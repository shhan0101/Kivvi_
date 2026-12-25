"""개정 영향 분석용 검색. 입력은 원문 색인과 개정 질의로 한정한다."""
import json
import os
from pathlib import Path

from .db import load_env


def _setting(name, default):
    if name in os.environ:
        return os.environ[name]
    return load_env().get(name, default).strip("'\"")


def use_hybrid():
    backend = _setting("IMPACT_RETRIEVAL", "hybrid")
    if backend not in {"hybrid", "baseline"}:
        raise ValueError("IMPACT_RETRIEVAL must be hybrid or baseline")
    return backend == "hybrid"


def _articles(ids, vector, keyword, weight, k):
    """Fuse chunk ranks first, then retain each article's highest ranked chunk."""
    scores = {}
    for rows, w in ((vector, weight), (keyword, 1 - weight)):
        if w > 0:
            for rank, i in enumerate(rows, 1):
                scores[i] = scores.get(i, 0.0) + w / (60 + rank)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return list(dict.fromkeys(ids[i] for i in ordered))[:k]


def build_hybrid(root: Path, ctx=None, *, timeout=300):
    import numpy as np
    from kiwipiepy import Kiwi
    from search.bm25 import BM25
    from .vectors import IMPACT_QUERY_INSTRUCT, Index, OllamaEncoder

    weight = float(_setting("IMPACT_VECTOR_WEIGHT", "0.9"))
    if not 0 <= weight <= 1:
        raise ValueError("IMPACT_VECTOR_WEIGHT must be between 0 and 1")
    out = root / "out"
    index = Index(out / "vector/qwen3-embedding-4b-q8_0")
    if index.model_name != "qwen3-embedding:4b-q8_0":
        raise ValueError(f"Unexpected index model: {index.model_name}")
    encoder = OllamaEncoder(index.model_name, IMPACT_QUERY_INSTRUCT, timeout=timeout)
    ext = np.load(out / "kg/ext_emb_q4b.npy")
    ext_ids = json.loads((out / "kg/ext_ids.json").read_text(encoding="utf-8"))
    if len(index.vecs) != len(index.chunks) or len(ext) != len(ext_ids):
        raise ValueError("Vector and chunk counts differ")
    vectors = np.vstack((index.vecs, ext)).astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid or empty embedding in impact index")
    vectors /= norms
    ids = [c["article_id"] for c in index.chunks] + ext_ids
    if ctx is None:
        from .impact_view import load_context
        regs = [json.loads(p.read_text(encoding="utf-8")) for p in (out / "parsed").glob("[0-9]*.json")]
        ctx = load_context(root, {r["reg_id"]: r for r in regs})
    if ctx is None:
        raise FileNotFoundError("Missing impact graph nodes or edges")
    texts = [c["text"] for c in index.chunks] + [ctx.unit_text[i] for i in ext_ids]
    kiwi = Kiwi(num_workers=2)
    bm = BM25([(i, [t.form for t in tokens]) for i, tokens in enumerate(kiwi.tokenize(texts))])

    def rag(q, k):
        if k <= 0 or not q.strip():
            return []
        # Match the legacy impact pool depth and query truncation.
        vector, keyword = [], []
        if weight > 0:
            query = encoder.encode([q[:1200]], normalize_embeddings=True)[0]
            if not np.isfinite(query).all():
                raise ValueError("Invalid query embedding")
            vector = np.argsort(-(vectors @ query), kind="stable")[:200]
        if weight < 1:
            terms = [t.form for t in kiwi.tokenize(q) if not t.tag.startswith(("J", "E", "SF", "SP", "SS", "SE", "SO"))]
            keyword = [i for i, _ in bm.top(terms, k=200)]
        return _articles(ids, vector, keyword, weight, k)

    return rag
