"""검색용 임베딩 캐시, Ollama 클라이언트와 리랭커."""
import gc
import hashlib
import os
import re
import subprocess

import numpy as np


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:12]


def safe(name):
    """파일 이름에 쓸 수 있게: 'Qwen/Qwen3-Embedding-0.6B' -> 'qwen3-embedding-0.6b'."""
    tail = str(name).split("/")[-1].lower()
    return re.sub(r"[^0-9a-z가-힣._-]+", "-", tail).strip("-")


def free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


class CrossReranker:
    """sentence-transformers CrossEncoder (bge-reranker-v2-m3 등). 운영 코드(Searcher)와 같이 기본은 fp32다."""

    def __init__(self, model, max_length=0, fp16=False, device="cuda", trust_remote_code=False, batch_size=16, **_):
        from sentence_transformers import CrossEncoder
        kw = {"device": device, "trust_remote_code": trust_remote_code}
        if max_length:
            kw["max_length"] = max_length
        self.name, self.bs = model, batch_size
        self.m = CrossEncoder(model, **kw)
        if fp16 and device == "cuda":
            self.m.model.half()

    def predict(self, pairs, batch_size=None, **_):
        return [float(x) for x in self.m.predict(pairs, batch_size=batch_size or self.bs, show_progress_bar=False)]

    def close(self):
        del self.m
        free_gpu()


class QwenReranker:
    """Qwen3-Reranker 계열: 'yes'/'no' 토큰 확률로 점수를 낸다. 모델이 GPU에 안 들어가면 gpu_mem만 GPU에 두고 나머지는 CPU로 넘긴다."""

    def __init__(self, model, max_length=4096, gpu_mem="6GiB", cpu_mem="24GiB", batch_size=4, instruction=None,
                 device="cuda", **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.max_length, self.bs = model, max_length, batch_size
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        kw = {"torch_dtype": torch.float16}
        if device == "cuda":
            kw.update(device_map="auto", max_memory={0: gpu_mem, "cpu": cpu_mem})
        self.m = AutoModelForCausalLM.from_pretrained(model, **kw).eval()
        self.dev = self.m.get_input_embeddings().weight.device
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        self.inst = instruction or "Given a Korean employee question, retrieve the internal company regulation passage that answers it"
        self.prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
                       "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def predict(self, pairs, batch_size=None, **_):
        import torch
        bs = batch_size or self.bs
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))  # 길이가 비슷한 것끼리 묶어 패딩을 줄인다
        scores = [0.0] * len(pairs)
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            texts = [self.prefix + f"<Instruct>: {self.inst}\n<Query>: {pairs[i][0]}\n<Document>: {pairs[i][1]}" + self.suffix for i in idx]
            enc = self.tok(texts, padding=True, truncation=False, return_tensors="pt")
            if enc["input_ids"].shape[1] > self.max_length:
                raise ValueError(f"Qwen reranker input exceeds {self.max_length} tokens")
            enc = enc.to(self.dev)
            with torch.no_grad():
                # 마지막 위치만 계산한다(logits_to_keep=1): 전체 위치의 어휘 로짓(15만 차원)을 만들지 않아 메모리와 시간이 크게 준다
                logits = self.m(**enc, logits_to_keep=1, use_cache=False).logits[:, -1, :]
            two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
            for i, p in zip(idx, torch.softmax(two, dim=1)[:, 1].tolist()):
                scores[i] = float(p)
        return scores

    def close(self):
        del self.m
        free_gpu()


class OllamaEmbedder:
    """Ollama로 서빙하는 임베딩 모델 (예: qwen3-embedding:4b-q8_0, 2,560차원). 문서 벡터를 emb_<E>.npy로 저장해 쓰므로 DB 차원 제한이 없다.
    dimensions를 주면 앞쪽 N차원만 쓴다(Matryoshka 축소). max_seq_length는 Ollama 쪽 num_ctx가 정한다."""

    def __init__(self, model, base_url="http://localhost:11434", instruction="", doc_prefix="", batch_size=16, dimensions=0,
                 timeout=600, **_):
        self.name, self.url, self.bs, self.dimensions, self.timeout = model, base_url.rstrip("/"), batch_size, dimensions, timeout
        self.instruction, self.doc_prefix, self.max_seq_length = instruction or "", doc_prefix or "", 0

    def _embed(self, texts):
        import requests
        r = requests.post(f"{self.url}/api/embed", json={"model": self.name, "input": list(texts), "truncate": True}, timeout=self.timeout)
        r.raise_for_status()
        v = np.array(r.json()["embeddings"], dtype=np.float32)
        if self.dimensions:
            v = v[:, :self.dimensions]
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    def encode_queries(self, texts):
        return self._embed([self.instruction + t for t in texts])

    def encode_docs(self, texts):
        out = []
        for i in range(0, len(texts), self.bs):
            out.append(self._embed([self.doc_prefix + t for t in texts[i:i + self.bs]]))
            if (i // self.bs) % 20 == 0:
                print(f"  문서 임베딩 {i}/{len(texts)}", flush=True)
        return np.vstack(out)

    def close(self):
        try:
            subprocess.run(["ollama", "stop", self.name], capture_output=True, timeout=60)
        except Exception:  # noqa: BLE001
            pass


def make_reranker(spec):
    """kind = "none" 이면 None(리랭커 없음, RRF 순서 그대로). "cross" 또는 "qwen"."""
    spec = dict(spec)
    kind = spec.pop("kind", "cross")
    if kind == "none":
        return None
    header = spec.pop("header", None)
    r = {"cross": CrossReranker, "qwen": QwenReranker}[kind](**spec)
    r.header = header
    return r


def doc_vectors(embedder, texts, path, meta):
    """색인 청크 전체의 문서 벡터. 같은 모델·접두어·본문이면 디스크 캐시(emb_<E>.npy)를 쓴다. meta가 다르면 오류."""
    import json
    meta_path = path[:-4] + ".meta.json"
    if os.path.exists(path) and os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as file:
            old = json.load(file)
        if old != meta:
            raise RuntimeError(f"{os.path.basename(path)}가 다른 설정으로 만들어졌습니다 (모델·접두어·본문이 다름). 이름을 바꾸거나 파일을 옮기세요.\n  기존 {old}\n  지금 {meta}")
        return np.load(path)
    mat = embedder.encode_docs(texts).astype(np.float32)
    np.save(path, mat)
    with open(meta_path, "w", encoding="utf-8") as file:
        json.dump(meta, file, ensure_ascii=False)
    return mat
