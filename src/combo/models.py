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
                 device="cuda", dedicated_gpu=False, dynamic_batch=True, prefix_cache=True, selected_head=False, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.max_length, self.bs = model, max_length, batch_size
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        kw = {"torch_dtype": torch.float16}
        self.dedicated_gpu = dedicated_gpu and device == "cuda"
        self.dynamic_batch = self.dedicated_gpu and dynamic_batch
        self.prefix_cache = self.dedicated_gpu and prefix_cache
        self.head = None
        if device == "cuda" and not self.dedicated_gpu:
            kw.update(device_map="auto", max_memory={0: gpu_mem, "cpu": cpu_mem})
        self.m = AutoModelForCausalLM.from_pretrained(model, **kw).eval()
        self.dev = self.m.get_input_embeddings().weight.device
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
        if self.dedicated_gpu:
            # 큰 어휘 임베딩은 CPU에 두고, 모든 Transformer 층은 GPU에 상주시킨다.
            self.dev = torch.device("cuda")
            for name, module in self.m.model.named_children():
                if name != "embed_tokens":
                    module.to(self.dev)
        if self.dedicated_gpu or selected_head:
            # 비교 실험에서는 자동 배치 경로에서도 같은 no/yes 가중치만 사용한다.
            weight = self.m.get_output_embeddings().weight
            if weight.is_meta and self.m.config.tie_word_embeddings:
                weight = self.m.get_input_embeddings().weight
            if weight.is_meta:
                raise RuntimeError("리랭커의 출력 가중치를 읽을 수 없습니다.")
            self.head = weight.detach()[[self.no, self.yes]].to(self.dev)
        self.inst = instruction or "Given a Korean employee question, retrieve the internal company regulation passage that answers it"
        self.prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
                       "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def _shared_prefix(self, encoded):
        """같은 질문의 후보끼리만 공통 토큰의 K/V를 재사용한다."""
        import torch
        from transformers import DynamicCache

        class PrefixCache(DynamicCache):
            # 문서 부분을 저장하지 않으므로 다음 배치에 다른 후보의 정보가 섞이지 않는다.
            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                layer = self.layers[layer_idx]
                def join(prefix, current):
                    return torch.cat((prefix.expand(current.size(0), -1, -1, -1), current), dim=-2)
                return join(layer.keys, key_states), join(layer.values, value_states)

        n = 0
        for tokens in zip(*encoded):
            if len(set(tokens)) > 1 or n == 512:
                break
            n += 1
        n = min(n, min(map(len, encoded)) - 1)
        if n < 8:
            return 0, None
        with torch.no_grad():
            inputs = self.m.get_input_embeddings()(torch.tensor([encoded[0][:n]])).to(self.dev)
            prefix = self.m.model(inputs_embeds=inputs, use_cache=True).past_key_values
        return n, PrefixCache(prefix)

    def predict(self, pairs, batch_size=None, **_):
        import torch
        bs = batch_size or self.bs
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))  # 길이가 비슷한 것끼리 묶어 패딩을 줄인다
        scores = [0.0] * len(pairs)
        texts = [self.prefix + f"<Instruct>: {self.inst}\n<Query>: {q}\n<Document>: {doc}" + self.suffix for q, doc in pairs]
        if not texts:
            return scores
        encoded = self.tok(texts, padding=False, truncation=False)["input_ids"]
        if max(map(len, encoded)) > self.max_length:
            raise ValueError(f"Qwen reranker input exceeds {self.max_length} tokens")
        prefix_len, cache = 0, None
        if self.dynamic_batch:
            order.sort(key=lambda i: len(encoded[i]))
        if self.prefix_cache and len(encoded) > 1:
            prefix_len, cache = self._shared_prefix(encoded)
        s = 0
        while s < len(order):
            idx = order[s:s + bs]
            if self.dynamic_batch:
                while len(idx) > 1 and len(idx) * len(encoded[idx[-1]]) > 1024:
                    idx.pop()
            s += len(idx)
            enc = self.tok.pad({"input_ids": [encoded[i][prefix_len:] for i in idx]}, padding=True, return_tensors="pt")
            with torch.no_grad():
                if self.dedicated_gpu:
                    inputs = self.m.get_input_embeddings()(enc["input_ids"]).to(self.dev)
                    mask = enc["attention_mask"].to(self.dev)
                    # 패딩은 공통 접두사와 문서 사이에 있으므로 실제 토큰만 위치에 반영한다.
                    positions = mask.cumsum(-1) + prefix_len - 1 if cache is not None else None
                    if cache is not None:
                        mask = torch.nn.functional.pad(mask, (prefix_len, 0), value=1)
                    hidden = self.m.model(inputs_embeds=inputs, attention_mask=mask, position_ids=positions,
                                          past_key_values=cache, use_cache=False).last_hidden_state[:, -1, :]
                    del inputs
                elif self.head is not None:
                    hidden = self.m.model(**enc.to(self.dev), use_cache=False).last_hidden_state[:, -1, :]
                if self.head is not None:
                    two = torch.nn.functional.linear(hidden, self.head).float()
                    del hidden
                else:
                    logits = self.m(**enc.to(self.dev), logits_to_keep=1, use_cache=False).logits[:, -1, :]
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
                 timeout=600, cpu_only=False, keep_alive=None, **_):
        self.options = {"options": {"num_gpu": 0}} if cpu_only else {}
        if keep_alive:
            self.options["keep_alive"] = keep_alive
        self.name, self.url, self.bs, self.dimensions, self.timeout = model, base_url.rstrip("/"), batch_size, dimensions, timeout
        self.instruction, self.doc_prefix, self.max_seq_length = instruction or "", doc_prefix or "", 0

    def _embed(self, texts):
        import requests
        r = requests.post(f"{self.url}/api/embed", json={"model": self.name, "input": list(texts), "truncate": True, **self.options}, timeout=self.timeout)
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
