from types import SimpleNamespace

import pytest

from src.combo.models import OllamaEmbedder, QwenReranker
from config import retrieval_options


def test_retrieval_options_preserve_normal_mode():
    assert retrieval_options({}) == (None, True, False, False, False)
    assert retrieval_options({"RAG_WARMUP": "0", "RAG_DEDICATED_GPU": "1"}) == (None, False, True, True, True)
    with pytest.raises(ValueError, match="RAG_ABLATION_STAGE"):
        retrieval_options({"RAG_ABLATION_STAGE": "5"})


@pytest.mark.parametrize("stage, switches", [
    (0, (False, False, False, False)),
    (1, (True, False, False, False)),
    (2, (True, True, False, False)),
    (3, (True, True, True, False)),
    (4, (True, True, True, True)),
])
def test_stage_overrides_normal_settings(stage, switches):
    options = retrieval_options({"RAG_ABLATION_STAGE": str(stage), "RAG_WARMUP": "0", "RAG_DEDICATED_GPU": "1"})
    assert options == (stage, *switches)


def test_embedding_residency_and_device(monkeypatch):
    calls = []

    def post(url, json, timeout):
        calls.append(json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"embeddings": [[3, 4]]})

    monkeypatch.setattr("requests.post", post)
    model = OllamaEmbedder("test", cpu_only=True, keep_alive="30m")
    assert model.encode_queries(["준비"])[0].tolist() == pytest.approx([0.6, 0.8])
    assert calls[0]["options"] == {"num_gpu": 0}
    assert calls[0]["keep_alive"] == "30m"
    OllamaEmbedder("test").encode_docs(["문서"])
    assert "options" not in calls[1] and "keep_alive" not in calls[1]


def test_selected_logits_match_full_forward_with_mixed_lengths():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "a": 2, "b": 3}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    r = QwenReranker.__new__(QwenReranker)
    r.tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", padding_side="left")
    r.m = Qwen3ForCausalLM(Qwen3Config(vocab_size=8, hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                      head_dim=8, tie_word_embeddings=True)).eval()
    r.no, r.yes, r.bs, r.max_length = 2, 3, 6, 1024
    r.inst = r.suffix = ""
    r.prefix = "a b " * 6  # 실제 지시문처럼 공통 부분이 캐시 하한 8토큰을 넘도록 한다.
    r.dev = torch.device("cpu")
    pairs = [("a", "a " * 360), ("a", "b"), ("b", "b " * 340), ("a", "a")]
    r.dedicated_gpu = r.dynamic_batch = r.prefix_cache = False
    r.head = None
    baseline = r.predict(pairs)
    r.head = r.m.get_output_embeddings().weight.detach()[[r.no, r.yes]]
    calls = []

    def capture(module, args, kwargs):
        calls.append((kwargs.get("use_cache"), kwargs.get("past_key_values") is not None))

    hook = r.m.model.register_forward_pre_hook(capture, with_kwargs=True)
    for stage in range(5):
        _, _, r.dedicated_gpu, r.dynamic_batch, r.prefix_cache = retrieval_options({"RAG_ABLATION_STAGE": str(stage)})
        calls.clear()
        assert r.predict(pairs) == pytest.approx(baseline, abs=1e-5)
        assert sum(bool(prime) for prime, _ in calls) == int(stage == 4)
        assert sum(not prime for prime, _ in calls) == (2 if stage >= 3 else 1)
        assert all(cached == (stage == 4) for prime, cached in calls if not prime)
    hook.remove()
    assert r.predict([]) == []
    with pytest.raises(ValueError):
        r.predict([("a", "b " * 1100)])
