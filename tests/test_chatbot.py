import unittest
from types import SimpleNamespace

from chatbot import chat, standalone


class ChatTests(unittest.TestCase):
    def test_chat(self):
        turns = iter(["A?", "B?", "C?", "D?", "E?", "/reset", "F?", "/exit"])
        prompts, outputs = [], []
        def rewrite(system, user):
            prompts.append(user)
            return user.splitlines()[-1]
        def ask(question, k, on_token):
            self.assertEqual(k, 15)
            on_token("preview")
            return {"answer": "verified"}
        bot = SimpleNamespace(generator=SimpleNamespace(_ask=rewrite), ask=ask)
        chat(bot, 15, lambda _: next(turns), lambda msg, **kwargs: outputs.append(msg))
        self.assertEqual(len(prompts), 4)
        self.assertIn("B?\nC?\nD?", prompts[-1])
        self.assertNotIn("A?", prompts[-1])
        self.assertNotIn("verified", prompts[-1])
        self.assertEqual(outputs.count("preview"), 6)
        self.assertEqual(outputs[-1], "verified")

    def test_followup(self):
        self.assertEqual(standalone("얼마?", ["식대?"], lambda *_: "식대는 얼마?"), "식대는 얼마?")
        self.assertEqual(standalone("얼마?", ["식대?"], lambda *_: "식대는 500원?"), "얼마?")


def test_web_generator_is_isolated(monkeypatch):
    from app import web_chat
    from src.answer import pipeline
    from src.answer.generate import Generator

    original_ask = Generator._ask
    monkeypatch.setattr("config.RAG_WARMUP", False)
    monkeypatch.setattr(web_chat, "_state", {"assistant": None, "loading": False, "error": None})
    monkeypatch.setattr(web_chat, "_request_answer", lambda system, user: "ok")
    monkeypatch.setattr(pipeline, "Assistant", lambda generator_factory: generator_factory())
    web_chat._load()
    assert web_chat._state["error"] is None
    assert web_chat._state["assistant"]._ask("", "") == "ok"
    assert Generator._ask is original_ask


def test_web_ready_only_after_warmup(monkeypatch):
    from app import web_chat
    from src.answer import pipeline

    state = {"assistant": None, "loading": False, "error": None}
    observed = []
    def prime():
        observed.append((state["assistant"], state["loading"]))
    bot = SimpleNamespace(searcher=SimpleNamespace(warmup=prime))
    monkeypatch.setattr("config.RAG_WARMUP", True)
    monkeypatch.setattr(web_chat, "_state", state)
    monkeypatch.setattr(pipeline, "Assistant", lambda **kwargs: bot)
    web_chat._load()
    web_chat._load()
    assert observed == [(None, True)]
    assert state == {"assistant": bot, "loading": False, "error": None}


def test_baseline_prepares_client_without_model_warmup(monkeypatch):
    from app import web_chat
    from src.answer import pipeline

    calls = []
    bot = SimpleNamespace(searcher=SimpleNamespace(warmup=lambda: calls.append("warmup")))
    monkeypatch.setattr(web_chat, "_state", {"assistant": None, "loading": False, "error": None})
    monkeypatch.setattr(web_chat, "MODEL", "gpt-test")
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setattr("config.RAG_ABLATION_STAGE", 0)
    monkeypatch.setattr("config.RAG_WARMUP", False)
    monkeypatch.setattr("regcheck.nl.prepare_chat", calls.append)
    monkeypatch.setattr(pipeline, "Assistant", lambda **kwargs: bot)
    web_chat._load()
    assert web_chat._state["assistant"] is bot
    assert calls == ["gpt-test"]


def test_skip_sentence_verifier_but_keep_other_guards(monkeypatch):
    from unittest.mock import Mock
    from src.answer import pipeline

    entry = {"문서명": "지침", "조문상태": "현행", "article": "제4조", "body": "식대 9,000원 이내"}
    searcher = SimpleNamespace(assemble=lambda _: {"groups": [{"items": [entry]}]},
                               kiwi=None, last_hint=None, close=lambda: None)
    monkeypatch.setattr(pipeline, "Searcher", lambda: searcher)
    monkeypatch.setattr(pipeline, "GAP_CHECK", False)
    monkeypatch.setattr(pipeline, "missing_terms", lambda *_: ["확인용"])
    for parallel in (False, True):
        monkeypatch.setattr(pipeline, "FAST_PIPELINE", parallel)
        generator = Mock()
        generator.conflicts.return_value = ([], True)
        generator.verify.side_effect = AssertionError("unexpected sentence verification")
        bot = pipeline.Assistant(scope_filter=False, use_glossary=False, generator_factory=lambda: generator)
        monkeypatch.setattr(bot, "_retrieve", lambda *_: [entry])
        try:
            generator.answer.return_value = {"answer": "식대 9,000원 이내[1]", "cited": [1], "warnings": []}
            result = bot.ask("식대는?")
            assert result["mode"] == "answer"
            assert any("확인용" in warning for warning in result["warnings"])
            generator.conflicts.assert_called_once()
            generator.answer.return_value = {"answer": "식대 20,000원[1]", "cited": [1], "warnings": []}
            assert bot.ask("식대는?")["mode"] == "partial"
        finally:
            bot.close()
        generator.verify.assert_not_called()
