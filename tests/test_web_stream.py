"""Exercise the real HTTP handler without loading models or accessing a database."""

import json
import threading
import urllib.request
from pathlib import Path

import pytest

from regcheck.nl import stream_answer


def test_hidden_blocks_and_partial_tags():
    parts = []
    result = stream_answer(["<thi", "nk>private", "</thi", "nk>가", None, "나", " < 4"], parts.append)
    assert result == "".join(parts) == "가나 < 4"
    assert len(parts) >= 2


@pytest.fixture
def server(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "app"))
    import web_server

    with web_server.ThreadingHTTPServer(("127.0.0.1", 0), web_server.Handler) as http:
        worker = threading.Thread(target=http.serve_forever, daemon=True)
        worker.start()

        def post(stream=True):
            headers = {"Content-Type": "application/json"}
            if stream:
                headers["Accept"] = "application/x-ndjson"
            return urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{http.server_port}/api/ask",
                data=b'{"q":"test"}', headers=headers), timeout=5)

        try:
            yield web_server.web_chat, post
        finally:
            http.shutdown()
            worker.join()


def test_partial_content_arrives_before_verified_answer(server, monkeypatch):
    chat, post = server
    released = threading.Event()

    def ask(question, history, on_token=None):
        if on_token:
            on_token("초안")
            assert released.wait(timeout=4)
            on_token("입니다")
        return {"answer": "최종 답변", "entries": [], "cited": []}

    monkeypatch.setattr(chat, "ask", ask)
    with post() as r:
        assert json.loads(r.readline()) == {"delta": "초안"}
        released.set()
        assert json.loads(r.readline()) == {"delta": "입니다"}
        final = json.loads(r.readline())["final"]
        assert final["answer"] == "최종 답변"
        assert not r.read()
    with post(stream=False) as r:
        assert json.load(r) == final


def test_interrupted_draft_is_never_final(server, monkeypatch):
    chat, post = server

    def fail(question, history, on_token):
        on_token("초안")
        raise ValueError("private error")

    monkeypatch.setattr(chat, "ask", fail)
    with post() as r:
        draft, error = [json.loads(line) for line in r]
    assert draft == {"delta": "초안"}
    assert "error" in error and "private" not in error["error"]
    assert "final" not in error
