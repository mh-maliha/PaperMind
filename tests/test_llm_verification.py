"""LLM integration tested against a mock Ollama server (no model needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ai_engine.llm_client import LLMConfig, complete, list_ollama_models
from ai_engine.verification import verify_claims
from core.schemas import Sentence, Status

CANNED = ("**Key results**\n- The proposed CNN achieves an accuracy of 98.7% on the NSL-KDD test set [1].\n"
          "- The model was also validated on 14 hospitals with 99.9% accuracy [2].\n")


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"models": [{"name": "mock:latest"}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"message": {"content": CANNED}}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def mock_ollama():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_verification_flags_hallucinations():
    sents = [Sentence("The proposed CNN achieves an accuracy of 98.7% and a macro F1-score of 0.97 on the NSL-KDD test set.",
                      3, "results", 0)]
    out = verify_claims(CANNED, sents, sents[0].text)
    assert out[0].status == Status.SUPPORTED and out[0].page == 3
    assert out[1].status == Status.UNVERIFIED          # invented claim + numbers not in paper


def test_ollama_client(mock_ollama):
    cfg = LLMConfig("ollama", model="mock", base_url=mock_ollama)
    assert list_ollama_models(mock_ollama) == ["mock:latest"]
    assert "98.7%" in complete(cfg, "sys", "prompt")


def test_chatbot_llm_mode(svc, mock_ollama):
    from rag.chatbot import ResearchChatbot
    svc.llm = LLMConfig("ollama", model="mock", base_url=mock_ollama)
    try:
        a = ResearchChatbot(svc).ask("What accuracy does the model reach?", [svc.ids["cnn_ids"]], use_llm=True)
        assert a.mode == "llm" and a.citations
        assert "could not be matched" in a.text           # the invented hospital claim is flagged
    finally:
        svc.llm = LLMConfig()


def test_llm_paper_analysis(svc, mock_ollama):
    from ai_engine.pipeline import load_bundle, run_llm_analysis
    svc.llm = LLMConfig("ollama", model="mock", base_url=mock_ollama)
    try:
        assert run_llm_analysis(svc.ids["cnn_ids"], svc) == []
        b = load_bundle(svc.repo, svc.ids["cnn_ids"])
        assert b.summary.abstractive and b.limitations.llm_critique
        assert {c.status for c in b.summary.abstractive_claims} == {Status.SUPPORTED, Status.UNVERIFIED}
    finally:
        svc.llm = LLMConfig()


def test_llm_unreachable_falls_back(svc):
    from rag.chatbot import ResearchChatbot
    svc.llm = LLMConfig("ollama", model="x", base_url="http://127.0.0.1:9", timeout=2)
    try:
        a = ResearchChatbot(svc).ask("What are its limitations?", [svc.ids["cnn_ids"]], use_llm=True)
        assert a.mode == "extractive" and "LLM unavailable" in a.text
    finally:
        svc.llm = LLMConfig()
