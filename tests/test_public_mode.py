"""Public (hosted) mode: per-session isolation and locked-down settings."""
import os
import time
from pathlib import Path

import pytest

import config

ROOT = Path(__file__).resolve().parent.parent


def test_workspaces_are_isolated(sample_pdfs, tmp_path):
    from ai_engine.pipeline import get_services, ingest_pdf
    a = get_services(workspace=tmp_path / "a")
    b = get_services(workspace=tmp_path / "b")
    res = ingest_pdf(sample_pdfs["cnn_ids"], "cnn_ids.pdf", a)
    assert res.error is None
    assert a.repo.count_papers() == 1
    assert b.repo.count_papers() == 0                      # the other visitor sees nothing
    assert Path(a.repo.get_paper(res.paper_id).file_path).parent == tmp_path / "a" / "uploads"
    assert b.retriever.retrieve("intrusion detection") == []
    a.repo.close()
    b.repo.close()


def test_settings_not_written_in_public_mode(monkeypatch):
    monkeypatch.setattr(config, "PUBLIC_MODE", True)
    before = config.SETTINGS_PATH.read_text() if config.SETTINGS_PATH.exists() else None
    s = config.Settings()
    s.llm.provider = "anthropic"
    s.save()
    after = config.SETTINGS_PATH.read_text() if config.SETTINGS_PATH.exists() else None
    assert before == after


def test_stale_workspaces_are_cleaned():
    from utils import workspace
    fresh, stale = workspace.new_workspace(), workspace.new_workspace()
    old = time.time() - 10 * 3600
    os.utime(stale / ".alive", (old, old))
    workspace.cleanup_stale(ttl_hours=6)
    assert fresh.exists() and not stale.exists()
    workspace.delete_workspace(fresh)


@pytest.mark.parametrize("script", ["app.py", "pages/settings.py", "pages/upload_papers.py"])
def test_pages_run_in_public_mode(script, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(config, "PUBLIC_MODE", True)
    at = AppTest.from_file(str(ROOT / script), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    if script == "pages/settings.py":
        providers = at.selectbox[0].options
        assert not any("Ollama" in p for p in providers)   # no server-side calls to visitor URLs
        assert at.session_state["_pm_workspace"].exists()
