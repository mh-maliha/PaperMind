"""Execute every Streamlit page.

Uses Streamlit's AppTest when Streamlit is installed; otherwise a lightweight
stub so page code is still exercised in minimal environments.
"""
import importlib.util
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["dashboard", "upload_papers", "paper_library", "paper_analysis", "paper_comparison", "research_chat",
         "research_gaps", "report_generator", "settings"]
HAS_ST = importlib.util.find_spec("streamlit") is not None


@pytest.fixture(scope="module")
def library(svc):
    """Point the app's cached services at the populated test library."""
    return svc


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page, library, monkeypatch):
    if HAS_ST:
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / "pages" / f"{page}.py"), default_timeout=60)
        import utils.ui as ui
        monkeypatch.setattr(ui, "services", lambda: library)
        at.run()
        assert not at.exception, at.exception
        return
    from tests.streamlit_stub import RerunPage, StopPage, make_stub
    st = make_stub(chat_question="What are its limitations?")
    monkeypatch.setitem(sys.modules, "streamlit", st)
    for mod in [m for m in sys.modules if m == "utils.ui"]:
        monkeypatch.delitem(sys.modules, mod)
    import utils.ui as ui
    monkeypatch.setattr(ui, "services", lambda: library)
    try:
        runpy.run_path(str(ROOT / "pages" / f"{page}.py"), run_name="__main__")
    except (StopPage, RerunPage):
        pass
    assert not st.errors, st.errors
