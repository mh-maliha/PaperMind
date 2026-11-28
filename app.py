"""PaperMind – AI Research Assistant.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

_favicon = ROOT / "assets" / "favicon.png"
st.set_page_config(page_title="PaperMind · AI Research Workspace", page_icon=str(_favicon) if _favicon.exists() else "🧠",
                   layout="wide", initial_sidebar_state="auto")

from utils.ui import apply_theme, services  # noqa: E402

apply_theme()

# URL paths come from the file names, so renaming a title never breaks links.
pages = {
    "Workspace": [
        st.Page("pages/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True),
        st.Page("pages/upload_papers.py", title="Upload Papers", icon=":material/upload_file:"),
        st.Page("pages/paper_library.py", title="Paper Library", icon=":material/library_books:"),
    ],
    "Research": [
        st.Page("pages/paper_analysis.py", title="Paper Analysis", icon=":material/biotech:"),
        st.Page("pages/paper_comparison.py", title="Paper Comparison", icon=":material/compare_arrows:"),
        st.Page("pages/research_gaps.py", title="Research Insights", icon=":material/insights:"),
        st.Page("pages/research_chat.py", title="Research Assistant", icon=":material/forum:"),
        st.Page("pages/report_generator.py", title="Reports", icon=":material/description:"),
    ],
    "System": [
        st.Page("pages/settings.py", title="Settings", icon=":material/settings:"),
    ],
}

nav = st.navigation(pages)
_wordmark, _icon = ROOT / "assets" / "logo_wordmark.png", ROOT / "assets" / "logo.png"
if _wordmark.exists():
    st.logo(str(_wordmark), size="large", icon_image=str(_icon) if _icon.exists() else None)

with st.sidebar:
    try:
        from config import PUBLIC_MODE, SESSION_TTL_HOURS
        svc = services()
        llm = svc.llm.label if svc.llm.enabled else "Off · extractive"
        rows = [("Papers", str(svc.repo.count_papers())), ("Language model", llm), ("Search", svc.store.backend)]
        body = "".join(f"<div class='pm-side-row'><span>{html.escape(k)}</span><span>{html.escape(v)}</span></div>"
                       for k, v in rows)
        note = ""
        if PUBLIC_MODE:
            note = (f"<div class='pm-side-note'>🔒 Private session: your papers are visible only to you and are deleted "
                    f"after {SESSION_TTL_HOURS:g} h of inactivity.</div>")
        st.html(f"<div class='pm-side-panel'><div class='pm-side-title'>Workspace</div>{body}{note}</div>")
        if PUBLIC_MODE and st.session_state.pop("_pm_expired", False):
            st.warning("Your previous session expired, so its papers were removed.")
    except Exception as exc:  # pragma: no cover
        st.error(f"Startup error: {exc}")

nav.run()
