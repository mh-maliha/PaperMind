"""PaperMind – AI Research Assistant.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="PaperMind", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

from utils.ui import llm_status, services  # noqa: E402

pages = {
    "Overview": [
        st.Page("pages/dashboard.py", title="Dashboard", icon="📊", default=True),
    ],
    "Papers": [
        st.Page("pages/upload_papers.py", title="Upload Papers", icon="📤"),
        st.Page("pages/paper_library.py", title="Paper Library", icon="📚"),
        st.Page("pages/paper_analysis.py", title="Paper Analysis", icon="🔬"),
    ],
    "Research": [
        st.Page("pages/paper_comparison.py", title="Paper Comparison", icon="⚖️"),
        st.Page("pages/research_chat.py", title="Research Chat", icon="💬"),
        st.Page("pages/research_gaps.py", title="Research Gaps", icon="🧭"),
        st.Page("pages/report_generator.py", title="Reports", icon="📝"),
    ],
    "System": [
        st.Page("pages/settings.py", title="Settings", icon="⚙️"),
    ],
}

nav = st.navigation(pages)
_logo = Path(__file__).resolve().parent / "assets" / "logo.png"
if hasattr(st, "logo") and _logo.exists():
    st.logo(str(_logo))

with st.sidebar:
    st.markdown("### 🧠 PaperMind")
    st.caption("AI Research Assistant")
    try:
        from config import PUBLIC_MODE, SESSION_TTL_HOURS
        svc = services()
        if PUBLIC_MODE:
            st.caption(f"🔒 Private session: your papers are visible only to you and are deleted after "
                       f"{SESSION_TTL_HOURS:g} h of inactivity.")
            if st.session_state.pop("_pm_expired", False):
                st.warning("Your previous session expired, so its papers were removed.")
        st.caption(f"📚 {svc.repo.count_papers()} papers in library")
        st.caption(llm_status(svc))
        st.caption(f"🔎 Search: {svc.store.backend}")
    except Exception as exc:  # pragma: no cover
        st.error(f"Startup error: {exc}")

nav.run()
