"""Shared Streamlit UI helpers (services cache, evidence rendering, pickers)."""
from __future__ import annotations

import html

import streamlit as st

from core.schemas import Evidence, Status

STATUS_COLOR = {
    Status.EXTRACTED: "#1F4E79", Status.AUTHOR_STATED: "#2E7D32", Status.HEURISTIC: "#B26A00",
    Status.AI_GENERATED: "#6A1B9A", Status.SUPPORTED: "#2E7D32", Status.UNVERIFIED: "#C62828",
}


@st.cache_resource(show_spinner="Starting PaperMind…")
def _services(_version: int):
    from ai_engine.pipeline import get_services
    return get_services()


def _session_services():
    """Public mode: one private library per browser session, kept in session state."""
    from pathlib import Path

    from ai_engine.pipeline import get_services
    from config import get_settings
    from utils import workspace as wsmod

    ws: Path | None = st.session_state.get("_pm_workspace")
    svc = st.session_state.get("_pm_services")
    if ws is not None and not ws.exists():          # expired and cleaned up: start fresh
        if svc is not None:
            svc.repo.close()
        svc, ws = None, None
        st.session_state["_pm_expired"] = True
    if ws is None:
        ws = wsmod.new_workspace()
        st.session_state["_pm_workspace"] = ws
    if svc is None:
        settings = st.session_state.get("_pm_settings") or get_settings()
        st.session_state["_pm_settings"] = settings
        with st.spinner("Starting PaperMind…"):
            svc = get_services(settings, workspace=ws)
        st.session_state["_pm_services"] = svc
    wsmod.touch(ws)
    return svc


def services():
    from config import PUBLIC_MODE
    if PUBLIC_MODE:
        return _session_services()
    return _services(st.session_state.get("services_version", 0))


def reset_services():
    from config import PUBLIC_MODE
    if PUBLIC_MODE:                     # only this visitor's session is affected
        svc = st.session_state.pop("_pm_services", None)
        if svc is not None:
            svc.repo.close()
        return
    st.session_state["services_version"] = st.session_state.get("services_version", 0) + 1
    st.cache_resource.clear()


def badge(status: str) -> str:
    color = STATUS_COLOR.get(status, "#555")
    label = Status.LABELS.get(status, status)
    return (f"<span style='background:{color}18;color:{color};border:1px solid {color}55;border-radius:10px;"
            f"padding:0 7px;font-size:0.75em;white-space:nowrap'>{html.escape(label)}</span>")


def render_evidence(evs: list[Evidence], show_paper: bool = False, empty: str = "Nothing found.",
                    show_confidence: bool = True, key: str = "") -> None:
    if not evs:
        st.caption(empty)
        return
    for i, e in enumerate(evs):
        meta = []
        if show_paper and e.paper_title:
            meta.append(f"<b>{html.escape(e.paper_title[:60])}</b>")
        if e.page:
            meta.append(f"p. {e.page}")
        if e.section:
            meta.append(e.section.replace("_", " "))
        if e.category and e.category not in ("Overview",):
            meta.append(html.escape(e.category))
        if show_confidence and e.confidence is not None and e.status != Status.EXTRACTED:
            meta.append(f"confidence {e.confidence:.0%}")
        st.markdown(
            f"<div style='margin:0 0 .55em 0;line-height:1.45'>• {html.escape(e.text)}<br>"
            f"<span style='font-size:.8em;color:#6b7280'>{' · '.join(meta)}</span> {badge(e.status)}</div>",
            unsafe_allow_html=True)
        if e.support and e.support != e.text:
            with st.expander("Supporting evidence", expanded=False):
                st.markdown(f"> {e.support}")


def legend() -> None:
    st.caption("📄 Extracted = verbatim from the paper · ✍️ Author-stated = the authors' own words · "
               "🧠 AI hypothesis = PaperMind inference · ✅/⚠️ = AI text checked against the paper")


def paper_options(svc) -> dict[str, int]:
    return {f"{p.title[:90]} ({p.year or 'n.d.'}) · #{p.id}": p.id for p in svc.repo.list_papers(order="title ASC")}


def pick_paper(svc, label: str = "Paper", key: str = "paper_pick") -> int | None:
    opts = paper_options(svc)
    if not opts:
        st.info("Your library is empty. Upload papers first.")
        st.page_link("pages/upload_papers.py", label="Upload papers", icon="📤")
        return None
    ids = list(opts.values())
    current = st.session_state.get("selected_paper")
    idx = ids.index(current) if current in ids else 0
    choice = st.selectbox(label, list(opts), index=idx, key=key)
    pid = opts[choice]
    st.session_state["selected_paper"] = pid
    return pid


def pick_papers(svc, label: str = "Papers", key: str = "papers_pick", default_all: bool = False,
                min_n: int = 1) -> list[int]:
    opts = paper_options(svc)
    if len(opts) < min_n:
        st.info(f"You need at least {min_n} paper(s) in the library for this page.")
        st.page_link("pages/upload_papers.py", label="Upload papers", icon="📤")
        return []
    # scope helpers: category / collection
    cats = [c.name for c in svc.repo.list_categories()]
    cols = svc.repo.list_collections()
    with st.expander("Quick select by category or collection"):
        c1, c2 = st.columns(2)
        cat = c1.selectbox("Category", ["—"] + cats, key=f"{key}_cat")
        col = c2.selectbox("Collection", ["—"] + [c.name for c in cols], key=f"{key}_col")
        if st.button("Apply", key=f"{key}_apply"):
            sel = set()
            if cat != "—":
                sel |= {p.id for p in svc.repo.list_papers(category=cat)}
            if col != "—":
                cid = next(c.id for c in cols if c.name == col)
                sel |= {p.id for p in svc.repo.list_papers(collection_id=cid)}
            st.session_state[key] = [k for k, v in opts.items() if v in sel]
            st.rerun()
    if key not in st.session_state:
        st.session_state[key] = list(opts) if default_all else []
    st.session_state[key] = [k for k in st.session_state[key] if k in opts]   # drop deleted papers
    chosen = st.multiselect(label, list(opts), key=key)
    return [opts[c] for c in chosen]


def download_buttons(name: str, report, key: str) -> None:
    from reports.docx_exporter import export_docx
    from reports.pdf_exporter import export_pdf
    from reports.report_builder import to_markdown
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ PDF", export_pdf(report), f"{name}.pdf", "application/pdf", key=f"{key}_pdf",
                       width="stretch")
    c2.download_button("⬇️ DOCX", export_docx(report), f"{name}.docx",
                       "application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"{key}_docx",
                       width="stretch")
    c3.download_button("⬇️ Markdown", to_markdown(report).encode(), f"{name}.md", "text/markdown", key=f"{key}_md",
                       width="stretch")


def llm_status(svc) -> str:
    return f"🤖 LLM: {svc.llm.label}" if svc.llm.enabled else "🤖 LLM: off (extractive mode)"
