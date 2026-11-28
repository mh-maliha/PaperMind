"""Shared Streamlit UI: services cache, design-system components, evidence rendering, pickers.

All HTML built here escapes every value that can come from a PDF or a user
(titles, authors, evidence text…). Only static markup is left unescaped.
"""
from __future__ import annotations

import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

from core.schemas import Evidence, Status

ASSETS = Path(__file__).resolve().parent.parent / "assets"

# Evidence status → accent colour (forest/sage palette; amber/red only for caution states).
STATUS_COLOR = {
    Status.EXTRACTED: "#244B3C", Status.AUTHOR_STATED: "#2E6B4F", Status.HEURISTIC: "#9A6A1E",
    Status.AI_GENERATED: "#4F6F7C", Status.SUPPORTED: "#2E6B4F", Status.UNVERIFIED: "#A64B3C",
}

# Material icon paths (Apache 2.0) for the few HTML components that need an icon.
_ICONS = {
    "doc": "M14 2H6c-1.1 0-2 .9-2 2v16c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V8l-6-6zm2 16H8v-2h8v2zm0-4H8v-2h8v2zm-3-5V3.5L18.5 9H13z",
    "check": "M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z",
    "topic": "M12 2 6.5 11h11L12 2zm5.5 11a4.5 4.5 0 1 0 0 9 4.5 4.5 0 0 0 0-9zM3 13.5h8v8H3v-8z",
    "folder": "M10 4H4c-1.1 0-1.99.9-1.99 2L2 18c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V8c0-1.1-.9-2-2-2h-8l-2-2z",
    "upload": "M9 16h6v-6h4l-7-7-7 7h4v6zm-4 2h14v2H5v-2z",
    "search": "M15.5 14h-.79l-.28-.27A6.47 6.47 0 0 0 16 9.5 6.5 6.5 0 1 0 9.5 16c1.61 0 3.09-.59 4.23-1.57l.27.28v.79l5 4.99L20.49 19l-4.99-5zm-6 0C7.01 14 5 11.99 5 9.5S7.01 5 9.5 5 14 7.01 14 9.5 11.99 14 9.5 14z",
    "book": "M18 2H6c-1.1 0-2 .9-2 2v16c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2zM6 4h5v8l-2.5-1.5L6 12V4z",
    "chat": "M20 2H4c-1.1 0-1.99.9-1.99 2L2 22l4-4h14c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2zM6 9h12v2H6V9zm8 5H6v-2h8v2zm4-6H6V6h12v2z",
    "compare": "M9.01 14H2v2h7.01v3L13 15l-3.99-4v3zm5.98-1v-3H22V8h-7.01V5L11 9l3.99 4z",
    "bulb": "M9 21c0 .55.45 1 1 1h4c.55 0 1-.45 1-1v-1H9v1zm3-19C8.14 2 5 5.14 5 9c0 2.38 1.19 4.47 3 5.74V17c0 .55.45 1 1 1h6c.55 0 1-.45 1-1v-2.26c1.81-1.27 3-3.36 3-5.74 0-3.86-3.14-7-7-7z",
    "pages": "M4 6H2v14c0 1.1.9 2 2 2h14v-2H4V6zm16-4H8c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2zm-1 9H9V9h10v2zm-4 4H9v-2h6v2zm4-8H9V5h10v2z",
}

e = html.escape  # short alias for the HTML builders below


def svg(name: str) -> str:
    """An icon as a CSS-masked span: st.html sanitises inline <svg>, so the shapes live in the stylesheet."""
    return f"<span class='pm-i pm-i-{name if name in _ICONS else 'doc'}' aria-hidden='true'></span>"


def _icon_css() -> str:
    from urllib.parse import quote
    rules = [".pm-i{display:inline-block;width:1.15rem;height:1.15rem;background-color:currentColor;"
             "-webkit-mask:var(--pm-i) center/contain no-repeat;mask:var(--pm-i) center/contain no-repeat}"]
    for name, path in _ICONS.items():
        svg_doc = quote(f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='{path}'/></svg>")
        rules.append(f'.pm-i-{name}{{--pm-i:url("data:image/svg+xml,{svg_doc}")}}')
    return "\n".join(rules)


# ====================================================================== services
@st.cache_resource(show_spinner="Starting PaperMind…")
def _services(_version: int):
    from ai_engine.pipeline import get_services
    return get_services()


def _session_services():
    """Public mode: one private library per browser session, kept in session state."""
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


# ====================================================================== design system
@lru_cache(maxsize=1)
def _css() -> str:
    path = ASSETS / "styles.css"
    return (path.read_text(encoding="utf-8") if path.exists() else "") + "\n" + _icon_css()


def apply_theme() -> None:
    """Inject the shared stylesheet (called once per run from app.py)."""
    st.session_state["_pm_card_n"] = 0          # card keys restart each run, so they stay stable
    css = _css()
    if css:
        st.html(f"<style>{css}</style>")


def card(**kwargs):
    """A bordered container styled as a white card (CSS targets the `st-key-pmcard…` class)."""
    n = st.session_state.get("_pm_card_n", 0) + 1
    st.session_state["_pm_card_n"] = n
    return st.container(border=True, key=kwargs.pop("key", None) or f"pmcard_{n}", **kwargs)


def page_header(title: str, description: str = "", eyebrow: str = "") -> None:
    st.html(f"<div class='pm-header'>{f'<span class=pm-eyebrow>{e(eyebrow)}</span>' if eyebrow else ''}"
            f"<h1>{e(title)}</h1>{f'<p>{e(description)}</p>' if description else ''}</div>")


def section(title: str, caption: str = "") -> None:
    st.html(f"<div class='pm-section'><h3>{e(title)}</h3>{f'<p>{e(caption)}</p>' if caption else ''}</div>")


def stat_cards(items: list[tuple[str, object, str, str]]) -> None:
    """items: (label, value, hint, icon-name). Responsive grid: 4 → 2 → 1 columns."""
    cards = "".join(
        f"<div class='pm-stat'><div class='pm-stat-icon'>{svg(icon)}</div><div>"
        f"<div class='pm-stat-label'>{e(label)}</div><div class='pm-stat-value'>{e(str(value))}</div>"
        f"{f'<div class=pm-stat-hint>{e(hint)}</div>' if hint else ''}</div></div>"
        for label, value, hint, icon in items)
    st.html(f"<div class='pm-stats'>{cards}</div>")


def empty_state(title: str, text: str = "", icon: str = "doc") -> None:
    st.html(f"<div class='pm-empty'><div class='pm-empty-icon'>{svg(icon)}</div><h4>{e(title)}</h4>"
            f"{f'<p>{e(text)}</p>' if text else ''}</div>")


def chip(text: str, outline: bool = False) -> str:
    return f"<span class='pm-chip{' pm-chip-outline' if outline else ''}' title='{e(text)}'>{e(text)}</span>"


def pill(text: str, kind: str = "ok") -> str:
    return f"<span class='pm-pill pm-pill-{kind}'>{e(text)}</span>"


def paper_status(analysis) -> tuple[str, str]:
    """(label, kind) for a paper's processing state, from the stored analysis."""
    if not analysis:
        return "Not analysed", "pending"
    if analysis.llm:
        return "AI-enhanced", "info"
    return "Analysed", "ok"


def paper_card_html(paper, status: tuple[str, str] | None = None, tldr: str = "", max_authors: int = 3) -> str:
    from utils.helpers import format_authors
    meta = [e(format_authors(paper.authors, max_authors)), e(str(paper.year)) if paper.year else "n.d."]
    if paper.venue:
        meta.append(f"<i>{e(paper.venue[:70])}</i>")
    tags = [chip(c[0]) for c in paper.categories[:3]] + [chip(c, outline=True) for c in paper.collections[:3]]
    if status:
        tags.insert(0, pill(*status))
    return (f"<div class='pm-paper-title'>{e(paper.title)}</div>"
            f"<div class='pm-paper-meta'>{'<span class=pm-dot>·</span>'.join(meta)}</div>"
            f"<div class='pm-tags'>{''.join(tags)}</div>"
            + (f"<div class='pm-paper-tldr'>{e(tldr)}</div>" if tldr else ""))


def paper_card(paper, status: tuple[str, str] | None = None, tldr: str = "") -> None:
    st.html(paper_card_html(paper, status, tldr))


def chips(items: list[str], empty: str = "—", outline: bool = False) -> None:
    if items:
        st.html(f"<div class='pm-tags'>{''.join(chip(i, outline) for i in items)}</div>")
    else:
        st.caption(empty)


def style_fig(fig, height: int | None = None, legend: bool = True):
    """Apply the PaperMind look to a Plotly figure."""
    fig.update_layout(
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#202923"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=4, r=4, t=8, b=4), colorway=["#244B3C", "#8FAE9B", "#C08B3E", "#5E7F8C", "#A65E4E",
                                                   "#6F8F4E", "#B9C7BD", "#7A6A8F"],
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#E5EAE5", font=dict(color="#202923")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None, font=dict(size=11)),
        showlegend=legend,
    )
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor="#EDF1EC", zerolinecolor="#E5EAE5", linecolor="#E5EAE5", title_font=dict(color="#68736B"),
                     tickfont=dict(color="#68736B"))
    fig.update_yaxes(gridcolor="#EDF1EC", zerolinecolor="#E5EAE5", linecolor="#E5EAE5", title_font=dict(color="#68736B"),
                     tickfont=dict(color="#68736B"))
    return fig


# ====================================================================== evidence
def badge(status: str) -> str:
    color = STATUS_COLOR.get(status, "#68736B")
    label = Status.LABELS.get(status, status)
    return (f"<span class='pm-badge' style='background:{color}14;color:{color};border:1px solid {color}40'>"
            f"{e(label)}</span>")


def render_evidence(evs: list[Evidence], show_paper: bool = False, empty: str = "Nothing found.",
                    show_confidence: bool = True, key: str = "") -> None:
    if not evs:
        st.caption(empty)
        return
    for ev in evs:
        meta = []
        if ev.page:
            meta.append(f"<span class='pm-ev-page'>p. {e(str(ev.page))}</span>")
        if show_paper and ev.paper_title:
            meta.append(f"<b>{e(ev.paper_title[:70])}</b>")
        if ev.section:
            meta.append(e(ev.section.replace("_", " ")))
        if ev.category and ev.category not in ("Overview",):
            meta.append(e(ev.category))
        if show_confidence and ev.confidence is not None and ev.status != Status.EXTRACTED:
            meta.append(f"confidence {ev.confidence:.0%}")
        meta.append(badge(ev.status))
        color = STATUS_COLOR.get(ev.status, "#244B3C")
        st.html(f"<div class='pm-ev' style='--pm-ev:{color}'><div class='pm-ev-text'>{e(ev.text)}</div>"
                f"<div class='pm-ev-meta'>{''.join(f'<span>{m}</span>' for m in meta)}</div></div>")
        if ev.support and ev.support != ev.text:
            with st.expander("Supporting evidence", expanded=False):
                st.html(f"<div class='pm-ev-text'>{e(ev.support)}</div>")


def legend() -> None:
    items = [Status.EXTRACTED, Status.AUTHOR_STATED, Status.HEURISTIC, Status.SUPPORTED, Status.UNVERIFIED]
    st.html("<div class='pm-legend'><span>Evidence key:</span>" + "".join(badge(s) for s in items) + "</div>")


def render_sources(citations: list[Evidence]) -> None:
    """Numbered source list for chat answers ([n] → paper, page, passage)."""
    rows = []
    for n, ev in enumerate(citations, 1):
        where = f"p. {ev.page}" if ev.page else "page unknown"
        sec = f" · {e(ev.section.replace('_', ' '))}" if ev.section else ""
        rows.append(f"<div class='pm-source'><div class='pm-source-head'><span class='pm-ref'>{n}</span>"
                    f"{e(ev.paper_title or 'Paper')} <span style='color:#68736B;font-weight:500'>· {e(where)}{sec}"
                    f"</span></div><div class='pm-source-text'>{e(ev.text[:700])}</div></div>")
    st.html("".join(rows))


# ====================================================================== pickers
def paper_options(svc) -> dict[str, int]:
    return {f"{p.title[:90]} ({p.year or 'n.d.'}) · #{p.id}": p.id for p in svc.repo.list_papers(order="title ASC")}


def _empty_library_prompt(text: str) -> None:
    empty_state("Your library is empty", text, icon="upload")
    st.page_link("pages/upload_papers.py", label="Upload papers", icon=":material/upload_file:")


def pick_paper(svc, label: str = "Paper", key: str = "paper_pick") -> int | None:
    opts = paper_options(svc)
    if not opts:
        _empty_library_prompt("Upload a research paper to see its analysis here.")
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
        if not opts:
            _empty_library_prompt(f"This page needs at least {min_n} paper(s).")
        else:
            empty_state(f"You need at least {min_n} papers", f"Your library has {len(opts)}. Upload more to use this "
                        "page.", icon="pages")
            st.page_link("pages/upload_papers.py", label="Upload papers", icon=":material/upload_file:")
        return []
    # scope helpers: category / collection
    cats = [c.name for c in svc.repo.list_categories()]
    cols = svc.repo.list_collections()
    # The quick-select expander must come before the multiselect: it writes the widget's state.
    with st.expander("Quick select by category or collection", icon=":material/filter_list:"):
        c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
        cat = c1.selectbox("Category", ["—"] + cats, key=f"{key}_cat")
        col = c2.selectbox("Collection", ["—"] + [c.name for c in cols], key=f"{key}_col")
        if c3.button("Apply", key=f"{key}_apply", width="stretch"):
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
    chosen = st.multiselect(label, list(opts), key=key, placeholder="Choose papers…")
    return [opts[c] for c in chosen]


def download_buttons(name: str, report, key: str) -> None:
    from reports.docx_exporter import export_docx
    from reports.pdf_exporter import export_pdf
    from reports.report_builder import to_markdown
    c1, c2, c3 = st.columns(3)
    c1.download_button("PDF", export_pdf(report), f"{name}.pdf", "application/pdf", key=f"{key}_pdf",
                       width="stretch", icon=":material/picture_as_pdf:")
    c2.download_button("Word (DOCX)", export_docx(report), f"{name}.docx",
                       "application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"{key}_docx",
                       width="stretch", icon=":material/article:")
    c3.download_button("Markdown", to_markdown(report).encode(), f"{name}.md", "text/markdown", key=f"{key}_md",
                       width="stretch", icon=":material/code:")


def llm_status(svc) -> str:
    return f"🤖 LLM: {svc.llm.label}" if svc.llm.enabled else "🤖 LLM: off (extractive mode)"
