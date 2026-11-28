"""Upload one or many PDFs and run the full analysis pipeline."""
import streamlit as st

from ai_engine.pipeline import ingest_pdf
from config import MAX_UPLOAD_MB
from utils.ui import card, page_header, section, services

svc = services()
page_header("Upload Papers", "Add research papers to your library. PaperMind extracts the text (with OCR for scanned "
            "pages), detects metadata, and builds an evidence-linked analysis and search index.", eyebrow="Workspace")

main, side = st.columns([2.2, 1], gap="large")

with side:
    with card():
        st.html("<div class='pm-section' style='margin-top:0'><h3>How it works</h3></div>"
                "<ol class='pm-steps'><li>Text extraction &amp; OCR</li><li>Metadata &amp; sections</li>"
                "<li>Summary, insights &amp; limitations</li><li>Categories &amp; search index</li></ol>"
                f"<div class='pm-paper-meta' style='margin:.6rem 0 0'>PDF only · up to {MAX_UPLOAD_MB} MB per file · "
                "duplicates are detected automatically.</div>")

with main:
    files = st.file_uploader("Drop research papers here", type=["pdf"], accept_multiple_files=True,
                             help=f"PDF only, up to {MAX_UPLOAD_MB} MB per file.")

    with card():
        st.html("<div class='pm-section' style='margin-top:0'><h3>Options</h3></div>")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            cols = svc.repo.list_collections()
            col_names = ["— none —"] + [c.name for c in cols] + ["➕ New collection…"]
            col_choice = st.selectbox("Add to collection", col_names)
            new_col = st.text_input("New collection name") if col_choice == "➕ New collection…" else ""
        with c2:
            use_llm = st.toggle("Also run LLM analysis", value=False, disabled=not svc.llm.enabled,
                                help="Adds an abstractive summary and reviewer critique. Configure an LLM in Settings. "
                                     "Extractive analysis always runs.")
            if not svc.llm.enabled:
                st.caption("LLM is off: PaperMind uses its built-in extractive NLP.")

    n = len(files or [])
    label = f"Process {n} paper{'s' if n != 1 else ''}" if n else "Process papers"
    go = st.button(label, type="primary", disabled=not files, icon=":material/rocket_launch:")

if go:
    collection_id = None
    if col_choice == "➕ New collection…" and new_col.strip():
        try:
            collection_id = svc.repo.create_collection(new_col.strip())
        except Exception:
            collection_id = next((c.id for c in svc.repo.list_collections() if c.name == new_col.strip()), None)
    elif col_choice not in ("— none —", "➕ New collection…"):
        collection_id = next(c.id for c in cols if c.name == col_choice)

    section("Processing", "Each file runs through the full pipeline. Expand an item for details.")
    results = []
    overall = st.progress(0.0, text="Starting…")
    for i, f in enumerate(files):
        with st.status(f"Processing **{f.name}**", expanded=False) as status:
            bar = st.progress(0.0)

            def cb(frac, msg, _bar=bar):
                _bar.progress(min(frac, 1.0), text=msg)

            res = ingest_pdf(f.getvalue(), f.name, svc, progress=cb, use_llm=use_llm)
            if res.error:
                status.update(label=f"{f.name}: {res.error}", state="error")
            elif res.duplicate:
                status.update(label=f"{f.name} is already in the library ({res.title})", state="complete")
            else:
                status.update(label=f"{res.title}", state="complete")
            for w in res.warnings:
                st.warning(w)
        if res.paper_id and collection_id:
            svc.repo.add_to_collection(collection_id, [res.paper_id])
        results.append(res)
        overall.progress((i + 1) / len(files), text=f"{i + 1} of {len(files)} done")

    ok = [r for r in results if r.paper_id and not r.error]
    failed = [r for r in results if r.error]
    dups = [r for r in ok if r.duplicate]
    msg = f"Processed {len(ok)} of {len(results)} file(s)." + (f" {len(dups)} already in the library." if dups else "")
    (st.success if ok and not failed else st.warning if ok else st.error)(msg)
    if ok:
        st.session_state["selected_paper"] = ok[-1].paper_id
        st.page_link("pages/paper_analysis.py", label="Open the analysis", icon=":material/biotech:")

section("New to PaperMind?")
with st.expander("Try it with sample papers", icon=":material/science:"):
    st.caption("Four synthetic papers (fictional authors and results) for exploring PaperMind.")
    if st.button("Load sample papers", icon=":material/download:"):
        from tests.sample_papers import PAPERS, build_pdf
        bar = st.progress(0.0)
        for i, p in enumerate(PAPERS):
            ingest_pdf(build_pdf(p), f"{p['slug']}.pdf", svc)
            bar.progress((i + 1) / len(PAPERS), text=p["title"])
        st.success("Sample papers loaded.")
        st.page_link("pages/dashboard.py", label="Go to the dashboard", icon=":material/space_dashboard:")
