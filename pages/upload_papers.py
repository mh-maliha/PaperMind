"""Upload one or many PDFs and run the full analysis pipeline."""
import streamlit as st

from ai_engine.pipeline import ingest_pdf
from config import MAX_UPLOAD_MB
from utils.ui import services

svc = services()
st.title("📤 Upload Papers")
st.caption("PDF → text extraction (OCR for scanned pages) → metadata → chunking → summary, insights, limitations → "
           "categories → search index.")

files = st.file_uploader("Research papers (PDF)", type=["pdf"], accept_multiple_files=True,
                         help=f"Up to {MAX_UPLOAD_MB} MB per file.")

c1, c2 = st.columns(2)
with c1:
    cols = svc.repo.list_collections()
    col_names = ["— none —"] + [c.name for c in cols] + ["➕ New collection…"]
    col_choice = st.selectbox("Add to collection", col_names)
    new_col = st.text_input("New collection name") if col_choice == "➕ New collection…" else ""
with c2:
    use_llm = st.toggle("Also run LLM analysis (abstractive summary + reviewer critique)", value=False,
                        disabled=not svc.llm.enabled,
                        help="Configure Ollama or an API in Settings. Extractive analysis always runs.")
    if not svc.llm.enabled:
        st.caption("LLM is off — PaperMind will use its built-in extractive NLP.")

if st.button("🚀 Process papers", type="primary", disabled=not files):
    collection_id = None
    if col_choice == "➕ New collection…" and new_col.strip():
        try:
            collection_id = svc.repo.create_collection(new_col.strip())
        except Exception:
            collection_id = next((c.id for c in svc.repo.list_collections() if c.name == new_col.strip()), None)
    elif col_choice not in ("— none —", "➕ New collection…"):
        collection_id = next(c.id for c in cols if c.name == col_choice)

    results = []
    overall = st.progress(0.0, text="Starting…")
    for i, f in enumerate(files):
        with st.status(f"Processing **{f.name}**", expanded=False) as status:
            bar = st.progress(0.0)

            def cb(frac, msg, _bar=bar):
                _bar.progress(min(frac, 1.0), text=msg)

            res = ingest_pdf(f.getvalue(), f.name, svc, progress=cb, use_llm=use_llm)
            if res.error:
                status.update(label=f"❌ {f.name}: {res.error}", state="error")
            elif res.duplicate:
                status.update(label=f"↩️ {f.name} is already in the library ({res.title})", state="complete")
            else:
                status.update(label=f"✅ {res.title}", state="complete")
            for w in res.warnings:
                st.warning(w)
        if res.paper_id and collection_id:
            svc.repo.add_to_collection(collection_id, [res.paper_id])
        results.append(res)
        overall.progress((i + 1) / len(files), text=f"{i + 1}/{len(files)} done")

    ok = [r for r in results if r.paper_id and not r.error]
    st.success(f"Processed {len(ok)} of {len(results)} file(s).")
    if ok:
        st.session_state["selected_paper"] = ok[-1].paper_id
        st.page_link("pages/paper_analysis.py", label="Open the analysis", icon="🔬")

with st.expander("Try it with sample papers"):
    st.caption("Four synthetic papers (fictional authors and results) for exploring PaperMind.")
    if st.button("Load sample papers"):
        from tests.sample_papers import PAPERS, build_pdf
        bar = st.progress(0.0)
        for i, p in enumerate(PAPERS):
            ingest_pdf(build_pdf(p), f"{p['slug']}.pdf", svc)
            bar.progress((i + 1) / len(PAPERS), text=p["title"])
        st.success("Sample papers loaded.")
