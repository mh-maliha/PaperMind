"""Single-paper analysis: summary, insights, limitations, full text, report."""
import pandas as pd
import streamlit as st

from ai_engine.pipeline import load_bundle, reanalyze, run_llm_analysis
from core.schemas import Status
from reports.report_builder import paper_report
from utils.helpers import format_authors
from utils.ui import download_buttons, legend, pick_paper, render_evidence, services

svc = services()
repo = svc.repo
st.title("🔬 Paper Analysis")

pid = pick_paper(svc)
if pid is None:
    st.stop()
paper = repo.get_paper(pid)
b = load_bundle(repo, pid)
analysis = repo.get_analysis(pid)
if not b:
    st.warning("This paper has not been analysed yet.")
    if st.button("Analyse now"):
        reanalyze(pid, svc)
        st.rerun()
    st.stop()

# ---------------------------------------------------------------- header
st.markdown(f"## {paper.title}")
st.markdown(f"{format_authors(paper.authors, 6)} · **{paper.year or 'n.d.'}**"
            + (f" · _{paper.venue}_" if paper.venue else "")
            + (f" · DOI [{paper.doi}](https://doi.org/{paper.doi})" if paper.doi else ""))
st.markdown(" ".join(f"`{c[0]}` " for c in paper.categories))
info = analysis.info if analysis else {}
for w in info.get("warnings", []):
    st.warning(w)

a1, a2, a3 = st.columns([1, 1, 3])
if a1.button("🤖 Run LLM analysis", disabled=not svc.llm.enabled,
             help="Adds an abstractive summary and a reviewer critique, each verified against the paper."):
    with st.spinner(f"Asking {svc.llm.label}…"):
        errs = run_llm_analysis(pid, svc)
    for e in errs:
        st.error(e)
    st.rerun()
if a2.button("🔄 Re-analyse"):
    with st.spinner("Re-processing…"):
        reanalyze(pid, svc)
    st.rerun()
if not svc.llm.enabled:
    a3.caption("LLM is off: everything below is extracted directly from the paper with page references.")

tabs = st.tabs(["Overview", "Summary", "Insights", "Limitations & gaps", "Full text", "Report"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    if b.summary.tldr:
        st.markdown("#### TL;DR")
        render_evidence([b.summary.tldr])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pages", paper.n_pages)
    c2.metric("Words", f"{paper.word_count:,}")
    c3.metric("References", paper.n_references)
    c4.metric("Stated limitations", len(b.limitations.stated))
    st.markdown("#### Abstract")
    st.write(paper.abstract or "_No abstract detected._")
    k1, k2 = st.columns(2)
    with k1:
        st.markdown("#### Keywords")
        st.markdown(" ".join(f"`{k}`" for k in paper.keywords) or "—")
    with k2:
        st.markdown("#### Recommended topics")
        st.caption("Key phrases not yet covered by your categories — candidates for custom categories.")
        st.markdown(" ".join(f"`{k}`" for k in info.get("recommended_topics", [])) or "—")
    if info.get("category_evidence"):
        with st.expander("Why these categories?"):
            for c, hits in info["category_evidence"].items():
                st.markdown(f"**{c}** — matched: {', '.join(hits) or 'semantic similarity only'}")
    st.caption(f"Extraction: {info.get('backend', '?')} · sections detected: "
               + ", ".join(dict.fromkeys(s for s in info.get("sections", []) if s not in ("front_matter", "other"))))

# ---------------------------------------------------------------- summary
with tabs[1]:
    legend()
    view = st.radio("View", ["Structured", "Overview", "By section"], horizontal=True)
    if view == "Structured":
        for k, evs in b.summary.structured.items():
            st.markdown(f"#### {k}")
            render_evidence(evs)
        missing = [k for k in ["Research objectives", "Problem statement", "Methodology", "Datasets used",
                               "Experimental results", "Conclusions"] if k not in b.summary.structured]
        if missing:
            st.caption("Not found in the text: " + ", ".join(missing))
    elif view == "Overview":
        render_evidence(b.summary.overview)
    else:
        for sec, evs in b.summary.by_section.items():
            with st.expander(sec, expanded=False):
                render_evidence(evs)
    if b.summary.abstractive:
        st.divider()
        st.markdown("#### 🤖 AI-generated summary")
        st.markdown(b.summary.abstractive)
        claims = b.summary.abstractive_claims
        n_ok = sum(c.status == Status.SUPPORTED for c in claims)
        with st.expander(f"Verification: {n_ok}/{len(claims)} statements matched to the paper"):
            render_evidence(claims)

# ---------------------------------------------------------------- insights
with tabs[2]:
    ins = b.insights
    legend()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### ❓ Research questions")
        render_evidence(ins.research_questions, empty="No explicit research question found.")
        st.markdown("#### 💡 Proposed solutions")
        render_evidence(ins.proposed_solutions)
        st.markdown("#### 🏆 Technical contributions")
        render_evidence(ins.contributions)
    with c2:
        st.markdown("#### 🔑 Key findings")
        render_evidence(ins.findings)
        if ins.code_links:
            st.markdown("#### 💻 Code & data links")
            for u in ins.code_links:
                st.markdown(f"- {u}")
    st.markdown("#### 🧩 Algorithms & models")
    if ins.algorithms:
        st.dataframe(pd.DataFrame([{"Algorithm / model": a.name, "Mentions": a.mentions, "Role": a.role,
                                    "Page": a.evidence.page, "Example": a.evidence.text} for a in ins.algorithms]),
                     hide_index=True, width="stretch")
    else:
        st.caption("None detected.")
    st.markdown("#### 🗂️ Datasets")
    if ins.datasets:
        st.dataframe(pd.DataFrame([{"Dataset": d.name, "Role": "used in study" if d.role == "used" else "mentioned only",
                                    "Mentions": d.mentions, "Page": d.evidence.page, "Evidence": d.evidence.text}
                                   for d in ins.datasets]), hide_index=True, width="stretch")
    else:
        st.caption("None detected.")
    st.markdown("#### 📏 Evaluation metrics")
    if ins.metric_values:
        st.dataframe(pd.DataFrame([{"Metric": m["metric"], "Value": m["value"], "Page": m["page"],
                                    "Section": m["section"], "Sentence": m["sentence"]} for m in ins.metric_values]),
                     hide_index=True, width="stretch")
    elif ins.metrics:
        st.markdown(", ".join(m.name for m in ins.metrics))
    else:
        st.caption("None detected.")

# ---------------------------------------------------------------- limitations
with tabs[3]:
    lim = b.limitations
    st.info("**Author-stated** items are the authors' own words. **AI hypotheses** are PaperMind's inferences and "
            "are shown with the passage that triggered them — treat them as prompts for your own judgement.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### ✍️ Limitations stated by the authors")
        if not lim.has_limitations_section:
            st.caption("No dedicated limitations section — these were found in the discussion/conclusion.")
        render_evidence(lim.stated, empty="The authors don't state limitations explicitly.")
        st.markdown("#### 🔭 Future research directions (author-stated)")
        render_evidence(lim.future_directions, empty="No future work mentioned.")
    with c2:
        st.markdown("#### 🗂️ Dataset limitations")
        render_evidence(lim.dataset_limitations, empty="None identified.")
        st.markdown("#### 🧠 Potential methodological weaknesses (AI hypotheses)")
        render_evidence(lim.methodological_weaknesses, empty="None flagged.")
    st.markdown("#### 🚀 Potential research opportunities (AI hypotheses)")
    render_evidence(lim.opportunities)
    if lim.llm_critique:
        st.divider()
        st.markdown("#### 🤖 AI reviewer critique")
        st.markdown(lim.llm_critique)
        with st.expander("Verification of each statement"):
            render_evidence(lim.llm_claims)

# ---------------------------------------------------------------- full text
with tabs[4]:
    pages = repo.get_pages(pid)
    if pages:
        n = st.number_input("Page", 1, len(pages), 1)
        st.text_area(f"Page {n} of {len(pages)}", pages[n - 1][1], height=500)
        from pathlib import Path
        if paper.file_path and Path(paper.file_path).exists():
            st.download_button("⬇️ Original PDF", Path(paper.file_path).read_bytes(), paper.filename, "application/pdf")

# ---------------------------------------------------------------- report
with tabs[5]:
    st.markdown("Download a complete analysis report for this paper.")
    rep = paper_report(b, {"doi": paper.doi, "venue": paper.venue, "n_pages": paper.n_pages})
    safe = "".join(ch if ch.isalnum() else "_" for ch in paper.title[:40])
    download_buttons(f"PaperMind_{safe}", rep, key=f"rep_{pid}")
