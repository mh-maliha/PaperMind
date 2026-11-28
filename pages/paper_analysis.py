"""Single-paper analysis: summary, insights, limitations, full text, report."""
import html
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

from ai_engine.pipeline import load_bundle, reanalyze, run_llm_analysis
from core.schemas import Status
from reports.report_builder import paper_report
from utils.helpers import format_authors
from utils.ui import (card, chip, chips, download_buttons, legend, page_header, paper_status, pick_paper, pill,
                      render_evidence, section, services, stat_cards)

svc = services()
repo = svc.repo
page_header("Paper Analysis", "Evidence-backed analysis of a single paper. Every statement links to the page it "
            "came from.", eyebrow="Research")

pid = pick_paper(svc, label="Paper to analyse")
if pid is None:
    st.stop()
paper = repo.get_paper(pid)
b = load_bundle(repo, pid)
analysis = repo.get_analysis(pid)
if not b:
    st.warning("This paper has not been analysed yet.")
    if st.button("Analyse now", type="primary", icon=":material/play_arrow:"):
        reanalyze(pid, svc)
        st.rerun()
    st.stop()

# ---------------------------------------------------------------- paper header
e = html.escape
meta = [e(format_authors(paper.authors, 6)), f"<b>{e(str(paper.year)) if paper.year else 'n.d.'}</b>"]
if paper.venue:
    meta.append(f"<i>{e(paper.venue)}</i>")
if paper.doi:
    meta.append(f"DOI {e(paper.doi)}")
tags = [pill(*paper_status(analysis))] + [chip(c[0]) for c in paper.categories]
with card(key="pmcard_pm_paperhead"):
    st.html(f"<div class='pm-paper-title' style='font-size:1.3rem'>{e(paper.title)}</div>"
            f"<div class='pm-paper-meta'>{'<span class=pm-dot>·</span>'.join(meta)}</div>"
            f"<div class='pm-tags'>{''.join(tags)}</div>")
    a1, a2, a4, a3 = st.columns([1.3, 1, 1, 2.2], vertical_alignment="center")
    if paper.doi:   # opens in a new tab, so the session is kept
        a4.link_button("Open DOI", f"https://doi.org/{quote(paper.doi, safe='/:.;()-_')}", icon=":material/open_in_new:",
                       width="stretch")
    if a1.button("Run LLM analysis", disabled=not svc.llm.enabled, icon=":material/auto_awesome:", width="stretch",
                 help="Adds an abstractive summary and a reviewer critique, each verified against the paper."):
        with st.spinner(f"Asking {svc.llm.label}…"):
            errs = run_llm_analysis(pid, svc)
        for err in errs:
            st.error(err)
        st.rerun()
    if a2.button("Re-analyse", icon=":material/autorenew:", width="stretch"):
        with st.spinner("Re-processing…"):
            reanalyze(pid, svc)
        st.rerun()
    if not svc.llm.enabled:
        a3.caption("LLM is off: everything below is extracted directly from the paper with page references.")

info = analysis.info if analysis else {}
for w in info.get("warnings", []):
    st.warning(w)

stat_cards([
    ("Pages", paper.n_pages, "", "pages"),
    ("Words", f"{paper.word_count:,}", "", "doc"),
    ("References", paper.n_references, "", "book"),
    ("Stated limitations", len(b.limitations.stated), "author-stated", "bulb"),
])

tabs = st.tabs([":material/info: Overview", ":material/summarize: Summary", ":material/lightbulb: Insights",
                ":material/report: Limitations & gaps", ":material/article: Full text", ":material/download: Report"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    if b.summary.tldr:
        section("TL;DR")
        render_evidence([b.summary.tldr])
    section("Abstract")
    with card():
        st.write(paper.abstract or "_No abstract detected._")
    k1, k2 = st.columns(2, gap="large")
    with k1:
        section("Keywords")
        chips(paper.keywords)
    with k2:
        section("Recommended topics", "Key phrases not yet covered by your categories: candidates for custom ones.")
        chips(info.get("recommended_topics", []), outline=True)
    if info.get("category_evidence"):
        with st.expander("Why these categories?", icon=":material/help:"):
            for c, hits in info["category_evidence"].items():
                st.markdown(f"**{c}**: matched {', '.join(hits) or 'semantic similarity only'}")
    st.caption(f"Extraction: {info.get('backend', '?')} · sections detected: "
               + ", ".join(dict.fromkeys(s for s in info.get("sections", []) if s not in ("front_matter", "other"))))

# ---------------------------------------------------------------- summary
with tabs[1]:
    legend()
    view = st.segmented_control("View", ["Structured", "Overview", "By section"], default="Structured",
                                required=True, label_visibility="collapsed")
    if view == "Structured":
        for k, evs in b.summary.structured.items():
            section(k)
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
        section("AI-generated summary", "Written by the LLM, then checked statement by statement against the paper.")
        with card():
            st.markdown(b.summary.abstractive)
        claims = b.summary.abstractive_claims
        n_ok = sum(c.status == Status.SUPPORTED for c in claims)
        with st.expander(f"Verification: {n_ok}/{len(claims)} statements matched to the paper",
                         icon=":material/fact_check:"):
            render_evidence(claims)

# ---------------------------------------------------------------- insights
with tabs[2]:
    ins = b.insights
    legend()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("Research questions")
        render_evidence(ins.research_questions, empty="No explicit research question found.")
        section("Proposed solutions")
        render_evidence(ins.proposed_solutions)
        section("Technical contributions")
        render_evidence(ins.contributions)
    with c2:
        section("Key findings")
        render_evidence(ins.findings)
        if ins.code_links:
            section("Code & data links")
            for u in ins.code_links:
                st.markdown(f"- {u}")
    section("Algorithms & models")
    if ins.algorithms:
        st.dataframe(pd.DataFrame([{"Algorithm / model": a.name, "Mentions": a.mentions, "Role": a.role,
                                    "Page": a.evidence.page, "Example": a.evidence.text} for a in ins.algorithms]),
                     hide_index=True, width="stretch")
    else:
        st.caption("None detected.")
    section("Datasets")
    if ins.datasets:
        st.dataframe(pd.DataFrame([{"Dataset": d.name, "Role": "used in study" if d.role == "used" else "mentioned only",
                                    "Mentions": d.mentions, "Page": d.evidence.page, "Evidence": d.evidence.text}
                                   for d in ins.datasets]), hide_index=True, width="stretch")
    else:
        st.caption("None detected.")
    section("Evaluation metrics")
    if ins.metric_values:
        st.dataframe(pd.DataFrame([{"Metric": m["metric"], "Value": m["value"], "Page": m["page"],
                                    "Section": m["section"], "Sentence": m["sentence"]} for m in ins.metric_values]),
                     hide_index=True, width="stretch")
    elif ins.metrics:
        chips([m.name for m in ins.metrics])
    else:
        st.caption("None detected.")

# ---------------------------------------------------------------- limitations
with tabs[3]:
    lim = b.limitations
    st.info("**Author-stated** items are the authors' own words. **AI hypotheses** are PaperMind's inferences and "
            "are shown with the passage that triggered them. Treat them as prompts for your own judgement.",
            icon=":material/info:")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        section("Limitations stated by the authors",
                "" if lim.has_limitations_section else
                "No dedicated limitations section: these were found in the discussion/conclusion.")
        render_evidence(lim.stated, empty="The authors don't state limitations explicitly.")
        section("Future research directions", "Author-stated.")
        render_evidence(lim.future_directions, empty="No future work mentioned.")
    with c2:
        section("Dataset limitations")
        render_evidence(lim.dataset_limitations, empty="None identified.")
        section("Potential methodological weaknesses", "AI hypotheses.")
        render_evidence(lim.methodological_weaknesses, empty="None flagged.")
    section("Potential research opportunities", "AI hypotheses: candidate research gaps for this paper.")
    render_evidence(lim.opportunities)
    if lim.llm_critique:
        st.divider()
        section("AI reviewer critique")
        with card():
            st.markdown(lim.llm_critique)
        with st.expander("Verification of each statement", icon=":material/fact_check:"):
            render_evidence(lim.llm_claims)

# ---------------------------------------------------------------- full text
with tabs[4]:
    pages = repo.get_pages(pid)
    if pages:
        c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
        n = c1.number_input("Page", 1, len(pages), 1)
        if paper.file_path and Path(paper.file_path).exists():
            c2.download_button("Original PDF", Path(paper.file_path).read_bytes(), paper.filename, "application/pdf",
                               icon=":material/picture_as_pdf:")
        st.text_area(f"Page {n} of {len(pages)}", pages[n - 1][1], height=500)
    else:
        st.caption("No extracted text stored for this paper.")

# ---------------------------------------------------------------- report
with tabs[5]:
    section("Download the analysis report", "A complete report of this paper's analysis, with page references.")
    rep = paper_report(b, {"doi": paper.doi, "venue": paper.venue, "n_pages": paper.n_pages})
    safe = "".join(ch if ch.isalnum() else "_" for ch in paper.title[:40])
    download_buttons(f"PaperMind_{safe}", rep, key=f"rep_{pid}")
