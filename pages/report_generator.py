"""Research Report Generator: individual reports, literature reviews, matrices, references."""
import streamlit as st

from ai_engine.comparison_engine import comparison_dataframe, metric_table, research_matrix
from ai_engine.gap_analyzer import analyze_gaps
from ai_engine.pipeline import load_bundle, load_bundles
from reports.references import metadata_frame, to_bibtex, to_csv, to_excel, to_ris
from reports.report_builder import gap_report, literature_review, matrix_report, paper_report, to_markdown
from utils.ui import download_buttons, pick_paper, pick_papers, services

svc = services()
repo = svc.repo
st.title("📝 Reports")

kind = st.radio("Report type", ["Individual paper analysis", "Comparative literature review", "Research matrix",
                                "Research gap analysis", "References & metadata"], horizontal=False)

if kind == "Individual paper analysis":
    pid = pick_paper(svc, key="rep_paper")
    if pid:
        b = load_bundle(repo, pid)
        p = repo.get_paper(pid)
        if b:
            rep = paper_report(b, {"doi": p.doi, "venue": p.venue, "n_pages": p.n_pages})
            download_buttons("paper_report", rep, key="r1")
            with st.expander("Preview (Markdown)", expanded=True):
                st.markdown(to_markdown(rep))

elif kind == "Comparative literature review":
    ids = pick_papers(svc, "Papers", key="rep_lr", min_n=2)
    topic = st.text_input("Topic")
    if len(ids) >= 2:
        rep = literature_review(load_bundles(repo, ids), topic)
        download_buttons("literature_review", rep, key="r2")
        with st.expander("Preview (Markdown)", expanded=True):
            st.markdown(to_markdown(rep))

elif kind == "Research matrix":
    ids = pick_papers(svc, "Papers", key="rep_mx", default_all=True)
    if ids:
        bundles = load_bundles(repo, ids)
        mx = research_matrix(bundles)
        st.dataframe(mx, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Excel workbook (matrix, metrics, comparison)",
                           to_excel({"Research matrix": mx, "Metrics": metric_table(bundles),
                                     "Comparison": comparison_dataframe(bundles)}),
                           "research_matrix.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
        c2.download_button("⬇️ CSV", mx.to_csv(index=False).encode(), "research_matrix.csv", "text/csv",
                           width="stretch")
        download_buttons("research_matrix", matrix_report(bundles), key="r3")

elif kind == "Research gap analysis":
    ids = pick_papers(svc, "Papers", key="rep_gap", min_n=2)
    topic = st.text_input("Topic")
    if len(ids) >= 2:
        bundles = load_bundles(repo, ids)
        rep = gap_report(bundles, analyze_gaps(bundles), topic)
        download_buttons("research_gaps", rep, key="r4")
        with st.expander("Preview (Markdown)"):
            st.markdown(to_markdown(rep))

else:
    papers = repo.list_papers()
    ids = pick_papers(svc, "Papers", key="rep_refs", default_all=True)
    chosen = [p for p in papers if p.id in ids]
    if chosen:
        c1, c2, c3, c4 = st.columns(4)
        c1.download_button("⬇️ BibTeX", to_bibtex(chosen).encode(), "papermind.bib", "text/plain", width="stretch")
        c2.download_button("⬇️ RIS (Zotero/Mendeley/EndNote)", to_ris(chosen).encode(), "papermind.ris", "text/plain",
                           width="stretch")
        c3.download_button("⬇️ CSV", to_csv(chosen), "papermind_metadata.csv", "text/csv", width="stretch")
        c4.download_button("⬇️ Excel", to_excel({"Papers": metadata_frame(chosen)}), "papermind_metadata.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
        st.code(to_bibtex(chosen[:3]), language="bibtex")
