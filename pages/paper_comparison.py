"""Compare papers side by side and build the research matrix."""
import html

import pandas as pd
import streamlit as st

from ai_engine.comparison_engine import (DIMENSIONS, compare, comparison_dataframe, metric_table, overlap_analysis,
                                         research_matrix, similarity_matrix)
from ai_engine.pipeline import load_bundles
from reports.references import to_excel
from reports.report_builder import literature_review, matrix_report
from utils.ui import (card, chip, download_buttons, empty_state, page_header, paper_options, pick_papers, render_evidence,
                      section, services, style_fig)

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None

svc = services()
page_header("Paper Comparison", "Compare objectives, methods, datasets, findings and limitations side by side, "
            "and build a literature-review matrix.", eyebrow="Research")

# preselect papers sent from the library page
if "compare_pick_ids" in st.session_state:
    opts = paper_options(svc)
    inv = {v: k for k, v in opts.items()}
    st.session_state["compare_pick"] = [inv[i] for i in st.session_state.pop("compare_pick_ids") if i in inv]

with card():
    ids = pick_papers(svc, "Papers to compare (2 or more)", key="compare_pick", min_n=2)
if len(ids) < 2:
    if len(paper_options(svc)) >= 2:
        empty_state("Select at least two papers", "Choose papers above, or select them in the Paper Library and "
                    "click Compare selected.", icon="compare")
    st.stop()
bundles = load_bundles(svc.repo, ids)

tab_side, tab_matrix, tab_metrics, tab_overlap = st.tabs(
    [":material/view_column: Side by side", ":material/table_chart: Research matrix",
     ":material/bar_chart: Performance metrics", ":material/join_inner: Overlap & similarity"])

with tab_side:
    table = compare(bundles)
    dims = st.pills("Dimensions", DIMENSIONS, selection_mode="multi", default=DIMENSIONS)
    for d in dims or []:
        section(d)
        cols = st.columns(len(bundles), gap="small")
        for col, b in zip(cols, bundles):
            with col:
                with card(height="stretch"):
                    cell = table[d].get(b.id)
                    st.html(f"<div class='pm-paper-title' style='font-size:.86rem'>{html.escape(b.short_title)}</div>")
                    st.markdown(cell.text.replace("\n", "  \n") if cell else "—")
                    if cell and cell.evidence:
                        with st.expander(f"Evidence ({cell.pages})"):
                            render_evidence(cell.evidence, show_confidence=False)
    st.download_button("Comparison table (CSV)", comparison_dataframe(bundles, table).to_csv().encode(),
                       "papermind_comparison.csv", "text/csv", icon=":material/download:")

with tab_matrix:
    section("Literature-review matrix", "Generated from the analyses. Page numbers point to supporting text; "
            "‘[AI hypothesis]’ marks limitations inferred by PaperMind rather than stated by the authors.")
    mx = research_matrix(bundles)
    cols_pick = st.multiselect("Columns", list(mx.columns), default=list(mx.columns))
    st.dataframe(mx[cols_pick], hide_index=True, width="stretch")
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("CSV", mx.to_csv(index=False).encode(), "research_matrix.csv", "text/csv",
                       width="stretch", icon=":material/download:")
    c2.download_button("Excel", to_excel({"Research matrix": mx, "Metrics": metric_table(bundles),
                                          "Comparison": comparison_dataframe(bundles)}),
                       "research_matrix.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch",
                       icon=":material/table_view:")
    section("Matrix as a report")
    download_buttons("research_matrix", matrix_report(bundles), key="mx")

with tab_metrics:
    mt = metric_table(bundles)
    if mt.empty:
        empty_state("No metric values found", "No numeric metric values were extracted from these papers.",
                    icon="pages")
    else:
        st.warning("Values come from each paper's own experimental setup. Unless papers share a dataset and "
                   "protocol, numbers are not directly comparable.", icon=":material/warning:")
        st.dataframe(mt, width="stretch")
        # chart metrics that share a scale
        rows = []
        for b in bundles:
            for r in b.insights.metric_values:
                v = r["value"].split("→")[-1].strip().rstrip("%")
                try:
                    val = float(v)
                except ValueError:
                    continue
                if "%" in r["value"]:
                    val /= 100
                if 0 <= val <= 1:
                    rows.append({"Paper": b.short_title, "Metric": r["metric"], "Value": val})
        if rows and px:
            section("Metrics on a 0–1 scale")
            df = pd.DataFrame(rows).drop_duplicates(["Paper", "Metric"])
            fig = px.bar(df, x="Metric", y="Value", color="Paper", barmode="group", range_y=[0, 1])
            fig.update_layout(xaxis_title=None, yaxis_title=None)
            with card():
                st.plotly_chart(style_fig(fig, 380), width="stretch", config={"displayModeBar": False})

with tab_overlap:
    ov = overlap_analysis(bundles)
    c1, c2, c3 = st.columns(3, gap="medium")
    for col, key, label in [(c1, "datasets", "Datasets"), (c2, "algorithms", "Algorithms"), (c3, "metrics", "Metrics")]:
        with col:
            with card(height="stretch"):
                st.markdown(f"**{label}**")
                shared = ov[key]["shared"]
                st.html("<div class='pm-paper-meta' style='margin:.1rem 0 .3rem'>Shared</div><div class='pm-tags'>"
                        + ("".join(chip(s) for s in shared) or "<span class='pm-paper-meta'>none</span>") + "</div>")
                for b in bundles:
                    u = ov[key]["unique"].get(b.id, [])
                    st.caption(f"Only in {b.short_title}: {', '.join(u) or '—'}")
    section("Content similarity", f"Uses {svc.engine.backend} embeddings of title + abstract (1 = identical).")
    sim = similarity_matrix(bundles, svc.engine)
    with card():
        if px:
            fig = px.imshow(sim, text_auto=".2f", color_continuous_scale=["#F7F8F5", "#8FAE9B", "#244B3C"],
                            zmin=0, zmax=1)
            st.plotly_chart(style_fig(fig, 400, legend=False), width="stretch", config={"displayModeBar": False})
        else:
            st.dataframe(sim)

st.divider()
section("Comparative literature review", "Export a written review of the selected papers.")
topic = st.text_input("Topic (optional, used in the title)")
download_buttons("literature_review", literature_review(bundles, topic), key="lr")
