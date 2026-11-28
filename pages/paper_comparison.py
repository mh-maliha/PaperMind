"""Compare papers side by side and build the research matrix."""
import pandas as pd
import streamlit as st

from ai_engine.comparison_engine import (DIMENSIONS, compare, comparison_dataframe, metric_table, overlap_analysis,
                                         research_matrix, similarity_matrix)
from ai_engine.pipeline import load_bundles
from reports.references import to_excel
from reports.report_builder import literature_review, matrix_report
from utils.ui import download_buttons, paper_options, pick_papers, render_evidence, services

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None

svc = services()
st.title("⚖️ Paper Comparison")

# preselect papers sent from the library page
if "compare_pick_ids" in st.session_state:
    opts = paper_options(svc)
    inv = {v: k for k, v in opts.items()}
    st.session_state["compare_pick"] = [inv[i] for i in st.session_state.pop("compare_pick_ids") if i in inv]

ids = pick_papers(svc, "Papers to compare (2 or more)", key="compare_pick", min_n=2)
if len(ids) < 2:
    st.info("Select at least two papers.")
    st.stop()
bundles = load_bundles(svc.repo, ids)

tab_side, tab_matrix, tab_metrics, tab_overlap = st.tabs(
    ["Side by side", "Research matrix", "Performance metrics", "Overlap & similarity"])

with tab_side:
    table = compare(bundles)
    dims = st.multiselect("Dimensions", DIMENSIONS, default=DIMENSIONS)
    for d in dims:
        st.markdown(f"#### {d}")
        cols = st.columns(len(bundles))
        for col, b in zip(cols, bundles):
            with col:
                cell = table[d].get(b.id)
                st.markdown(f"**{b.short_title}**")
                st.markdown(cell.text.replace("\n", "  \n") if cell else "—")
                if cell and cell.evidence:
                    with st.expander(f"Evidence ({cell.pages})"):
                        render_evidence(cell.evidence, show_confidence=False)
    st.download_button("⬇️ Comparison table (CSV)", comparison_dataframe(bundles, table).to_csv().encode(),
                       "papermind_comparison.csv", "text/csv")

with tab_matrix:
    st.caption("Literature-review matrix generated from the analyses. Page numbers point to supporting text; "
               "‘[AI hypothesis]’ marks limitations inferred by PaperMind rather than stated by the authors.")
    mx = research_matrix(bundles)
    cols_pick = st.multiselect("Columns", list(mx.columns), default=list(mx.columns))
    st.dataframe(mx[cols_pick], hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ CSV", mx.to_csv(index=False).encode(), "research_matrix.csv", "text/csv",
                       width="stretch")
    c2.download_button("⬇️ Excel", to_excel({"Research matrix": mx, "Metrics": metric_table(bundles),
                                             "Comparison": comparison_dataframe(bundles)}),
                       "research_matrix.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    st.markdown("**Matrix as a report**")
    download_buttons("research_matrix", matrix_report(bundles), key="mx")

with tab_metrics:
    mt = metric_table(bundles)
    if mt.empty:
        st.caption("No numeric metric values were extracted from these papers.")
    else:
        st.warning("Values come from each paper's own experimental setup. Unless papers share a dataset and "
                   "protocol, numbers are not directly comparable.")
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
            df = pd.DataFrame(rows).drop_duplicates(["Paper", "Metric"])
            fig = px.bar(df, x="Metric", y="Value", color="Paper", barmode="group", height=380, range_y=[0, 1])
            st.plotly_chart(fig, width="stretch")

with tab_overlap:
    ov = overlap_analysis(bundles)
    c1, c2, c3 = st.columns(3)
    for col, key, label in [(c1, "datasets", "Datasets"), (c2, "algorithms", "Algorithms"), (c3, "metrics", "Metrics")]:
        with col:
            st.markdown(f"#### {label}")
            st.markdown("**Shared:** " + (", ".join(ov[key]["shared"]) or "none"))
            for b in bundles:
                u = ov[key]["unique"].get(b.id, [])
                st.caption(f"Only in {b.short_title}: {', '.join(u) or '—'}")
    st.markdown("#### Content similarity")
    sim = similarity_matrix(bundles, svc.engine)
    if px:
        fig = px.imshow(sim, text_auto=True, color_continuous_scale="Blues", zmin=0, zmax=1, height=400)
        st.plotly_chart(fig, width="stretch")
    else:
        st.dataframe(sim)
    st.caption(f"Similarity uses {svc.engine.backend} embeddings of title + abstract.")

st.divider()
st.markdown("### 📝 Comparative literature review")
topic = st.text_input("Topic (optional, used in the title)")
download_buttons("literature_review", literature_review(bundles, topic), key="lr")
