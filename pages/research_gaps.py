"""Research Insights: gap discovery across a set of papers on one topic."""
import pandas as pd
import streamlit as st

from ai_engine.gap_analyzer import add_llm_synthesis, analyze_gaps
from ai_engine.llm_client import LLMError
from ai_engine.pipeline import load_bundles
from reports.report_builder import gap_report
from utils.ui import (card, download_buttons, empty_state, legend, page_header, paper_options, pick_papers, render_evidence,
                      section, services, stat_cards, style_fig)

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None

svc = services()
page_header("Research Insights", "Find limitations that recur across papers, areas nobody has tested, and candidate "
            "research directions ranked by how many papers support them.", eyebrow="Research")

with card():
    ids = pick_papers(svc, "Papers on the topic", key="gap_pick", min_n=2)
    topic = st.text_input("Topic name (optional)", placeholder="e.g. Network intrusion detection")
if len(ids) < 2:
    if len(paper_options(svc)) >= 2:
        empty_state("Select at least two papers", "Gaps emerge from comparing several studies. Tip: use quick "
                    "select to pick a whole category or collection.", icon="bulb")
    st.stop()

bundles = load_bundles(svc.repo, ids)
gaps = analyze_gaps(bundles)

stat_cards([
    ("Papers analysed", gaps.n_papers, "in this set", "doc"),
    ("Recurring limitation themes", sum(1 for t in gaps.recurring_limitations if t.support >= 2), "shared by 2+ papers",
     "topic"),
    ("Underexplored areas", len(gaps.underexplored), "not tested by these papers", "search"),
    ("Research directions", len(gaps.research_directions), "AI hypotheses, ranked", "bulb"),
])
legend()

tab_rec, tab_under, tab_future, tab_dirs = st.tabs(
    [":material/repeat: Recurring limitations", ":material/explore: Underexplored areas",
     ":material/update: Authors' future directions", ":material/route: Research directions"])

with tab_rec:
    if gaps.limitation_categories:
        section("Limitations by category", "How many statements fall into each category, by source.")
        df = pd.DataFrame([{"Category": c, "Papers": len({e.paper_id for e in evs}),
                            "Author-stated": sum(e.status == "author-stated" for e in evs),
                            "AI hypotheses": sum(e.status != "author-stated" for e in evs)}
                           for c, evs in gaps.limitation_categories.items()])
        with card():
            if px:
                fig = px.bar(df.melt(id_vars=["Category", "Papers"], value_vars=["Author-stated", "AI hypotheses"],
                                     var_name="Source", value_name="Statements"),
                             x="Statements", y="Category", color="Source", orientation="h",
                             color_discrete_map={"Author-stated": "#244B3C", "AI hypotheses": "#C08B3E"})
                fig.update_layout(yaxis={"categoryorder": "total ascending", "title": None}, xaxis_title=None)
                st.plotly_chart(style_fig(fig, 320), width="stretch", config={"displayModeBar": False})
            else:
                st.dataframe(df, hide_index=True)
    section("Themes", "Expand a theme to see the supporting passages.")
    if not gaps.recurring_limitations:
        st.caption("No limitation themes found in these papers.")
    for t in gaps.recurring_limitations:
        kind = "author-stated" if t.author_stated else "AI hypothesis"
        with st.expander(f"**{t.category}** · {t.support} paper(s) · {kind}: {t.label}"):
            st.caption(f"Key terms: {t.keywords}")
            render_evidence(t.evidence, show_paper=True)

with tab_under:
    section("Underexplored areas", "Aspects that these papers rarely or never evaluate.")
    render_evidence(gaps.underexplored, show_paper=True, empty="Nothing obviously underexplored in this set.")

with tab_future:
    section("Future work named by the authors", "Grouped by theme, with the number of papers mentioning it.")
    if not gaps.future_directions:
        st.caption("None of these papers names future work.")
    for t in gaps.future_directions:
        st.markdown(f"**{t.label}** · {t.support} paper(s)")
        render_evidence(t.evidence, show_paper=True, show_confidence=False)

with tab_dirs:
    section("Candidate research directions", "Ranked by supporting evidence. These are AI hypotheses: check the "
            "supporting passages before relying on them.")
    render_evidence(gaps.research_directions, show_paper=True)
    st.divider()
    if svc.llm.enabled:
        if st.button("Ask the LLM to synthesise research gaps", icon=":material/auto_awesome:"):
            with st.spinner(f"Asking {svc.llm.label}…"):
                try:
                    add_llm_synthesis(gaps, bundles, svc.llm, topic)
                    st.session_state["gap_llm"] = (tuple(ids), gaps.llm_synthesis, gaps.llm_claims)
                except LLMError as exc:
                    st.error(str(exc))
        saved = st.session_state.get("gap_llm")
        if saved and saved[0] == tuple(ids):
            gaps.llm_synthesis, gaps.llm_claims = saved[1], saved[2]
            with card():
                st.markdown(gaps.llm_synthesis)
            with st.expander("Verification against the evidence", icon=":material/fact_check:"):
                render_evidence(gaps.llm_claims)
    else:
        st.caption("Connect an LLM in Settings for a written synthesis of these gaps.")

st.divider()
section("Export gap analysis", "Download the full analysis with supporting evidence.")
download_buttons("research_gaps", gap_report(bundles, gaps, topic), key="gaps")
