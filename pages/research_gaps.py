"""Research Gap Discovery across a set of papers on one topic."""
import pandas as pd
import streamlit as st

from ai_engine.gap_analyzer import add_llm_synthesis, analyze_gaps
from ai_engine.llm_client import LLMError
from ai_engine.pipeline import load_bundles
from reports.report_builder import gap_report
from utils.ui import download_buttons, legend, pick_papers, render_evidence, services

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None

svc = services()
st.title("🧭 Research Gap Discovery")
st.caption("Pick the papers on a topic (use quick-select for a whole category or collection). PaperMind finds "
           "limitations that recur across papers, areas nobody has tested, and ranks candidate research directions "
           "by how many papers support them.")

ids = pick_papers(svc, "Papers on the topic", key="gap_pick", min_n=2)
topic = st.text_input("Topic name (optional)")
if len(ids) < 2:
    st.info("Select at least two papers — gaps emerge from comparing several studies.")
    st.stop()

bundles = load_bundles(svc.repo, ids)
gaps = analyze_gaps(bundles)
legend()

c1, c2, c3 = st.columns(3)
c1.metric("Papers analysed", gaps.n_papers)
c2.metric("Recurring limitation themes", sum(1 for t in gaps.recurring_limitations if t.support >= 2))
c3.metric("Underexplored areas", len(gaps.underexplored))

tab_rec, tab_under, tab_future, tab_dirs = st.tabs(
    ["Recurring limitations", "Underexplored areas", "Authors' future directions", "Research directions"])

with tab_rec:
    if gaps.limitation_categories:
        df = pd.DataFrame([{"Category": c, "Papers": len({e.paper_id for e in evs}),
                            "Author-stated": sum(e.status == "author-stated" for e in evs),
                            "AI hypotheses": sum(e.status != "author-stated" for e in evs)}
                           for c, evs in gaps.limitation_categories.items()])
        if px:
            fig = px.bar(df.melt(id_vars=["Category", "Papers"], value_vars=["Author-stated", "AI hypotheses"],
                                 var_name="Source", value_name="Statements"),
                         x="Statements", y="Category", color="Source", orientation="h", height=320,
                         color_discrete_map={"Author-stated": "#2E7D32", "AI hypotheses": "#B26A00"})
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, width="stretch")
        else:
            st.dataframe(df, hide_index=True)
    for t in gaps.recurring_limitations:
        kind = "✍️ author-stated" if t.author_stated else "🧠 AI hypothesis"
        with st.expander(f"**{t.category}** · {t.support} paper(s) · {kind} — {t.label}"):
            st.caption(f"Key terms: {t.keywords}")
            render_evidence(t.evidence, show_paper=True)

with tab_under:
    render_evidence(gaps.underexplored, show_paper=True, empty="Nothing obviously underexplored in this set.")

with tab_future:
    if not gaps.future_directions:
        st.caption("None of these papers names future work.")
    for t in gaps.future_directions:
        st.markdown(f"**{t.label}** — {t.support} paper(s)")
        render_evidence(t.evidence, show_paper=True, show_confidence=False)

with tab_dirs:
    st.caption("Candidate research directions, ranked by supporting evidence. These are AI hypotheses — "
               "check the supporting passages before relying on them.")
    render_evidence(gaps.research_directions, show_paper=True)
    st.divider()
    if svc.llm.enabled:
        if st.button("🤖 Ask the LLM to synthesise research gaps"):
            with st.spinner(f"Asking {svc.llm.label}…"):
                try:
                    add_llm_synthesis(gaps, bundles, svc.llm, topic)
                    st.session_state["gap_llm"] = (tuple(ids), gaps.llm_synthesis, gaps.llm_claims)
                except LLMError as exc:
                    st.error(str(exc))
        saved = st.session_state.get("gap_llm")
        if saved and saved[0] == tuple(ids):
            gaps.llm_synthesis, gaps.llm_claims = saved[1], saved[2]
            st.markdown(gaps.llm_synthesis)
            with st.expander("Verification against the evidence"):
                render_evidence(gaps.llm_claims)
    else:
        st.caption("Connect an LLM in Settings for a written synthesis of these gaps.")

st.divider()
st.markdown("### Export gap analysis")
download_buttons("research_gaps", gap_report(bundles, gaps, topic), key="gaps")
