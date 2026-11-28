"""Dashboard: library overview, category distribution, topic map, recent papers."""
import pandas as pd
import streamlit as st

from ai_engine.research_classifier import discover_topics
from utils.helpers import format_authors
from utils.ui import services

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None

svc = services()
repo = svc.repo
papers = repo.list_papers()

st.title("📊 Dashboard")
st.caption("Upload papers, get evidence-backed summaries, find limitations and research gaps.")

if not papers:
    st.info("Your library is empty. Start by uploading a few research papers (PDF).")
    c1, c2 = st.columns(2)
    c1.page_link("pages/upload_papers.py", label="Upload papers", icon="📤")
    c2.page_link("pages/settings.py", label="Configure a local LLM (optional)", icon="⚙️")
    st.stop()

# ---------------------------------------------------------------- KPIs
analyses = {p.id: repo.get_analysis(p.id) for p in papers}
n_lims = sum(len(a.limitations.get("stated", [])) for a in analyses.values() if a)
datasets = {d["name"] for a in analyses.values() if a for d in a.insights.get("datasets", []) if d.get("role") == "used"}
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Papers", len(papers))
c2.metric("Collections", len(repo.list_collections()))
c3.metric("Pages processed", sum(p.n_pages for p in papers))
c4.metric("Datasets identified", len(datasets))
c5.metric("Limitations found", n_lims)

left, right = st.columns([1, 1])

# ---------------------------------------------------------------- categories
with left:
    st.subheader("Papers by category")
    counts = {k: v for k, v in repo.category_counts().items() if v}
    if counts:
        df = pd.DataFrame({"Category": list(counts), "Papers": list(counts.values())})
        if px:
            fig = px.bar(df, x="Papers", y="Category", orientation="h", height=300)
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, width="stretch")
        else:
            st.bar_chart(df.set_index("Category"))
    else:
        st.caption("No categories assigned yet.")

# ---------------------------------------------------------------- years
with right:
    st.subheader("Publication years")
    years = pd.Series([p.year for p in papers if p.year])
    if len(years):
        df = years.value_counts().sort_index().rename_axis("Year").reset_index(name="Papers")
        if px:
            fig = px.bar(df, x="Year", y="Papers", height=300)
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_type="category")
            st.plotly_chart(fig, width="stretch")
        else:
            st.bar_chart(df.set_index("Year"))
    else:
        st.caption("No publication years detected.")

# ---------------------------------------------------------------- topic map
st.subheader("🗺️ Topic map")
if len(papers) >= 3:
    docs = [{"id": p.id, "title": p.title, "abstract": p.abstract, "keywords": p.keywords} for p in papers]
    tm = discover_topics(docs)
    rows = [{"x": tm.coords[p.id][0], "y": tm.coords[p.id][1], "Topic": tm.topic_names[tm.labels[p.id]],
             "Title": p.title, "Year": p.year} for p in papers]
    df = pd.DataFrame(rows)
    if px:
        fig = px.scatter(df, x="x", y="y", color="Topic", hover_name="Title", hover_data={"x": False, "y": False, "Year": True},
                         height=420)
        fig.update_traces(marker=dict(size=14, line=dict(width=1, color="white")))
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), xaxis_visible=False, yaxis_visible=False)
        st.plotly_chart(fig, width="stretch")
    else:
        st.scatter_chart(df, x="x", y="y", color="Topic")
    st.caption(f"{tm.k} topic cluster(s) discovered automatically"
               + (f" (silhouette {tm.silhouette:.2f})" if tm.silhouette is not None else "")
               + ". Papers close together share vocabulary and themes.")
    with st.expander("Discovered topics → suggested custom categories"):
        for c, name in tm.topic_names.items():
            members = [p.title for p in papers if tm.labels[p.id] == c]
            st.markdown(f"**{name}** — {len(members)} paper(s): " + "; ".join(m[:60] for m in members[:5]))
            st.caption("Top terms: " + ", ".join(tm.topic_terms[c][:10]))
else:
    st.caption("Add at least 3 papers to see an automatic topic map.")

# ---------------------------------------------------------------- recent
st.subheader("🕒 Recently added")
for p in papers[:6]:
    with st.container(border=True):
        a, b = st.columns([5, 1])
        a.markdown(f"**{p.title}**  \n{format_authors(p.authors)} · {p.year or 'n.d.'} · "
                   + " ".join(f"`{c[0]}`" for c in p.categories[:3]))
        an = analyses.get(p.id)
        if an and an.summary.get("tldr"):
            a.caption("TL;DR: " + an.summary["tldr"]["text"])
        if b.button("Open", key=f"open_{p.id}", width="stretch"):
            st.session_state["selected_paper"] = p.id
            st.switch_page("pages/paper_analysis.py")
