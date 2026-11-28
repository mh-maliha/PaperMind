"""Dashboard: the research workspace overview (stats, activity, charts, recent papers)."""
import pandas as pd
import streamlit as st

from ai_engine.research_classifier import discover_topics
from utils.ui import card, empty_state, paper_card, paper_status, section, services, stat_cards, style_fig

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None

svc = services()
repo = svc.repo
papers = repo.list_papers()

# ---------------------------------------------------------------- welcome
with card(key="pmcard_pm_hero"):
    st.html("<span class='pm-eyebrow'>AI Research Workspace</span><h1>Welcome to PaperMind</h1>"
            "<p class='pm-hero-sub'>Your intelligent workspace for academic research: evidence-backed summaries, limitations, "
            "research gaps and comparisons, all linked to the page they came from.</p>")
    b1, b2, _ = st.columns([1.2, 1.3, 3], gap="small")
    if b1.button("Upload New Paper", type="primary", icon=":material/upload_file:", width="stretch"):
        st.switch_page("pages/upload_papers.py")
    if b2.button("Explore Paper Library", icon=":material/library_books:", width="stretch"):
        st.switch_page("pages/paper_library.py")

if not papers:
    empty_state("Your library is empty",
                "Upload a few research papers (PDF), or load the sample papers from the Upload page to explore "
                "PaperMind. Analysis works offline; an LLM is optional.", icon="upload")
    st.stop()

# ---------------------------------------------------------------- statistics
analyses = {p.id: repo.get_analysis(p.id) for p in papers}
n_analysed = sum(1 for a in analyses.values() if a)
cat_counts = {k: v for k, v in repo.category_counts().items() if v}
collections = repo.list_collections()
n_lims = sum(len(a.limitations.get("stated", [])) for a in analyses.values() if a)
datasets = {d["name"] for a in analyses.values() if a for d in a.insights.get("datasets", []) if d.get("role") == "used"}

stat_cards([
    ("Total papers", len(papers), f"{sum(p.n_pages for p in papers):,} pages processed", "doc"),
    ("Analysed papers", n_analysed, f"{n_analysed / len(papers):.0%} of your library", "check"),
    ("Research topics", len(cat_counts), f"of {len(repo.list_categories())} categories in use", "topic"),
    ("Collections", len(collections), f"{len(datasets)} datasets · {n_lims} stated limitations", "folder"),
])

# ---------------------------------------------------------------- activity + overview
left, right = st.columns([1, 1], gap="large")
with left:
    section("Research activity", "Papers added to your library per day.")
    days = pd.to_datetime(pd.Series([p.added_at for p in papers]), errors="coerce").dropna().dt.date
    with card():
        if len(days):
            df = days.value_counts().sort_index().rename_axis("Date").reset_index(name="Papers")
            df["Day"] = pd.to_datetime(df["Date"]).dt.strftime("%d %b %Y")
            if px:
                fig = px.bar(df, x="Day", y="Papers")
                fig.update_traces(marker_color="#244B3C", hovertemplate="%{x}: %{y} paper(s)<extra></extra>")
                fig.update_layout(xaxis_type="category", bargap=.75 if len(df) < 3 else .35)
                fig.update_xaxes(title=None)
                fig.update_yaxes(title=None, dtick=1 if df["Papers"].max() < 10 else None)
                st.plotly_chart(style_fig(fig, 260, legend=False), width="stretch", config={"displayModeBar": False})
            else:
                st.bar_chart(df.set_index("Day")["Papers"])
        else:
            st.caption("No upload dates recorded yet.")

with right:
    section("Research overview", "How your library is distributed.")
    with card():
        tab_cat, tab_year = st.tabs(["By category", "By publication year"])
        with tab_cat:
            if cat_counts:
                df = pd.DataFrame({"Category": list(cat_counts), "Papers": list(cat_counts.values())})
                if px:
                    fig = px.bar(df, x="Papers", y="Category", orientation="h")
                    fig.update_traces(marker_color="#8FAE9B", hovertemplate="%{y}: %{x}<extra></extra>")
                    fig.update_layout(yaxis={"categoryorder": "total ascending", "title": None}, xaxis_title=None,
                                      bargap=.45)
                    fig.update_xaxes(dtick=1 if df["Papers"].max() < 10 else None)
                    st.plotly_chart(style_fig(fig, 214, legend=False), width="stretch", config={"displayModeBar": False})
                else:
                    st.bar_chart(df.set_index("Category"))
            else:
                st.caption("No categories assigned yet.")
        with tab_year:
            years = pd.Series([p.year for p in papers if p.year])
            if len(years):
                df = years.value_counts().sort_index().rename_axis("Year").reset_index(name="Papers")
                if px:
                    fig = px.bar(df, x="Year", y="Papers")
                    fig.update_traces(marker_color="#244B3C", hovertemplate="%{x}: %{y}<extra></extra>")
                    fig.update_layout(xaxis_type="category", xaxis_title=None, yaxis_title=None, bargap=.5)
                    fig.update_yaxes(dtick=1 if df["Papers"].max() < 10 else None)
                    st.plotly_chart(style_fig(fig, 214, legend=False), width="stretch", config={"displayModeBar": False})
                else:
                    st.bar_chart(df.set_index("Year"))
            else:
                st.caption("No publication years detected.")

# ---------------------------------------------------------------- topic map
section("Topic map", "Papers close together share vocabulary and themes. Clusters are discovered automatically.")
with card():
    if len(papers) >= 3:
        docs = [{"id": p.id, "title": p.title, "abstract": p.abstract, "keywords": p.keywords} for p in papers]
        tm = discover_topics(docs)
        rows = [{"x": tm.coords[p.id][0], "y": tm.coords[p.id][1], "Topic": tm.topic_names[tm.labels[p.id]],
                 "Title": p.title, "Year": p.year} for p in papers]
        df = pd.DataFrame(rows)
        if px:
            fig = px.scatter(df, x="x", y="y", color="Topic", hover_name="Title",
                             hover_data={"x": False, "y": False, "Year": True})
            fig.update_traces(marker=dict(size=15, line=dict(width=1.5, color="white"), opacity=.92))
            fig.update_layout(xaxis_visible=False, yaxis_visible=False)
            st.plotly_chart(style_fig(fig, 340), width="stretch", config={"displayModeBar": False})
        else:
            st.scatter_chart(df, x="x", y="y", color="Topic")
        st.caption(f"{tm.k} topic cluster(s)" + (f" · silhouette {tm.silhouette:.2f}" if tm.silhouette is not None else ""))
        with st.expander("Discovered topics and suggested custom categories", icon=":material/category:"):
            for c, name in tm.topic_names.items():
                members = [p.title for p in papers if tm.labels[p.id] == c]
                st.markdown(f"**{name}** · {len(members)} paper(s): " + "; ".join(m[:60] for m in members[:5]))
                st.caption("Top terms: " + ", ".join(tm.topic_terms[c][:10]))
    else:
        st.caption(f"Add at least 3 papers to see an automatic topic map (you have {len(papers)}).")

# ---------------------------------------------------------------- recent
section("Recent papers", "The latest additions to your library.")
for p in papers[:6]:
    with card():
        a, b = st.columns([5, 1], vertical_alignment="center")
        an = analyses.get(p.id)
        with a:
            paper_card(p, paper_status(an), tldr=an.summary["tldr"]["text"] if an and an.summary.get("tldr") else "")
        if b.button("Open", key=f"open_{p.id}", icon=":material/arrow_forward:", width="stretch"):
            st.session_state["selected_paper"] = p.id
            st.switch_page("pages/paper_analysis.py")
