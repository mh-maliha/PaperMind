"""Paper library: search, filter, collections, categories, metadata editing."""
import pandas as pd
import streamlit as st

from ai_engine.pipeline import delete_paper
from ai_engine.research_classifier import classify
from utils.helpers import format_authors
from utils.ui import services
from utils.validators import validate_category_name

svc = services()
repo = svc.repo
st.title("📚 Paper Library")

tab_papers, tab_collections, tab_categories = st.tabs(["Papers", "Collections", "Categories"])

# =============================================================== Papers
with tab_papers:
    c1, c2, c3, c4 = st.columns([3, 1.4, 1.4, 1.2])
    query = c1.text_input("Search", placeholder="Title, author, keyword… or a question for semantic search")
    cat = c2.selectbox("Category", ["All"] + [c.name for c in repo.list_categories()])
    cols = repo.list_collections()
    col = c3.selectbox("Collection", ["All"] + [c.name for c in cols])
    order = c4.selectbox("Sort", ["Newest added", "Oldest added", "Year ↓", "Year ↑", "Title"])
    order_sql = {"Newest added": "added_at DESC", "Oldest added": "added_at ASC", "Year ↓": "year DESC",
                 "Year ↑": "year ASC", "Title": "title ASC"}[order]
    semantic = st.toggle("Full-text semantic search (searches inside papers)", value=False)

    col_id = next((c.id for c in cols if c.name == col), None) if col != "All" else None
    if semantic and query:
        hits = svc.retriever.retrieve(query, k=30)
        best: dict[int, float] = {}
        for h in hits:
            best[h.paper_id] = max(best.get(h.paper_id, 0), h.score)
        papers = [p for p in (repo.get_paper(pid) for pid in sorted(best, key=lambda k: -best[k])) if p]
        if cat != "All":
            papers = [p for p in papers if cat in [c[0] for c in p.categories]]
        if col_id:
            papers = [p for p in papers if col in p.collections]
        passages = {h.paper_id: h for h in hits}
    else:
        papers = repo.list_papers(query=query, category=None if cat == "All" else cat, collection_id=col_id,
                                  order=order_sql)
        passages = {}

    st.caption(f"{len(papers)} paper(s)")
    selected: list[int] = []
    for p in papers:
        with st.container(border=True):
            top = st.columns([0.05, 0.75, 0.2])
            if top[0].checkbox(" ", key=f"sel_{p.id}", label_visibility="collapsed"):
                selected.append(p.id)
            top[1].markdown(f"**{p.title}**  \n{format_authors(p.authors)} · {p.year or 'n.d.'}"
                            + (f" · _{p.venue[:60]}_" if p.venue else ""))
            tags = " ".join(f"`{c[0]}`" for c in p.categories) + " " + " ".join(f"📁{c}" for c in p.collections)
            top[1].markdown(tags or "")
            if p.id in passages:
                h = passages[p.id]
                top[1].caption(f"Match (p. {h.page}): …{h.text[:220]}…")
            if top[2].button("Open analysis", key=f"open_{p.id}", width="stretch"):
                st.session_state["selected_paper"] = p.id
                st.switch_page("pages/paper_analysis.py")
            with st.expander("Details & edit"):
                with st.form(f"edit_{p.id}"):
                    title = st.text_input("Title", p.title)
                    authors = st.text_input("Authors (comma-separated)", ", ".join(p.authors))
                    year = st.number_input("Year", 1900, 2100, int(p.year) if p.year else None, placeholder="unknown")
                    doi = st.text_input("DOI", p.doi or "")
                    venue = st.text_input("Venue", p.venue or "")
                    notes = st.text_area("Notes", p.notes or "")
                    all_cats = [c.name for c in repo.list_categories()]
                    cur = [c[0] for c in p.categories]
                    new_cats = st.multiselect("Categories", all_cats, default=[c for c in cur if c in all_cats])
                    if st.form_submit_button("Save"):
                        repo.update_paper(p.id, title=title, authors=[a.strip() for a in authors.split(",") if a.strip()],
                                          year=int(year) if year else None, doi=doi or None, venue=venue or None, notes=notes)
                        for c in set(cur) - set(new_cats):
                            repo.remove_paper_category(p.id, c)
                        added = [c for c in new_cats if c not in cur]
                        if added:
                            repo.set_paper_categories(p.id, [(c, 1.0) for c in added], source="manual")
                        st.success("Saved.")
                        st.rerun()
                if p.abstract:
                    st.markdown("**Abstract**")
                    st.write(p.abstract)
                st.caption(f"File: {p.filename} · {p.n_pages} pages · {p.word_count:,} words · "
                           f"{p.n_references} references · added {p.added_at}")
                if st.button("🗑️ Delete paper", key=f"del_{p.id}"):
                    st.session_state[f"confirm_del_{p.id}"] = True
                if st.session_state.get(f"confirm_del_{p.id}"):
                    st.warning("This removes the paper, its analysis and its search index entries.")
                    if st.button("Confirm delete", key=f"cdel_{p.id}", type="primary"):
                        delete_paper(p.id, svc)
                        st.session_state.pop(f"confirm_del_{p.id}", None)
                        st.rerun()

    if selected:
        st.divider()
        st.markdown(f"**{len(selected)} selected**")
        a, b, c = st.columns(3)
        target = a.selectbox("Add to collection", [c.name for c in cols] or ["(create one first)"])
        if b.button("Add", disabled=not cols):
            cid = next(c.id for c in cols if c.name == target)
            repo.add_to_collection(cid, selected)
            st.success("Added.")
            st.rerun()
        if c.button("Compare selected", disabled=len(selected) < 2):
            st.session_state["compare_pick_ids"] = selected
            st.switch_page("pages/paper_comparison.py")

    if papers:
        from reports.references import metadata_frame
        st.download_button("⬇️ Export this list (CSV)", metadata_frame(papers).to_csv(index=False).encode(),
                           "papermind_library.csv", "text/csv")

# =============================================================== Collections
with tab_collections:
    st.subheader("Personal research collections")
    with st.form("new_collection", clear_on_submit=True):
        n = st.text_input("Name")
        d = st.text_input("Description (optional)")
        if st.form_submit_button("Create collection") and n.strip():
            try:
                repo.create_collection(n.strip(), d)
                st.success(f"Created “{n}”.")
                st.rerun()
            except Exception:
                st.error("A collection with this name already exists.")
    for c in repo.list_collections():
        with st.expander(f"📁 {c.name} ({len(c.paper_ids)} papers)"):
            if c.description:
                st.caption(c.description)
            for pid in c.paper_ids:
                p = repo.get_paper(pid)
                if not p:
                    continue
                a, b = st.columns([6, 1])
                a.markdown(f"- {p.title}")
                if b.button("Remove", key=f"rm_{c.id}_{pid}"):
                    repo.remove_from_collection(c.id, pid)
                    st.rerun()
            if st.button("Delete collection", key=f"delcol_{c.id}"):
                repo.delete_collection(c.id)
                st.rerun()

# =============================================================== Categories
with tab_categories:
    st.subheader("Research categories")
    st.caption("Built-in categories plus your own. Papers are classified automatically with a keyword lexicon and "
               "semantic similarity to each category's description, so a good description matters for custom ones.")
    counts = repo.category_counts()
    df = pd.DataFrame([{"Category": c.name, "Type": "custom" if c.is_custom else "built-in", "Papers": counts.get(c.name, 0),
                        "Keywords": ", ".join(c.keywords[:10])} for c in repo.list_categories()])
    st.dataframe(df, hide_index=True, width="stretch")

    with st.form("new_cat", clear_on_submit=True):
        st.markdown("**Add a custom category**")
        name = st.text_input("Name", placeholder="e.g. Federated Learning")
        desc = st.text_area("Description", placeholder="What papers in this category are about…")
        kws = st.text_input("Keywords (comma-separated)", placeholder="federated, client, aggregation, privacy")
        if st.form_submit_button("Add category"):
            v = validate_category_name(name)
            if not v.ok:
                st.error(v.message)
            else:
                try:
                    repo.add_category(name.strip(), desc, [k.strip() for k in kws.split(",") if k.strip()])
                    st.success(f"Added “{name}”. Re-classify the library to apply it.")
                except Exception:
                    st.error("That category already exists.")

    custom = [c for c in repo.list_categories() if c.is_custom]
    if custom:
        rm = st.selectbox("Remove a custom category", ["—"] + [c.name for c in custom])
        if rm != "—" and st.button("Remove"):
            repo.delete_category(next(c.id for c in custom if c.name == rm))
            st.rerun()

    if st.button("🔄 Re-classify all papers"):
        cats = [{"name": c.name, "description": c.description, "keywords": c.keywords} for c in repo.list_categories()]
        bar = st.progress(0.0)
        allp = repo.list_papers()
        for i, p in enumerate(allp):
            body = " ".join(t for _, t in repo.get_pages(p.id))
            scores = classify(p.title, p.abstract, p.keywords, body, cats, svc.engine)
            repo.set_paper_categories(p.id, [(s.name, s.score) for s in scores], source="auto")
            bar.progress((i + 1) / max(len(allp), 1))
        st.success("Done.")
