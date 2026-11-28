"""Paper library: search, filter, collections, categories, metadata editing."""
import html

import pandas as pd
import streamlit as st

from ai_engine.pipeline import delete_paper
from ai_engine.research_classifier import classify
from utils.ui import card, empty_state, page_header, paper_card_html, paper_status, section, services
from utils.validators import validate_category_name

svc = services()
repo = svc.repo
page_header("Paper Library", "Search, organise and curate your papers. Group them into collections and categories, "
            "or select several to compare.", eyebrow="Workspace")

n_total = repo.count_papers()
tab_papers, tab_collections, tab_categories = st.tabs(
    [f"Papers ({n_total})", f"Collections ({len(repo.list_collections())})", "Categories"])

# =============================================================== Papers
with tab_papers:
    with card():
        c1, c2, c3, c4 = st.columns([3, 1.4, 1.4, 1.3])
        query = c1.text_input("Search", placeholder="Title, author, keyword… or a question",
                              icon=":material/search:")
        cat = c2.selectbox("Category", ["All"] + [c.name for c in repo.list_categories()])
        cols = repo.list_collections()
        col = c3.selectbox("Collection", ["All"] + [c.name for c in cols])
        order = c4.selectbox("Sort by", ["Newest added", "Oldest added", "Year ↓", "Year ↑", "Title"])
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

    head_l, head_r = st.columns([4, 1], vertical_alignment="center")
    head_l.caption(f"Showing {len(papers)} of {n_total} paper(s)" + (" · ranked by relevance" if passages else ""))
    if papers:
        from reports.references import metadata_frame
        head_r.download_button("Export list (CSV)", metadata_frame(papers).to_csv(index=False).encode(),
                               "papermind_library.csv", "text/csv", icon=":material/download:", width="stretch")

    if not papers:
        if n_total:
            empty_state("No papers match", "Try a different search term or clear the filters.", icon="search")
        else:
            empty_state("Your library is empty", "Upload research papers to start building your library.",
                        icon="upload")
            st.page_link("pages/upload_papers.py", label="Upload papers", icon=":material/upload_file:")

    selected: list[int] = []
    for p in papers:
        with card():
            top = st.columns([0.05, 0.74, 0.21], vertical_alignment="center")
            if top[0].checkbox(f"Select {p.title[:40]}", key=f"sel_{p.id}", label_visibility="collapsed"):
                selected.append(p.id)
            with top[1]:
                body = paper_card_html(p, paper_status(repo.get_analysis(p.id)))
                if p.id in passages:
                    h = passages[p.id]
                    body += (f"<div class='pm-paper-tldr'><span class='pm-ev-page'>p. {html.escape(str(h.page))}</span> "
                             f"…{html.escape(h.text[:220])}…</div>")
                st.html(body)
            if top[2].button("Open analysis", key=f"open_{p.id}", icon=":material/biotech:", width="stretch"):
                st.session_state["selected_paper"] = p.id
                st.switch_page("pages/paper_analysis.py")
            with st.expander("Details & edit", icon=":material/edit_note:"):
                with st.form(f"edit_{p.id}", border=False):
                    f1, f2 = st.columns([3, 1])
                    title = f1.text_input("Title", p.title)
                    year = f2.number_input("Year", 1900, 2100, int(p.year) if p.year else None, placeholder="unknown")
                    authors = st.text_input("Authors (comma-separated)", ", ".join(p.authors))
                    f3, f4 = st.columns(2)
                    doi = f3.text_input("DOI", p.doi or "")
                    venue = f4.text_input("Venue", p.venue or "")
                    notes = st.text_area("Notes", p.notes or "")
                    all_cats = [c.name for c in repo.list_categories()]
                    cur = [c[0] for c in p.categories]
                    new_cats = st.multiselect("Categories", all_cats, default=[c for c in cur if c in all_cats])
                    if st.form_submit_button("Save changes", type="primary", icon=":material/save:"):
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
                if st.button("Delete paper", key=f"del_{p.id}", icon=":material/delete:"):
                    st.session_state[f"confirm_del_{p.id}"] = True
                if st.session_state.get(f"confirm_del_{p.id}"):
                    st.warning("This removes the paper, its analysis and its search index entries.")
                    if st.button("Confirm delete", key=f"cdel_{p.id}", type="primary"):
                        delete_paper(p.id, svc)
                        st.session_state.pop(f"confirm_del_{p.id}", None)
                        st.rerun()

    if selected:
        with card(key="pmcard_pm_bulkbar"):
            st.markdown(f"**{len(selected)} paper(s) selected**")
            a, b, c = st.columns([2, 1, 1.3], vertical_alignment="bottom")
            target = a.selectbox("Add to collection", [c.name for c in cols] or ["(create one first)"])
            if b.button("Add", disabled=not cols, icon=":material/create_new_folder:", width="stretch"):
                cid = next(c.id for c in cols if c.name == target)
                repo.add_to_collection(cid, selected)
                st.success("Added.")
                st.rerun()
            if c.button("Compare selected", disabled=len(selected) < 2, type="primary",
                        icon=":material/compare_arrows:", width="stretch"):
                st.session_state["compare_pick_ids"] = selected
                st.switch_page("pages/paper_comparison.py")

# =============================================================== Collections
with tab_collections:
    section("Research collections", "Personal groups of papers, e.g. for a project, a chapter or a reading list.")
    with card():
        with st.form("new_collection", clear_on_submit=True, border=False):
            a, b, c = st.columns([2, 3, 1.2], vertical_alignment="bottom")
            n = a.text_input("Name")
            d = b.text_input("Description (optional)")
            if c.form_submit_button("Create", icon=":material/add:", width="stretch") and n.strip():
                try:
                    repo.create_collection(n.strip(), d)
                    st.success(f"Created “{n}”.")
                    st.rerun()
                except Exception:
                    st.error("A collection with this name already exists.")
    all_cols = repo.list_collections()
    if not all_cols:
        empty_state("No collections yet", "Create one above, then add papers from the Papers tab or during upload.",
                    icon="folder")
    for c in all_cols:
        with st.expander(f"{c.name} · {len(c.paper_ids)} paper(s)", icon=":material/folder:"):
            if c.description:
                st.caption(c.description)
            for pid in c.paper_ids:
                p = repo.get_paper(pid)
                if not p:
                    continue
                a, b = st.columns([6, 1], vertical_alignment="center")
                a.markdown(f"- {p.title}")
                if b.button("Remove", key=f"rm_{c.id}_{pid}", type="tertiary"):
                    repo.remove_from_collection(c.id, pid)
                    st.rerun()
            if st.button("Delete collection", key=f"delcol_{c.id}", icon=":material/delete:"):
                repo.delete_collection(c.id)
                st.rerun()

# =============================================================== Categories
with tab_categories:
    section("Research categories", "Built-in categories plus your own. Papers are classified automatically with a "
            "keyword lexicon and semantic similarity to each category's description, so a good description "
            "matters for custom ones.")
    counts = repo.category_counts()
    df = pd.DataFrame([{"Category": c.name, "Type": "custom" if c.is_custom else "built-in", "Papers": counts.get(c.name, 0),
                        "Keywords": ", ".join(c.keywords[:10])} for c in repo.list_categories()])
    st.dataframe(df, hide_index=True, width="stretch")

    left, right = st.columns([3, 2], gap="large")
    with left:
        with card():
            with st.form("new_cat", clear_on_submit=True, border=False):
                st.markdown("**Add a custom category**")
                name = st.text_input("Name", placeholder="e.g. Federated Learning")
                desc = st.text_area("Description", placeholder="What papers in this category are about…")
                kws = st.text_input("Keywords (comma-separated)", placeholder="federated, client, aggregation, privacy")
                if st.form_submit_button("Add category", icon=":material/add:"):
                    v = validate_category_name(name)
                    if not v.ok:
                        st.error(v.message)
                    else:
                        try:
                            repo.add_category(name.strip(), desc, [k.strip() for k in kws.split(",") if k.strip()])
                            st.success(f"Added “{name}”. Re-classify the library to apply it.")
                        except Exception:
                            st.error("That category already exists.")
    with right:
        with card():
            st.markdown("**Maintenance**")
            custom = [c for c in repo.list_categories() if c.is_custom]
            if custom:
                rm = st.selectbox("Remove a custom category", ["—"] + [c.name for c in custom])
                if rm != "—" and st.button("Remove", icon=":material/delete:"):
                    repo.delete_category(next(c.id for c in custom if c.name == rm))
                    st.rerun()
            st.caption("Re-run classification after adding or editing categories.")
            if st.button("Re-classify all papers", icon=":material/autorenew:"):
                cats = [{"name": c.name, "description": c.description, "keywords": c.keywords}
                        for c in repo.list_categories()]
                bar = st.progress(0.0)
                allp = repo.list_papers()
                for i, p in enumerate(allp):
                    body = " ".join(t for _, t in repo.get_pages(p.id))
                    scores = classify(p.title, p.abstract, p.keywords, body, cats, svc.engine)
                    repo.set_paper_categories(p.id, [(s.name, s.score) for s in scores], source="auto")
                    bar.progress((i + 1) / max(len(allp), 1))
                st.success("Done.")
