from database.repository import Repository, get_repository


def test_crud_and_filters(tmp_path):
    repo = get_repository(tmp_path / "t.db")
    pid = repo.add_paper({"title": "A Study of Many Things", "authors": ["Ann Lee"], "year": 2020,
                          "keywords": ["things"]}, "a.pdf", "hash1", "/x/a.pdf")
    assert repo.find_by_hash("hash1").id == pid
    assert repo.find_by_title("a study of many THINGS!").id == pid
    repo.update_paper(pid, notes="important", authors=["Ann Lee", "Bo Chen"])
    p = repo.get_paper(pid)
    assert p.notes == "important" and p.authors == ["Ann Lee", "Bo Chen"]
    assert repo.list_papers(query="things")[0].id == pid
    assert repo.list_papers(query="nothing-like-this") == []


def test_categories_and_collections(tmp_path):
    repo = get_repository(tmp_path / "t.db")
    assert {"Cybersecurity", "Machine Learning"} <= {c.name for c in repo.list_categories()}
    pid = repo.add_paper({"title": "Paper"}, "p.pdf", "h", "/p")
    repo.add_category("Federated Learning", "FL papers", ["federated"])
    repo.set_paper_categories(pid, [("Machine Learning", 0.9), ("Federated Learning", 0.5)])
    assert [c[0] for c in repo.get_paper(pid).categories] == ["Machine Learning", "Federated Learning"]
    assert repo.list_papers(category="Federated Learning")[0].id == pid
    # manual assignments survive automatic re-classification
    repo.set_paper_categories(pid, [("Cybersecurity", 1.0)], source="manual")
    repo.set_paper_categories(pid, [("Machine Learning", 0.8)], source="auto")
    names = [c[0] for c in repo.get_paper(pid).categories]
    assert "Cybersecurity" in names and "Federated Learning" not in names
    cid = repo.create_collection("Thesis")
    repo.add_to_collection(cid, [pid])
    assert repo.list_collections()[0].paper_ids == [pid]
    assert repo.list_papers(collection_id=cid)[0].id == pid
    repo.delete_paper(pid)
    assert repo.list_collections()[0].paper_ids == []          # cascade


def test_analysis_roundtrip(tmp_path):
    repo = Repository(tmp_path / "t.db")
    pid = repo.add_paper({"title": "P"}, "p.pdf", "h", "/p")
    repo.save_analysis(pid, summary={"a": 1})
    repo.save_analysis(pid, insights={"b": 2})
    a = repo.get_analysis(pid)
    assert a.summary == {"a": 1} and a.insights == {"b": 2}


def test_pipeline_ingest_and_duplicates(svc, sample_pdfs):
    from ai_engine.pipeline import ingest_pdf
    assert len(svc.repo.list_papers()) == 4
    again = ingest_pdf(sample_pdfs["cnn_ids"], "copy.pdf", svc)
    assert again.duplicate and again.paper_id == svc.ids["cnn_ids"]
    bad = ingest_pdf(b"not a pdf", "x.pdf", svc)
    assert bad.error
    cats = [c[0] for c in svc.repo.get_paper(svc.ids["cnn_ids"]).categories]
    assert "Cybersecurity" in cats
    assert [c[0] for c in svc.repo.get_paper(svc.ids["defect_prediction"]).categories][0] == "Software Engineering"
    assert [c[0] for c in svc.repo.get_paper(svc.ids["transformer_summ"]).categories][0] == "Artificial Intelligence"
