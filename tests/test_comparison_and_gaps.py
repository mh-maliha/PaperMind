from ai_engine.comparison_engine import compare, metric_table, overlap_analysis, research_matrix
from ai_engine.gap_analyzer import analyze_gaps
from ai_engine.pipeline import load_bundles
from core.schemas import Status


def _ids(svc, *slugs):
    return [svc.ids[s] for s in slugs]


def test_research_matrix(svc):
    b = load_bundles(svc.repo, _ids(svc, "cnn_ids", "rf_ids"))
    mx = research_matrix(b)
    assert list(mx["Methodology"]) == ["CNN", "Ensemble + Random Forest + XGBoost"]
    assert mx["Dataset"][0].startswith("NSL-KDD") and mx["Dataset"][1].startswith("UNSW-NB15")
    assert "(p." in mx["Limitation"][0]


def test_compare_and_overlap(svc):
    b = load_bundles(svc.repo, _ids(svc, "cnn_ids", "rf_ids"))
    t = compare(b)
    assert t["Datasets"][b[0].id].text == "NSL-KDD"
    ov = overlap_analysis(b)
    assert {"Random Forest", "XGBoost"} <= set(ov["algorithms"]["shared"])
    mt = metric_table(b)
    assert "Accuracy" in mt.index


def test_gap_discovery(svc):
    b = load_bundles(svc.repo, _ids(svc, "cnn_ids", "rf_ids", "transformer_summ", "defect_prediction"))
    g = analyze_gaps(b)
    top = g.recurring_limitations[0]
    assert top.author_stated and top.support >= 2
    assert all(e.paper_id for t in g.recurring_limitations for e in t.evidence)
    assert all(e.status == Status.HEURISTIC for e in g.research_directions)
    g2 = analyze_gaps(load_bundles(svc.repo, _ids(svc, "cnn_ids", "rf_ids")))
    untested = [e for e in g2.underexplored if e.category == "Untested dataset"]
    assert any("CICIDS2017" in e.text for e in untested)
    assert not any("UNSW-NB15" in e.text for e in untested)   # used by the other paper
