from ai_engine.insight_extractor import extract_insights
from ai_engine.limitation_analyzer import analyze_limitations
from ai_engine.summarizer import SummaryResult, summarize
from core.schemas import Status


def test_structured_summary_fields_and_pages(processed):
    doc = processed["cnn_ids"]
    s = summarize(doc, extract_insights(doc))
    for f in ("Research objectives", "Problem statement", "Methodology", "Datasets used", "Experimental results",
              "Conclusions"):
        assert s.structured.get(f), f"missing {f}"
    assert all(e.page in (1, 2) and e.status == Status.EXTRACTED for v in s.structured.values() for e in v)
    # every summary sentence must exist verbatim in the paper (no hallucination in extractive mode)
    flat = " ".join(doc.text.split())
    assert all(e.text in flat for v in s.structured.values() for e in v)
    assert "98.7%" in " ".join(e.text for e in s.structured["Experimental results"])
    assert s.structured["Conclusions"][0].section == "conclusion"


def test_summary_roundtrip(processed):
    s = summarize(processed["rf_ids"])
    s2 = SummaryResult.from_dict(s.to_dict())
    assert s2.tldr.text == s.tldr.text and len(s2.overview) == len(s.overview)


def test_insights(processed):
    ins = extract_insights(processed["cnn_ids"])
    assert ins.dataset_names == ["NSL-KDD"]                     # CICIDS2017 is future work only
    assert {d.name for d in ins.datasets if d.role == "mentioned"} >= {"CICIDS2017"}
    assert ins.algorithm_names[0] == "CNN"
    vals = {(m["metric"], m["value"]) for m in ins.metric_values}
    assert ("Accuracy", "98.7%") in vals and ("F1-score", "0.97") in vals
    assert ("False positive rate", "4.1% → 3.2%") in vals
    assert any("research question" in e.text for e in ins.research_questions)
    assert ins.contributions and ins.findings


def test_limitations_author_vs_ai(processed):
    doc = processed["cnn_ids"]
    rep = analyze_limitations(doc, extract_insights(doc))
    assert rep.has_limitations_section
    assert all(e.status == Status.AUTHOR_STATED for e in rep.stated)
    assert any("NSL-KDD" in e.text for e in rep.stated)
    assert any(e.category == "Dataset" for e in rep.stated)
    assert rep.future_directions and "CICIDS2017" in rep.future_directions[0].text
    assert rep.methodological_weaknesses and all(e.status == Status.HEURISTIC for e in rep.methodological_weaknesses)
    assert all(e.status == Status.HEURISTIC and e.support for e in rep.opportunities)


def test_limitations_without_dedicated_section(processed):
    doc = processed["rf_ids"]                                   # limitations live in "Discussion"
    rep = analyze_limitations(doc, extract_insights(doc))
    assert not rep.has_limitations_section
    assert any("single benchmark dataset" in e.text for e in rep.stated)


def test_related_work_criticism_not_counted(processed):
    doc = processed["cnn_ids"]
    rep = analyze_limitations(doc, extract_insights(doc))
    assert not any(e.section == "related_work" for e in rep.stated)
