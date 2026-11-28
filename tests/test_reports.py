import io

from ai_engine.pipeline import load_bundles
from reports.docx_exporter import export_docx
from reports.pdf_exporter import export_pdf
from reports.references import to_bibtex, to_excel, to_ris
from reports.report_builder import literature_review, paper_report, to_markdown


def test_paper_report_all_formats(svc):
    b = load_bundles(svc.repo, [svc.ids["cnn_ids"]])[0]
    rep = paper_report(b)
    md = to_markdown(rep)
    assert "Limitations stated by the authors" in md and "(p. 2)" in md and "AI hypotheses" in md
    pdf = export_pdf(rep)
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000
    docx = export_docx(rep)
    from docx import Document
    text = "\n".join(p.text for p in Document(io.BytesIO(docx)).paragraphs)
    assert "NSL-KDD" in text and "Author-stated" in text


def test_literature_review(svc):
    b = load_bundles(svc.repo, list(svc.ids.values()))
    rep = literature_review(b, "Applied ML")
    md = to_markdown(rep)
    assert "Research matrix" in md and "References" in md and "Rahman" in md
    assert export_pdf(rep).startswith(b"%PDF")


def test_reference_exports(svc):
    papers = svc.repo.list_papers()
    bib = to_bibtex(papers)
    assert bib.count("@") == 4 and "rahman2023deep" in bib
    assert to_ris(papers).count("ER  - ") == 4
    assert to_excel({"x": __import__("pandas").DataFrame({"a": [1]})})[:2] == b"PK"
