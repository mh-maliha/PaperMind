from core.metadata_extractor import extract_metadata
from core.pdf_processor import classify_heading, process_text
from core.text_chunker import chunk_document
from core.text_cleaner import clean_text, split_sentences, strip_repeated_lines
from utils.validators import validate_pdf


def test_sentence_splitter_handles_abbreviations():
    s = split_sentences("We follow Smith et al. 2020 closely. Fig. 3 shows 95.3% accuracy for the model. Done here now ok.")
    assert s == ["We follow Smith et al. 2020 closely.", "Fig. 3 shows 95.3% accuracy for the model.",
                 "Done here now ok."]


def test_clean_text_dehyphenates_and_fixes_ligatures():
    assert clean_text("classi-\nfication with ﬁne features") == "classification with fine features"


def test_running_headers_removed():
    pages = [f"Journal of Things\nbody text {i}\n{i}" for i in range(4)]
    out = strip_repeated_lines(pages)
    assert all("Journal of Things" not in p for p in out)


def test_heading_classification():
    assert classify_heading("I. INTRODUCTION")[2] == "introduction"
    assert classify_heading("5. Limitations")[2] == "limitations"
    assert classify_heading("IV. Proposed Method")[2] == "methods"
    assert classify_heading("Threats to Validity")[2] == "limitations"
    assert not classify_heading("Institute for Language Technologies")[0]
    assert not classify_heading("3D Reconstruction of indoor scenes")[0]
    assert not classify_heading("We use the dataset.")[0]


def test_sections_and_pages(processed):
    doc = processed["cnn_ids"]
    keys = [s.key for s in doc.sections]
    for k in ("abstract", "introduction", "methods", "results", "limitations", "conclusion", "references"):
        assert k in keys
    assert doc.n_pages >= 2
    lim = next(s for s in doc.sections if s.key == "limitations")
    assert lim.page_start == 2                     # limitations start on page 2 of the fixture
    assert {s.page for s in doc.sentences} == {1, 2}


def test_two_column_reading_order(processed):
    """The CNN paper is two-column; sentences must not be interleaved across columns."""
    txt = processed["cnn_ids"].text
    assert "We use the NSL-KDD dataset, which contains 125,973 training records" in " ".join(txt.split())


def test_metadata(processed):
    m = extract_metadata(processed["cnn_ids"])
    assert m.title == "Deep Convolutional Networks for Network Intrusion Detection"
    assert m.authors == ["Amina Rahman", "David Chen", "Laura Fischer"]
    assert m.year == 2023
    assert m.abstract.startswith("Network intrusion detection systems")
    assert "intrusion detection" in m.author_keywords
    assert m.n_references == 3


def test_chunks_keep_pages_and_skip_references(processed):
    chunks = chunk_document(processed["cnn_ids"], chunk_size=500, overlap=100)
    assert chunks and all(c.page >= 1 for c in chunks)
    assert not any(c.section == "references" for c in chunks)
    assert any(c.page == 2 for c in chunks)
    assert all(len(c.text) <= 900 for c in chunks)


def test_plain_text_processing():
    doc = process_text("Title here\nAbstract: This paper studies things in great depth for testing purposes.\n"
                       "1. Introduction\nWe study a problem.\fThis continues on page two of the document.")
    assert doc.n_pages == 2
    assert doc.has_section("abstract")


def test_validate_pdf(sample_pdfs):
    assert validate_pdf(sample_pdfs["cnn_ids"], "a.pdf").ok
    assert not validate_pdf(b"hello", "b.pdf").ok
    assert not validate_pdf(b"", "c.pdf").ok
