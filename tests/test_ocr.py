"""Scanned-PDF path: an image-only PDF must be recovered with Tesseract OCR."""
import io

import pytest

from core.ocr_processor import is_available, render_page


@pytest.mark.skipif(not is_available(), reason="Tesseract OCR not installed")
def test_scanned_pdf_is_ocrd(sample_pdfs):
    from core.pdf_processor import process_pdf
    img = render_page(sample_pdfs["rf_ids"], 0, dpi=200).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PDF")                     # image-only PDF: no text layer
    doc = process_pdf(buf.getvalue(), enable_ocr=True)
    assert doc.ocr_pages == [1]
    assert "UNSW-NB15" in doc.text and "Random Forest" in doc.text
    assert doc.has_section("abstract")
