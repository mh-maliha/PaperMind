"""OCR for scanned PDF pages using Tesseract.

Pages are rendered with PyMuPDF when installed, otherwise pypdfium2 (bundled
with pdfplumber). Requires the `tesseract` binary on PATH
(Windows: https://github.com/UB-Mannheim/tesseract/wiki).
"""
from __future__ import annotations

import io
import logging
import shutil

log = logging.getLogger(__name__)

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # pragma: no cover
    try:
        import fitz  # older PyMuPDF
    except ImportError:
        fitz = None

try:
    import pypdfium2 as pdfium
except ImportError:  # pragma: no cover
    pdfium = None

from PIL import Image


def is_available() -> bool:
    return pytesseract is not None and shutil.which("tesseract") is not None and (fitz or pdfium) is not None


def render_page(data: bytes, page_index: int, dpi: int = 300) -> Image.Image | None:
    if fitz is not None:
        with fitz.open(stream=data, filetype="pdf") as doc:
            pix = doc[page_index].get_pixmap(dpi=dpi)
            return Image.open(io.BytesIO(pix.tobytes("png")))
    if pdfium is not None:
        pdf = pdfium.PdfDocument(data)
        try:
            return pdf[page_index].render(scale=dpi / 72).to_pil()
        finally:
            pdf.close()
    return None


def ocr_page(data: bytes, page_index: int, lang: str = "eng", dpi: int = 300) -> str:
    """OCR a single page. Returns "" if OCR is unavailable or fails."""
    if not is_available():
        return ""
    try:
        img = render_page(data, page_index, dpi=dpi)
        if img is None:
            return ""
        img = img.convert("L")   # greyscale improves Tesseract accuracy
        return pytesseract.image_to_string(img, lang=lang, config="--psm 1")
    except Exception as exc:  # pragma: no cover - depends on system tesseract
        log.warning("OCR failed on page %s: %s", page_index + 1, exc)
        return ""
