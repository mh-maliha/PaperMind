"""PDF processing engine: text extraction, OCR fallback, section detection.

Backends (first available wins, or set `Settings.pdf_backend`):
  1. PyMuPDF   – fastest, accurate reading order, font info
  2. pdfplumber – layout-aware, good two-column handling
  3. pypdf      – pure-Python last resort

Every page keeps its 1-based page number so all downstream evidence can
cite pages. Pages with almost no extractable text are OCR'd with Tesseract.
"""
from __future__ import annotations

import io
import logging
import re
from collections import Counter

from .ocr_processor import is_available as ocr_available, ocr_page
from .schemas import PageText, ProcessedDocument, Section, Sentence
from .text_cleaner import clean_text, split_sentences, strip_repeated_lines

log = logging.getLogger(__name__)

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # pragma: no cover
    try:
        import fitz  # older PyMuPDF
    except ImportError:
        fitz = None
try:
    import pdfplumber
except ImportError:  # pragma: no cover
    pdfplumber = None
try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None


# ----------------------------------------------------------------------------
# Section vocabulary
# ----------------------------------------------------------------------------
SECTION_ALIASES: dict[str, list[str]] = {
    "abstract": ["abstract", "summary"],
    "introduction": ["introduction", "intro", "background and motivation", "motivation", "overview"],
    "related_work": ["related work", "related works", "literature review", "prior work", "background",
                     "previous work", "state of the art", "related studies", "review of literature"],
    "methods": ["method", "methods", "methodology", "approach", "proposed method", "proposed approach",
                "proposed model", "model", "framework", "materials and methods", "our approach",
                "system design", "proposed framework", "proposed system", "system architecture",
                "preliminaries", "research methodology", "problem formulation", "system model"],
    "experiments": ["experiments", "experiment", "experimental setup", "experimental design", "evaluation",
                    "experimental evaluation", "setup", "implementation", "implementation details",
                    "datasets", "dataset", "data", "data collection", "empirical evaluation",
                    "performance evaluation", "experimental settings"],
    "results": ["results", "results and discussion", "results and analysis", "findings", "analysis",
                "ablation study", "ablation studies", "main results", "experimental results",
                "performance analysis"],
    "discussion": ["discussion", "general discussion"],
    "limitations": ["limitations", "limitation", "limitations and future work", "threats to validity",
                    "limitations of the study", "study limitations", "broader impact",
                    "ethical considerations", "limitations and future directions"],
    "future_work": ["future work", "future directions", "outlook", "future research",
                    "future research directions"],
    "conclusion": ["conclusion", "conclusions", "concluding remarks", "conclusion and future work",
                   "conclusions and future work", "summary and conclusion", "conclusion and outlook"],
    "references": ["references", "bibliography", "works cited", "literature cited"],
    "acknowledgements": ["acknowledgements", "acknowledgments", "acknowledgement", "acknowledgment"],
    "appendix": ["appendix", "appendices", "supplementary material"],
}
_ALIAS_LOOKUP = {a: canon for canon, aliases in SECTION_ALIASES.items() for a in aliases}
_ALIASES_BY_LEN = sorted(_ALIAS_LOOKUP.items(), key=lambda kv: -len(kv[0]))

_NUM_PREFIX = r"(?:(?:\d{1,2}(?:\.\d{1,2})*(?:\.|(?=\s)))|(?:[IVX]{1,5}(?:\.|(?=\s)))|(?:[A-H]\.))?"
_HEADING_RE = re.compile(rf"^\s*(?P<num>{_NUM_PREFIX})\s*(?P<title>[A-Za-z][A-Za-z &\-/,:]{{2,70}}?)\s*:?\s*$")


def _canonical(title: str) -> str | None:
    t = re.sub(r"[^a-z &/]", "", title.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if t in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[t]
    for alias, canon in _ALIASES_BY_LEN:
        if t.startswith(alias + " ") and len(t) - len(alias) < 25:
            return canon
    return None


def classify_heading(line: str) -> tuple[bool, str, str | None]:
    """Return (is_heading, heading_text, canonical_key_or_'other')."""
    s = line.strip()
    if not s or len(s) > 75:
        return False, "", None
    if s.endswith((",", ";")) or (s.endswith(".") and not re.match(r"^([IVX]+|\d+)\.\s*\w+\.?$", s)):
        return False, "", None
    m = _HEADING_RE.match(s)
    if not m:
        return False, "", None
    title = m.group("title").strip(" :")
    num = (m.group("num") or "").strip()
    canon = _canonical(title)
    if canon:
        # Un-numbered single generic words like "Data"/"Model" inside body text are risky:
        # only accept them if they are numbered or in Title/UPPER case.
        if not num and canon in ("experiments", "methods") and title.lower() in ("data", "model", "setup", "approach", "framework", "implementation", "dataset"):
            if not (title.isupper() or title.istitle()):
                return False, "", None
            if title.lower() in ("data", "model"):
                return False, "", None
        return True, title, canon
    words = title.split()
    titlecase = sum(w[0].isupper() for w in words if w[0].isalpha()) >= max(1, len(words) * 0.6)
    letter_prefix = bool(re.fullmatch(r"[A-H]\.", num))
    top_level = bool(re.fullmatch(r"\d{1,2}\.?|[IVX]{1,5}\.?", num))
    if top_level and not letter_prefix and titlecase and 1 <= len(words) <= 8:
        return True, title, "other"
    return False, "", None


# ----------------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------------

def _title_from_spans(spans: list[tuple[float, float, str]], page_height: float) -> str | None:
    """spans: (font_size, top_y, text). Pick largest font text in the top 45% of page 1."""
    spans = [s for s in spans if s[1] < page_height * 0.45 and s[2].strip()]
    if not spans:
        return None
    size_counts = Counter()
    for size, _, text in spans:
        size_counts[round(size, 1)] += len(text)
    body = size_counts.most_common(1)[0][0]
    biggest = max(size_counts)
    if biggest <= body * 1.15:
        return None
    big = sorted([s for s in spans if round(s[0], 1) >= biggest - 0.6], key=lambda s: s[1])
    title = re.sub(r"\s+", " ", " ".join(s[2] for s in big)).strip()
    return title if 2 <= len(title.split()) <= 30 else None


def _extract_pymupdf(data: bytes):
    pages, spans, meta = [], [], {}
    with fitz.open(stream=data, filetype="pdf") as doc:
        meta = {k.capitalize() if k != "creationDate" else "CreationDate": str(v)
                for k, v in (doc.metadata or {}).items() if v}
        for i, page in enumerate(doc):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]   # text blocks
            full = [b for b in blocks if b[0] < mid - 20 and b[2] > mid + 20]
            two_col = len(blocks) > 6 and len(full) / max(len(blocks), 1) < 0.35
            if two_col:
                header_bottom = max((b[3] for b in full if b[1] < page.rect.height * 0.4), default=0)
                def key(b):
                    if b[3] <= header_bottom + 1:
                        return (0, b[1], b[0])
                    return (1 if b[0] < mid - 10 else 2, b[1], b[0])
                blocks.sort(key=key)
            else:
                blocks.sort(key=lambda b: (round(b[1]), b[0]))
            pages.append("\n".join(b[4].strip() for b in blocks))
            if i == 0:
                for blk in page.get_text("dict")["blocks"]:
                    for line in blk.get("lines", []):
                        for sp in line.get("spans", []):
                            spans.append((sp["size"], sp["bbox"][1], sp["text"]))
                first_h = page.rect.height
        title = _title_from_spans(spans, first_h) if spans else None
    return pages, title, meta


def _plumber_page_text(page) -> str:
    words = page.extract_words(keep_blank_chars=False)
    if len(words) < 40:
        return page.extract_text() or ""
    mid = page.width / 2
    # Group words into visual lines; in a two-column layout almost no line has
    # a word spanning the vertical gutter, whereas in single-column text nearly all do.
    lines: dict[int, list] = {}
    for w in words:
        lines.setdefault(round(w["top"] / 3), []).append(w)
    crosses = {k: any(w["x0"] < mid - 2 and w["x1"] > mid + 2 for w in ws) for k, ws in lines.items()}
    # Full-width header lines (title/authors) are at the top; find where the body starts
    keys = sorted(lines)
    header_end = 0
    for k in keys:
        if crosses[k] and lines[k][0]["top"] < page.height * 0.4:
            header_end = k
    body_keys = [k for k in keys if k > header_end]
    if len(body_keys) < 10:
        return page.extract_text() or ""
    cross_ratio = sum(crosses[k] for k in body_keys) / len(body_keys)
    right_lines = sum(1 for k in body_keys if any(w["x0"] > mid for w in lines[k]))
    two_col = cross_ratio < 0.1 and right_lines > 0.3 * len(body_keys)
    if not two_col:
        return page.extract_text() or ""
    split_y = max((w["bottom"] for w in lines[header_end]), default=0) if header_end else 0
    parts = []
    if split_y > 0:
        parts.append(page.crop((0, 0, page.width, split_y)).extract_text() or "")
    parts.append(page.crop((0, split_y, mid, page.height)).extract_text() or "")
    parts.append(page.crop((mid, split_y, page.width, page.height)).extract_text() or "")
    return "\n".join(parts)


def _extract_pdfplumber(data: bytes):
    pages, title, meta = [], None, {}
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        meta = {k: str(v) for k, v in (pdf.metadata or {}).items()}
        if pdf.pages:
            p0 = pdf.pages[0]
            words = p0.extract_words(extra_attrs=["size"])
            spans = [(w["size"], w["top"], w["text"]) for w in words]
            title = _title_from_spans(spans, p0.height)
        for p in pdf.pages:
            pages.append(_plumber_page_text(p))
    return pages, title, meta


def _extract_pypdf(data: bytes):
    reader = PdfReader(io.BytesIO(data))
    pages = [(pg.extract_text() or "") for pg in reader.pages]
    try:
        meta = {k.lstrip("/"): str(v) for k, v in (reader.metadata or {}).items()}
    except Exception:
        meta = {}
    return pages, None, meta


BACKENDS = {
    "pymupdf": (lambda: fitz is not None, _extract_pymupdf),
    "pdfplumber": (lambda: pdfplumber is not None, _extract_pdfplumber),
    "pypdf": (lambda: PdfReader is not None, _extract_pypdf),
}


def available_backends() -> list[str]:
    return [name for name, (ok, _) in BACKENDS.items() if ok()]


def extract_raw(data: bytes, backend: str = "auto"):
    order = list(BACKENDS) if backend == "auto" else [backend] + [b for b in BACKENDS if b != backend]
    last_err = None
    for name in order:
        ok, fn = BACKENDS[name]
        if not ok():
            continue
        try:
            pages, title, meta = fn(data)
            if any(p.strip() for p in pages) or name == order[-1]:
                return pages, title, meta, name
        except Exception as exc:
            last_err = exc
            log.warning("PDF backend %s failed: %s", name, exc)
    if last_err:
        raise ValueError(f"Could not read PDF: {last_err}")
    raise ValueError("No PDF backend available. Install pymupdf or pdfplumber.")


# ----------------------------------------------------------------------------
# Sections & sentences (page-aware)
# ----------------------------------------------------------------------------

def detect_sections(pages: list[PageText]) -> list[Section]:
    sections: list[Section] = []
    cur = {"key": "front_matter", "heading": "Front matter", "lines": [], "start": 1, "end": 1}

    def flush():
        body = "\n".join(t for _, t in cur["lines"]).strip()
        if body or cur["key"] != "front_matter":
            sections.append(Section(cur["key"], cur["heading"], body, cur["start"], cur["end"]))

    for page in pages:
        for raw in page.text.splitlines():
            line = raw.strip()
            m_abs = re.match(r"^(abstract|summary)\s*[\-—–:.]\s*(.{20,})$", line, re.I)
            if m_abs and cur["key"] == "front_matter":
                flush()
                cur = {"key": "abstract", "heading": "Abstract", "lines": [(page.number, m_abs.group(2))],
                       "start": page.number, "end": page.number}
                continue
            ok, head, canon = classify_heading(line)
            # Once we're in references, ignore "other" numbered lines (they're citations)
            if ok and cur["key"] == "references" and canon in ("other", None):
                ok = False
            if ok:
                flush()
                cur = {"key": canon or "other", "heading": head, "lines": [], "start": page.number, "end": page.number}
            else:
                cur["lines"].append((page.number, raw))
                cur["end"] = page.number
    flush()

    # Fold un-recognised numbered sections into the preceding canonical section
    merged: list[Section] = []
    for s in sections:
        if s.key == "other" and merged and merged[-1].key not in ("references", "front_matter", "acknowledgements"):
            p = merged[-1]
            merged[-1] = Section(p.key, p.heading, f"{p.text}\n\n{s.heading}\n{s.text}".strip(), p.page_start, s.page_end)
        else:
            merged.append(s)
    return merged


def build_sentences(pages: list[PageText], sections: list[Section]) -> list[Sentence]:
    """Split each section into sentences and map each to its starting page."""
    out: list[Sentence] = []
    page_texts = {p.number: re.sub(r"\s+", " ", p.text) for p in pages}
    idx = 0
    for sec in sections:
        sents = split_sentences(sec.text, min_words=4)
        page = sec.page_start
        for s in sents:
            probe = s[:40]
            # advance the page pointer until we find the sentence start
            for pg in range(page, sec.page_end + 1):
                if probe in page_texts.get(pg, ""):
                    page = pg
                    break
            out.append(Sentence(s, page, sec.key, idx))
            idx += 1
    return out


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------

def process_pdf(data: bytes, backend: str = "auto", enable_ocr: bool = True,
                ocr_lang: str = "eng", ocr_min_chars: int = 80) -> ProcessedDocument:
    raw_pages, font_title, meta, used = extract_raw(data, backend)

    ocr_pages: list[int] = []
    if enable_ocr and ocr_available():
        for i, txt in enumerate(raw_pages):
            if len(txt.strip()) < ocr_min_chars:
                ocr_txt = ocr_page(data, i, lang=ocr_lang)
                if len(ocr_txt.strip()) > len(txt.strip()):
                    raw_pages[i] = ocr_txt
                    ocr_pages.append(i + 1)

    cleaned = [clean_text(p) for p in strip_repeated_lines(raw_pages)]
    pages = [PageText(i + 1, t, ocr=(i + 1) in ocr_pages) for i, t in enumerate(cleaned)]
    doc = ProcessedDocument(pages=pages, metadata=meta, font_title=font_title, backend=used, ocr_pages=ocr_pages)
    doc.sections = detect_sections(pages)
    doc.sentences = build_sentences(pages, doc.sections)
    return doc


def process_text(text: str, page_break: str = "\f") -> ProcessedDocument:
    """Process plain text (pages split on form-feeds). Handy for tests and .txt input."""
    raw_pages = text.split(page_break) if page_break in text else [text]
    pages = [PageText(i + 1, clean_text(t)) for i, t in enumerate(raw_pages)]
    doc = ProcessedDocument(pages=pages, backend="text")
    doc.sections = detect_sections(pages)
    doc.sentences = build_sentences(pages, doc.sections)
    return doc
