"""Bibliographic metadata: title, authors, year, DOI/arXiv, abstract, keywords, venue."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass, field

from .schemas import ProcessedDocument
from .text_cleaner import STOPWORDS, dedupe_keep_order, normalize_whitespace, truncate


@dataclass
class PaperMetadata:
    title: str = "Untitled paper"
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    venue: str | None = None
    abstract: str = ""
    abstract_page: int | None = None
    author_keywords: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    n_pages: int = 0
    word_count: int = 0
    n_references: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


_BAD_TITLE = re.compile(
    r"(arxiv|preprint|proceedings|journal of|conference|vol\.|volume|doi|http|www\.|copyright|"
    r"licen[sc]e|submitted|accepted|published|received|©|issn|page \d|workshop|under review)", re.I)
_AFFIL = re.compile(r"universit|institut|department|school|laborator|\blab\b|college|inc\.|corporation|"
                    r"centre|center|faculty|@|\d{4,}", re.I)
_NAME = r"[A-Z][a-zA-Z'\-]+(?:\s+[A-Z]\.)*(?:\s+(?:van|de|der|von|da|del|di|le)\b)?(?:\s+[A-Z][a-zA-Z'\-]+){1,2}"


def extract_title(doc: ProcessedDocument) -> str:
    if doc.font_title and not _BAD_TITLE.search(doc.font_title):
        return doc.font_title.rstrip(".")
    meta = (doc.metadata.get("Title") or "").strip()
    if 3 <= len(meta.split()) <= 30 and not re.search(r"\.(docx?|tex|pdf)$|untitled|microsoft word", meta, re.I):
        return meta
    first = doc.pages[0].text if doc.pages else ""
    lines = [ln.strip() for ln in first.splitlines() if ln.strip()]
    for i, ln in enumerate(lines[:15]):
        if re.match(r"^(abstract|keywords|introduction)\b", ln, re.I):
            break
        if _BAD_TITLE.search(ln) or len(ln.split()) < 3 or len(ln) > 220 or _AFFIL.search(ln):
            continue
        title = ln
        if i + 1 < len(lines):
            nxt = lines[i + 1]
            if (len(nxt.split()) <= 10 and not re.search(r"[@,\d]|abstract", nxt, re.I)
                    and not _AFFIL.search(nxt) and nxt[:1].isupper() and not title.endswith(".")
                    and len(title) > 35 and not re.fullmatch(_NAME, nxt)):
                title = f"{title} {nxt}"
        return title.rstrip(".")
    return "Untitled paper"


def extract_authors(doc: ProcessedDocument, title: str) -> list[str]:
    meta = (doc.metadata.get("Author") or "").strip()
    if meta and not re.search(r"microsoft|user|admin|unknown|^\w+$", meta, re.I):
        parts = re.split(r"\s*(?:,|;| and |&)\s*", meta)
        names = [p.strip() for p in parts if 1 < len(p.split()) <= 4]
        if names:
            return dedupe_keep_order(names)[:20]
    first = doc.pages[0].text if doc.pages else ""
    lines = [ln.strip() for ln in first.splitlines() if ln.strip()]
    start = 0
    key = title.lower()[:25]
    for i, ln in enumerate(lines[:20]):
        if key and key in ln.lower():
            start = i + 1
            # skip wrapped title continuation
            if i + 1 < len(lines) and lines[i + 1].lower() in title.lower():
                start = i + 2
            break
    names: list[str] = []
    for ln in lines[start:start + 10]:
        if re.match(r"^(abstract|keywords|index terms|introduction|1\.?\s)", ln, re.I):
            break
        if _AFFIL.search(ln):
            continue
        cleaned = re.sub(r"[\d\*†‡§¶]+", ",", ln)
        for cand in re.split(r"\s*(?:,|;|\band\b|&|·|\|)\s*", cleaned):
            cand = cand.strip(" *†‡")
            if re.fullmatch(_NAME, cand) and not any(w.lower() in STOPWORDS for w in cand.split()):
                names.append(cand)
    return dedupe_keep_order(names)[:20]


def extract_year(doc: ProcessedDocument) -> int | None:
    head = doc.pages[0].text[:5000] if doc.pages else ""
    years = [int(y) for y in re.findall(r"\b(19[6-9]\d|20[0-4]\d)\b", head)]
    if years:
        c = Counter(years)
        top = c.most_common()
        # tie-break to the most recent year
        best = max(n for _, n in top)
        return max(y for y, n in top if n == best)
    cd = doc.metadata.get("CreationDate", "") or doc.metadata.get("Creationdate", "")
    m = re.search(r"(19[6-9]\d|20[0-4]\d)", cd)
    return int(m.group(1)) if m else None


def extract_ids(text: str) -> tuple[str | None, str | None]:
    doi = re.search(r"\b(10\.\d{4,9}/[^\s\"<>,;]+[^\s\"<>,;.)\]])", text)
    arxiv = re.search(r"arXiv:\s?(\d{4}\.\d{4,5}(?:v\d+)?)", text, re.I)
    return (doi.group(1) if doi else None, arxiv.group(1) if arxiv else None)


def extract_venue(doc: ProcessedDocument) -> str | None:
    head = doc.pages[0].text[:3000] if doc.pages else ""
    m = re.search(r"((?:Proceedings of|In Proceedings of|Published in|Journal of|Transactions on|"
                  r"IEEE|ACM|Conference on|Workshop on)[^\n]{3,100})", head)
    if m:
        return normalize_whitespace(m.group(1)).rstrip(".,")
    if doc.metadata.get("Subject"):
        return doc.metadata["Subject"][:120]
    return None


def extract_abstract(doc: ProcessedDocument) -> tuple[str, int | None]:
    for s in doc.sections:
        if s.key == "abstract" and s.text.strip():
            txt = re.split(r"\n\s*(?:keywords|key words|index terms)\b", s.text, flags=re.I)[0]
            return truncate(normalize_whitespace(txt), 3500), s.page_start
    text = doc.text
    m = re.search(r"\babstract\b[\s.:—–\-]*(.{200,3500}?)(?:\n\s*(?:keywords|index terms|1\.?\s+introduction|introduction)\b)",
                  text, re.I | re.S)
    if m:
        return truncate(normalize_whitespace(m.group(1)), 3500), 1
    for p in doc.pages[:2]:
        for para in re.split(r"\n\s*\n", p.text):
            if len(para.split()) > 60:
                return truncate(normalize_whitespace(para), 3500), p.number
    return "", None


def extract_author_keywords(text: str) -> list[str]:
    m = re.search(r"(?:keywords|key words|index terms)\s*[:—\-–.]?\s*(.{5,400}?)(?:\n\s*\n|\n\s*(?:\d\.?\s+|I\.\s+)?introduction|\.\s*\n)",
                  text[:15000], re.I | re.S)
    if not m:
        return []
    parts = re.split(r"\s*[;,·•]\s*", normalize_whitespace(m.group(1)))
    return [p.strip(" .") for p in parts if 1 <= len(p.split()) <= 6][:12]


def extract_keyphrases(text: str, top_k: int = 12) -> list[str]:
    """RAKE-style candidate phrases scored by word degree/frequency and repetition."""
    body = re.sub(r"https?://\S+|\[\d+(?:[,\-–]\s*\d+)*\]|\(\w+ et al\.,? \d{4}\w?\)", " ", text)
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]*|[^\sA-Za-z0-9]", body)
    phrases, cur = [], []
    for w in tokens:
        lw = w.lower()
        if not re.match(r"[a-z]", lw) or lw in STOPWORDS or len(lw) < 3:
            if cur:
                phrases.append(cur)
            cur = []
        else:
            cur.append(lw)
    if cur:
        phrases.append(cur)
    phrases = [p for p in phrases if 1 <= len(p) <= 4]
    freq, degree = Counter(), Counter()
    for p in phrases:
        for w in p:
            freq[w] += 1
            degree[w] += len(p) - 1
    wscore = {w: (degree[w] + freq[w]) / freq[w] for w in freq}
    counts = Counter(" ".join(p) for p in phrases)
    scored = {}
    for ph, cnt in counts.items():
        toks = ph.split()
        if (len(toks) == 1 and cnt < 4) or (len(toks) > 1 and cnt < 2):
            continue
        scored[ph] = sum(wscore[t] for t in toks) * (1 + 0.5 * (cnt - 1) ** 0.5)
    out: list[str] = []
    for ph, _ in sorted(scored.items(), key=lambda kv: -kv[1]):
        if any(ph in o or o in ph for o in out):
            continue
        out.append(ph)
        if len(out) >= top_k:
            break
    return out


def count_references(doc: ProcessedDocument) -> int:
    ref = doc.section_text("references")
    if not ref:
        return 0
    bracketed = re.findall(r"(?m)^\s*\[\d+\]", ref)
    if len(bracketed) >= 3:
        return len(bracketed)
    numbered = re.findall(r"(?m)^\s*\d{1,3}\.\s+[A-Z]", ref)
    if len(numbered) >= 3:
        return len(numbered)
    return len(re.findall(r"(?:19|20)\d{2}[a-z]?\)?\.\s*$", ref, re.M)) or len(re.findall(r"\((?:19|20)\d{2}[a-z]?\)", ref))


def extract_metadata(doc: ProcessedDocument) -> PaperMetadata:
    body = "\n".join(s.text for s in doc.sections if s.key not in ("references", "acknowledgements")) or doc.text
    title = extract_title(doc)
    md = PaperMetadata(title=title)
    md.authors = extract_authors(doc, title)
    md.year = extract_year(doc)
    md.doi, md.arxiv_id = extract_ids(doc.text)
    md.venue = extract_venue(doc)
    md.abstract, md.abstract_page = extract_abstract(doc)
    md.author_keywords = extract_author_keywords(doc.text)
    md.keywords = dedupe_keep_order(md.author_keywords + extract_keyphrases(body))[:15]
    md.n_pages = doc.n_pages
    md.word_count = len(body.split())
    md.n_references = count_references(doc)
    return md
