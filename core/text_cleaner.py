"""Text cleaning, sentence splitting and tokenisation.

Dependency-free: the sentence splitter is tuned for academic prose (it
handles "et al.", "e.g.", "Fig. 3", initials and decimals), which in practice
beats general-purpose tokenizers on PDF text.
"""
from __future__ import annotations

import re
from typing import Iterable

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers herself him himself his how
    i if in into is it its itself just me more most my myself no nor not now of off on once
    only or other our ours ourselves out over own same she should so some such than that
    the their theirs them themselves then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you
    your yours yourself yourselves may might must shall us via within without upon among
    however thus therefore hence moreover furthermore although though whereas et al eg ie
    fig figure table section paper work approach method methods result results show shows
    shown use used using based propose proposed present presented new one two three first
    second also well et al. i.e. e.g. respectively given different various many much several
    study studies research researchers authors author proposed provide provides provided
    """.split()
)

_ABBREVIATIONS = [
    "et al.", "e.g.", "i.e.", "etc.", "Fig.", "fig.", "Figs.", "Eq.", "eq.", "Eqs.",
    "Sec.", "sec.", "Tab.", "No.", "no.", "vs.", "cf.", "Dr.", "Prof.", "Mr.", "Ms.",
    "approx.", "resp.", "Ref.", "Refs.", "Vol.", "pp.", "Inc.", "Ltd.", "St.",
]
_PLACEHOLDER = "⁣"  # invisible separator used to protect abbreviation dots

_SENT_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]+[A-Za-z]|[A-Za-z]{2,}")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str, min_words: int = 4) -> list[str]:
    """Split text into sentences, protecting abbreviations and decimals."""
    if not text:
        return []
    t = normalize_whitespace(text)
    for abbr in _ABBREVIATIONS:
        t = t.replace(abbr, abbr.replace(".", _PLACEHOLDER))
    # protect decimals like 3.5 and section refs like 4.2
    t = re.sub(r"(\d)\.(\d)", rf"\1{_PLACEHOLDER}\2", t)
    # protect single-letter initials ("J. Smith")
    t = re.sub(r"\b([A-Z])\.(?=\s+[A-Z])", rf"\1{_PLACEHOLDER}", t)
    parts = _SENT_BOUNDARY.split(t)
    out = []
    for p in parts:
        s = p.replace(_PLACEHOLDER, ".").strip()
        if len(s.split()) >= min_words:
            out.append(s)
    return out


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    toks = [w.lower() for w in _WORD.findall(text)]
    if remove_stopwords:
        toks = [w for w in toks if w not in STOPWORDS and len(w) > 2]
    return toks


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return cut + "…"


def dedupe_keep_order(items: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for it in items:
        key = it.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out


# ----------------------------------------------------------------------------
# PDF text cleaning
# ----------------------------------------------------------------------------

LIGATURES = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi", "\ufb04": "ffl",
             "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'}


def clean_text(text: str) -> str:
    """Normalise raw PDF text while preserving line structure (needed for headings)."""
    if not text:
        return ""
    text = text.replace("\u00ad", "").replace("\x00", "")
    for a, b in LIGATURES.items():
        text = text.replace(a, b)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate line breaks
    text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)       # bare page numbers
    text = re.sub(r"(?mi)^\s*page \d+( of \d+)?\s*$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_repeated_lines(pages: list[str], edge: int = 3) -> list[str]:
    """Remove running headers/footers: lines repeated near the top/bottom of most pages."""
    if len(pages) < 2:
        return pages
    from collections import Counter

    def edges(p: str) -> set[str]:
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        return set(lines[:edge] + lines[-edge:])

    counts: Counter = Counter()
    for p in pages:
        counts.update(edges(p))
    threshold = len(pages) if len(pages) < 4 else max(3, int(len(pages) * 0.6))
    repeated = {ln for ln, c in counts.items() if c >= threshold and len(ln) < 120 and not ln.isdigit()}
    if not repeated:
        return pages
    out = []
    for p in pages:
        e = edges(p)
        out.append("\n".join(ln for ln in p.splitlines() if not (ln.strip() in repeated and ln.strip() in e)))
    return out


def word_overlap(a: str, b: str) -> float:
    """Fraction of content words of `a` that also appear in `b` (0..1)."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta:
        return 0.0
    return len(ta & tb) / len(ta)
