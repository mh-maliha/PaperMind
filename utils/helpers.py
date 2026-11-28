"""Small shared helpers."""
from __future__ import annotations

import hashlib
import re


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def short_title(title: str, n: int = 50) -> str:
    return title if len(title) <= n else title[: n - 1].rstrip() + "…"


def format_authors(authors: list[str], max_names: int = 3) -> str:
    if not authors:
        return "Unknown authors"
    if len(authors) <= max_names:
        return ", ".join(authors)
    return f"{', '.join(authors[:max_names])} et al."


def first_author_surname(authors: list[str]) -> str:
    if not authors:
        return "Unknown"
    return re.sub(r"[^A-Za-z\-]", "", authors[0].split()[-1]) or "Unknown"


def cite_key(authors: list[str], year: int | None, title: str) -> str:
    word = next((w for w in re.findall(r"[A-Za-z]+", title) if len(w) > 3), "paper")
    return f"{first_author_surname(authors).lower()}{year or ''}{word.lower()}"


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"
