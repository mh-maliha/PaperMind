"""Shared data structures.

`Evidence` is the backbone of PaperMind's anti-hallucination design: every
extracted fact carries its source paper, page, supporting text, category
and a verification status that says *how* we know it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


class Status:
    """How a piece of evidence was obtained."""
    EXTRACTED = "extracted"            # verbatim sentence from the paper
    AUTHOR_STATED = "author-stated"    # verbatim, and the authors present it as a limitation/claim
    HEURISTIC = "ai-hypothesis"        # rule-based inference about the paper, not stated by authors
    AI_GENERATED = "ai-generated"      # LLM output, not yet checked
    SUPPORTED = "supported"            # LLM output matched to a passage in the paper
    UNVERIFIED = "unverified"          # LLM output with no matching passage

    LABELS = {
        EXTRACTED: "📄 Extracted",
        AUTHOR_STATED: "✍️ Author-stated",
        HEURISTIC: "🧠 AI hypothesis",
        AI_GENERATED: "🤖 AI-generated",
        SUPPORTED: "✅ Supported by text",
        UNVERIFIED: "⚠️ Unverified",
    }


@dataclass
class Evidence:
    text: str
    page: int | None = None            # 1-based page number
    section: str = ""
    category: str = ""
    confidence: float = 1.0
    status: str = Status.EXTRACTED
    paper_id: int | None = None
    paper_title: str = ""
    support: str = ""                  # supporting passage (for AI-generated / hypotheses)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Evidence":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @property
    def cite(self) -> str:
        parts = []
        if self.paper_title:
            parts.append(self.paper_title if len(self.paper_title) < 60 else self.paper_title[:57] + "…")
        if self.page:
            parts.append(f"p. {self.page}")
        return ", ".join(parts)


@dataclass
class PageText:
    number: int                        # 1-based
    text: str
    ocr: bool = False


@dataclass
class Section:
    key: str                           # canonical key, e.g. "methods"
    heading: str
    text: str
    page_start: int = 1
    page_end: int = 1


@dataclass
class Sentence:
    text: str
    page: int
    section: str
    index: int


@dataclass
class Chunk:
    text: str
    page: int
    section: str
    chunk_index: int
    paper_id: int | None = None
    page_end: int | None = None


@dataclass
class ProcessedDocument:
    pages: list[PageText]
    metadata: dict[str, str] = field(default_factory=dict)
    font_title: str | None = None
    sections: list[Section] = field(default_factory=list)
    sentences: list[Sentence] = field(default_factory=list)
    backend: str = ""
    ocr_pages: list[int] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text)

    @property
    def n_pages(self) -> int:
        return len(self.pages)

    def section_text(self, *keys: str) -> str:
        return "\n".join(s.text for s in self.sections if s.key in keys)

    def has_section(self, key: str) -> bool:
        return any(s.key == key and s.text.strip() for s in self.sections)

    def sentences_in(self, *keys: str) -> list[Sentence]:
        return [s for s in self.sentences if s.section in keys]

    def body_sentences(self) -> list[Sentence]:
        return [s for s in self.sentences if s.section not in ("references", "acknowledgements")]
