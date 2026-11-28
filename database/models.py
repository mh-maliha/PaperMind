"""Typed records returned by the repository."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


def _loads(v: Any, default):
    if v in (None, ""):
        return default
    try:
        return json.loads(v)
    except (TypeError, json.JSONDecodeError):
        return default


@dataclass
class Paper:
    id: int
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    venue: str | None = None
    abstract: str = ""
    keywords: list[str] = field(default_factory=list)
    filename: str = ""
    file_hash: str = ""
    file_path: str = ""
    n_pages: int = 0
    word_count: int = 0
    n_references: int = 0
    notes: str = ""
    added_at: str = ""
    categories: list[tuple[str, float, str]] = field(default_factory=list)  # (name, score, source)
    collections: list[str] = field(default_factory=list)

    @classmethod
    def from_row(cls, row) -> "Paper":
        d = dict(row)
        d["authors"] = _loads(d.get("authors"), [])
        d["keywords"] = _loads(d.get("keywords"), [])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Analysis:
    paper_id: int
    summary: dict = field(default_factory=dict)
    insights: dict = field(default_factory=dict)
    limitations: dict = field(default_factory=dict)
    llm: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    updated_at: str = ""

    @classmethod
    def from_row(cls, row) -> "Analysis":
        d = dict(row)
        return cls(
            paper_id=d["paper_id"],
            summary=_loads(d.get("summary"), {}),
            insights=_loads(d.get("insights"), {}),
            limitations=_loads(d.get("limitations"), {}),
            llm=_loads(d.get("llm"), {}),
            info=_loads(d.get("info"), {}),
            updated_at=d.get("updated_at", ""),
        )


@dataclass
class Category:
    id: int
    name: str
    description: str = ""
    keywords: list[str] = field(default_factory=list)
    is_custom: bool = False

    @classmethod
    def from_row(cls, row) -> "Category":
        d = dict(row)
        return cls(d["id"], d["name"], d.get("description") or "", _loads(d.get("keywords"), []), bool(d.get("is_custom")))


@dataclass
class Collection:
    id: int
    name: str
    description: str = ""
    created_at: str = ""
    paper_ids: list[int] = field(default_factory=list)
