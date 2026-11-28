"""Retriever: hybrid passage search + sentence-level evidence selection."""
from __future__ import annotations

from dataclasses import dataclass

from core.schemas import Evidence, Status
from core.text_cleaner import split_sentences, tokenize

from .vector_store import bm25_tokens


@dataclass
class Passage:
    text: str
    paper_id: int
    paper_title: str
    page: int
    page_end: int
    section: str
    score: float

    @property
    def cite(self) -> str:
        pages = f"p. {self.page}" if self.page == self.page_end else f"pp. {self.page}–{self.page_end}"
        return f"{self.paper_title}, {pages}"


class Retriever:
    def __init__(self, store, repo):
        self.store = store
        self.repo = repo
        self._titles: dict[int, str] = {}

    def _title(self, pid: int) -> str:
        if pid not in self._titles:
            p = self.repo.get_paper(pid)
            self._titles[pid] = p.title if p else f"Paper {pid}"
        return self._titles[pid]

    def retrieve(self, query: str, k: int = 6, paper_ids: list[int] | None = None,
                 per_paper_min: int = 0) -> list[Passage]:
        hits = self.store.query(query, k=k, paper_ids=paper_ids)
        # make sure every requested paper is represented (useful for comparisons)
        if per_paper_min and paper_ids and len(paper_ids) > 1:
            have = {h.chunk["paper_id"] for h in hits}
            for pid in paper_ids:
                if pid not in have:
                    hits += self.store.query(query, k=per_paper_min, paper_ids=[pid])
        out = []
        for h in hits:
            c = h.chunk
            out.append(Passage(c["text"], c["paper_id"], self._title(c["paper_id"]), int(c["page"]),
                               int(c.get("page_end") or c["page"]), c["section"], h.score))
        return out

    @staticmethod
    def best_sentences(query: str, passages: list[Passage], n: int = 3) -> list[Evidence]:
        """Pick the sentences inside retrieved passages that best answer the query."""
        q = set(bm25_tokens(query))
        scored = []
        for rank, p in enumerate(passages):
            for s in split_sentences(p.text, min_words=6):
                toks = set(bm25_tokens(s))
                if not toks:
                    continue
                overlap = len(q & toks) / (len(q) or 1)
                density = len(q & toks) / len(toks)
                score = overlap + 0.5 * density + 0.15 / (rank + 1)
                scored.append((score, s, p))
        scored.sort(key=lambda x: -x[0])
        out, seen = [], set()
        for score, s, p in scored:
            if s in seen or score <= 0.05:
                continue
            seen.add(s)
            out.append(Evidence(s, p.page, p.section, "Answer support", round(min(1.0, score), 2), Status.EXTRACTED,
                                paper_id=p.paper_id, paper_title=p.paper_title))
            if len(out) >= n:
                break
        return out


def question_terms(q: str) -> list[str]:
    return tokenize(q)
