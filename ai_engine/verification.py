"""Grounding checks for AI-generated text.

Each claim an LLM produces is matched against the paper's own sentences.
A claim is marked *supported* only if a sufficiently similar passage exists
and every number in the claim also appears in the paper; otherwise it is
*unverified*. The matched passage and page are attached as evidence so users
can check it themselves.
"""
from __future__ import annotations

import re

from core.schemas import Evidence, Sentence, Status
from core.text_cleaner import tokenize

_NUM = re.compile(r"\d+(?:\.\d+)?")


def split_claims(text: str) -> list[str]:
    claims = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        line = re.sub(r"\*\*([^*]+)\*\*:?", r"\1", line).strip()
        if not line or line.endswith(":") or len(line.split()) < 5:
            continue
        # break long paragraphs into sentences
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
            if len(s.split()) >= 5:
                claims.append(s.strip())
    return claims


def _score(claim_toks: set[str], sent_toks: set[str]) -> float:
    if not claim_toks or not sent_toks:
        return 0.0
    inter = len(claim_toks & sent_toks)
    # blend of claim recall and Jaccard to reward focused matches
    return 0.7 * inter / len(claim_toks) + 0.3 * inter / len(claim_toks | sent_toks)


def best_support(claim: str, sentences: list[Sentence]) -> tuple[Sentence | None, float]:
    ct = set(tokenize(claim))
    best, best_s = None, 0.0
    for s in sentences:
        sc = _score(ct, set(tokenize(s.text)))
        if sc > best_s:
            best, best_s = s, sc
    return best, best_s


def verify_claims(text: str, sentences: list[Sentence], full_text: str, category: str = "",
                  paper_id: int | None = None, paper_title: str = "", threshold: float = 0.42) -> list[Evidence]:
    out = []
    numbers_in_paper = set(_NUM.findall(full_text))
    for claim in split_claims(text):
        sent, score = best_support(claim, sentences)
        nums = set(_NUM.findall(claim))
        nums_ok = nums <= numbers_in_paper
        supported = sent is not None and score >= threshold and nums_ok
        out.append(Evidence(
            text=claim,
            page=sent.page if sent and score >= 0.25 else None,
            section=sent.section if sent else "",
            category=category,
            confidence=round(min(1.0, score), 2),
            status=Status.SUPPORTED if supported else Status.UNVERIFIED,
            paper_id=paper_id,
            paper_title=paper_title,
            support=sent.text if sent and score >= 0.25 else "",
        ))
    return out
