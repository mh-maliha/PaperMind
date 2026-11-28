"""AI Research Summarizer (module 02).

Produces a structured, evidence-backed summary:
  Research objectives · Problem statement · Methodology · Datasets used ·
  Experimental results · Conclusions
plus a TL;DR, a short overview and per-section summaries.

The extractive engine (TextRank over TF-IDF sentence graphs, section-aware
weighting, MMR de-duplication) always runs and every sentence keeps its page.
If an LLM is configured, an abstractive summary is added and each of its
claims is verified against the paper.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.schemas import Evidence, ProcessedDocument, Sentence, Status
from core.text_cleaner import STOPWORDS

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None

SECTION_WEIGHTS = {
    "abstract": 1.6, "introduction": 1.15, "conclusion": 1.45, "results": 1.3, "discussion": 1.2,
    "methods": 1.0, "experiments": 1.05, "limitations": 0.9, "future_work": 0.8, "related_work": 0.5,
    "front_matter": 0.3, "other": 0.9, "appendix": 0.4,
}
_NOISE = re.compile(r"(^\s*(table|figure|fig\.)\s*\d)|(http\S+)|(©)|(arxiv:)|(synthetic sample paper)", re.I)

SUMMARY_FIELDS = ["Research objectives", "Problem statement", "Methodology", "Datasets used",
                  "Experimental results", "Conclusions"]

FIELD_SPEC = {
    # field: (sections, cue regex, n)
    "Research objectives": (("abstract", "introduction"),
                            r"\b(aim(s|ed)? to|goal|objective|purpose|we (investigate|study|examine|explore|ask|seek)|"
                            r"this (paper|study|work) (investigates|examines|explores|addresses)|research question|RQ\d)\b", 2),
    "Problem statement": (("abstract", "introduction"),
                          r"\b(problem|challenge|difficult|limitation|lack|fail\w*|cannot|suffer\w*|remains|gap|"
                          r"however|costly|time[- ]consuming|insufficient|struggle\w*)\b", 2),
    "Methodology": (("methods", "experiments", "abstract", "introduction"),
                    r"\b(we (propose|present|introduce|develop|design|use|train|apply|employ|collect|conduct)|"
                    r"our (model|method|approach|framework)|consists of|architecture|algorithm|classifier|"
                    r"cross-validation|fine-tune\w*|survey\w*)\b", 3),
    "Experimental results": (("results", "experiments", "abstract", "discussion"),
                             r"\b(achiev\w*|outperform\w*|improv\w*|accuracy|f1|auc|rouge|recall|precision|reduc\w*|"
                             r"\d+(\.\d+)?\s?%|results (show|indicate))\b", 4),
    "Conclusions": (("conclusion", "discussion", "abstract"),
                    r"\b(conclu\w*|in this paper|we (presented|showed|demonstrated)|overall|suggest\w*|"
                    r"indicate\w*|future work)\b", 2),
}


@dataclass
class SummaryResult:
    tldr: Evidence | None = None
    overview: list[Evidence] = field(default_factory=list)
    structured: dict[str, list[Evidence]] = field(default_factory=dict)
    by_section: dict[str, list[Evidence]] = field(default_factory=dict)
    abstractive: str | None = None
    abstractive_claims: list[Evidence] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tldr": self.tldr.to_dict() if self.tldr else None,
            "overview": [e.to_dict() for e in self.overview],
            "structured": {k: [e.to_dict() for e in v] for k, v in self.structured.items()},
            "by_section": {k: [e.to_dict() for e in v] for k, v in self.by_section.items()},
            "abstractive": self.abstractive,
            "abstractive_claims": [e.to_dict() for e in self.abstractive_claims],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SummaryResult":
        E = Evidence.from_dict
        return cls(
            tldr=E(d["tldr"]) if d.get("tldr") else None,
            overview=[E(x) for x in d.get("overview", [])],
            structured={k: [E(x) for x in v] for k, v in d.get("structured", {}).items()},
            by_section={k: [E(x) for x in v] for k, v in d.get("by_section", {}).items()},
            abstractive=d.get("abstractive"),
            abstractive_claims=[E(x) for x in d.get("abstractive_claims", [])],
        )


# ----------------------------------------------------------------------------
# Ranking primitives
# ----------------------------------------------------------------------------

def good_sentence(text: str) -> bool:
    words = text.split()
    if not 7 <= len(words) <= 75 or _NOISE.search(text):
        return False
    if sum(c.isalpha() for c in text) / max(len(text), 1) < 0.65:
        return False
    return text.count("[") <= 3


def textrank(texts: list[str], weights: list[float] | None = None) -> np.ndarray:
    if not texts:
        return np.array([])
    if len(texts) == 1:
        return np.array([1.0])
    try:
        X = TfidfVectorizer(stop_words=list(STOPWORDS), ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    except ValueError:
        return np.ones(len(texts))
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, 0.0)
    scores = None
    if nx is not None:
        try:
            pr = nx.pagerank(nx.from_numpy_array(sim), alpha=0.85, max_iter=200, weight="weight")
            scores = np.array([pr[i] for i in range(len(texts))])
        except Exception:
            scores = None
    if scores is None:
        row = sim.sum(axis=1, keepdims=True)
        row[row == 0] = 1
        M = (sim / row).T
        scores = np.ones(len(texts)) / len(texts)
        for _ in range(100):
            scores = 0.15 / len(texts) + 0.85 * M @ scores
    return scores * (np.asarray(weights) if weights is not None else 1)


def mmr(texts: list[str], scores: np.ndarray, k: int, diversity: float = 0.35) -> list[int]:
    if not texts:
        return []
    try:
        sim = cosine_similarity(TfidfVectorizer(stop_words=list(STOPWORDS)).fit_transform(texts))
    except ValueError:
        sim = np.zeros((len(texts), len(texts)))
    norm = scores / (scores.max() or 1)
    chosen: list[int] = []
    cands = list(range(len(texts)))
    while cands and len(chosen) < min(k, len(texts)):
        best = max(cands, key=lambda c: (1 - diversity) * norm[c] - diversity * max((sim[c][s] for s in chosen), default=0))
        chosen.append(best)
        cands.remove(best)
    return chosen


def _ev(s: Sentence, category: str, conf: float = 1.0) -> Evidence:
    return Evidence(text=s.text, page=s.page, section=s.section, category=category,
                    confidence=round(float(conf), 2), status=Status.EXTRACTED)


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------

def summarize(doc: ProcessedDocument, insights=None, n_overview: int = 5) -> SummaryResult:
    sents = [s for s in doc.body_sentences() if good_sentence(s.text)]
    res = SummaryResult()
    if not sents:
        return res
    if len(sents) > 900:   # keep graph tractable on very long papers
        sents = [s for s in sents if s.section in SECTION_WEIGHTS][:900]
    texts = [s.text for s in sents]
    weights = []
    sec_pos: dict[str, int] = {}
    sec_len: dict[str, int] = {}
    for s in sents:
        sec_len[s.section] = sec_len.get(s.section, 0) + 1
    for s in sents:
        j = sec_pos.get(s.section, 0)
        sec_pos[s.section] = j + 1
        lead = 1.0 + 0.25 * (1 - j / max(sec_len[s.section], 1))
        weights.append(SECTION_WEIGHTS.get(s.section, 0.9) * lead)
    scores = textrank(texts, weights)
    norm = scores / (scores.max() or 1)

    # Overview + TL;DR
    idx = sorted(mmr(texts, scores, n_overview))
    res.overview = [_ev(sents[i], "Overview", norm[i]) for i in idx]
    proposal = re.compile(r"\b(we (propose|present|introduce|show|find|demonstrate)|this (paper|study|work))\b", re.I)
    pref = [i for i in range(len(sents)) if sents[i].section in ("abstract", "conclusion")] or list(range(len(sents)))
    best = max(pref, key=lambda i: scores[i] * (1.6 if proposal.search(texts[i]) else 1.0))
    res.tldr = _ev(sents[best], "TL;DR", norm[best])

    # Structured fields
    for fld, (sections, cue, n) in FIELD_SPEC.items():
        rx = re.compile(cue, re.I)
        if fld == "Conclusions":
            # use the paper's own conclusion when it exists; abstract only as fallback
            for sec_key in sections:
                cand = [i for i, s in enumerate(sents) if s.section == sec_key]
                if cand:
                    break
        else:
            cand = [i for i, s in enumerate(sents) if s.section in sections]
        cued = [i for i in cand if rx.search(texts[i])]
        pool = cued or cand
        sec_bonus = {k: 0.6 * (len(sections) - j) / len(sections) for j, k in enumerate(sections)}
        # combine centrality, cue strength and section priority
        pool.sort(key=lambda i: -(norm[i] + 0.25 * len(rx.findall(texts[i])) + sec_bonus.get(sents[i].section, 0)))
        picked: list[int] = []
        for i in pool:
            if any(texts[i] == texts[p] for p in picked):
                continue
            picked.append(i)
            if len(picked) >= n:
                break
        if picked:
            res.structured[fld] = [_ev(sents[i], fld, norm[i]) for i in sorted(picked)]

    # Datasets: reuse the insight extractor's evidence if available
    if insights is not None and getattr(insights, "datasets", None):
        used, seen = [], set()
        for d in insights.datasets:
            if d.role == "used" and d.evidence.text not in seen:
                seen.add(d.evidence.text)
                used.append(d.evidence)
        if used:
            res.structured["Datasets used"] = used[:5]
    res.structured = {k: res.structured[k] for k in SUMMARY_FIELDS if k in res.structured}

    # Per-section summaries
    for sec in doc.sections:
        if sec.key in ("references", "acknowledgements", "front_matter") or len(sec.text.split()) < 40:
            continue
        label = sec.heading if sec.key == "other" else sec.key.replace("_", " ").title()
        if label in res.by_section:
            continue
        sec_idx = [i for i, s in enumerate(sents) if s.section == sec.key]
        if not sec_idx:
            continue
        local = np.array([scores[i] for i in sec_idx])
        top = sorted(mmr([texts[i] for i in sec_idx], local, 2 if sec.key == "abstract" else 3))
        res.by_section[label] = [_ev(sents[sec_idx[j]], label, norm[sec_idx[j]]) for j in top]
    return res


def add_abstractive(res: SummaryResult, doc: ProcessedDocument, title: str, llm_cfg,
                    paper_id: int | None = None) -> SummaryResult:
    """Ask the LLM for an abstractive summary and verify each claim."""
    from .llm_client import SYSTEM, clip, complete
    from .verification import verify_claims

    prompt = (f"Paper title: {title}\n\nPaper text:\n{clip(doc.text)}\n\n"
              "Write a structured summary in Markdown with these headings: **Research objectives**, "
              "**Problem statement**, **Methodology**, **Datasets used**, **Experimental results** (bullets, exact numbers), "
              "**Conclusions**. Use only information in the text. Maximum 300 words.")
    res.abstractive = complete(llm_cfg, SYSTEM, prompt)
    res.abstractive_claims = verify_claims(res.abstractive, doc.body_sentences(), doc.text,
                                           category="AI summary", paper_id=paper_id, paper_title=title)
    return res
