"""Research Gap Discovery (feature C).

Analyse a set of papers on one topic together and surface:
  * recurring limitations – themes several papers admit to, with evidence
  * underexplored areas  – datasets named only as future work, metrics nobody
                           reports, methods used by a single paper
  * future directions    – authors' own suggestions, grouped
  * research directions  – AI hypotheses ranked by how many papers support
                           them, each with the passages that support it
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

from core.schemas import Evidence, Status
from core.text_cleaner import STOPWORDS

from .comparison_engine import PaperBundle, primary_methods
from .limitation_analyzer import OPPORTUNITY_TEMPLATES

# Metrics that are commonly expected for a given kind of study
EXPECTED_METRICS = {
    "classification": ["Precision", "Recall", "F1-score", "AUC", "False positive rate"],
    "systems": ["Latency", "Throughput"],
    "generation": ["Human evaluation", "ROUGE", "BLEU", "BERTScore"],
}


@dataclass
class Theme:
    label: str
    category: str
    papers: list[int]
    evidence: list[Evidence] = field(default_factory=list)
    keywords: str = ""

    @property
    def support(self) -> int:
        return len(set(self.papers))

    @property
    def author_stated(self) -> bool:
        return any(e.status == Status.AUTHOR_STATED for e in self.evidence)


@dataclass
class GapReport:
    n_papers: int
    recurring_limitations: list[Theme] = field(default_factory=list)
    limitation_categories: dict[str, list[Evidence]] = field(default_factory=dict)
    underexplored: list[Evidence] = field(default_factory=list)
    future_directions: list[Theme] = field(default_factory=list)
    research_directions: list[Evidence] = field(default_factory=list)
    llm_synthesis: str | None = None
    llm_claims: list[Evidence] = field(default_factory=list)


def _theme_label(texts: list[str], n: int = 4) -> str:
    try:
        vec = TfidfVectorizer(stop_words=list(STOPWORDS | {"limitation", "limitations", "study", "approach", "model",
                                                            "paper", "work", "future", "may", "not"}),
                              ngram_range=(1, 2), token_pattern=r"(?u)\b[A-Za-z][A-Za-z\-]{2,}\b")
        X = vec.fit_transform(texts)
        terms = np.array(vec.get_feature_names_out())
        top = terms[np.argsort(-np.asarray(X.sum(axis=0)).ravel())]
        chosen: list[str] = []
        for t in top:
            if any(t in c or c in t for c in chosen):
                continue
            chosen.append(t)
            if len(chosen) >= n:
                break
        return ", ".join(chosen)
    except ValueError:
        return "misc"


def _make_theme(group: list[Evidence], category: str) -> Theme:
    """Label a group with its most representative statement (highest confidence, author-stated first)."""
    from .comparison_engine import short_limitation
    rep = sorted(group, key=lambda e: (e.status != Status.AUTHOR_STATED, -e.confidence, len(e.text)))[0]
    return Theme(short_limitation(rep, 90), category, sorted({e.paper_id for e in group}), group,
                 _theme_label([e.text for e in group]))


def cluster_evidence(evs: list[Evidence], distance: float = 0.85) -> list[list[Evidence]]:
    """Group similar sentences (TF-IDF cosine, average-linkage agglomerative clustering)."""
    if len(evs) <= 1:
        return [evs] if evs else []
    try:
        X = TfidfVectorizer(stop_words=list(STOPWORDS), ngram_range=(1, 2), sublinear_tf=True).fit_transform(
            [e.text for e in evs]).toarray()
    except ValueError:
        return [evs]
    if not X.any():
        return [evs]
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=distance).fit_predict(X + 1e-9)
    groups: dict[int, list[Evidence]] = defaultdict(list)
    for lab, e in zip(labels, evs):
        groups[lab].append(e)
    return sorted(groups.values(), key=lambda g: -len({e.paper_id for e in g}))


def analyze_gaps(bundles: list[PaperBundle]) -> GapReport:
    rep = GapReport(n_papers=len(bundles))
    if not bundles:
        return rep
    titles = {b.id: b.short_title for b in bundles}

    # ---- Recurring limitations (author-stated + AI hypotheses, kept distinct) ----
    all_lims: list[Evidence] = []
    for b in bundles:
        for e in b.limitations.stated + b.limitations.methodological_weaknesses + \
                [x for x in b.limitations.dataset_limitations if x.status == Status.HEURISTIC]:
            e.paper_id, e.paper_title = b.id, b.title
            all_lims.append(e)
    by_cat: dict[str, list[Evidence]] = defaultdict(list)
    for e in all_lims:
        by_cat[e.category].append(e)
    rep.limitation_categories = dict(sorted(by_cat.items(), key=lambda kv: -len({e.paper_id for e in kv[1]})))

    themes = []
    for cat, evs in by_cat.items():
        stated = [e for e in evs if e.status == Status.AUTHOR_STATED]
        hyps = [e for e in evs if e.status != Status.AUTHOR_STATED]
        for part in (stated, hyps):
            for group in cluster_evidence(part):
                themes.append(_make_theme(group, cat))
    # A category raised by several papers is a recurring theme even when the wording differs
    for cat, evs in by_cat.items():
        for part, is_stated in ((
                [e for e in evs if e.status == Status.AUTHOR_STATED], True),
                ([e for e in evs if e.status != Status.AUTHOR_STATED], False)):
            papers = {e.paper_id for e in part}
            if len(papers) >= 2 and not any(t.category == cat and t.author_stated == is_stated and t.support >= 2
                                            for t in themes):
                t = _make_theme(part, cat)
                t.label = f"{cat} — {len(papers)} papers, e.g. “{t.label}”"
                themes.append(t)
    rep.recurring_limitations = sorted([t for t in themes if t.support >= 2] or themes,
                                       key=lambda t: (not t.author_stated, -t.support, -len(t.evidence)))[:10]

    # ---- Future directions (authors' own) ----
    fut = []
    for b in bundles:
        for e in b.limitations.future_directions:
            e.paper_id, e.paper_title = b.id, b.title
            fut.append(e)
    rep.future_directions = [_make_theme(g, "Future direction") for g in cluster_evidence(fut, 0.9)]

    # ---- Underexplored areas ----
    used_ds = defaultdict(set)
    mentioned_ds: dict[str, list[Evidence]] = defaultdict(list)
    for b in bundles:
        for d in b.insights.datasets:
            ev = d.evidence
            ev.paper_id, ev.paper_title = b.id, b.title
            if d.role == "used":
                used_ds[d.name].add(b.id)
            else:
                mentioned_ds[d.name].append(ev)
    for name, evs in mentioned_ds.items():
        if name not in used_ds:
            papers = sorted({e.paper_id for e in evs})
            rep.underexplored.append(Evidence(
                f"Dataset '{name}' is proposed for future work in {len(papers)} paper(s) but none of the analysed papers evaluates on it.",
                evs[0].page, evs[0].section, "Untested dataset", min(0.9, 0.5 + 0.2 * len(papers)), Status.HEURISTIC,
                paper_id=evs[0].paper_id, paper_title=evs[0].paper_title, support=evs[0].text))
    if len(bundles) >= 2:
        for name, pids in used_ds.items():
            if len(pids) == 1 and len(used_ds) > 1:
                pid = next(iter(pids))
                rep.underexplored.append(Evidence(
                    f"Only one paper ({titles[pid]}) evaluates on '{name}'; results on it are not independently replicated.",
                    None, "", "Single-study dataset", 0.4, Status.HEURISTIC, paper_id=pid))

    reported = defaultdict(set)
    for b in bundles:
        for m in b.insights.metrics:
            reported[m.name].add(b.id)
    is_classif = sum(1 for b in bundles if {"Accuracy", "F1-score", "Recall", "AUC"} & {m.name for m in b.insights.metrics})
    is_gen = sum(1 for b in bundles if {"ROUGE", "BLEU"} & {m.name for m in b.insights.metrics})
    expectations = []
    if is_classif:
        expectations += EXPECTED_METRICS["classification"]
    if is_gen:
        expectations += EXPECTED_METRICS["generation"]
    expectations += EXPECTED_METRICS["systems"]
    for met in dict.fromkeys(expectations):
        n = len(reported.get(met, ()))
        if n == 0 or (len(bundles) >= 3 and n / len(bundles) < 0.34):
            rep.underexplored.append(Evidence(
                f"'{met}' is reported by {n} of {len(bundles)} papers; this aspect of performance is under-evaluated.",
                None, "", "Under-reported metric", 0.45 if n == 0 else 0.35, Status.HEURISTIC))

    alg_count = defaultdict(set)
    for b in bundles:
        for a in primary_methods(b, 4):
            alg_count[a].add(b.id)
    if len(bundles) >= 3:
        for a, pids in alg_count.items():
            if len(pids) == 1:
                pid = next(iter(pids))
                rep.underexplored.append(Evidence(
                    f"'{a}' appears as a core method in only one paper ({titles[pid]}); it is not compared elsewhere.",
                    None, "", "Rarely compared method", 0.3, Status.HEURISTIC, paper_id=pid))

    # ---- Research directions (AI hypotheses ranked by support) ----
    dirs: list[Evidence] = []
    for t in rep.recurring_limitations[:6]:
        tmpl = OPPORTUNITY_TEMPLATES.get(t.category, OPPORTUNITY_TEMPLATES["Scope"])
        supp = "; ".join(f"{titles.get(e.paper_id, '?')} p.{e.page}" for e in t.evidence[:4] if e.page)
        dirs.append(Evidence(f"{tmpl} Recurring issue: {t.label}", None, "", t.category,
                             round(min(0.95, 0.35 + 0.15 * t.support), 2), Status.HEURISTIC,
                             support=f"Raised in {t.support} paper(s): {supp}"))
    for t in rep.future_directions[:4]:
        if t.support >= 1:
            e = t.evidence[0]
            dirs.append(Evidence(f"Follow up the authors' direction: {e.text}", e.page, e.section, "Future direction",
                                 round(min(0.9, 0.4 + 0.15 * t.support), 2), Status.HEURISTIC,
                                 paper_id=e.paper_id, paper_title=e.paper_title, support=e.text))
    for u in rep.underexplored:
        if u.category == "Untested dataset":
            dirs.append(Evidence(f"Benchmark the existing approaches on the untested dataset: {u.text}", u.page, u.section,
                                 "Dataset", u.confidence, Status.HEURISTIC, paper_id=u.paper_id,
                                 paper_title=u.paper_title, support=u.support))
    rep.research_directions = sorted(dirs, key=lambda e: -e.confidence)[:10]
    return rep


def add_llm_synthesis(rep: GapReport, bundles: list[PaperBundle], llm_cfg, topic: str = "") -> GapReport:
    from core.schemas import Sentence
    from .llm_client import SYSTEM, complete
    from .verification import verify_claims

    lines = []
    for t in rep.recurring_limitations[:8]:
        for e in t.evidence[:3]:
            lines.append(f"- [{e.paper_title}, p.{e.page}] ({e.status}) {e.text}")
    for t in rep.future_directions[:6]:
        for e in t.evidence[:2]:
            lines.append(f"- [{e.paper_title}, p.{e.page}] (future work) {e.text}")
    prompt = (f"Topic: {topic or 'the selected papers'}\nPapers analysed: {len(bundles)}\n\nEvidence:\n" + "\n".join(lines) +
              "\n\nIdentify 3–5 research gaps. For each: a bold title, why it is a gap (cite the papers/pages above), "
              "and one concrete study that would address it. Clearly separate what authors stated from your own inference.")
    rep.llm_synthesis = complete(llm_cfg, SYSTEM, prompt)
    sents = [Sentence(e.text, e.page or 0, e.section, i) for i, t in enumerate(rep.recurring_limitations) for e in t.evidence]
    rep.llm_claims = verify_claims(rep.llm_synthesis, sents, " ".join(s.text for s in sents), "AI gap synthesis")
    return rep
