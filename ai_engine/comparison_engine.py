"""Paper Comparison (module 05) and Research Matrix Generator (feature B).

Works on stored analyses, so comparisons are instant and every cell links
back to the page it came from.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.schemas import Evidence
from core.text_cleaner import truncate

from .insight_extractor import Insights
from .limitation_analyzer import LimitationReport
from .summarizer import SummaryResult


@dataclass
class PaperBundle:
    """Everything PaperMind knows about one paper."""
    id: int
    title: str
    authors: list[str]
    year: int | None
    categories: list[str]
    summary: SummaryResult
    insights: Insights
    limitations: LimitationReport
    abstract: str = ""

    @property
    def short_title(self) -> str:
        return self.title if len(self.title) <= 48 else self.title[:46] + "…"


@dataclass
class Cell:
    text: str
    evidence: list[Evidence] = field(default_factory=list)

    @property
    def pages(self) -> str:
        ps = sorted({e.page for e in self.evidence if e.page})
        return ", ".join(f"p.{p}" for p in ps)


DIMENSIONS = ["Research objectives", "Methodology", "Datasets", "Algorithms", "Performance metrics",
              "Limitations", "Contributions"]


def _tag(evs: list[Evidence], b: PaperBundle) -> list[Evidence]:
    for e in evs:
        e.paper_id, e.paper_title = b.id, b.title
    return evs


_LEAD = re.compile(r"^(first|second|third|finally|moreover|however|additionally|also|further(more)?),?\s+|"
                   r"^(a|one|another|the main|our) (major |main |key )?limitation (of (our|this) (approach|study|work) )?is (that )?",
                   re.I)


def short_limitation(e: Evidence, n: int = 95) -> str:
    t = _LEAD.sub("", e.text).strip()
    t = re.sub(r"^(its|their) ", "", t, flags=re.I)
    t = t[0].upper() + t[1:] if t else t
    return truncate(t, n)


_AUXILIARY = {"Adam optimizer", "SMOTE", "Transfer Learning", "TF-IDF", "PCA"}


def primary_methods(b: PaperBundle, n: int = 3, proposed_only: bool = False) -> list[str]:
    """Algorithms named in the paper's own proposal first, then other algorithms it uses (e.g. baselines)."""
    from .insight_extractor import _ALG_RE
    algs = [a for a in b.insights.algorithms if a.role == "used"]
    if not algs:
        return []
    proposal = " ".join(e.text for e in b.insights.proposed_solutions[:2])
    in_prop = [a.name for a in algs if a.name in _ALG_RE and _ALG_RE[a.name].search(proposal) and a.name not in _AUXILIARY]
    if proposed_only and in_prop:
        return in_prop[:n]
    rest = [a.name for a in algs if a.name not in in_prop and a.name not in _AUXILIARY]
    return (in_prop + rest)[:n]


def headline_metrics(b: PaperBundle, n: int = 3) -> list[str]:
    """Best-looking metric values from results/abstract sections (first value per metric)."""
    seen, out = set(), []
    rows = sorted(b.insights.metric_values, key=lambda r: (r["section"] not in ("results", "experiments", "abstract"), r["page"]))
    for r in rows:
        if r["metric"] in seen:
            continue
        seen.add(r["metric"])
        out.append(f"{r['metric']} {r['value']}")
        if len(out) >= n:
            break
    return out


def compare(bundles: list[PaperBundle]) -> dict[str, dict[int, Cell]]:
    """dimension -> paper id -> Cell"""
    table: dict[str, dict[int, Cell]] = {d: {} for d in DIMENSIONS}
    for b in bundles:
        ins, lim, summ = b.insights, b.limitations, b.summary
        obj = summ.structured.get("Research objectives") or ins.research_questions
        table["Research objectives"][b.id] = Cell("\n".join(truncate(e.text, 220) for e in obj[:2]), _tag(obj[:2], b))
        meth = summ.structured.get("Methodology") or ins.proposed_solutions
        table["Methodology"][b.id] = Cell("\n".join(truncate(e.text, 220) for e in meth[:2]), _tag(meth[:2], b))
        ds = ins.used_datasets
        table["Datasets"][b.id] = Cell(", ".join(d.name for d in ds) or "—", _tag([d.evidence for d in ds], b))
        algs = primary_methods(b, 5)
        table["Algorithms"][b.id] = Cell(", ".join(algs) or "—",
                                         _tag([a.evidence for a in ins.algorithms if a.name in algs], b))
        mv = headline_metrics(b, 4)
        mev = [Evidence(r["sentence"], r["page"], r["section"], r["metric"]) for r in b.insights.metric_values[:4]]
        table["Performance metrics"][b.id] = Cell("; ".join(mv) or "—", _tag(mev, b))
        lims = lim.stated[:3]
        table["Limitations"][b.id] = Cell("\n".join(f"• {short_limitation(e)}" for e in lims) or "None stated", _tag(lims, b))
        con = ins.contributions[:3] or ins.proposed_solutions[:2]
        table["Contributions"][b.id] = Cell("\n".join(truncate(e.text, 200) for e in con), _tag(con, b))
    return table


def comparison_dataframe(bundles: list[PaperBundle], table: dict[str, dict[int, Cell]] | None = None,
                         with_pages: bool = True) -> pd.DataFrame:
    table = table or compare(bundles)
    data = {}
    for b in bundles:
        col = []
        for d in DIMENSIONS:
            c = table[d].get(b.id, Cell("—"))
            col.append(f"{c.text}\n[{c.pages}]" if with_pages and c.pages else c.text)
        data[b.short_title] = col
    return pd.DataFrame(data, index=DIMENSIONS)


def research_matrix(bundles: list[PaperBundle], with_pages: bool = True) -> pd.DataFrame:
    """One row per paper: the classic literature-review matrix."""
    rows = []
    for b in bundles:
        algs = primary_methods(b, 3, proposed_only=True)
        ds = b.insights.used_datasets
        lim = b.limitations.stated[0] if b.limitations.stated else None
        finding = b.insights.findings[0] if b.insights.findings else None

        def pg(e):
            return f" (p.{e.page})" if with_pages and e and e.page else ""
        rows.append({
            "Paper": b.short_title,
            "Year": b.year or "",
            "Category": ", ".join(b.categories[:2]),
            "Methodology": " + ".join(algs) if algs else "—",
            "Dataset": ", ".join(d.name for d in ds[:3]) + (pg(ds[0].evidence) if ds else "") if ds else "—",
            "Metrics": "; ".join(headline_metrics(b, 3)) or "—",
            "Key finding": (truncate(finding.text, 140) + pg(finding)) if finding else "—",
            "Limitation": (short_limitation(lim, 90) + pg(lim)) if lim else
                          (f"[AI hypothesis] {truncate(b.limitations.methodological_weaknesses[0].text, 80)}"
                           if b.limitations.methodological_weaknesses else "—"),
        })
    return pd.DataFrame(rows)


def overlap_analysis(bundles: list[PaperBundle]) -> dict:
    """Shared vs unique datasets / algorithms / metrics across papers."""
    def sets(getter):
        return {b.id: set(getter(b)) for b in bundles}
    out = {}
    for name, getter in {
        "datasets": lambda b: b.insights.dataset_names,
        "algorithms": lambda b: primary_methods(b, 6),
        "metrics": lambda b: [m.name for m in b.insights.metrics],
    }.items():
        s = sets(getter)
        allv = set().union(*s.values()) if s else set()
        shared = {v for v in allv if sum(v in x for x in s.values()) >= 2}
        out[name] = {"shared": sorted(shared),
                     "unique": {bid: sorted(x - shared) for bid, x in s.items()},
                     "counts": {v: sum(v in x for x in s.values()) for v in sorted(allv)}}
    return out


def metric_table(bundles: list[PaperBundle]) -> pd.DataFrame:
    """Metric × paper values (first reported value). Values on different datasets are not directly comparable."""
    metrics: dict[str, dict[str, str]] = {}
    for b in bundles:
        for r in b.insights.metric_values:
            metrics.setdefault(r["metric"], {})
            metrics[r["metric"]].setdefault(b.short_title, f"{r['value']} (p.{r['page']})")
    if not metrics:
        return pd.DataFrame()
    df = pd.DataFrame(metrics).T
    return df.reindex(columns=[b.short_title for b in bundles]).fillna("—")


def similarity_matrix(bundles: list[PaperBundle], engine) -> pd.DataFrame:
    texts = [f"{b.title}. {b.abstract}" for b in bundles]
    S = engine.similarity(texts, texts) if engine else np.eye(len(bundles))
    names = [b.short_title for b in bundles]
    return pd.DataFrame(np.round(S, 2), index=names, columns=names)
