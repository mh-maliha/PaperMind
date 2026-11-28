"""Research Gap & Limitation Analyzer (module 04).

Strictly separates two kinds of output:

* **Author-stated** (`Status.AUTHOR_STATED`) – verbatim sentences in which the
  authors admit a limitation or name future work, with page numbers.
* **AI hypotheses** (`Status.HEURISTIC`) – checks a critical reviewer might
  raise (single dataset, no variance reporting, small sample, ...) and
  research opportunities derived from limitations. Each carries the passage
  that triggered it as supporting evidence and is never presented as the
  authors' own claim.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.schemas import Evidence, ProcessedDocument, Sentence, Status
from core.text_cleaner import truncate

# (pattern, weight)
CUES: list[tuple[str, float]] = [
    (r"\b(a|one|main|key|major|important|notable|primary|another|further|second) (limitation|drawback|weakness|shortcoming|caveat)s?\b", 3.0),
    (r"\blimitations? (of|in|to) (our|this|the present|the current)\b", 3.0),
    (r"\b(our|this) (study|work|approach|method|analysis|paper|model) (has|have) (several |some |a few |two |three )?(limitations|drawbacks)\b", 3.0),
    (r"\b(is|are) limited (to|by|in)\b|\blimited (number|sample|amount|size|data|scope|set)\b", 2.0),
    (r"\b(beyond|outside) the scope\b", 2.0),
    (r"\b(may|might|does|do|did|could) not (generali[sz]e|transfer|scale|hold|apply|capture|account for|reflect|extend)\b", 2.4),
    (r"\b(we|this study|our study|our work|this work) (did|do|does|could|can) not\b", 1.8),
    (r"\b(we|our (method|model|approach)) (assume|assumes|rely on|relies on)\b", 1.6),
    (r"\b(remains? (unclear|open|unknown|an open question|to be (seen|explored|investigated)))\b", 1.8),
    (r"\b(small|modest|limited) (sample|dataset|cohort|number of (participants|subjects|samples))\b", 2.4),
    (r"\b(outdated|imbalanced|noisy|biased|synthetic) (data|dataset|labels|benchmark)\b|\b(dataset|data) is (highly )?(imbalanced|outdated|noisy)\b", 2.2),
    (r"\b(only|solely|exclusively) (on|in|for|with|evaluated|tested|considered|used)\b", 1.3),
    (r"\b(fails?|struggles?|unable) to\b", 1.4),
    (r"\b(computationally (expensive|costly|intensive)|high (computational|memory) cost|expensive to train|substantial (gpu )?memory)\b", 2.0),
    (r"\b(dependen(ce|t) on|depends on) (a single|one|the) (dataset|benchmark)\b", 2.4),
    (r"\b(should be interpreted with caution|cannot (be )?rule(d)? out|causal(ity)? cannot)\b", 2.4),
    (r"\b(not (been )?(evaluated|tested|validated|explored|investigated|considered|addressed))\b", 1.7),
    (r"\b(threats? to validity|may contain noise|may not capture)\b", 2.4),
]
_CUES = [(re.compile(p, re.I), w) for p, w in CUES]

FUTURE_RE = re.compile(r"\b(future (work|research|studies|directions?)|in the future|we (plan|intend|hope) to|"
                       r"will (explore|study|investigate|extend|evaluate|address)|should (explore|investigate|study|address)|"
                       r"(remains|is) an open (question|problem)|promising direction|worth (exploring|investigating))\b", re.I)

_OTHERS = re.compile(r"\b(existing|prior|previous|earlier|conventional|traditional|current|state-of-the-art) "
                     r"(methods?|approaches|works?|models?|systems?|techniques|studies)\b|\bthey\b|\bet al\.", re.I)
_SELF = re.compile(r"\b(we|our|this (study|work|paper|approach|method|model|analysis|evaluation))\b", re.I)

CATEGORIES: dict[str, str] = {
    "Dataset": r"\b(data(set)?s?|sample|participants|subjects|cohort|corpus|annotat\w*|label\w*|imbalanc\w*|noise|noisy|outdated|records|classes)\b",
    "Generalisability": r"\b(generali[sz]\w*|transfer\w*|domain\w*|other (languages|settings|populations|tasks|datasets|networks|environments)|"
                        r"real[- ]world|external validity|english|closed-source|industrial|encrypted)\b",
    "Methodology": r"\b(assum\w*|approximat\w*|simplif\w*|heuristic\w*|design|causal\w*|correlat\w*|confound\w*|features?)\b",
    "Evaluation": r"\b(evaluat\w*|metric\w*|benchmark\w*|baseline\w*|human evaluation|significance|ablation|rouge|test set|latency)\b",
    "Compute & scalability": r"\b(comput\w*|scal\w*|memory|gpu|efficien\w*|cost\w*|expensive|runtime|real-time|throughput)\b",
    "Robustness & security": r"\b(adversarial\w*|robust\w*|evasion|attack\w*|drift)\b",
    "Ethics & bias": r"\b(bias\w*|fairness|ethic\w*|privacy|harm\w*|misuse|societal)\b",
    "Scope": r"\b(scope|focus\w*|limited to|only)\b",
}
_CAT_RE = {k: re.compile(v, re.I) for k, v in CATEGORIES.items()}

OPPORTUNITY_TEMPLATES = {
    "Dataset": "Build or adopt larger, more recent or more balanced datasets and re-test the approach.",
    "Generalisability": "Evaluate the approach across additional datasets, domains or settings to test generalisation.",
    "Methodology": "Relax the stated assumptions or compare against alternative methodological designs.",
    "Evaluation": "Strengthen the evaluation (more baselines, significance testing, human or real-world evaluation).",
    "Compute & scalability": "Develop more efficient variants and measure latency/throughput under realistic workloads.",
    "Robustness & security": "Study robustness under adversarial conditions, distribution shift or concept drift.",
    "Ethics & bias": "Audit for bias and fairness, and assess privacy and misuse risks.",
    "Scope": "Extend the scope of the study to the cases the authors excluded.",
}


@dataclass
class LimitationReport:
    stated: list[Evidence] = field(default_factory=list)            # author-stated limitations
    future_directions: list[Evidence] = field(default_factory=list) # author-stated future work
    dataset_limitations: list[Evidence] = field(default_factory=list)
    methodological_weaknesses: list[Evidence] = field(default_factory=list)  # AI hypotheses
    opportunities: list[Evidence] = field(default_factory=list)     # AI hypotheses w/ supporting evidence
    has_limitations_section: bool = False
    llm_critique: str | None = None
    llm_claims: list[Evidence] = field(default_factory=list)

    def to_dict(self) -> dict:
        ev = lambda xs: [x.to_dict() for x in xs]
        return {"stated": ev(self.stated), "future_directions": ev(self.future_directions),
                "dataset_limitations": ev(self.dataset_limitations),
                "methodological_weaknesses": ev(self.methodological_weaknesses),
                "opportunities": ev(self.opportunities), "has_limitations_section": self.has_limitations_section,
                "llm_critique": self.llm_critique, "llm_claims": ev(self.llm_claims)}

    @classmethod
    def from_dict(cls, d: dict) -> "LimitationReport":
        E = Evidence.from_dict
        return cls(**{k: [E(x) for x in d.get(k, [])] for k in
                      ("stated", "future_directions", "dataset_limitations", "methodological_weaknesses",
                       "opportunities", "llm_claims")},
                   has_limitations_section=d.get("has_limitations_section", False),
                   llm_critique=d.get("llm_critique"))

    def by_category(self) -> dict[str, list[Evidence]]:
        out: dict[str, list[Evidence]] = {}
        for e in self.stated:
            out.setdefault(e.category, []).append(e)
        return out


def categorize(sentence: str) -> str:
    best, hits = "Scope", 0
    for cat, rx in _CAT_RE.items():
        n = len(rx.findall(sentence))
        if n > hits:
            best, hits = cat, n
    return best


def _score(s: Sentence) -> float:
    score = sum(w for rx, w in _CUES if rx.search(s.text))
    if s.section == "limitations":
        score += 3.0 if score else 2.6          # every substantive sentence of a limitations section counts
    elif score == 0:
        return 0.0
    elif s.section in ("discussion", "conclusion", "future_work"):
        score += 1.0
    elif s.section == "related_work":
        score -= 2.5
    elif s.section in ("introduction", "front_matter", "abstract"):
        score -= 1.0
    if _OTHERS.search(s.text) and not _SELF.search(s.text):
        score -= 2.0
    if _SELF.search(s.text):
        score += 0.5
    if len(s.text.split()) > 60:
        score -= 0.8
    if s.section == "limitations" and re.match(r"^(this|our) (study|work|paper) has (several|some|a few)? ?limitations\.?$", s.text, re.I):
        return 0.0                               # pure topic sentence, no content
    return score


def detect_stated(doc: ProcessedDocument, max_items: int = 15) -> list[Evidence]:
    cands = []
    for s in doc.body_sentences():
        if s.section in ("appendix",) or len(s.text.split()) < 6:
            continue
        if FUTURE_RE.search(s.text) and not any(rx.search(s.text) for rx, _ in _CUES[:6]) and s.section != "limitations":
            continue   # pure future-work sentences go to future_directions
        sc = _score(s)
        if sc >= 1.8:
            cands.append((sc, s))
    cands.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for sc, s in cands:
        sig = re.sub(r"\W+", " ", s.text.lower())[:80]
        if sig in seen:
            continue
        seen.add(sig)
        out.append(Evidence(truncate(s.text, 450), s.page, s.section, categorize(s.text),
                            round(max(0.3, min(1.0, sc / 6.0)), 2), Status.AUTHOR_STATED))
        if len(out) >= max_items:
            break
    return sorted(out, key=lambda e: (e.page or 0))


def detect_future_directions(doc: ProcessedDocument, max_items: int = 8) -> list[Evidence]:
    out = []
    for s in doc.body_sentences():
        if s.section in ("related_work",) or not FUTURE_RE.search(s.text):
            continue
        if _OTHERS.search(s.text) and not _SELF.search(s.text):
            continue
        conf = 0.9 if s.section in ("future_work", "conclusion", "limitations", "discussion") else 0.6
        out.append(Evidence(s.text, s.page, s.section, "Future direction", conf, Status.AUTHOR_STATED))
    return out[:max_items]


def _find(doc: ProcessedDocument, rx: re.Pattern) -> Sentence | None:
    for s in doc.body_sentences():
        if rx.search(s.text):
            return s
    return None


def reviewer_hypotheses(doc: ProcessedDocument, insights, stated: list[Evidence]) -> list[Evidence]:
    """Rule-based methodological concerns. Each is an AI hypothesis, not an author claim."""
    text = doc.text
    lower = text.lower()
    out: list[Evidence] = []

    def add(msg: str, cat: str, conf: float, support: Sentence | None = None):
        out.append(Evidence(msg, support.page if support else None, support.section if support else "",
                            cat, conf, Status.HEURISTIC, support=support.text if support else ""))

    datasets = insights.used_datasets if insights else []
    empirical = bool(insights and insights.metric_values) or bool(re.search(r"\b(experiment|evaluation|participants|dataset)s?\b", lower))

    if not doc.has_section("limitations") and not stated:
        add("The paper does not explicitly discuss its limitations, so the generality of its claims may be overstated.",
            "Scope", 0.6)
    if empirical and len(datasets) == 1:
        d = datasets[0]
        out.append(Evidence(f"Evaluation appears to rely on a single dataset ({d.name}), limiting evidence of generalisation.",
                            d.evidence.page, d.evidence.section, "Generalisability", 0.55, Status.HEURISTIC,
                            support=d.evidence.text))
    variance = re.compile(r"\b(p\s?[<=]\s?0?\.\d+|statistical(ly)? significan\w*|confidence intervals?|standard deviation|"
                          r"\bstd\b|±|\+/-|t-test|wilcoxon|bootstrap|error bars?|random seeds?|multiple runs|cross-validation)", re.I)
    if empirical and not variance.search(text):
        add("No significance tests, variance across runs or confidence intervals were found; reported gains may not be robust.",
            "Evaluation", 0.5)
    if empirical and not (insights and insights.code_links) and not re.search(
            r"\b(code|implementation|data|dataset) (is|are|will be|has been) (publicly |made )?(available|released)", lower):
        add("No public code or data link was detected, which may hinder reproducibility.", "Methodology", 0.4)
    m = re.search(r"\b(?:n\s?=\s?|with |of |surveyed |recruited |included |sample of )(\d{1,3}) "
                  r"(participants|subjects|patients|respondents|users|students|developers|annotators|documents)\b", lower)
    if m and int(m.group(1)) < 60:
        add(f"Small sample detected ({m.group(1)} {m.group(2)}); statistical power and representativeness may be limited.",
            "Dataset", 0.6, _find(doc, re.compile(re.escape(m.group(0).split()[-2]) + r"\s+" + m.group(2), re.I)))
    if empirical and "ablation" not in lower and insights and len(insights.algorithms) >= 2:
        add("No ablation study was found; the contribution of individual components is unclear.", "Evaluation", 0.35)
    if re.search(r"\benglish\b", lower) and not re.search(r"\b(multilingual|cross-lingual)\b", lower):
        add("Experiments appear limited to English; transfer to other languages is untested.", "Generalisability", 0.3,
            _find(doc, re.compile(r"\benglish\b", re.I)))
    old = _find(doc, re.compile(r"\b(NSL-KDD|KDD ?Cup ?99|KDD99|DARPA (1998|1999))\b"))
    if old and not any("outdated" in e.text.lower() for e in stated):
        add("Relies on a legacy intrusion-detection benchmark (KDD-family) widely criticised as unrepresentative of modern traffic.",
            "Dataset", 0.55, old)
    if re.search(r"\bsmote\b|\boversampl", lower):
        add("Synthetic oversampling (e.g. SMOTE) can leak information if applied before the train/test split; check the order.",
            "Methodology", 0.3, _find(doc, re.compile(r"smote|oversampl", re.I)))
    if re.search(r"\b(correlat\w+|associated with)\b", lower) and re.search(r"\b(causes|causal|effect of)\b", lower) \
            and not re.search(r"\b(randomi[sz]ed|causal inference|instrumental|counterfactual)\b", lower):
        add("Causal language is used alongside correlational evidence; causal conclusions may not be supported.",
            "Methodology", 0.35)
    if empirical and re.search(r"\b(accuracy)\b", lower) and re.search(r"\b(imbalanc\w*)\b", lower) \
            and not re.search(r"\b(f1|recall|auc|mcc|balanced accuracy)\b", lower):
        add("Accuracy is reported on imbalanced data without class-sensitive metrics, which can be misleading.",
            "Evaluation", 0.5)
    return out


def derive_opportunities(stated: list[Evidence], future: list[Evidence], hypotheses: list[Evidence],
                         max_items: int = 8) -> list[Evidence]:
    """Turn limitations into candidate research opportunities, keeping the source as support."""
    out, used_cats = [], set()
    for e in future:
        out.append(Evidence(f"Pursue the authors' suggested direction: {e.text}", e.page, e.section, "Opportunity",
                            0.7, Status.HEURISTIC, support=e.text))
    for e in stated + hypotheses:
        if e.category in used_cats:
            continue
        used_cats.add(e.category)
        tmpl = OPPORTUNITY_TEMPLATES.get(e.category, OPPORTUNITY_TEMPLATES["Scope"])
        out.append(Evidence(tmpl, e.page, e.section, e.category, round(0.6 * e.confidence + 0.2, 2), Status.HEURISTIC,
                            support=e.support or e.text))
    return out[:max_items]


def analyze_limitations(doc: ProcessedDocument, insights=None) -> LimitationReport:
    stated = detect_stated(doc)
    future = detect_future_directions(doc)
    hyps = reviewer_hypotheses(doc, insights, stated)
    rep = LimitationReport(
        stated=stated,
        future_directions=future,
        dataset_limitations=[e for e in stated + hyps if e.category == "Dataset"],
        methodological_weaknesses=[e for e in hyps if e.category != "Dataset"],
        opportunities=derive_opportunities(stated, future, hyps),
        has_limitations_section=doc.has_section("limitations"),
    )
    return rep


def add_llm_critique(rep: LimitationReport, doc: ProcessedDocument, title: str, llm_cfg,
                     paper_id: int | None = None) -> LimitationReport:
    from .llm_client import SYSTEM, clip, complete
    from .verification import verify_claims

    stated_block = "\n".join(f"- (p. {e.page}) {e.text}" for e in rep.stated[:10]) or "(none detected)"
    prompt = (f"Paper title: {title}\n\nAuthor-stated limitations detected so far:\n{stated_block}\n\n"
              f"Paper text:\n{clip(doc.text)}\n\n"
              "As a rigorous peer reviewer, write Markdown with two sections: **Stated by the authors** "
              "(paraphrase each, cite the page) and **Additional concerns (reviewer hypotheses)** covering data, "
              "methodology, evaluation and generalisability. One line per point explaining why it matters. "
              "Do not invent facts about the paper.")
    rep.llm_critique = complete(llm_cfg, SYSTEM, prompt)
    rep.llm_claims = verify_claims(rep.llm_critique, doc.body_sentences(), doc.text, "AI critique",
                                   paper_id=paper_id, paper_title=title)
    return rep
