"""Research Insight Extractor (module 03).

Identifies research questions, proposed solutions, algorithms/models,
evaluation metrics (with values), datasets, key findings and technical
contributions. Every item is an `Evidence` (or an `Entity` wrapping one)
with page number and supporting sentence.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from core.schemas import Evidence, ProcessedDocument, Sentence, Status
from core.text_cleaner import STOPWORDS, dedupe_keep_order

# ----------------------------------------------------------------------------
# Gazetteers
# ----------------------------------------------------------------------------
ALGORITHMS: dict[str, str] = {
    # canonical name: regex
    "CNN": r"\bCNNs?\b|convolutional neural networks?",
    "RNN": r"\bRNNs?\b|recurrent neural networks?",
    "LSTM": r"\b(Bi-?)?LSTMs?\b|long short-term memory",
    "GRU": r"\bGRUs?\b",
    "Transformer": r"\btransformers?\b(?! (oil|station))",
    "BERT": r"\b(Ro)?BERT(a)?\b|\bDistilBERT\b",
    "GPT": r"(?-i:\bGPT-?\d?\w*\b)",
    "BART": r"\bBART\b",
    "T5": r"\bT5\b",
    "PEGASUS": r"\bPEGASUS\b",
    "LLM": r"\bLLMs?\b|large language models?",
    "ResNet": r"\bResNet-?\d*\b",
    "VGG": r"\bVGG-?\d*\b",
    "U-Net": r"\bU-?Net\b",
    "Vision Transformer": r"\bViT\b|vision transformers?",
    "YOLO": r"\bYOLO\w*\b",
    "R-CNN": r"\b(Faster|Mask)?\s?R-CNN\b",
    "GAN": r"\bGANs?\b|generative adversarial networks?",
    "VAE": r"\bVAEs?\b|variational autoencoders?",
    "Autoencoder": r"\bautoencoders?\b|\bauto-encoders?\b",
    "Diffusion model": r"\bdiffusion models?\b",
    "GNN": r"\bGNNs?\b|\bGCNs?\b|graph (neural|convolutional) networks?",
    "MLP": r"\bMLPs?\b|multi-?layer perceptrons?",
    "DNN": r"\bDNNs?\b|deep neural networks?",
    "Random Forest": r"\brandom forests?\b|(?-i:\bRF\b)",
    "XGBoost": r"\bXGBoost\b",
    "LightGBM": r"\bLightGBM\b",
    "Gradient Boosting": r"\bgradient boost(ing|ed)\b|\bGBDT\b|\bGBM\b",
    "AdaBoost": r"\bAdaBoost\b",
    "Decision Tree": r"\bdecision trees?\b|\bC4\.5\b|(?-i:\bCART\b)",
    "SVM": r"\bSVMs?\b|support vector machines?",
    "KNN": r"\bk-?NN\b|k-nearest neighbou?rs?",
    "Naive Bayes": r"\bna[iï]ve bayes\b",
    "Logistic Regression": r"\blogistic regression\b",
    "Linear Regression": r"\blinear regression\b",
    "K-Means": r"\bk-?means\b",
    "PCA": r"\bPCA\b|principal component analysis",
    "LDA (topic model)": r"\blatent dirichlet allocation\b",
    "TF-IDF": r"\bTF-?IDF\b",
    "Word2Vec": r"\bword2vec\b",
    "Reinforcement Learning": r"\breinforcement learning\b|\bDQN\b|\bPPO\b|\bQ-learning\b",
    "Federated Learning": r"\bfederated learning\b",
    "Transfer Learning": r"\btransfer learning\b|\bfine-?tun(e|ed|ing)\b",
    "Ensemble": r"\bensembles?\b|\bsoft voting\b|\bstacking\b",
    "Attention mechanism": r"\battention mechanisms?\b|\bself-attention\b|hierarchical attention",
    "SMOTE": r"\bSMOTE\b",
    "Adam optimizer": r"(?-i:\bAdam\b)(?: optimi[sz]er)?",
    "Genetic Algorithm": r"\bgenetic algorithms?\b",
    "ARIMA": r"\bARIMA\b",
    "CRF": r"\bCRFs?\b|conditional random fields?",
    "HMM": r"\bHMMs?\b|hidden markov models?",
    "Bayesian model": r"\bbayesian (network|model|optimi[sz]ation|inference)s?\b",
}
_ALG_RE = {k: re.compile(v, re.I) for k, v in ALGORITHMS.items()}

KNOWN_DATASETS = [
    # security / networking
    "NSL-KDD", "KDD Cup 99", "KDD99", "UNSW-NB15", "CICIDS2017", "CIC-IDS2017", "CSE-CIC-IDS2018", "CIC-IDS2018",
    "Bot-IoT", "ToN-IoT", "TON_IoT", "CTU-13", "DARPA 1999", "ISCX", "CAIDA", "Kitsune", "EMBER", "Drebin",
    "MAWI", "CIC-DDoS2019",
    # vision
    "ImageNet", "CIFAR-10", "CIFAR-100", "MNIST", "Fashion-MNIST", "MS COCO", "COCO", "Pascal VOC", "Cityscapes",
    "ADE20K", "KITTI", "nuScenes", "CelebA", "FFHQ", "LSUN", "SVHN",
    # language
    "SQuAD", "GLUE", "SuperGLUE", "MNLI", "SST-2", "CoNLL-2003", "WikiText-103", "Penn Treebank", "IMDB", "Yelp",
    "AG News", "WMT14", "WMT16", "CNN/DailyMail", "XSum", "arXiv", "PubMed", "Wikipedia", "Common Crawl", "C4",
    "The Pile", "BookCorpus", "OpenWebText", "MMLU", "GSM8K", "HumanEval", "MBPP", "HellaSwag", "TruthfulQA",
    "Natural Questions", "TriviaQA", "HotpotQA", "MS MARCO", "BEIR",
    # speech / other
    "LibriSpeech", "Common Voice", "Kinetics", "MIMIC-III", "MIMIC-IV", "UK Biobank", "UCI", "Kaggle",
    "PROMISE", "Defects4J", "GitHub", "Stack Overflow",
]

METRICS: dict[str, str] = {
    "Accuracy": r"\baccurac(y|ies)\b",
    "Precision": r"\bprecision\b",
    "Recall": r"\brecall\b",
    "F1-score": r"\bF1(-score)?\b|\bF-?score\b|\bF-measure\b",
    "AUC": r"\bAUC\b|\bAUROC\b|\bROC-AUC\b",
    "False positive rate": r"\bfalse (positive|alarm) rates?\b|\bFPR\b",
    "Detection rate": r"\bdetection rates?\b",
    "ROUGE": r"\bROUGE(-[12L])?\b",
    "BLEU": r"\bBLEU\b",
    "METEOR": r"\bMETEOR\b",
    "BERTScore": r"\bBERTScore\b",
    "Perplexity": r"\bperplexity\b",
    "mAP": r"(?-i:\bmAP\b)",
    "IoU": r"\bm?IoU\b",
    "RMSE": r"\bRMSE\b",
    "MAE": r"\bMAE\b",
    "MSE": r"\bMSE\b",
    "R²": r"\bR2\b|\bR-squared\b|\bR²",
    "Top-1 accuracy": r"\btop-1\b",
    "Exact match": r"\bexact match\b",
    "WER": r"\bWER\b|word error rate",
    "FID": r"\bFID\b",
    "PSNR": r"\bPSNR\b",
    "SSIM": r"\bSSIM\b",
    "Latency": r"\blatency\b|\binference time\b",
    "Throughput": r"\bthroughput\b",
    "Human evaluation": r"\bhuman evaluation\b",
    "Specificity": r"\bspecificity\b",
    "Sensitivity": r"\bsensitivity\b",
    "NDCG": r"\bNDCG\b",
    "MRR": r"\bMRR\b",
    "pass@k": r"\bpass@\d+\b",
}
_MET_RE = {k: re.compile(v, re.I) for k, v in METRICS.items()}
_VALUE = r"(\d{1,3}(?:\.\d+)?\s?%|0?\.\d{2,4}|\d{1,3}\.\d{1,3})"

CUES = {
    "research_questions": re.compile(
        r"\b(research questions?|RQ\d|we (ask|investigate whether|examine whether|study whether)|"
        r"(aim|goal|objective|purpose) (of this (paper|study|work) )?(is|was) to|"
        r"this (study|paper|work) (investigates|examines|explores|asks)|whether|can (we|a|an)\b.*\?)", re.I),
    "proposed_solutions": re.compile(
        r"\b(we (propose|present|introduce|develop|design|devise|formulate)|this (paper|work) (proposes|presents|introduces)|"
        r"our (proposed )?(method|model|approach|framework|system|architecture)|the proposed (method|model|approach|framework|system))\b", re.I),
    "contributions": re.compile(
        r"\b((main |key |primary )?contributions?|we (release|provide|make (publicly )?available|open-source|present|propose|"
        r"introduce|design)|to the best of our knowledge|first (to|work|study))\b", re.I),
    "findings": re.compile(
        r"\b(outperform\w*|improv\w*|achiev\w*|reduc\w*|increas\w*|surpass\w*|state[- ]of[- ]the[- ]art|"
        r"significant\w*|reveal\w*|(we )?(find|found|observe) that|results (show|indicate|suggest|demonstrate)|"
        r"most important|strongest predictor|preferred)\b", re.I),
}


@dataclass
class Entity:
    name: str
    kind: str                 # algorithm | dataset | metric
    mentions: int
    evidence: Evidence
    values: list[str] = field(default_factory=list)   # for metrics
    role: str = "used"        # used | mentioned (e.g. only in related/future work)

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "mentions": self.mentions,
                "evidence": self.evidence.to_dict(), "values": self.values, "role": self.role}

    @classmethod
    def from_dict(cls, d: dict) -> "Entity":
        return cls(d["name"], d["kind"], d["mentions"], Evidence.from_dict(d["evidence"]), d.get("values", []),
                   d.get("role", "used"))


@dataclass
class Insights:
    research_questions: list[Evidence] = field(default_factory=list)
    proposed_solutions: list[Evidence] = field(default_factory=list)
    algorithms: list[Entity] = field(default_factory=list)
    metrics: list[Entity] = field(default_factory=list)
    datasets: list[Entity] = field(default_factory=list)
    findings: list[Evidence] = field(default_factory=list)
    contributions: list[Evidence] = field(default_factory=list)
    metric_values: list[dict] = field(default_factory=list)   # {metric, value, page, sentence}
    code_links: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        ev = lambda xs: [x.to_dict() for x in xs]
        return {
            "research_questions": ev(self.research_questions), "proposed_solutions": ev(self.proposed_solutions),
            "algorithms": ev(self.algorithms), "metrics": ev(self.metrics), "datasets": ev(self.datasets),
            "findings": ev(self.findings), "contributions": ev(self.contributions),
            "metric_values": self.metric_values, "code_links": self.code_links,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Insights":
        E, N = Evidence.from_dict, Entity.from_dict
        return cls(
            research_questions=[E(x) for x in d.get("research_questions", [])],
            proposed_solutions=[E(x) for x in d.get("proposed_solutions", [])],
            algorithms=[N(x) for x in d.get("algorithms", [])],
            metrics=[N(x) for x in d.get("metrics", [])],
            datasets=[N(x) for x in d.get("datasets", [])],
            findings=[E(x) for x in d.get("findings", [])],
            contributions=[E(x) for x in d.get("contributions", [])],
            metric_values=d.get("metric_values", []),
            code_links=d.get("code_links", []),
        )

    @property
    def dataset_names(self) -> list[str]:
        """Datasets actually used in the study (excludes future-work / related-work mentions)."""
        return [d.name for d in self.datasets if d.role == "used"]

    @property
    def used_datasets(self) -> list[Entity]:
        return [d for d in self.datasets if d.role == "used"]

    @property
    def algorithm_names(self) -> list[str]:
        return [a.name for a in self.algorithms]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _rank(sentences: list[Sentence], cue: re.Pattern, k: int, category: str,
          section_bonus: dict[str, float] | None = None, prefer_numbers: bool = False) -> list[Evidence]:
    scored = []
    n = max(len(sentences), 1)
    for s in sentences:
        hits = len(cue.findall(s.text))
        if not hits or len(s.text) > 500 or len(s.text.split()) < 6:
            continue
        sc = hits + (section_bonus or {}).get(s.section, 0)
        if prefer_numbers and re.search(r"\d+(\.\d+)?\s?%|\b\d+\.\d+\b", s.text):
            sc += 1.0
        sc -= 0.3 * s.index / n
        scored.append((sc, s))
    scored.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for sc, s in scored:
        if s.text in seen:
            continue
        seen.add(s.text)
        out.append(Evidence(s.text, s.page, s.section, category, round(min(1.0, 0.35 + sc / 5), 2), Status.EXTRACTED))
        if len(out) >= k:
            break
    return sorted(out, key=lambda e: (e.page or 0))


def _entity_scan(sentences: list[Sentence], patterns: dict[str, re.Pattern], kind: str) -> list[Entity]:
    hits: dict[str, list[Sentence]] = defaultdict(list)
    for s in sentences:
        for name, rx in patterns.items():
            if rx.search(s.text):
                hits[name].append(s)
    ents = []
    for name, ss in hits.items():
        # choose the most "defining" mention: prefer methods/experiments sections
        pref = sorted(ss, key=lambda s: (s.section not in ("methods", "experiments", "results"), s.index))
        used = [x for x in ss if _is_usage(x)]
        best = (sorted(used, key=lambda s: (s.section not in ("methods", "experiments", "results"), s.index)) or pref)[0]
        ents.append(Entity(name, kind, len(ss), Evidence(best.text, best.page, best.section, f"{kind.title()}: {name}",
                                                         round(min(1.0, 0.5 + 0.1 * len(ss)), 2), Status.EXTRACTED),
                           role="used" if used else "mentioned"))
    return sorted(ents, key=lambda e: (e.role != "used", -e.mentions))


_FUTURE = re.compile(r"\b(future (work|research|studies)|will (evaluate|explore|study|investigate|extend|test)|"
                     r"plan to|we intend|remains? to be|could be (applied|extended)|not (yet )?(evaluated|tested))\b", re.I)


def _is_usage(s: Sentence) -> bool:
    """True if a mention describes the study itself, not related or future work."""
    if s.section in ("related_work", "future_work", "references"):
        return False
    return not _FUTURE.search(s.text)


def extract_datasets(sentences: list[Sentence]) -> list[Entity]:
    pats = {d: re.compile(rf"(?<![A-Za-z0-9]){re.escape(d)}(?![A-Za-z0-9])", re.I if len(d) > 5 else 0)
            for d in KNOWN_DATASETS}
    ents = _entity_scan(sentences, pats, "dataset")
    # generic "<Name> dataset/corpus/benchmark"
    generic = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*(?:\s[A-Z0-9][A-Za-z0-9\-]*)?)\s+"
                         r"(dataset|corpus|benchmark|data ?set)\b")
    seen = {e.name.lower() for e in ents}
    extra: dict[str, list[Sentence]] = defaultdict(list)
    for s in sentences:
        for m in generic.finditer(s.text):
            name = m.group(1).strip()
            first = name.split()[0].lower()
            if first in STOPWORDS | {"this", "our", "each", "the", "a", "an", "we", "large", "new", "public", "single",
                                     "benchmark", "training", "test", "same", "both", "these", "real", "synthetic"}:
                continue
            if name.lower() in seen or any(name.lower() in x or x in name.lower() for x in seen):
                continue
            extra[name].append(s)
    for name, ss in extra.items():
        used = [x for x in ss if _is_usage(x)]
        b = (used or ss)[0]
        ents.append(Entity(name, "dataset", len(ss), Evidence(b.text, b.page, b.section, f"Dataset: {name}", 0.5,
                                                              Status.EXTRACTED), role="used" if used else "mentioned"))
    # Merge aliases (e.g. CIC-IDS2017 vs CICIDS2017; COCO vs MS COCO)
    merged: dict[str, Entity] = {}
    for e in ents:
        key = re.sub(r"[^a-z0-9]", "", e.name.lower()).replace("ms", "", 1) if e.name.lower().startswith("ms ") else re.sub(r"[^a-z0-9]", "", e.name.lower())
        if key in merged:
            merged[key].mentions += e.mentions
        else:
            merged[key] = e
    return sorted(merged.values(), key=lambda e: (e.role != "used", -e.mentions))[:12]


def extract_metric_values(sentences: list[Sentence]) -> list[dict]:
    rows = []
    for s in sentences:
        for name, rx in _MET_RE.items():
            for m in rx.finditer(s.text):
                # value within ~40 chars after (e.g. "accuracy of 98.7%") or before ("98.7% accuracy")
                after = s.text[m.end(): m.end() + 45]
                before = s.text[max(0, m.start() - 30): m.start()]
                ft = re.search(rf"^[^.;]{{0,25}}?\bfrom {_VALUE} to {_VALUE}", after)
                if ft:
                    rows.append({"metric": name, "value": f"{ft.group(1)} → {ft.group(2)}".replace(" %", "%"),
                                 "page": s.page, "section": s.section, "sentence": s.text})
                    continue
                v = re.search(rf"^\W*(?:of|is|was|=|:|reaches|reached|score of|at)?\s*(?:about|approximately|~)?\s*{_VALUE}", after)
                if not v:
                    v = re.search(rf"{_VALUE}\s*(?:\w+\s){{0,2}}$", before)
                if v:
                    rows.append({"metric": name, "value": v.group(1).replace(" ", ""), "page": s.page,
                                 "section": s.section, "sentence": s.text})
    # de-duplicate
    seen, out = set(), []
    for r in rows:
        key = (r["metric"], r["value"], r["page"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------

def extract_insights(doc: ProcessedDocument) -> Insights:
    body = doc.body_sentences()
    intro = [s for s in body if s.section in ("abstract", "introduction", "front_matter")] or body[:60]
    results_secs = ("results", "experiments", "discussion", "conclusion", "abstract")
    results = [s for s in body if s.section in results_secs] or body

    ins = Insights()
    ins.research_questions = _rank(intro, CUES["research_questions"], 4, "Research question",
                                   {"introduction": 0.5, "abstract": 0.3})
    ins.proposed_solutions = _rank([s for s in body if s.section in ("abstract", "introduction", "methods")] or body,
                                   CUES["proposed_solutions"], 4, "Proposed solution",
                                   {"abstract": 0.5, "introduction": 0.4, "methods": 0.3})
    ins.contributions = _rank(intro, CUES["contributions"], 5, "Contribution", {"introduction": 0.6})
    ins.findings = _rank(results, CUES["findings"], 6, "Key finding",
                         {"results": 0.6, "experiments": 0.4, "abstract": 0.3, "conclusion": 0.2}, prefer_numbers=True)

    non_related = [s for s in body if s.section != "related_work"]
    ins.algorithms = _entity_scan(non_related, _ALG_RE, "algorithm")[:15]
    ins.datasets = extract_datasets(non_related)
    ins.metric_values = extract_metric_values([s for s in non_related if s.section in results_secs + ("methods",)] or non_related)
    not_eval = re.compile(r"\b(did not|do not|does not|not (been )?(evaluat|measur|report|test))", re.I)
    mets = _entity_scan([s for s in non_related if s.section not in ("limitations", "future_work")
                         and not not_eval.search(s.text)], _MET_RE, "metric")
    for m in mets:
        m.values = dedupe_keep_order([r["value"] for r in ins.metric_values if r["metric"] == m.name])[:6]
    ins.metrics = mets[:12]
    ins.code_links = dedupe_keep_order(
        u.rstrip(".") for u in re.findall(r"https?://(?:www\.)?(?:github\.com|gitlab\.com|huggingface\.co|"
                                          r"bitbucket\.org|zenodo\.org)/[^\s)\]}>,;]+", doc.text))[:5]
    return ins
