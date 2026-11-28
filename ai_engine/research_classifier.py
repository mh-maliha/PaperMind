"""Automatic Research Categorization (module 07).

* Multi-label classification into built-in and user-defined categories,
  combining a weighted keyword lexicon with embedding similarity to the
  category description (works for custom categories with no training data).
* Topic recommendations per paper (keyphrases not yet covered by a category).
* Library-level topic discovery: TF-IDF → LSA → K-Means with k chosen by
  silhouette, labelled with distinctive terms; suggests new custom categories.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from core.text_cleaner import STOPWORDS

BUILTIN_CATEGORIES: list[dict] = [
    {"name": "Cybersecurity",
     "description": "Security of computer systems and networks: intrusion detection, malware, attacks, threats, "
                    "vulnerabilities, cryptography, privacy, authentication, anomaly detection in traffic.",
     "keywords": ["intrusion detection", "ids", "malware", "attack", "attacks", "threat", "vulnerability", "security",
                  "cyber", "phishing", "ddos", "botnet", "encryption", "cryptograph", "authentication", "adversarial",
                  "anomaly detection", "nsl-kdd", "unsw-nb15", "cicids", "zero-day", "ransomware", "firewall", "privacy"]},
    {"name": "Artificial Intelligence",
     "description": "Artificial intelligence broadly: reasoning, planning, knowledge representation, natural language "
                    "processing, large language models, computer vision, agents and generative AI.",
     "keywords": ["artificial intelligence", "natural language processing", "nlp", "language model", "llm", "transformer",
                  "summarization", "computer vision", "agent", "reasoning", "knowledge graph", "generative", "chatbot",
                  "question answering", "planning", "bert", "gpt", "translation"]},
    {"name": "Machine Learning",
     "description": "Machine learning methods: supervised and unsupervised learning, deep learning, neural networks, "
                    "training, classification, regression, model evaluation, feature learning.",
     "keywords": ["machine learning", "deep learning", "neural network", "classifier", "classification", "regression",
                  "training", "random forest", "svm", "xgboost", "cnn", "lstm", "gradient", "supervised", "unsupervised",
                  "reinforcement learning", "feature", "overfitting", "cross-validation", "ensemble", "embedding"]},
    {"name": "Networking",
     "description": "Computer networks and communication: network traffic, protocols, routing, wireless, 5G, IoT, "
                    "software-defined networking, latency, throughput and network performance.",
     "keywords": ["network traffic", "protocol", "routing", "packet", "tcp", "wireless", "5g", "iot", "sdn",
                  "bandwidth", "latency", "throughput", "network flows", "flows", "topology", "edge computing", "qos"]},
    {"name": "Software Engineering",
     "description": "Software development and maintenance: testing, defects and bugs, code quality, repositories, "
                    "requirements, refactoring, developer productivity and empirical software engineering.",
     "keywords": ["software", "defect", "bug", "testing", "code", "repository", "github", "developer", "commit",
                  "refactoring", "requirements", "maintenance", "technical debt", "code review", "continuous integration",
                  "static analysis", "open-source projects"]},
    {"name": "Data Science",
     "description": "Data science and analytics: data collection, data mining, statistics, visualization, "
                    "exploratory analysis, big data processing and predictive analytics.",
     "keywords": ["data mining", "statistics", "statistical", "visualization", "analytics", "big data", "dataset",
                  "exploratory", "correlation", "clustering", "pandas", "data analysis", "survey", "predictive",
                  "feature importance", "mining software repositories"]},
]


@dataclass
class CategoryScore:
    name: str
    score: float           # 0..1
    keyword_hits: list[str] = field(default_factory=list)


def _paper_text(title: str, abstract: str, keywords: list[str], body: str = "") -> str:
    kw = "; ".join(keywords)
    return f"{title}. {title}. {kw}. {kw}. {abstract} {body[:6000]}"


def _keyword_score(text_lower: str, keywords: list[str]) -> tuple[float, list[str]]:
    hits, total = [], 0.0
    for kw in keywords:
        k = kw.lower().strip()
        if not k:
            continue
        n = len(re.findall(rf"(?<![a-z0-9]){re.escape(k)}", text_lower))
        if n:
            hits.append(kw)
            total += (1.5 if " " in k else 1.0) * np.log1p(n)
    return total, hits


def classify(title: str, abstract: str, keywords: list[str], body: str, categories: list[dict],
             engine=None, threshold: float = 0.45, max_labels: int = 3) -> list[CategoryScore]:
    """Score each category; return those above threshold (relative to best), best first.

    `categories`: dicts with name, description, keywords.
    `engine`: optional EmbeddingEngine for semantic similarity.
    """
    if not categories:
        return []
    text = _paper_text(title, abstract, keywords, body)
    low = text.lower()
    kw_scores, hits = [], []
    for c in categories:
        s, h = _keyword_score(low, c.get("keywords", []) + [c["name"]])
        kw_scores.append(s)
        hits.append(h)
    kw_arr = np.array(kw_scores)
    kw_norm = kw_arr / (kw_arr.max() or 1)

    # semantic similarity between the paper (title+abstract) and each category description
    head = f"{title}. {abstract}"
    cat_texts = [f"{c['name']}: {c.get('description', '')} {' '.join(c.get('keywords', []))}" for c in categories]
    if engine is not None:
        sim = engine.similarity([head], cat_texts)[0]
    else:
        vec = TfidfVectorizer(stop_words=list(STOPWORDS), ngram_range=(1, 2), sublinear_tf=True)
        X = vec.fit_transform([head] + cat_texts)
        sim = cosine_similarity(X[0], X[1:]).ravel()
    sim_norm = sim / (sim.max() or 1)

    combined = 0.65 * kw_norm + 0.35 * sim_norm
    if combined.max() <= 0:
        return []
    rel = combined / combined.max()
    order = np.argsort(-combined)
    out = []
    for i in order:
        if rel[i] < threshold or kw_arr[i] == 0 and sim[i] < 0.05:
            continue
        out.append(CategoryScore(categories[i]["name"], round(float(rel[i]), 3), hits[i][:8]))
        if len(out) >= max_labels:
            break
    return out


def recommend_topics(keywords: list[str], categories: list[dict], top_k: int = 6) -> list[str]:
    """Keyphrases that aren't already captured by an existing category's lexicon."""
    covered = {k.lower() for c in categories for k in c.get("keywords", [])} | {c["name"].lower() for c in categories}
    out = []
    for kw in keywords:
        k = kw.lower()
        if k in covered or any(k == c or (len(c) > 4 and c in k and len(k) - len(c) < 4) for c in covered):
            continue
        if len(k) < 4 or k.isdigit():
            continue
        out.append(kw)
        if len(out) >= top_k:
            break
    return out


# ----------------------------------------------------------------------------
# Library-level topic discovery
# ----------------------------------------------------------------------------
EXTRA_STOP = {"model", "models", "data", "results", "learning", "paper", "method", "approach", "performance", "task",
              "tasks", "set", "based", "large", "high", "low", "number", "time", "problem", "work", "analysis", "able",
              "improve", "improves", "improved", "existing", "study", "evaluation", "proposed", "propose", "using"}


@dataclass
class TopicMap:
    labels: dict[int, int]
    topic_names: dict[int, str]
    topic_terms: dict[int, list[str]]
    coords: dict[int, tuple[float, float]]
    related: dict[int, list[tuple[int, float]]]
    k: int = 1
    silhouette: float | None = None


def _label(terms: list[str], n: int = 3) -> str:
    chosen: list[str] = []
    for t in terms:
        if any(t in c or c in t for c in chosen):
            continue
        chosen.append(t)
        if len(chosen) >= n:
            break
    return " · ".join(chosen).title() or "General"


def discover_topics(papers: list[dict], k: int | None = None, max_k: int = 8, seed: int = 42) -> TopicMap:
    """papers: dicts with id, title, abstract, keywords, body (optional)."""
    if not papers:
        return TopicMap({}, {}, {}, {}, {}, 0)
    docs = [_paper_text(p["title"], p.get("abstract", ""), p.get("keywords", []), p.get("body", "")) for p in papers]
    n = len(papers)
    vec = TfidfVectorizer(stop_words=list(STOPWORDS | EXTRA_STOP), ngram_range=(1, 2), sublinear_tf=True,
                          max_df=0.9 if n > 4 else 1.0, token_pattern=r"(?u)\b[A-Za-z][A-Za-z\-]{2,}\b")
    X = vec.fit_transform(docs)
    terms = np.array(vec.get_feature_names_out())
    sim = cosine_similarity(X)
    if n > 2 and X.shape[1] > 2:
        Z = normalize(TruncatedSVD(n_components=max(2, min(100, n - 1, X.shape[1] - 1)), random_state=seed).fit_transform(X))
    else:
        Z = normalize(X.toarray())

    sil, assign, k_final = None, np.zeros(n, dtype=int), 1
    if n >= 3:
        best = None
        for kk in ([k] if k else range(2, min(max_k, n - 1) + 1)):
            km = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(Z)
            if len(set(km.labels_)) < 2:
                continue
            s = silhouette_score(Z, km.labels_, metric="cosine")
            if best is None or s - 0.01 * kk > best[0]:
                best = (s - 0.01 * kk, kk, km.labels_, s)
        if best:
            _, k_final, assign, sil = best

    Xd = X.toarray()
    gmean = Xd.mean(axis=0)
    names, tterms = {}, {}
    for c in range(k_final):
        cen = Xd[assign == c].mean(axis=0)
        distinct = cen - (0.5 * gmean if k_final > 1 else 0)
        top = [terms[i] for i in np.argsort(-distinct)[:12] if cen[i] > 0]
        tterms[c] = top
        names[c] = _label(top)

    if n >= 3 and Z.shape[1] >= 2:
        xy = TruncatedSVD(n_components=2, random_state=seed).fit_transform(Z)
    elif n == 2:
        xy = np.array([[0.0, 0.0], [1 - sim[0, 1], 0.0]])
    else:
        xy = np.zeros((n, 2))
    ids = [p["id"] for p in papers]
    related = {pid: sorted([(ids[j], float(sim[i, j])) for j in range(n) if j != i], key=lambda x: -x[1])[:5]
               for i, pid in enumerate(ids)}
    return TopicMap({pid: int(assign[i]) for i, pid in enumerate(ids)}, names, tterms,
                    {pid: (float(xy[i, 0]), float(xy[i, 1])) for i, pid in enumerate(ids)}, related, k_final,
                    float(sil) if sil is not None else None)
