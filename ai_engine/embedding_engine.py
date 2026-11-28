"""Text embeddings.

Primary: Sentence Transformers (default `all-MiniLM-L6-v2`, runs locally on CPU).
Fallback: a stateless hashed TF (uni+bi-gram) vectoriser, so vectors stay
comparable across sessions without fitting a vocabulary. The fallback is
lexical rather than semantic, but keeps every feature working.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from core.text_cleaner import STOPWORDS

log = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None


class EmbeddingEngine:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", prefer_semantic: bool = True):
        self.model_name = model_name
        self._model = None
        self.backend = "hashing"
        if prefer_semantic and SentenceTransformer is not None:
            try:
                self._model = SentenceTransformer(model_name)
                self.backend = "sentence-transformers"
            except Exception as exc:  # model download failure etc.
                log.warning("Could not load %s (%s); using hashing embeddings.", model_name, exc)
        self._hasher = HashingVectorizer(
            n_features=2 ** 18, alternate_sign=False, norm=None, ngram_range=(1, 2),
            stop_words=list(STOPWORDS), token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9\-]+\b",
        )

    @property
    def is_semantic(self) -> bool:
        return self._model is not None

    @property
    def dimension(self) -> int:
        if self._model is not None:
            return int(self._model.get_sentence_embedding_dimension())
        return 2 ** 18

    def embed(self, texts: list[str]):
        """Return L2-normalised embeddings (dense ndarray, or scipy sparse for the fallback)."""
        if not texts:
            return np.zeros((0, 1))
        if self._model is not None:
            return self._model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        X = self._hasher.transform(texts)
        X.data = np.log1p(X.data)          # sublinear TF
        return normalize(X)

    def embed_dense(self, texts: list[str]) -> np.ndarray:
        """Dense float32 vectors (needed by ChromaDB)."""
        if self._model is None:
            raise RuntimeError("Dense embeddings require sentence-transformers")
        return np.asarray(self.embed(texts), dtype=np.float32)

    def similarity(self, a: list[str], b: list[str]) -> np.ndarray:
        """Cosine similarity matrix of shape (len(a), len(b))."""
        if not a or not b:
            return np.zeros((len(a), len(b)))
        A, B = self.embed(a), self.embed(b)
        S = A @ B.T
        return S.toarray() if hasattr(S, "toarray") else np.asarray(S)


@lru_cache(maxsize=2)
def get_engine(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> EmbeddingEngine:
    return EmbeddingEngine(model_name)
