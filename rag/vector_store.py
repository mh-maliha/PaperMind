"""Vector store for paper chunks.

* `ChromaVectorStore` – persistent ChromaDB collection with Sentence
  Transformer embeddings (used when both packages are installed).
* `LocalVectorStore` – zero-dependency fallback that indexes the chunks
  already stored in SQLite with BM25 plus hashed embeddings.

Both expose the same interface: add / delete / query.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from core.text_cleaner import tokenize

log = logging.getLogger(__name__)

try:
    import chromadb
except ImportError:  # pragma: no cover
    chromadb = None


@dataclass
class Hit:
    chunk: dict          # keys: id, paper_id, page, page_end, section, text, chunk_index
    score: float
    source: str = ""     # "vector" | "bm25" | "hybrid"


# ----------------------------------------------------------------------------
# BM25 (Okapi) – small, dependency-free implementation
# ----------------------------------------------------------------------------
class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.N, 1)
        self.tf = [Counter(d) for d in docs]
        df = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(self.N)
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


def _stem(tok: str) -> str:
    return re.sub(r"(ies|es|s|ing|ed)$", "", tok) if len(tok) > 4 else tok


def bm25_tokens(text: str) -> list[str]:
    return [_stem(t) for t in tokenize(text)]


# ----------------------------------------------------------------------------
class LocalVectorStore:
    backend = "local (BM25 + hashed vectors)"

    def __init__(self, repo, engine=None):
        self.repo = repo
        self.engine = engine
        self._cache_key = None
        self._chunks: list[dict] = []
        self._bm25: BM25 | None = None
        self._vecs = None

    def add(self, paper_id: int, chunks: list[dict]) -> None:
        # chunks already persisted in SQLite by the pipeline; just invalidate cache
        self._cache_key = None

    def delete(self, paper_id: int) -> None:
        self._cache_key = None

    def _ensure_index(self):
        key = self.repo.conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks").fetchone()
        key = tuple(key)
        if key == self._cache_key:
            return
        self._chunks = self.repo.get_chunks()
        self._bm25 = BM25([bm25_tokens(c["text"]) for c in self._chunks]) if self._chunks else None
        self._vecs = self.engine.embed([c["text"] for c in self._chunks]) if (self.engine and self._chunks) else None
        self._cache_key = key

    def query(self, text: str, k: int = 6, paper_ids: list[int] | None = None, mode: str = "hybrid") -> list[Hit]:
        self._ensure_index()
        if not self._chunks:
            return []
        mask = np.array([paper_ids is None or c["paper_id"] in paper_ids for c in self._chunks])
        if not mask.any():
            return []
        bm = self._bm25.scores(bm25_tokens(text)) if self._bm25 else np.zeros(len(self._chunks))
        vec = np.zeros(len(self._chunks))
        if self._vecs is not None and mode in ("hybrid", "vector"):
            q = self.engine.embed([text])
            S = self._vecs @ q.T
            vec = np.asarray(S.toarray() if hasattr(S, "toarray") else S).ravel()
        bm[~mask] = -1
        vec[~mask] = -1
        if mode == "bm25":
            final = bm
        elif mode == "vector":
            final = vec
        else:
            final = rrf([bm, vec])
            final[~mask] = -1
        order = np.argsort(-final)[:k]
        return [Hit(self._chunks[i], float(final[i]), mode) for i in order if final[i] > 0 and (bm[i] > 0 or vec[i] > 0.05)]


def rrf(score_lists: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion of several score arrays."""
    fused = np.zeros(len(score_lists[0]))
    for scores in score_lists:
        if not np.any(scores > 0):
            continue
        ranks = np.empty(len(scores), dtype=int)
        ranks[np.argsort(-scores)] = np.arange(len(scores))
        fused += np.where(scores > 0, 1.0 / (k + ranks + 1), 0)
    return fused


# ----------------------------------------------------------------------------
class ChromaVectorStore:
    backend = "ChromaDB + Sentence Transformers"

    def __init__(self, repo, engine, persist_dir: str):
        if chromadb is None:
            raise RuntimeError("chromadb not installed")
        if engine is None or not engine.is_semantic:
            raise RuntimeError("ChromaDB backend requires sentence-transformers embeddings")
        self.repo = repo
        self.engine = engine
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.col = self.client.get_or_create_collection("papermind_chunks", metadata={"hnsw:space": "cosine"})
        self._local = LocalVectorStore(repo, None)   # BM25 side of the hybrid search

    def add(self, paper_id: int, chunks: list[dict]) -> None:
        self.delete(paper_id)
        if not chunks:
            return
        ids = [f"{paper_id}-{c['chunk_index']}" for c in chunks]
        emb = self.engine.embed_dense([c["text"] for c in chunks]).tolist()
        metas = [{"paper_id": paper_id, "page": int(c["page"]), "page_end": int(c.get("page_end") or c["page"]),
                  "section": c["section"], "chunk_index": int(c["chunk_index"])} for c in chunks]
        for i in range(0, len(ids), 500):
            self.col.add(ids=ids[i:i + 500], embeddings=emb[i:i + 500], documents=[c["text"] for c in chunks][i:i + 500],
                         metadatas=metas[i:i + 500])
        self._local.add(paper_id, chunks)

    def delete(self, paper_id: int) -> None:
        try:
            self.col.delete(where={"paper_id": paper_id})
        except Exception:
            pass
        self._local.delete(paper_id)

    def query(self, text: str, k: int = 6, paper_ids: list[int] | None = None, mode: str = "hybrid") -> list[Hit]:
        where = None
        if paper_ids:
            where = {"paper_id": paper_ids[0]} if len(paper_ids) == 1 else {"paper_id": {"$in": list(paper_ids)}}
        q = self.engine.embed_dense([text]).tolist()
        n = max(k * 3, 10)
        res = self.col.query(query_embeddings=q, n_results=n, where=where)
        vec_hits: dict[tuple, Hit] = {}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            ch = {"paper_id": meta["paper_id"], "page": meta["page"], "page_end": meta.get("page_end"),
                  "section": meta["section"], "chunk_index": meta["chunk_index"], "text": doc}
            vec_hits[(ch["paper_id"], ch["chunk_index"])] = Hit(ch, 1 - float(dist), "vector")
        if mode == "vector":
            return sorted(vec_hits.values(), key=lambda h: -h.score)[:k]
        bm_hits = self._local.query(text, n, paper_ids, mode="bm25")
        # reciprocal rank fusion
        fused: dict[tuple, float] = {}
        chunks: dict[tuple, dict] = {}
        for rank, h in enumerate(sorted(vec_hits.values(), key=lambda h: -h.score)):
            key = (h.chunk["paper_id"], h.chunk["chunk_index"])
            fused[key] = fused.get(key, 0) + 1 / (60 + rank + 1)
            chunks[key] = h.chunk
        for rank, h in enumerate(bm_hits):
            key = (h.chunk["paper_id"], h.chunk["chunk_index"])
            fused[key] = fused.get(key, 0) + 1 / (60 + rank + 1)
            chunks.setdefault(key, h.chunk)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [Hit(chunks[key], score, "hybrid") for key, score in top]


def get_vector_store(repo, engine, backend: str = "auto", persist_dir: str | None = None):
    if backend in ("auto", "chroma") and chromadb is not None and engine is not None and engine.is_semantic:
        try:
            from config import CHROMA_DIR
            return ChromaVectorStore(repo, engine, persist_dir or str(CHROMA_DIR))
        except Exception as exc:
            log.warning("ChromaDB unavailable (%s); falling back to local index.", exc)
    return LocalVectorStore(repo, engine)
