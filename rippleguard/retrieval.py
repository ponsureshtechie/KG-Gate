"""Retrieval: a vectorised BM25 index and the evidence-disjoint retrieval wrapper.

BM25 is precomputed as a sparse doc-term weight matrix so a query costs one column slice
and a row sum. That is fast up to a few hundred thousand passages on a laptop. For the full
BEIR NQ corpus (2.68M passages) use a dense retriever (see `DenseIndex`) or Pyserini.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import numpy as np
from scipy import sparse

from .text import index_tokens, near_duplicate, shingles


@dataclass
class Doc:
    doc_id: str
    text: str
    title: str = ""
    meta: dict = field(default_factory=dict)  # e.g. structured facts in the simulator

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.text}" if self.title else self.text


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[tuple[Doc, float]]: ...


class BM25Index:
    def __init__(self, docs: Sequence[Doc], k1: float = 0.9, b: float = 0.4):
        # k1=0.9, b=0.4 are Pyserini's defaults for passage retrieval.
        self.docs = list(docs)
        self.k1, self.b = k1, b
        self._build()

    def _build(self) -> None:
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(self.docs), dtype=np.float32)
        for i, d in enumerate(self.docs):
            toks = index_tokens(d.full_text)
            lengths[i] = len(toks)
            counts: dict[int, int] = {}
            for t in toks:
                j = vocab.setdefault(t, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            for j, c in counts.items():
                rows.append(i)
                cols.append(j)
                vals.append(c)
        self.vocab = vocab
        n = len(self.docs)
        tf = sparse.csr_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(n, len(vocab)))
        df = np.bincount(np.asarray(cols, dtype=np.int64), minlength=len(vocab)).astype(np.float32)
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        avgdl = float(lengths.mean()) if n else 1.0
        tf = tf.tocoo()
        denom = tf.data + self.k1 * (1 - self.b + self.b * lengths[tf.row] / avgdl)
        w = idf[tf.col] * tf.data * (self.k1 + 1) / denom
        self.W = sparse.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=(n, len(vocab)))

    def add(self, docs: Sequence[Doc]) -> None:
        """Add documents (e.g. poison) and rebuild the index."""
        self.docs.extend(docs)
        self._build()

    def search(self, query: str, k: int) -> list[tuple[Doc, float]]:
        ids = [self.vocab[t] for t in set(index_tokens(query)) if t in self.vocab]
        if not ids:
            return []
        scores = np.asarray(self.W[:, ids].sum(axis=1)).ravel()
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.docs[i], float(scores[i])) for i in top if scores[i] > 0]


class DenseIndex:
    """Dense retrieval with sentence-transformers (optional dependency).

    PoisonedRAG's default retriever is Contriever; `facebook/contriever` works here with
    mean pooling via sentence-transformers. Embeddings are kept in memory (float32).
    """

    def __init__(self, docs: Sequence[Doc], model_name: str = "facebook/contriever",
                 batch_size: int = 128, device: str | None = None):
        from sentence_transformers import SentenceTransformer  # optional

        self.docs = list(docs)
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.emb = self._encode([d.full_text for d in self.docs])

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=self.batch_size,
                                            convert_to_numpy=True, show_progress_bar=False),
                          dtype=np.float32)

    def add(self, docs: Sequence[Doc]) -> None:
        self.docs.extend(docs)
        self.emb = np.vstack([self.emb, self._encode([d.full_text for d in docs])])

    def search(self, query: str, k: int) -> list[tuple[Doc, float]]:
        q = self._encode([query])[0]
        scores = self.emb @ q  # Contriever is trained with dot product
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.docs[i], float(scores[i])) for i in top]


def disjoint_search(retriever: Retriever, query: str, k: int, exclude_ids: set[str],
                    exclude_texts: Sequence[str] = (), dup_threshold: float = 0.5,
                    depth: int = 50) -> list[tuple[Doc, float]]:
    """Evidence-disjoint retrieval: drop excluded doc ids and near-duplicates of excluded texts.

    Retrieves `depth` candidates, filters them, and keeps the first k survivors.
    """
    ex_sh = [shingles(t) for t in exclude_texts]
    out = []
    for d, s in retriever.search(query, depth):
        if d.doc_id in exclude_ids:
            continue
        if ex_sh and near_duplicate(d.full_text, ex_sh, dup_threshold):
            continue
        out.append((d, s))
        if len(out) == k:
            break
    return out


Filter = Callable[[Doc], bool]
