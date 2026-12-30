"""Zero-dependency Hybrid Search Retriever combining BM25, TF-IDF Cosine, and RRF."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer."""
    return TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class Document:
    """Single indexed knowledge-base document."""

    doc_id: str
    title: str
    content: str


class HybridRetriever:
    """Multi-stage retriever combining BM25 sparse search, cosine vector search, and RRF."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = [
            tokenize(f"{doc.title} {doc.content}") for doc in documents
        ]
        self._doc_tf: list[Counter[str]] = [Counter(tokens) for tokens in self._doc_tokens]
        self._doc_lengths: list[int] = [len(tokens) for tokens in self._doc_tokens]
        self._avg_doc_len: float = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 1.0
        )

        self._df: Counter[str] = Counter()
        for tf in self._doc_tf:
            for term in tf:
                self._df[term] += 1

        self._tfidf_vectors: list[dict[str, float]] = [
            self._build_tfidf(tf) for tf in self._doc_tf
        ]
        self._vector_norms: list[float] = [
            math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self._tfidf_vectors
        ]

    def _idf(self, term: str) -> float:
        n_docs = len(self.documents)
        df = self._df.get(term, 0)
        return math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def _build_tfidf(self, tf: Counter[str]) -> dict[str, float]:
        return {term: (1.0 + math.log(count)) * self._idf(term) for term, count in tf.items()}

    def search_bm25(self, query: str, top_k: int = 5) -> list[tuple[Document, float]]:
        """Rank documents using Okapi BM25."""
        q_tokens = tokenize(query)
        scored: list[tuple[Document, float]] = []

        for idx, doc in enumerate(self.documents):
            score = 0.0
            tf = self._doc_tf[idx]
            dl = self._doc_lengths[idx]
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf(term)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_doc_len))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((doc, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def search_dense_cosine(self, query: str, top_k: int = 5) -> list[tuple[Document, float]]:
        """Rank documents using normalized TF-IDF cosine similarity."""
        q_tf = Counter(tokenize(query))
        q_vec = self._build_tfidf(q_tf)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: list[tuple[Document, float]] = []
        for idx, doc in enumerate(self.documents):
            d_vec = self._tfidf_vectors[idx]
            dot = sum(val * d_vec.get(term, 0.0) for term, val in q_vec.items())
            if dot > 0.0:
                cosine = dot / (q_norm * self._vector_norms[idx])
                scored.append((doc, cosine))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def search_hybrid_rrf(
        self,
        query: str,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[tuple[Document, float]]:
        """Fuse BM25 and Cosine rankings using Reciprocal Rank Fusion (RRF)."""
        bm25_hits = self.search_bm25(query, top_k=max(top_k * 2, 10))
        dense_hits = self.search_dense_cosine(query, top_k=max(top_k * 2, 10))

        fused: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, (doc, _) in enumerate(bm25_hits, start=1):
            doc_map[doc.doc_id] = doc
            fused[doc.doc_id] = fused.get(doc.doc_id, 0.0) + 1.0 / (rrf_k + rank)

        for rank, (doc, _) in enumerate(dense_hits, start=1):
            doc_map[doc.doc_id] = doc
            fused[doc.doc_id] = fused.get(doc.doc_id, 0.0) + 1.0 / (rrf_k + rank)

        ranked = [(doc_map[doc_id], score) for doc_id, score in fused.items()]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]
