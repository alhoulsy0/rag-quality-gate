"""RAG Evaluation Metrics (MRR@5, Recall@K, Faithfulness, Abstention, P95 Latency) and CI Gate."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

from rag_gate.retrieval import Document, HybridRetriever, tokenize

STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "is",
    "are",
    "for",
    "with",
    "on",
    "by",
    "as",
    "at",
    "be",
    "this",
    "that",
    "from",
    "it",
}


@dataclass(frozen=True)
class EvalCase:
    """Single golden RAG evaluation test case."""

    query: str
    expected_doc_ids: list[str]
    answer: str
    unanswerable: bool = False


@dataclass(frozen=True)
class QualityGateConfig:
    """Minimum CI/CD release thresholds for RAG systems."""

    min_mrr_at_5: float = 0.80
    min_recall_at_5: float = 0.85
    min_faithfulness: float = 0.80
    min_abstention_accuracy: float = 0.90
    max_p95_latency_ms: float = 800.0


@dataclass
class GateResult:
    """Summary metrics and pass/fail gate decision."""

    mrr_at_5: float
    recall_at_5: float
    faithfulness: float
    abstention_accuracy: float
    p95_latency_ms: float
    cases_evaluated: int
    passed: bool
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_faithfulness(answer: str, context_docs: list[Document]) -> float:
    """Measure proportion of content-bearing answer tokens grounded in retrieved context."""
    answer_tokens = [t for t in tokenize(answer) if t not in STOPWORDS]
    if not answer_tokens:
        return 1.0
    context_vocab = set()
    for doc in context_docs:
        context_vocab.update(tokenize(f"{doc.title} {doc.content}"))
    grounded = sum(1 for tok in answer_tokens if tok in context_vocab)
    return grounded / len(answer_tokens)


def percentile(values: list[float], pct: float) -> float:
    """Compute percentile (0..100) using nearest-rank method."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def evaluate_rag(
    retriever: HybridRetriever,
    cases: list[EvalCase],
    config: QualityGateConfig | None = None,
    top_k: int = 5,
) -> GateResult:
    """Evaluate a retriever and answer set against CI quality gate thresholds."""
    gate = config or QualityGateConfig()
    mrr_scores: list[float] = []
    recall_scores: list[float] = []
    faithfulness_scores: list[float] = []
    abstention_hits: list[float] = []
    latencies_ms: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        hits = retriever.search_hybrid_rrf(case.query, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        retrieved_docs = [doc for doc, _ in hits]
        retrieved_ids = [doc.doc_id for doc in retrieved_docs]

        if case.unanswerable:
            abstained = len(retrieved_ids) == 0 or "insufficient context" in case.answer.lower()
            abstention_hits.append(1.0 if abstained else 0.0)
            continue

        expected_set = set(case.expected_doc_ids)
        rr = 0.0
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in expected_set:
                rr = 1.0 / rank
                break
        mrr_scores.append(rr)

        found = len(expected_set.intersection(retrieved_ids))
        recall_scores.append(found / len(expected_set) if expected_set else 1.0)
        faithfulness_scores.append(compute_faithfulness(case.answer, retrieved_docs))

    avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 1.0
    avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 1.0
    avg_faith = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 1.0
    avg_abstain = sum(abstention_hits) / len(abstention_hits) if abstention_hits else 1.0
    p95_ms = percentile(latencies_ms, 95.0)

    failures: list[str] = []
    if avg_mrr < gate.min_mrr_at_5:
        failures.append(f"MRR@5 {avg_mrr:.3f} < threshold {gate.min_mrr_at_5:.3f}")
    if avg_recall < gate.min_recall_at_5:
        failures.append(f"Recall@5 {avg_recall:.3f} < threshold {gate.min_recall_at_5:.3f}")
    if avg_faith < gate.min_faithfulness:
        failures.append(f"Faithfulness {avg_faith:.3f} < threshold {gate.min_faithfulness:.3f}")
    if avg_abstain < gate.min_abstention_accuracy:
        failures.append(
            f"Abstention {avg_abstain:.3f} < threshold {gate.min_abstention_accuracy:.3f}"
        )
    if p95_ms > gate.max_p95_latency_ms:
        failures.append(f"P95 latency {p95_ms:.2f}ms > threshold {gate.max_p95_latency_ms:.2f}ms")

    return GateResult(
        mrr_at_5=round(avg_mrr, 4),
        recall_at_5=round(avg_recall, 4),
        faithfulness=round(avg_faith, 4),
        abstention_accuracy=round(avg_abstain, 4),
        p95_latency_ms=round(p95_ms, 3),
        cases_evaluated=len(cases),
        passed=len(failures) == 0,
        failures=failures,
    )
