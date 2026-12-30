"""Unit and benchmark tests for RAG Quality Gate."""

from pathlib import Path

from rag_gate.cli import load_benchmark, main
from rag_gate.evaluator import (
    EvalCase,
    QualityGateConfig,
    compute_faithfulness,
    evaluate_rag,
)
from rag_gate.retrieval import Document, HybridRetriever

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "golden_dataset.json"


def test_golden_dataset_passes_ci_quality_gate():
    exit_code = main(["--dataset", str(DATASET_PATH), "--min-mrr", "0.9", "--min-faithfulness", "0.85"])
    assert exit_code == 0


def test_hybrid_rrf_ranks_relevant_document_first():
    docs, _ = load_benchmark(DATASET_PATH)
    retriever = HybridRetriever(docs)
    hits = retriever.search_hybrid_rrf("Reciprocal Rank Fusion BM25 hallucinations", top_k=3)
    assert hits[0][0].doc_id == "doc-rrf-02"


def test_faithfulness_flags_ungrounded_hallucination():
    docs = [Document(doc_id="d1", title="Policy", content="Retention window is 30 days.")]
    grounded = compute_faithfulness("Retention window is 30 days.", docs)
    hallucinated = compute_faithfulness("Quantum Mars colonies cost nine trillion euros.", docs)
    assert grounded == 1.0
    assert hallucinated == 0.0


def test_quality_gate_fails_on_low_faithfulness():
    docs, _ = load_benchmark(DATASET_PATH)
    retriever = HybridRetriever(docs)
    bad_cases = [
        EvalCase(
            query="How does zero-trust VPC prevent data egress?",
            expected_doc_ids=["doc-vpc-01"],
            answer="Completely fabricated banana spaceship telemetry.",
        )
    ]
    result = evaluate_rag(retriever, bad_cases, config=QualityGateConfig(min_faithfulness=0.80))
    assert result.passed is False
    assert any("Faithfulness" in msg for msg in result.failures)
