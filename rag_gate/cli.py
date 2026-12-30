"""CLI entry point to run a RAG Quality Gate benchmark in CI/CD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_gate.evaluator import EvalCase, QualityGateConfig, evaluate_rag
from rag_gate.retrieval import Document, HybridRetriever


def load_benchmark(dataset_path: Path) -> tuple[list[Document], list[EvalCase]]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    docs = [Document(**item) for item in raw["documents"]]
    cases = [EvalCase(**item) for item in raw["cases"]]
    return docs, cases


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Hybrid RAG Evaluation CI Quality Gate.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/golden_dataset.json"),
        help="Path to JSON benchmark dataset.",
    )
    parser.add_argument("--min-mrr", type=float, default=0.80)
    parser.add_argument("--min-recall", type=float, default=0.85)
    parser.add_argument("--min-faithfulness", type=float, default=0.80)
    parser.add_argument("--max-p95-ms", type=float, default=800.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    docs, cases = load_benchmark(args.dataset)
    retriever = HybridRetriever(docs)
    config = QualityGateConfig(
        min_mrr_at_5=args.min_mrr,
        min_recall_at_5=args.min_recall,
        min_faithfulness=args.min_faithfulness,
        max_p95_latency_ms=args.max_p95_ms,
    )
    result = evaluate_rag(retriever, cases, config=config)
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
