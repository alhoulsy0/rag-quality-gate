# RAG Quality Gate

[![CI](https://github.com/alhoulsy0/rag-quality-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/alhoulsy0/rag-quality-gate/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A deterministic **Hybrid Search RAG** engine (`BM25` + `TF-IDF Cosine` + `Reciprocal Rank Fusion`) paired with an automated **CI/CD Quality Gate** measuring **MRR@5**, **Recall@5**, **Faithfulness**, **Abstention Accuracy**, and **P95 Latency** — designed to fail pull requests automatically when retrieval or grounding quality regresses.

---

## Architecture

```mermaid
flowchart LR
    Q[Golden Queries] --> B[BM25 Sparse]
    Q --> D[Cosine Vector]
    B --> R[Reciprocal Rank Fusion]
    D --> R
    R --> E[Eval Engine: MRR@5 / Recall / Faithfulness / P95]
    E -->|Threshold Check| G{CI/CD Quality Gate}
```

## Quick Start

```bash
git clone https://github.com/alhoulsy0/rag-quality-gate.git
cd rag-quality-gate
pip install -r requirements.txt

# Run CI quality gate against the golden benchmark dataset
python -m rag_gate.cli --dataset data/golden_dataset.json --min-mrr 0.90 --min-faithfulness 0.85

# Run unit & regression tests
python -m pytest -v
```

## License

Licensed under the [MIT License](LICENSE).
