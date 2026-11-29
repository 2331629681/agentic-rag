<div align="center">

# agentic-rag

**Multi-hop Agentic RAG system built with LangGraph, hand-written BM25 + dense RRF hybrid retrieval, cross-encoder reranking, FastAPI SSE streaming, Langfuse tracing, and statistical ablation analysis on HotpotQA.**

<p>
  <a href="README_ZH.md">简体中文</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmark--ablation-results">Benchmark & Ablation</a> ·
  <a href="#quick-start">Quick Start</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Orchestration-LangGraph_%7C_FastAPI_SSE-0f766e?style=flat-square" alt="LangGraph" />
  <img src="https://img.shields.io/badge/Retrieval-BM25_%2B_BGE_RRF_%2B_Reranker-2563eb?style=flat-square" alt="Hybrid Retrieval" />
  <img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" />
</p>

</div>

---

## Overview

Naive single-shot RAG frequently misses bridge entities in multi-hop questions. **`agentic-rag`** builds a modular retrieval and reasoning pipeline on **LangGraph** that routes queries, decomposes multi-hop questions into sub-queries, runs parallel hybrid retrieval (`BM25 + Dense + RRF + Reranker`), checks evidence sufficiency, and triggers targeted supplementary retrieval when needed — served over **FastAPI + SSE** with **Langfuse** observability.

---

## Architecture

```mermaid
flowchart TB
    Q["User Question"] --> Route["Intent Router & Query Decomposer<br/>(agent/nodes.py)"]
    Route --> SubQ["Parallel Sub-Query Retrieval"]

    subgraph Hybrid["Hybrid Retrieval Stack (src/agentic_rag/retrieval/)"]
        direction LR
        BM["Hand-written BM25<br/>(bm25.py)"]
        DN["BGE Dense Vector<br/>(dense.py)"]
        BM --> RRF["Reciprocal Rank Fusion<br/>(fusion.py)"]
        DN --> RRF
        RRF --> RR["BGE Cross-Encoder Reranker<br/>(rerank.py)"]
    end

    SubQ --> Hybrid
    Hybrid --> Judge{"Evidence Sufficiency Check"}
    Judge -->|"Insufficient (Retry)"| SubQ
    Judge -->|"Sufficient"| Gen["Grounded Answer Generation<br/>(FastAPI SSE + Langfuse Trace)"]
```

---

## Benchmark & Ablation Results (HotpotQA 200 Questions · ~66k Passages)

| Pipeline Stage | Recall@5 | Answer F1 | RAGAS Faithfulness | Engineering Decision |
| :--- | :---: | :---: | :---: | :--- |
| Dense Baseline | 0.785 | 0.624 | 0.732 | Baseline |
| Hybrid (BM25 + BGE RRF + BGE Reranker) | 0.875 | 0.675 | — | Adopted |
| **Agentic Multi-Hop (LangGraph Decompose + Sufficiency Loop)** | **0.915** | **0.731** | **0.795** | **Selected Production Path** |
| Agentic + GraphRAG (LightRAG Ablation) | — | +0.002 (n.s.) | — | **Rejected** (+48% avg latency, statistically insignificant) |

Error attribution across 84 error cases identified answer generation (rather than retrieval recall) as the primary remaining bottleneck.

---

## Repository Structure

```text
agentic-rag/
├── src/agentic_rag/
│   ├── retrieval/          # bm25.py, dense.py, fusion.py, rerank.py, graph.py
│   ├── agent/              # LangGraph StateGraph (graph.py, nodes.py, prompts.py)
│   ├── pipelines/          # single_shot.py vs agentic.py
│   ├── api.py              # FastAPI + SSE streaming service
│   ├── metrics.py          # Recall@k / EM / F1 evaluation metrics
│   └── obs.py              # Langfuse tracing integration
├── scripts/                # prepare_data, evaluate, ragas_faithfulness, failure_report, significance, build_lightrag
└── tests/                  # test_retrieval.py, test_api.py
```

---

## Quick Start

```bash
python -m pip install -r requirements.txt
cp .env.example .env   # Fill in LLM API credentials & optional Langfuse keys

# Run unit tests
python -m pytest -v

# Start FastAPI SSE server
uvicorn agentic_rag.api:app --reload --port 8000
```

## License

Released under the [MIT License](LICENSE).
