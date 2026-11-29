# FinSage: Dual-Process Cognitive RAG for Financial Auditing

A production-structured Python implementation of **Thinking Fast and Slow in Finance**, a dual-process Retrieval-Augmented Generation (RAG) and multi-agent verification architecture benchmarked on **FinanceBench (150 Qs)**.

## Architecture Overview

Inspired by Kahneman's dual-process theory, FinSage balances **latency, unit economics, and numerical reliability** by routing straightforward lookups to a fast single-pass analyst (**System 1**) and escalating uncertain or complex financial queries to a self-correcting multi-agent audit loop (**System 2**).

```mermaid
flowchart LR
    Q[User Query] --> R[Hybrid Retrieval + Financial Reranker<br/>BM25 + Snowflake Dense + HyDE + BGE Reranker]
    R --> S1[System 1: Fast Financial Analyst]
    S1 --> G{Confident Answer?}
    G -- Yes --> Out[Final Verified Answer]
    G -- "No (IDK / Missing)" --> Ext[System 2: Quantitative Extractor]
    Ext --> Aud[Forensic Financial Auditor]
    Aud -- "ERROR (Retry <= 2)" --> Ext
    Aud -- CLEAN --> Syn[Final QA Synthesizer]
    Syn --> Out
```

## Key Engineering Features

- **Layout-Aware SEC Ingestion (`ingestion.py`):** Parses MinerU JSON outputs, converts HTML financial tables into row-oriented semantic text with footnotes, and guarantees persistent document metadata headers across every split chunk.
- **Financial-Aware Hybrid Retrieval (`retrieval.py`):** Combines separate text (0.4 BM25 / 0.6 Dense) and table (0.7 BM25 / 0.3 Dense) ensembles, qualitative-only HyDE expansion, dynamic cross-encoder `top_n` scaling (`5 -> 10` for ratios/calculations), core financial statement safety nets, and cover-page heuristics (pages 0–4).
- **Resilient LLM Layer (`llm.py`):** Environment-driven configuration with jittered exponential backoff for transient HTTP 400/429/503 errors and per-call token accounting.
- **Crash-Safe Benchmarking & Ablations (`pipeline.py`, `scripts/run_benchmark.py`):** Supports System-1-only ablation (`--force-system1`), optional LLM-as-Judge scoring, incremental CSV checkpointing, and automatic Chroma collection teardown.

## Project Structure

```text
.
├── src/finsage/
│   ├── config.py        # Typed environment-backed configuration
│   ├── schemas.py       # Dataclasses for Q&A, LLM responses, and eval logs
│   ├── prompts.py       # Decoupled prompt templates (HyDE, S1, S2, Judge)
│   ├── llm.py           # Retry-wrapped LLM client with token accounting
│   ├── ingestion.py     # MinerU JSON parser, table serializer, header-preserving splitter
│   ├── retrieval.py     # Hybrid BM25+Chroma index, HyDE, FinancialReranker
│   ├── agents.py        # System 1 & System 2 (Extractor -> Auditor -> Synthesizer)
│   ├── evaluator.py     # LLM-as-Judge scorer and summary metrics
│   └── pipeline.py      # End-to-end orchestrator with crash-safe checkpointing
├── scripts/
│   └── run_benchmark.py # CLI entrypoint for FinanceBench evaluation
├── tests/
│   └── test_core.py     # Deterministic unit tests (pytest)
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Quickstart

```bash
# 1. Create virtual environment & install package in editable mode
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Configure API credentials
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY

# 3. Run unit tests
pytest

# 4. Run full S1 + S2 cascade benchmark
python scripts/run_benchmark.py --data-dir ./data --output ./outputs/finsage_cascade.csv

# 5. Run System-1-only ablation baseline
python scripts/run_benchmark.py --data-dir ./data --force-system1 --output ./outputs/finsage_s1_ablation.csv
```
