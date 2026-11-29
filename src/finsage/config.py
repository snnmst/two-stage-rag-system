"""Centralized configuration for FinSage using environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for the OpenRouter / OpenAI-compatible LLM client."""

    api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    base_url: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    )
    model_name: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL_NAME", "qwen/qwen-2.5-72b-instruct")
    )
    temperature: float = 0.0
    max_tokens: int = 2000
    max_retries: int = 4
    http_referer: str = "https://github.com/snnmst/two-stage-rag-system"
    app_title: str = "FinSage Financial Auditing Pipeline"


@dataclass(frozen=True)
class RetrievalConfig:
    """Configuration for document chunking, hybrid retrieval, and reranking."""

    embedding_model: str = "Snowflake/snowflake-arctic-embed-m"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    chunk_size: int = 1000
    chunk_overlap: int = 300
    initial_k: int = 20
    vector_k: int = 15
    default_top_n: int = 5
    ratio_top_n: int = 10
    text_bm25_weight: float = 0.4
    text_dense_weight: float = 0.6
    table_bm25_weight: float = 0.7
    table_dense_weight: float = 0.3
    cover_page_indices: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class FinSageConfig:
    """Top-level configuration aggregating LLM, retrieval, and execution settings."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    max_system2_retries: int = 2
    force_system1: bool = False
    run_judge: bool = True
    latency_cap_seconds: float = 600.0
    inter_request_delay_sec: float = 1.0
    inter_doc_delay_sec: float = 5.0
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("FINSAGE_DATA_DIR", "./data")))
    output_dir: Path = field(default_factory=lambda: Path(os.getenv("FINSAGE_OUTPUT_DIR", "./outputs")))
