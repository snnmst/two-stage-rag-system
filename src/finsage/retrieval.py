"""Hybrid dense/sparse indexing, HyDE expansion, and financial cross-encoder reranking."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import torch
from langchain_community.cross_encoders.huggingface import HuggingFaceCrossEncoder
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

try:
    from langchain.retrievers import EnsembleRetriever
    from langchain.retrievers.document_compressors import CrossEncoderReranker
except ImportError:  # LangChain >= 1.x classic compatibility
    from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import (
        CrossEncoderReranker,
    )
    from langchain_classic.retrievers.ensemble import EnsembleRetriever

from finsage.config import RetrievalConfig
from finsage.llm import LLMClient
from finsage.prompts import HYDE_PROMPT

logger = logging.getLogger(__name__)

RATIO_PATTERN = re.compile(
    r"\b(ratio|margin|turnover|return on|debt.to|liquidity|solvency|"
    r"capex|capital expenditure|average|3.year|cagr|growth rate)\b",
    re.IGNORECASE,
)

FINANCIAL_TRIGGERS = re.compile(
    r"\b(cash|financial|margin|profit|debt|ratio|revenue|expense|income|"
    r"liabilities|equity|turnover|capex|dividend)\b",
    re.IGNORECASE,
)

QUANTITATIVE_TRIGGERS = re.compile(
    r"\b(20\d{2}|how much|what amount|value of|calculate|exact|total)\b",
    re.IGNORECASE,
)

COVER_TRIGGERS = (
    "symbol",
    "trading",
    "registered",
    "exchange",
    "address",
    "security",
    "securities",
    "stock",
    "title of each class",
    "ticker",
    "nasdaq",
    "nyse",
    "common stock",
)


@dataclass
class DocumentIndex:
    """Holds per-document hybrid retrievers and underlying stores for clean teardown."""

    ensemble_text: Any
    ensemble_table: Any
    vectorstore_text: Chroma
    vectorstore_table: Chroma
    bm25_text: BM25Retriever

    def cleanup(self) -> None:
        """Release Chroma collections to prevent memory leaks across long benchmarks."""
        for store in (self.vectorstore_text, self.vectorstore_table):
            try:
                store.delete_collection()
            except Exception as exc:
                logger.debug("Collection cleanup skipped: %s", exc)


def build_document_index(
    text_docs: list[Document],
    table_docs: list[Document],
    doc_name: str,
    config: RetrievalConfig,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> DocumentIndex:
    """Build hybrid BM25 + Chroma dense retrievers for text and table blocks."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = embeddings or HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        model_kwargs={"device": device},
    )

    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", doc_name)[:48]
    vectorstore_text = Chroma.from_documents(
        text_docs, embed_model, collection_name=f"text_{safe_name}"
    )
    vectorstore_table = Chroma.from_documents(
        table_docs, embed_model, collection_name=f"table_{safe_name}"
    )

    bm25_text = BM25Retriever.from_documents(text_docs)
    bm25_text.k = config.initial_k
    bm25_table = BM25Retriever.from_documents(table_docs)
    bm25_table.k = config.initial_k

    ensemble_text = EnsembleRetriever(
        retrievers=[bm25_text, vectorstore_text.as_retriever(search_kwargs={"k": config.initial_k})],
        weights=[config.text_bm25_weight, config.text_dense_weight],
    )
    ensemble_table = EnsembleRetriever(
        retrievers=[bm25_table, vectorstore_table.as_retriever(search_kwargs={"k": config.initial_k})],
        weights=[config.table_bm25_weight, config.table_dense_weight],
    )

    return DocumentIndex(
        ensemble_text=ensemble_text,
        ensemble_table=ensemble_table,
        vectorstore_text=vectorstore_text,
        vectorstore_table=vectorstore_table,
        bm25_text=bm25_text,
    )


def generate_hyde_document(query: str, llm_client: LLMClient) -> str:
    """Generate a hypothetical SEC filing excerpt to bridge vocabulary gaps on qualitative queries."""
    try:
        response = llm_client.invoke(HYDE_PROMPT.format(query=query))
        cleaned = response.content.replace("Hypothetical SEC 10-K Document:", "").strip()
        logger.debug("HyDE generated: %s...", cleaned[:100])
        return cleaned or query
    except Exception as exc:
        logger.warning("HyDE generation failed; using raw query: %s", exc)
        return query


def select_top_n(query: str, default_top_n: int = 5, ratio_top_n: int = 10) -> int:
    """Expand reranker top_n for multi-hop ratio and calculation queries."""
    return ratio_top_n if RATIO_PATTERN.search(query) else default_top_n


class FinancialReranker:
    """Financial-aware hybrid retriever + cross-encoder reranker."""

    def __init__(self, config: RetrievalConfig) -> None:
        self.config = config
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Initializing FinancialReranker (%s) on %s", config.reranker_model, device)
        self.model = HuggingFaceCrossEncoder(
            model_name=config.reranker_model,
            model_kwargs={"device": device},
        )
        self.compressor = CrossEncoderReranker(model=self.model, top_n=config.default_top_n)

    def retrieve(
        self,
        query: str,
        doc_index: DocumentIndex,
        llm_client: LLMClient | None = None,
    ) -> list[Document]:
        """Retrieve, augment with financial safety nets, deduplicate, and rerank chunks."""
        top_n = select_top_n(query, self.config.default_top_n, self.config.ratio_top_n)
        self.compressor.top_n = top_n
        candidates: list[Document] = []

        # 1. HyDE expansion for qualitative queries
        dense_query = query
        if llm_client is not None and not QUANTITATIVE_TRIGGERS.search(query):
            logger.debug("Qualitative query detected; running HyDE.")
            dense_query = generate_hyde_document(query, llm_client)

        # 2. Primary hybrid retrieval (dense text + BM25 text + hybrid tables)
        try:
            docs_vector = doc_index.vectorstore_text.as_retriever(
                search_kwargs={"k": self.config.vector_k}
            ).invoke(dense_query)
            docs_bm25 = doc_index.bm25_text.invoke(query)
            docs_table = doc_index.ensemble_table.invoke(query)
            candidates.extend(docs_vector + docs_bm25 + docs_table)
        except Exception as exc:
            logger.warning("Primary hybrid retrieval failed: %s", exc)

        # 3. Core financial statement safety net
        if FINANCIAL_TRIGGERS.search(query):
            for statement in ("Balance Sheets", "Statements of Income", "Cash Flows"):
                try:
                    stmt_docs = doc_index.ensemble_table.invoke(statement)
                    if stmt_docs:
                        candidates.append(stmt_docs[0])
                except Exception as exc:
                    logger.debug("Safety-net lookup failed for %s: %s", statement, exc)

        # 4. Cover-page heuristic (pages 0-4) for exchange/ticker/securities questions
        if any(trigger in query.lower() for trigger in COVER_TRIGGERS):
            try:
                cover_data = doc_index.vectorstore_text.get(
                    where={"page_idx": {"$in": list(self.config.cover_page_indices)}}
                )
                if cover_data and "documents" in cover_data:
                    metadatas = cover_data.get("metadatas") or [{}] * len(cover_data["documents"])
                    for txt, meta in zip(cover_data["documents"], metadatas):
                        candidates.append(Document(page_content=txt, metadata=meta or {}))

                cover_semantic = doc_index.vectorstore_text.as_retriever(
                    search_kwargs={"k": 5}
                ).invoke("securities exchange commission registered trading symbol ticker")
                candidates.extend(cover_semantic)
            except Exception as exc:
                logger.warning("Cover-page injection failed: %s", exc)

        # 5. Deduplicate while preserving insertion order
        unique_candidates = list({doc.page_content: doc for doc in candidates}.values())
        if not unique_candidates:
            return []

        # 6. Cross-encoder reranking
        try:
            return list(self.compressor.compress_documents(documents=unique_candidates, query=query))
        except Exception as exc:
            logger.warning("Cross-encoder reranking failed; returning top-%d raw candidates: %s", top_n, exc)
            return unique_candidates[:top_n]
