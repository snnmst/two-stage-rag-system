"""End-to-end FinSage dual-process cascade orchestrator."""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path

import pandas as pd
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from tqdm import tqdm

from finsage.agents import is_idk, parse_verified_answer, run_system_1, run_system_2
from finsage.config import FinSageConfig
from finsage.evaluator import llm_judge_score
from finsage.ingestion import load_mineru_documents, split_with_persistent_header
from finsage.llm import LLMClient
from finsage.retrieval import DocumentIndex, FinancialReranker, build_document_index
from finsage.schemas import EvaluationRecord, QAItem

logger = logging.getLogger(__name__)


class FinSagePipeline:
    """Orchestrates document indexing, hybrid retrieval, S1/S2 cascade, and evaluation."""

    def __init__(self, config: FinSageConfig) -> None:
        self.config = config
        self.llm_client = LLMClient(config.llm)
        self.reranker = FinancialReranker(config.retrieval)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading shared embedding model (%s) on %s", config.retrieval.embedding_model, device)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.retrieval.embedding_model,
            model_kwargs={"device": device},
        )

    def answer_question(self, doc_name: str, item: QAItem, doc_index: DocumentIndex) -> EvaluationRecord:
        """Run the full FinSage cascade for a single question against an indexed document."""
        start_time = time.time()
        final_ans = "Error: Not Run"
        source_system = "None"
        in_tokens = 0
        out_tokens = 0
        loop_count = 0
        extractor_log = ""
        auditor_log = ""
        retrieved_pages: list[int | None] = []

        try:
            docs = self.reranker.retrieve(item.question, doc_index, llm_client=self.llm_client)
            retrieved_pages = [d.metadata.get("page_idx") for d in docs]
            context_text = "\n\n".join(
                f"[Page {d.metadata.get('page_idx')}]\n{d.page_content}" for d in docs
            )

            sys1_ans, p1, c1 = run_system_1(item.question, context_text, self.llm_client)
            in_tokens += p1
            out_tokens += c1

            if not is_idk(sys1_ans):
                final_ans = sys1_ans
                source_system = "System-1 (Fast)"
            elif self.config.force_system1:
                final_ans = sys1_ans
                source_system = "System-1-Ablation (IDK)"
            else:
                sys2 = run_system_2(
                    item.question,
                    context_text,
                    self.llm_client,
                    max_retries=self.config.max_system2_retries,
                )
                final_ans = parse_verified_answer(sys2.final_answer)
                source_system = f"System-2 (Loops:{sys2.loop_attempts})"
                in_tokens += sys2.prompt_tokens
                out_tokens += sys2.completion_tokens
                loop_count = sys2.loop_attempts
                extractor_log = sys2.extractor_log
                auditor_log = sys2.auditor_log

        except Exception as exc:
            err = str(exc).lower()
            if any(tok in err for tok in ("429", "quota", "rate limit")):
                logger.warning("API rate limit encountered; backing off 15s.")
                final_ans = "Error: API Rate Limit"
                time.sleep(15.0)
            else:
                logger.exception("Pipeline error on doc=%s", doc_name)
                final_ans = f"Error: {exc}"

        latency = min(time.time() - start_time, self.config.latency_cap_seconds)

        judge_score = "SKIPPED"
        if self.config.run_judge and not final_ans.startswith("Error:") and item.expected_answer:
            judge_score = llm_judge_score(
                item.question, item.expected_answer, final_ans, self.llm_client
            )

        return EvaluationRecord(
            doc_name=doc_name,
            question=item.question,
            ground_truth=item.expected_answer,
            final_answer=final_ans,
            source_system=source_system,
            self_correct_loops=loop_count,
            judge_score=judge_score,
            latency_sec=round(latency, 2),
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=in_tokens + out_tokens,
            retrieved_pages=retrieved_pages,
            extractor_log=extractor_log,
            auditor_log=auditor_log,
        )

    def run_benchmark(
        self,
        dataset: dict[str, list[QAItem]],
        output_csv: str | Path,
    ) -> pd.DataFrame:
        """Execute FinSage over a multi-document benchmark with crash-safe incremental saving."""
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict] = []

        for doc_name in tqdm(list(dataset.keys()), desc="Processing filings"):
            json_path = self.config.data_dir / f"{doc_name}.json"
            if not json_path.exists():
                logger.warning("Document JSON not found, skipping: %s", json_path)
                continue

            logger.info("Indexing document: %s", doc_name)
            raw_docs = load_mineru_documents(json_path)
            text_raw = [d for d in raw_docs if d.metadata.get("type") in ("text", "list")]
            table_docs = [d for d in raw_docs if d.metadata.get("type") == "table"]

            if not text_raw and not table_docs:
                logger.warning("No usable blocks extracted from %s; skipping.", doc_name)
                continue

            text_docs = split_with_persistent_header(
                text_raw,
                chunk_size=self.config.retrieval.chunk_size,
                chunk_overlap=self.config.retrieval.chunk_overlap,
            )

            doc_index = build_document_index(
                text_docs=text_docs,
                table_docs=table_docs,
                doc_name=doc_name,
                config=self.config.retrieval,
                embeddings=self.embeddings,
            )

            try:
                for qa_item in dataset[doc_name]:
                    record = self.answer_question(doc_name, qa_item, doc_index)
                    rows.append(record.to_row())
                    if self.config.inter_request_delay_sec > 0:
                        time.sleep(self.config.inter_request_delay_sec)
            finally:
                doc_index.cleanup()
                del doc_index
                gc.collect()

            # Crash-safe checkpoint save after each document
            df_checkpoint = pd.DataFrame(rows)
            df_checkpoint.to_csv(output_path, index=False)
            logger.info("Checkpoint saved (%d rows) -> %s", len(df_checkpoint), output_path)

            if self.config.inter_doc_delay_sec > 0:
                time.sleep(self.config.inter_doc_delay_sec)

        return pd.DataFrame(rows)
