"""LLM-as-Judge evaluation and benchmark summary reporting."""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd

from finsage.llm import LLMClient
from finsage.prompts import JUDGE_PROMPT

logger = logging.getLogger(__name__)

VALID_VERDICTS = frozenset({"CORRECT", "PARTIALLY_CORRECT", "INCORRECT"})


def llm_judge_score(
    question: str,
    ground_truth: str,
    model_answer: str,
    llm_client: LLMClient,
    max_attempts: int = 3,
) -> str:
    """Score a model answer against ground truth using an LLM judge."""
    prompt = JUDGE_PROMPT.format(
        question=question,
        ground_truth=ground_truth,
        model_answer=model_answer,
    )
    for attempt in range(max_attempts):
        try:
            response = llm_client.invoke(prompt)
            tokens = response.content.strip().upper().split()
            verdict = tokens[0] if tokens else "JUDGE_ERROR"
            return verdict if verdict in VALID_VERDICTS else "JUDGE_ERROR"
        except Exception as exc:
            logger.warning("Judge attempt %d/%d failed: %s", attempt + 1, max_attempts, exc)
            if attempt == max_attempts - 1:
                return "JUDGE_ERROR"
            time.sleep(2.0)
    return "JUDGE_ERROR"


def summarize_results(df: pd.DataFrame) -> dict[str, Any]:
    """Compute aggregate accuracy, routing split, token usage, and latency statistics."""
    summary: dict[str, Any] = {
        "total_questions": len(df),
        "source_system_counts": df["Source_System"].value_counts().to_dict() if not df.empty else {},
        "total_tokens": int(df["Total_Tokens"].sum()) if not df.empty else 0,
        "avg_tokens_per_question": float(df["Total_Tokens"].mean()) if not df.empty else 0.0,
    }

    if not df.empty and "Latency_Sec" in df.columns:
        clean_lat = df[df["Latency_Sec"] < 600]["Latency_Sec"]
        if not clean_lat.empty:
            summary["latency_mean_sec"] = round(float(clean_lat.mean()), 2)
            summary["latency_median_sec"] = round(float(clean_lat.median()), 2)
            summary["latency_max_sec"] = round(float(clean_lat.max()), 2)

    if not df.empty and "Judge_Score" in df.columns:
        judged = df[df["Judge_Score"] != "SKIPPED"]
        total_judged = len(judged)
        if total_judged > 0:
            correct = int((judged["Judge_Score"] == "CORRECT").sum())
            partial = int((judged["Judge_Score"] == "PARTIALLY_CORRECT").sum())
            summary["judged_count"] = total_judged
            summary["strict_accuracy_pct"] = round(100.0 * correct / total_judged, 2)
            summary["lenient_accuracy_pct"] = round(100.0 * (correct + partial) / total_judged, 2)

    return summary
