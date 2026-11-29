"""Typed data schemas for FinSage inputs, agent outputs, and evaluation records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class QAItem:
    """Single benchmark or user question with optional ground truth."""

    question: str
    expected_answer: str = ""


@dataclass(frozen=True)
class DocumentContext:
    """Structured metadata extracted from SEC filing filenames."""

    company: str = "Unknown"
    year: str = "Unknown"
    report_type: str = "Unknown"

    def to_header(self) -> str:
        return f"Company: {self.company}, Year: {self.year}, Report: {self.report_type}"


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM output with token accounting."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class System2Result:
    """Structured trace returned by the System 2 multi-agent verification loop."""

    final_answer: str
    extractor_log: str
    auditor_log: str
    loop_attempts: int
    prompt_tokens: int
    completion_tokens: int


@dataclass
class EvaluationRecord:
    """Single row of benchmark output suitable for CSV/Parquet export."""

    doc_name: str
    question: str
    ground_truth: str
    final_answer: str
    source_system: str
    self_correct_loops: int
    judge_score: str
    latency_sec: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    retrieved_pages: list[int | None] = field(default_factory=list)
    extractor_log: str = ""
    auditor_log: str = ""

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["retrieved_pages"] = str(self.retrieved_pages)
        return {
            "doc_name": row["doc_name"],
            "Question": row["question"],
            "Ground_Truth": row["ground_truth"],
            "Final_Answer": row["final_answer"],
            "Source_System": row["source_system"],
            "Self_Correct_Loops": row["self_correct_loops"],
            "Judge_Score": row["judge_score"],
            "Latency_Sec": row["latency_sec"],
            "Input_Tokens": row["input_tokens"],
            "Output_Tokens": row["output_tokens"],
            "Total_Tokens": row["total_tokens"],
            "Retrieved_Pages": row["retrieved_pages"],
            "Extractor_Log": row["extractor_log"],
            "Auditor_Log": row["auditor_log"],
        }
