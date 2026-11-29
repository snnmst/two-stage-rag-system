"""Unit tests for FinSage core deterministic components (no API keys required)."""

import pandas as pd
from langchain_core.documents import Document

from finsage.agents import format_numeric_answer, is_idk, parse_verified_answer
from finsage.ingestion import (
    extract_context_from_filename,
    serialize_table_to_text,
    split_with_persistent_header,
)
from finsage.retrieval import select_top_n


def test_extract_context_from_filename_valid() -> None:
    ctx = extract_context_from_filename("3M_2022_10K.json")
    assert ctx.company == "3M"
    assert ctx.year == "2022"
    assert ctx.report_type == "10K"
    assert ctx.to_header() == "Company: 3M, Year: 2022, Report: 10K"


def test_extract_context_from_filename_fallback() -> None:
    ctx = extract_context_from_filename("unstructured_file.json")
    assert ctx.company == "Unknown"


def test_is_idk_balanced_detection() -> None:
    assert is_idk("INSUFFICIENT DATA") is True
    assert is_idk("The context does not contain FY2022 capex.") is True
    assert is_idk("FY2022 revenue was $34,229 million.") is False


def test_format_numeric_answer_cleans_long_floats() -> None:
    assert format_numeric_answer("The ratio is 11.5879999999.") == "The ratio is 11.59."
    assert format_numeric_answer("Revenue grew 12.5% in 2022.") == "Revenue grew 12.5% in 2022."


def test_parse_verified_answer() -> None:
    raw = "<scratchpad>ok</scratchpad>\n1. Evidence & Logic: x\n2. Verified Answer: $1,577.00 million"
    assert parse_verified_answer(raw) == "$1,577.00 million"


def test_select_top_n_dynamic_routing() -> None:
    assert select_top_n("What is the FY2019 fixed asset turnover ratio?") == 10
    assert select_top_n("Who is the CEO of 3M?") == 5


def test_serialize_table_to_text() -> None:
    df = pd.DataFrame(
        {
            "Line Item": ["Net Sales", "Operating Income"],
            "2022": ["34,229", "6,539"],
            "2021": ["35,355", "7,369"],
        }
    )
    text = serialize_table_to_text(df, "Company: 3M, Year: 2022, Report: 10K", "Income Statement")
    assert "Table Title: Income Statement" in text
    assert "- Net Sales: [2022: 34,229] | [2021: 35,355]" in text


def test_split_with_persistent_header() -> None:
    header = "Company: 3M, Year: 2022, Report: 10K"
    long_body = " ".join(["Financial performance remained resilient."] * 40)
    doc = Document(page_content=f"{header}\n\n{long_body}", metadata={"page_idx": 5})

    chunks = split_with_persistent_header([doc], chunk_size=200, chunk_overlap=30)
    assert len(chunks) > 1
    assert all(chunk.page_content.startswith(header) for chunk in chunks)
    assert all(chunk.metadata["page_idx"] == 5 for chunk in chunks)
