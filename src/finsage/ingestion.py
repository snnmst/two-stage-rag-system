"""MinerU JSON ingestion, HTML financial table serialization, and header-preserving chunking."""

from __future__ import annotations

import json
import logging
import re
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from finsage.schemas import DocumentContext

logger = logging.getLogger(__name__)

FILENAME_PATTERN = re.compile(r"^([A-Za-z0-9]+)_(\d{4}[A-Za-z0-9]*)_([A-Za-z0-9_-]+)")
FOOTNOTE_PATTERN = re.compile(r"^[(\*]|^note\s|^\d+[\.\)]\s", re.IGNORECASE)


def extract_context_from_filename(filename: str) -> DocumentContext:
    """Parse company, fiscal period, and filing type from a MinerU JSON filename."""
    stem = Path(filename).stem
    match = FILENAME_PATTERN.match(stem)
    if match:
        return DocumentContext(
            company=match.group(1),
            year=match.group(2),
            report_type=match.group(3),
        )
    return DocumentContext()


def _coerce_caption(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(str(x).strip() for x in value if str(x).strip()).strip()
    return ""


def _fallback_table_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    caption = _coerce_caption(item.get("table_caption"))
    if caption:
        parts.append(f"[caption] {caption}")
    body = item.get("table_body")
    if isinstance(body, str) and body.strip():
        parts.append(body.strip())
    return "\n".join(parts).strip()


def process_financial_table(html_content: str) -> pd.DataFrame | None:
    """Parse an HTML table string into a cleaned string DataFrame."""
    try:
        dfs = pd.read_html(StringIO(html_content))
        if not dfs:
            return None
        df = dfs[0].fillna("").astype(str)
        df.columns = [
            col if not str(col).startswith("Unnamed:") else "" for col in df.columns
        ]
        df = df.loc[:, (df != "").any(axis=0)]
        return df
    except Exception as exc:
        logger.debug("HTML table parsing failed; falling back to raw text: %s", exc)
        return None


def serialize_table_to_text(df: pd.DataFrame, context_header: str, title: str) -> str:
    """Serialize a financial table DataFrame into row-oriented semantic text."""
    lines = [f"{context_header}\nTable Title: {title}"]
    headers = [str(col).strip() for col in df.columns]

    for _, row in df.iterrows():
        primary_item = str(row.iloc[0]).strip()
        if not primary_item or primary_item.lower() == "nan":
            continue

        row_elements: list[str] = []
        for col_idx in range(1, len(headers)):
            val = str(row.iloc[col_idx]).strip()
            col_name = headers[col_idx]
            if val and val.lower() != "nan" and val != "-":
                if col_name.isdigit() and int(col_name) < 20:
                    row_elements.append(val)
                elif col_name:
                    row_elements.append(f"[{col_name}: {val}]")
                else:
                    row_elements.append(val)

        if row_elements:
            lines.append(f"- {primary_item}: {' | '.join(row_elements)}")

    return "\n".join(lines)


def load_mineru_documents(json_path: str | Path) -> list[Document]:
    """Load and normalize text, list, and table blocks from a MinerU JSON file."""
    path = Path(json_path)
    if not path.exists():
        logger.error("MinerU JSON file not found: %s", path)
        return []

    with path.open("r", encoding="utf-8") as fh:
        blocks: list[dict[str, Any]] = json.load(fh)

    doc_context = extract_context_from_filename(path.name)
    context_header = doc_context.to_header()
    docs: list[Document] = []

    for item in blocks:
        block_type = item.get("type", "")
        page_idx = item.get("page_idx", 0)

        if block_type == "table":
            html_content = item.get("table_body")
            footnote = _coerce_caption(item.get("table_footnote"))
            df = (
                process_financial_table(html_content)
                if isinstance(html_content, str) and html_content.strip()
                else None
            )

            if df is not None and not df.empty:
                title = _coerce_caption(item.get("table_caption")) or "Financial Table"
                content = serialize_table_to_text(df, context_header, title)
                if footnote:
                    content += f"\nTable Footnotes: {footnote}"
                metadata = {
                    "source": path.name,
                    "company": doc_context.company,
                    "year": doc_context.year,
                    "type": "table",
                    "page_idx": page_idx,
                    "title": title,
                    "rows": df.shape[0],
                    "cols": df.shape[1],
                }
                docs.append(Document(page_content=content, metadata=metadata))
            else:
                fallback = _fallback_table_text(item if isinstance(item, dict) else {})
                if fallback:
                    title = _coerce_caption(item.get("table_caption")) or "Financial Table (fallback)"
                    content = f"{context_header}\nTable Title: {title}\n{fallback}"
                    if footnote:
                        content += f"\nTable Footnotes: {footnote}"
                    metadata = {
                        "source": path.name,
                        "company": doc_context.company,
                        "year": doc_context.year,
                        "type": "table",
                        "page_idx": page_idx,
                        "title": title,
                        "parse": "fallback_text",
                    }
                    docs.append(Document(page_content=content, metadata=metadata))

        elif block_type == "text":
            content = str(item.get("text", "")).strip()
            is_footnote = bool(FOOTNOTE_PATTERN.match(content))
            if len(content) > 15 or (is_footnote and len(content) > 0):
                docs.append(
                    Document(
                        page_content=f"{context_header}\n\n{content}",
                        metadata={
                            "source": path.name,
                            "company": doc_context.company,
                            "year": doc_context.year,
                            "type": "text",
                            "page_idx": page_idx,
                        },
                    )
                )

        elif block_type == "list":
            list_items = item.get("list_items", [])
            content = "\n".join(str(x).strip() for x in list_items if str(x).strip())
            if len(content) > 20:
                docs.append(
                    Document(
                        page_content=f"{context_header}\n\n{content}",
                        metadata={
                            "source": path.name,
                            "company": doc_context.company,
                            "year": doc_context.year,
                            "type": "list",
                            "page_idx": page_idx,
                        },
                    )
                )

    return docs


def split_with_persistent_header(
    docs: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 300,
    header_separator: str = "\n\n",
) -> list[Document]:
    """Split text documents while guaranteeing every chunk retains its document context header."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunked_docs: list[Document] = []

    for doc in docs:
        content = doc.page_content
        if header_separator in content:
            header, body = content.split(header_separator, 1)
        else:
            header, body = "", content

        for chunk in splitter.split_text(body):
            merged = f"{header}{header_separator}{chunk}" if header else chunk
            chunked_docs.append(Document(page_content=merged, metadata=dict(doc.metadata)))

    return chunked_docs
