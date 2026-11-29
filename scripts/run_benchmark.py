"""CLI entrypoint for running FinSage on FinanceBench or custom MinerU JSON filings."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from finsage.config import FinSageConfig
from finsage.evaluator import summarize_results
from finsage.pipeline import FinSagePipeline
from finsage.schemas import QAItem

FINANCEBENCH_HF_URL = "hf://datasets/PatronusAI/financebench/financebench_merged.jsonl"


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_financebench_dataset(data_dir: Path) -> dict[str, list[QAItem]]:
    """Load FinanceBench rows matching available MinerU JSON files in data_dir."""
    available_docs = {p.stem for p in data_dir.glob("*.json")}
    if not available_docs:
        raise FileNotFoundError(f"No MinerU .json files found in {data_dir}")

    df = pd.read_json(FINANCEBENCH_HF_URL, lines=True)
    filtered = df[df["doc_name"].isin(available_docs)]

    dataset: dict[str, list[QAItem]] = {}
    for doc_name, group in filtered.groupby("doc_name"):
        dataset[str(doc_name)] = [
            QAItem(question=str(row["question"]), expected_answer=str(row["answer"]))
            for _, row in group.iterrows()
        ]
    return dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the FinSage dual-process cognitive RAG benchmark."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./data"),
        help="Directory containing MinerU parsed SEC filing .json files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./outputs/finsage_results.csv"),
        help="Destination CSV path for benchmark results.",
    )
    parser.add_argument(
        "--force-system1",
        action="store_true",
        help="Run System-1-only ablation without escalating IDK queries to System 2.",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Disable LLM-as-Judge evaluation to save tokens.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    configure_logging(args.log_level)

    config = FinSageConfig(
        data_dir=args.data_dir,
        output_dir=args.output.parent,
        force_system1=args.force_system1,
        run_judge=not args.skip_judge,
    )

    dataset = load_financebench_dataset(config.data_dir)
    total_q = sum(len(v) for v in dataset.values())
    logging.info("Loaded %d documents (%d questions).", len(dataset), total_q)

    pipeline = FinSagePipeline(config)
    results_df = pipeline.run_benchmark(dataset, output_csv=args.output)

    summary = summarize_results(results_df)
    logging.info("Benchmark Summary:\n%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
