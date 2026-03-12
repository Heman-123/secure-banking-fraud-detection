from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from rich.console import Console
from rich.table import Table

from .config import get_default_config
from .pipeline import score_transactions, train_pipeline


console = Console()


def _print_metrics(title: str, metrics: Dict[str, Any]) -> None:
    if not metrics:
        console.print(f"[bold yellow]{title}: no labelled data, metrics skipped[/]")
        return
    table = Table(title=title)
    table.add_column("Metric")
    table.add_column("Value")
    for k, v in metrics.items():
        table.add_row(k, f"{v:.4f}" if isinstance(v, (float, int)) else str(v))
    console.print(table)


def main(argv: list[str] | None = None) -> None:
    cfg = get_default_config()

    parser = argparse.ArgumentParser(
        description="Secure Banking Fraud Detection System"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train fraud detection models")
    train_parser.add_argument(
        "--train-path",
        type=str,
        default=str(cfg.paths.data_dir / "transactions_train.csv"),
        help="Path to labelled training CSV",
    )
    train_parser.add_argument(
        "--metrics-out",
        type=str,
        default=str(cfg.paths.outputs_dir / "training_metrics.json"),
        help="Where to write training metrics JSON",
    )

    score_parser = subparsers.add_parser(
        "score", help="Score new transactions for fraud risk"
    )
    score_parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to CSV with transactions to score",
    )
    score_parser.add_argument(
        "--output",
        type=str,
        default=str(cfg.paths.outputs_dir / "scored_transactions.csv"),
        help="Where to write scored CSV",
    )

    args = parser.parse_args(argv)

    if args.command == "train":
        train_path = Path(args.train_path)
        metrics_out = Path(args.metrics_out)
        console.print(f"[bold cyan]Training models on {train_path}[/]")
        artifacts = train_pipeline(train_path, cfg)
        console.print(
            f"[green]Models saved to[/] {artifacts.supervised_model_path}, {artifacts.anomaly_model_path}"
        )
        _print_metrics("Training & CV Metrics", artifacts.metrics)
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        with metrics_out.open("w") as f:
            json.dump(artifacts.metrics, f, indent=2)

    elif args.command == "score":
        input_path = Path(args.input)
        output_path = Path(args.output)
        console.print(
            f"[bold cyan]Scoring transactions in {input_path} -> {output_path}[/]"
        )
        df_scores, metrics = score_transactions(input_path, output_path, cfg)
        console.print(
            f"[green]Scored {len(df_scores)} transactions. Output written to {output_path}[/]"
        )
        if metrics:
            _print_metrics("Evaluation Metrics on Scored File", metrics)


if __name__ == "__main__":
    main()



