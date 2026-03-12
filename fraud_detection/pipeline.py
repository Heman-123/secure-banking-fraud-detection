from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import AppConfig, get_default_config
from .data_schema import DEFAULT_SCHEMA
from .evaluation import compute_core_metrics, compute_recall_at_top_k
from .models import (
    combine_supervised_and_anomaly_scores,
    load_model,
    save_model,
    train_anomaly_model,
    train_supervised_model,
)


@dataclass
class TrainingArtifacts:
    supervised_model_path: Path
    anomaly_model_path: Path
    metrics: Dict[str, float]


def train_pipeline(
    train_path: Path, config: AppConfig | None = None
) -> TrainingArtifacts:
    cfg = config or get_default_config()
    df = pd.read_csv(train_path)

    errors = DEFAULT_SCHEMA.validate(df, require_target=True)
    if errors:
        raise ValueError(f"Schema validation failed: {errors}")

    supervised_model, cv_metrics = train_supervised_model(df, cfg)
    anomaly_model = train_anomaly_model(df, cfg)

    supervised_path = cfg.paths.models_dir / "supervised_model.joblib"
    anomaly_path = cfg.paths.models_dir / "anomaly_model.joblib"
    save_model(supervised_model, supervised_path)
    save_model(anomaly_model, anomaly_path)

    y_true = df[cfg.model.target_column].astype(int).values
    X = df.drop(columns=[cfg.model.target_column])

    supervised_proba = supervised_model.predict_proba(X)[:, 1]
    anomaly_score = -anomaly_model.score_samples(
        supervised_model.named_steps["features"].transform(X)
    )
    risk_scores = combine_supervised_and_anomaly_scores(
        supervised_proba, anomaly_score
    )

    metrics = compute_core_metrics(y_true, risk_scores, cfg.model.risk_threshold)
    metrics["recall_at_top_3pct"] = compute_recall_at_top_k(y_true, risk_scores, 0.03)
    metrics.update(cv_metrics)

    return TrainingArtifacts(
        supervised_model_path=supervised_path,
        anomaly_model_path=anomaly_path,
        metrics=metrics,
    )


def score_transactions(
    input_path: Path,
    output_path: Path,
    config: AppConfig | None = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Score new transactions and write results to CSV."""
    cfg = config or get_default_config()
    df = pd.read_csv(input_path)

    errors = DEFAULT_SCHEMA.validate(df, require_target=False)
    if errors:
        raise ValueError(f"Schema validation failed: {errors}")

    supervised_model = load_model(cfg.paths.models_dir / "supervised_model.joblib")
    anomaly_model = load_model(cfg.paths.models_dir / "anomaly_model.joblib")

    supervised_proba = supervised_model.predict_proba(df)[:, 1]
    features = supervised_model.named_steps["features"].transform(df)
    anomaly_score = -anomaly_model.score_samples(features)
    risk_scores = combine_supervised_and_anomaly_scores(
        supervised_proba, anomaly_score
    )

    df_scores = df.copy()
    df_scores["fraud_proba"] = supervised_proba
    df_scores["anomaly_score"] = anomaly_score
    df_scores["risk_score"] = (risk_scores * 100).round(2)
    df_scores["is_high_risk"] = (risk_scores >= cfg.model.risk_threshold).astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_scores.to_csv(output_path, index=False)

    metrics: Dict[str, float] = {}
    if cfg.model.target_column in df_scores:
        y_true = df_scores[cfg.model.target_column].astype(int).values
        metrics = compute_core_metrics(y_true, risk_scores, cfg.model.risk_threshold)
        metrics["recall_at_top_3pct"] = compute_recall_at_top_k(
            y_true, risk_scores, 0.03
        )

    return df_scores, metrics



