from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from .config import AppConfig, get_default_config
from .features import build_feature_pipeline


@dataclass
class SupervisedModelBundle:
    pipeline: ImbPipeline
    feature_names: Tuple[str, ...]


def _build_supervised_pipeline(config: AppConfig) -> ImbPipeline:
    feature_pipeline = build_feature_pipeline(config)

    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        **config.hyperparams.xgboost_params,
    )

    clf = xgb

    if config.training.use_smote:
        model_pipeline = ImbPipeline(
            steps=[
                ("features", feature_pipeline),
                ("smote", SMOTE()),
                ("clf", clf),
            ]
        )
    else:
        model_pipeline = ImbPipeline(
            steps=[
                ("features", feature_pipeline),
                ("clf", clf),
            ]
        )
    return model_pipeline


def train_supervised_model(
    df: pd.DataFrame, config: AppConfig | None = None
) -> Tuple[ImbPipeline, Dict[str, float]]:
    """Train the main supervised fraud model and return it along with CV metrics."""
    cfg = config or get_default_config()
    y = df[cfg.model.target_column].astype(int)
    X = df.drop(columns=[cfg.model.target_column])

    model_pipeline = _build_supervised_pipeline(cfg)
    cv = StratifiedKFold(
        n_splits=cfg.training.n_splits_cv,
        shuffle=True,
        random_state=cfg.training.random_state,
    )

    oof_pred = cross_val_predict(
        model_pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
        verbose=0,
    )[:, 1]
    auc = roc_auc_score(y, oof_pred)

    model_pipeline.fit(X, y)

    metrics = {"roc_auc": float(auc)}
    return model_pipeline, metrics


def train_anomaly_model(
    df: pd.DataFrame, config: AppConfig | None = None
) -> IsolationForest:
    """Train an IsolationForest anomaly detector on engineered numeric features.

    This is used as a secondary signal for risk scoring.
    """
    cfg = config or get_default_config()
    feature_pipeline = build_feature_pipeline(cfg)

    X = df.drop(columns=[cfg.model.target_column], errors="ignore")
    X_trans = feature_pipeline.fit_transform(X)

    iso = IsolationForest(
        n_estimators=cfg.anomaly.n_estimators,
        contamination=cfg.anomaly.contamination,
        random_state=cfg.training.random_state,
    )
    iso.fit(X_trans)
    return iso


def save_model(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_model(path: Path):
    return joblib.load(path)


def combine_supervised_and_anomaly_scores(
    supervised_proba: np.ndarray,
    anomaly_score: np.ndarray,
    alpha: float = 0.8,
) -> np.ndarray:
    """Combine supervised probability and anomaly score into a unified risk score.

    - supervised_proba: P(fraud | x) from main classifier
    - anomaly_score: anomaly score from IsolationForest (higher → more anomalous)
    - alpha: weight for supervised model vs anomaly score
    """
    anomaly_norm = (anomaly_score - anomaly_score.min()) / (
        anomaly_score.max() - anomaly_score.min() + 1e-9
    )
    risk = alpha * supervised_proba + (1 - alpha) * anomaly_norm
    return np.clip(risk, 0.0, 1.0)



