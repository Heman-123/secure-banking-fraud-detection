from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any


@dataclass
class PathsConfig:
    project_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[1]
    )
    data_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    outputs_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data_dir = self.project_root / "data"
        self.models_dir = self.project_root / "models"
        self.outputs_dir = self.project_root / "outputs"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    target_column: str = "is_fraud"
    id_column: str = "transaction_id"
    datetime_column: str = "event_time"
    amount_column: str = "amount"
    categorical_features: tuple[str, ...] = (
        "merchant_category",
        "channel",
        "device_type",
        "browser",
        "country",
    )
    numerical_features: tuple[str, ...] = (
        "amount",
        "account_tenure_days",
        "failed_logins_24h",
        "ip_risk_score",
        "velocity_amount_1h",
        "velocity_amount_24h",
        "txn_count_1h",
        "txn_count_24h",
        "geo_distance_km",
    )
    # Threshold for converting risk score [0, 1] → fraud label
    risk_threshold: float = 0.7


@dataclass
class TrainingConfig:
    test_size: float = 0.2
    random_state: int = 42
    n_splits_cv: int = 5
    class_weight: str | None = "balanced"
    # Sampling strategy for imbalanced-learn
    use_smote: bool = True


@dataclass
class AnomalyConfig:
    contamination: float = 0.02
    n_estimators: int = 200


@dataclass
class HyperParamsConfig:
    xgboost_params: Dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 1.0,
            "min_child_weight": 1,
            "tree_method": "hist",
        }
    )
    log_reg_c: float = 0.1


@dataclass
class AppConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    hyperparams: HyperParamsConfig = field(default_factory=HyperParamsConfig)


def get_default_config() -> AppConfig:
    """Return default application configuration."""
    return AppConfig()



