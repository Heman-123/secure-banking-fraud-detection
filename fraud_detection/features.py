from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import AppConfig, get_default_config
from .data_schema import DEFAULT_SCHEMA


class TimeFeaturesTransformer(BaseEstimator, TransformerMixin):
    """Derive time-based features from an event_time column."""

    def __init__(self, datetime_col: str = "event_time") -> None:
        self.datetime_col = datetime_col

    def fit(self, X: pd.DataFrame, y=None):  # type: ignore[override]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # type: ignore[override]
        X = X.copy()
        dt = pd.to_datetime(X[self.datetime_col], errors="coerce")
        X["hour"] = dt.dt.hour.astype("Int64")
        X["day_of_week"] = dt.dt.dayofweek.astype("Int64")
        X["is_weekend"] = (X["day_of_week"] >= 5).astype(int)
        return X


class VelocityFeaturesTransformer(BaseEstimator, TransformerMixin):
    """Compute transaction velocity features per account over sliding windows."""

    def __init__(
        self,
        account_col: str = "account_id",
        datetime_col: str = "event_time",
        amount_col: str = "amount",
        windows: Tuple[str, ...] = ("1h", "24h"),
    ) -> None:
        self.account_col = account_col
        self.datetime_col = datetime_col
        self.amount_col = amount_col
        self.windows = windows

    def fit(self, X: pd.DataFrame, y=None):  # type: ignore[override]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # type: ignore[override]
        X = X.copy()
        X[self.datetime_col] = pd.to_datetime(X[self.datetime_col], errors="coerce")
        X = X.sort_values([self.account_col, self.datetime_col])
        X.set_index(self.datetime_col, inplace=True)

        for w in self.windows:
            # rolling amount sum and count per account
            amount_vel = (
                X.groupby(self.account_col)[self.amount_col]
                .rolling(w, min_periods=1)
                .sum()
                .rename(f"velocity_amount_{w}")
            )
            count_vel = (
                X.groupby(self.account_col)[self.amount_col]
                .rolling(w, min_periods=1)
                .count()
                .rename(f"txn_count_{w}")
            )
            X = X.join(amount_vel).join(count_vel)

        X.reset_index(inplace=True)
        return X


class GeoFeaturesTransformer(BaseEstimator, TransformerMixin):
    """Compute geo-distance from home location if coordinates are available."""

    def __init__(
        self,
        lat_col: str = "latitude",
        lon_col: str = "longitude",
        home_lat_col: str = "home_latitude",
        home_lon_col: str = "home_longitude",
    ) -> None:
        self.lat_col = lat_col
        self.lon_col = lon_col
        self.home_lat_col = home_lat_col
        self.home_lon_col = home_lon_col

    def fit(self, X: pd.DataFrame, y=None):  # type: ignore[override]
        return self

    @staticmethod
    def _haversine(
        lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
    ) -> np.ndarray:
        """Vectorised haversine distance in km."""
        R = 6371.0
        phi1 = np.radians(lat1)
        phi2 = np.radians(lat2)
        dphi = np.radians(lat2 - lat1)
        dlambda = np.radians(lon2 - lon1)
        a = (
            np.sin(dphi / 2.0) ** 2
            + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
        )
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        return R * c

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # type: ignore[override]
        X = X.copy()
        if (
            self.lat_col in X
            and self.lon_col in X
            and self.home_lat_col in X
            and self.home_lon_col in X
        ):
            mask = (
                X[[self.lat_col, self.lon_col, self.home_lat_col, self.home_lon_col]]
                .notnull()
                .all(axis=1)
            )
            dist = np.zeros(len(X))
            dist[mask.values] = self._haversine(
                X.loc[mask, self.lat_col].astype(float).values,
                X.loc[mask, self.lon_col].astype(float).values,
                X.loc[mask, self.home_lat_col].astype(float).values,
                X.loc[mask, self.home_lon_col].astype(float).values,
            )
            X["geo_distance_km"] = dist
        else:
            X["geo_distance_km"] = 0.0
        return X


@dataclass
class FeatureBuilder:
    """High-level feature engineering pipeline."""

    config: AppConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.config is None:
            self.config = get_default_config()

    def build_preprocessing_pipeline(self) -> Pipeline:
        """Create a scikit-learn preprocessing pipeline.

        - Time, velocity, geo transformers
        - Column-wise scaling / one-hot encoding
        """
        cfg = self.config.model
        time_velocity_geo = Pipeline(
            steps=[
                ("time", TimeFeaturesTransformer(DEFAULT_SCHEMA.datetime_column)),
                ("velocity", VelocityFeaturesTransformer()),
                ("geo", GeoFeaturesTransformer()),
            ]
        )

        numeric_features: Iterable[str] = cfg.numerical_features + (
            "hour",
            "day_of_week",
            "geo_distance_km",
        )
        categorical_features: Iterable[str] = cfg.categorical_features + (
            "is_weekend",
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), list(numeric_features)),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    list(categorical_features),
                ),
            ]
        )

        full_pipeline = Pipeline(
            steps=[
                ("feature_derivation", time_velocity_geo),
                ("preprocess", preprocessor),
            ]
        )
        return full_pipeline


def build_feature_pipeline(config: AppConfig | None = None) -> Pipeline:
    """Convenience function to build the full feature pipeline."""
    fb = FeatureBuilder(config=config or get_default_config())
    return fb.build_preprocessing_pipeline()



