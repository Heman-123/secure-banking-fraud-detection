from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd


@dataclass(frozen=True)
class TransactionSchema:
    """Logical schema for a banking transaction record."""

    id_column: str = "transaction_id"
    datetime_column: str = "event_time"
    target_column: str = "is_fraud"

    # Core fields expected from the bank logs
    required_columns: tuple[str, ...] = (
        "transaction_id",
        "account_id",
        "event_time",
        "amount",
        "currency",
        "merchant_id",
        "merchant_category",
        "channel",  # e.g. WEB, MOBILE, ATM, POS
        "device_id",
        "device_type",
        "ip_address",
        "country",
    )

    # Optional behavioural fields (helpful if available)
    optional_columns: tuple[str, ...] = (
        "browser",
        "latitude",
        "longitude",
        "home_country",
        "home_latitude",
        "home_longitude",
        "failed_logins_24h",
        "account_tenure_days",
        "ip_risk_score",
    )

    def validate(self, df: pd.DataFrame, require_target: bool = False) -> List[str]:
        """Validate that a DataFrame respects the expected schema.

        Returns a list of human-readable error messages.
        """
        errors: List[str] = []
        cols = set(df.columns)

        for col in self.required_columns:
            if col not in cols:
                errors.append(f"Missing required column: '{col}'")

        if require_target and self.target_column not in cols:
            errors.append(f"Missing target column: '{self.target_column}'")

        # Basic type sanity checks (only if columns exist)
        if "amount" in cols and not pd.api.types.is_numeric_dtype(df["amount"]):
            errors.append("Column 'amount' must be numeric.")

        if self.target_column in cols and not pd.api.types.is_bool_dtype(
            df[self.target_column]
        ):
            # allow 0/1 as integers as well
            if not pd.api.types.is_integer_dtype(df[self.target_column]):
                errors.append("Target column 'is_fraud' should be boolean or 0/1.")

        return errors


DEFAULT_SCHEMA = TransactionSchema()


