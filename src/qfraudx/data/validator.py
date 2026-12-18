"""Schema, missing-value, and class-balance validation for fraud datasets."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ValidationReport:
    """Structured result of validating a raw fraud DataFrame."""

    is_valid: bool
    n_rows: int
    n_features: int
    missing_counts: dict[str, int]
    class_counts: dict[int, int]
    fraud_ratio: float
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_fraud_dataframe(
    df: pd.DataFrame,
    target_column: str = "Class",
    drop_columns: list[str] | None = None,
) -> ValidationReport:
    """Validate structure, types, missing values, and binary target labels."""
    errors: list[str] = []
    warnings: list[str] = []

    if not df.columns.is_unique:
        return ValidationReport(False, len(df), 0, {}, {}, 0.0, ["Duplicate column names."])
    if df.empty:
        return ValidationReport(
            is_valid=False,
            n_rows=0,
            n_features=0,
            missing_counts={},
            class_counts={},
            fraud_ratio=0.0,
            errors=["Dataset is empty."],
        )

    if target_column not in df.columns:
        return ValidationReport(
            is_valid=False,
            n_rows=len(df),
            n_features=len(df.columns),
            missing_counts={c: int(df[c].isna().sum()) for c in df.columns},
            class_counts={},
            fraud_ratio=0.0,
            errors=[f"Required target column '{target_column}' is missing."],
        )

    drop_set = set(drop_columns or [])
    feature_cols = [c for c in df.columns if c != target_column and c not in drop_set]
    if not feature_cols:
        errors.append("No usable feature columns remain after excluding target/drop columns.")

    # Check target column integrity
    target_series = df[target_column]
    if target_series.isna().any():
        errors.append(
            f"Target column '{target_column}' contains {int(target_series.isna().sum())} missing values."
        )
        class_counts: dict[int, int] = {}
        fraud_ratio = 0.0
    else:
        unique_vals = set(target_series.unique().tolist())
        if not unique_vals.issubset({0, 1}):
            errors.append(f"Target column '{target_column}' must contain only 0 and 1.")
        vc = target_series[target_series.isin([0, 1])].astype(int).value_counts().to_dict()
        class_counts = {int(k): int(v) for k, v in vc.items()}
        if 0 not in class_counts or 1 not in class_counts:
            errors.append(
                f"Both classes (0=normal, 1=fraud) must be present; found counts={class_counts}."
            )
        fraud_ratio = float(class_counts.get(1, 0) / len(df))

    # Check feature types, all-NaN columns, and infinities
    missing_counts: dict[str, int] = {}
    for col in feature_cols:
        col_missing = int(df[col].isna().sum())
        if col_missing > 0:
            missing_counts[col] = col_missing
        if col_missing == len(df):
            errors.append(f"Feature column '{col}' is 100% missing.")
        elif not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Feature column '{col}' must be numeric, got {df[col].dtype}.")
        elif np.isinf(df[col].to_numpy(dtype=float, na_value=0.0)).any():
            errors.append(f"Feature column '{col}' contains infinite values (+/-inf).")

    if "Time" in df and (
        not pd.api.types.is_numeric_dtype(df.Time)
        or not np.isfinite(df.Time.to_numpy(dtype=float, na_value=np.nan)).all()
    ):
        errors.append("Time must be finite numeric values for chronological splitting.")
    if (
        "Amount" in feature_cols
        and pd.api.types.is_numeric_dtype(df.Amount)
        and (df.Amount < 0).any()
    ):
        errors.append("Amount must be non-negative.")
    if missing_counts:
        total_missing = sum(missing_counts.values())
        warnings.append(
            f"Detected {total_missing} missing feature values across {len(missing_counts)} columns; "
            "they will be imputed using training-set statistics only."
        )

    return ValidationReport(
        is_valid=len(errors) == 0,
        n_rows=len(df),
        n_features=len(feature_cols),
        missing_counts=missing_counts,
        class_counts=class_counts,
        fraud_ratio=fraud_ratio,
        errors=errors,
        warnings=warnings,
    )
