"""Reproducible chronological or stratified splits and training-only transformations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from qfraudx.config import AppConfig
from qfraudx.data.validator import validate_fraud_dataframe
from qfraudx.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class PreparedSplits:
    """All train/test matrices and metadata required for fair benchmarking."""

    # Full-split, full-feature matrices (imputed + standardized on train only)
    X_train_full: np.ndarray
    X_test_full: np.ndarray
    y_train_full: np.ndarray
    y_test_full: np.ndarray

    # Full-split, 4-feature reduced matrices (angle-scaled to [-pi, pi] on train only)
    X_train_reduced: np.ndarray
    X_test_reduced: np.ndarray

    # Matched cohort with a fixed training cap and label-blind evaluation by default
    X_train_subset: np.ndarray
    X_test_subset: np.ndarray
    y_train_subset: np.ndarray
    y_test_subset: np.ndarray

    feature_names_full: list[str]
    feature_names_selected: list[str]
    full_pipeline: Pipeline
    quantum_pipeline: Pipeline
    subset_metadata: dict[str, Any]
    X_validation_full: np.ndarray
    y_validation_full: np.ndarray
    X_validation_subset: np.ndarray
    y_validation_subset: np.ndarray
    indices: dict[str, np.ndarray]
    profile: dict[str, Any]


def _select_stratified_or_bounded_subset(
    X: np.ndarray,
    y: np.ndarray,
    target_size: int,
    min_fraud: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Sample a subset preserving class balance or ensuring minimum fraud representation.

    Returns:
        (X_sub, y_sub, base_rate_shifted)
    """
    n_total = len(y)
    if target_size >= n_total:
        if np.sum(y == 1) < min_fraud or not np.any(y == 0):
            raise ValueError("Insufficient examples for the requested subset.")
        return X.copy(), y.copy(), False

    fraud_idx = np.where(y == 1)[0]
    normal_idx = np.where(y == 0)[0]

    if len(fraud_idx) < min_fraud:
        raise ValueError(
            f"Not enough fraud samples ({len(fraud_idx)}) to satisfy min_fraud={min_fraud}."
        )
    natural_fraud = round(target_size * (len(fraud_idx) / n_total))
    n_pos = max(min_fraud, natural_fraud, target_size - len(normal_idx))
    if n_pos >= target_size:
        raise ValueError("Subset must contain both classes.")
    rng = np.random.default_rng(random_seed)
    indices = np.concatenate(
        [
            rng.choice(fraud_idx, n_pos, replace=False),
            rng.choice(normal_idx, target_size - n_pos, replace=False),
        ]
    )
    rng.shuffle(indices)
    return X[indices], y[indices], n_pos != natural_fraud


def _partition(df, y, cfg, seed):
    """Original positional indices, preserving tied timestamps and earliest identical input."""
    order = np.arange(len(df))
    if "Time" in df:
        order = np.argsort(df.Time.to_numpy(), kind="stable")
    inputs = df.drop(columns=[cfg.target_column, *cfg.drop_columns], errors="ignore")
    unique = order[~inputs.iloc[order].duplicated().to_numpy()]
    if "Time" in df:
        clock = df.Time.to_numpy()[unique]
        boundaries = [
            int(len(unique) * f)
            for f in (1 - cfg.test_size - cfg.validation_size, 1 - cfg.test_size)
        ]
        train, val, test = np.split(unique, np.searchsorted(clock, clock[boundaries]))
    else:
        pool, test = train_test_split(
            unique, test_size=cfg.test_size, stratify=y[unique], random_state=seed
        )
        train, val = train_test_split(
            pool,
            test_size=cfg.validation_size / (1 - cfg.test_size),
            stratify=y[pool],
            random_state=seed + 1,
        )
    if any(len(np.unique(y[part])) != 2 for part in (train, val, test)):
        raise ValueError("Each chronological or stratified partition needs both classes.")
    return train, val, test


def _describe(inputs, training, df, indices, y, cfg):
    """Flag extreme training values without trimming possible fraud signals."""
    q1, q3 = training.quantile([0.25, 0.75]).to_numpy()
    iqr = q3 - q1
    extreme = ((training < q1 - 1.5 * iqr) | (training > q3 + 1.5 * iqr)).sum()
    return {
        "rows": len(df),
        "frauds": int(y.sum()),
        "duplicates": int(df.duplicated().sum()),
        "repeated_inputs": len(df) - sum(len(indices[k]) for k in ("pool", "validation", "test")),
        "method": "chronological" if "Time" in df else "stratified",
        "imputation": cfg.preprocessing.imputation_strategy,
        "reduction": cfg.preprocessing.feature_selection_method,
        "angles": list(cfg.preprocessing.angle_scale_range),
        "partitions": {
            k: {"rows": len(idx), "frauds": int(y[idx].sum())} for k, idx in indices.items()
        },
        "features": [
            {
                "feature": c,
                "missing": int(inputs[c].isna().sum()),
                "train_median": float(training[c].median()),
                "train_iqr": float(iqr[j]),
                "train_outliers": int(extreme[c]),
            }
            for j, c in enumerate(inputs.columns)
        ],
    }


def prepare_fraud_splits(
    df: pd.DataFrame, config: AppConfig, *, evaluation: str = "natural"
) -> PreparedSplits:
    """Use evaluation='natural' in published runs. Historical mode retains the original 80-case diagnostic."""
    if evaluation not in {"historical", "natural"}:
        raise ValueError("Unknown evaluation protocol")
    seed = config.project.random_seed
    cfg = config.data
    q = config.quantum_subset
    report = validate_fraud_dataframe(df, cfg.target_column, cfg.drop_columns)
    if not report.is_valid:
        raise ValueError(f"Dataset validation failed: {report.errors}")
    inputs = df.drop(columns=[cfg.target_column, *cfg.drop_columns], errors="ignore")
    names = list(inputs.columns)
    y = df[cfg.target_column].to_numpy(dtype=int)
    pool, val, test = _partition(df, y, cfg, seed)
    train = pool
    if len(pool) > cfg.max_train:
        # Retain as many positives as possible, with room for negative examples.
        minimum = min(int(y[pool].sum()), cfg.max_train // 2)
        train, _, _ = _select_stratified_or_bounded_subset(
            pool, y[pool], cfg.max_train, minimum, seed
        )
    tr, yt, shift = _select_stratified_or_bounded_subset(
        train, y[train], q.n_train, q.min_train_fraud, seed
    )

    def bounded(part):
        # No label-dependent selection for either evaluation block.
        if len(part) <= q.max_evaluation:
            return part
        return part[np.linspace(0, len(part), num=q.max_evaluation, endpoint=False, dtype=int)]

    va, te = bounded(val), bounded(test)
    shifted_test = False
    if evaluation == "historical":
        te, _, shifted_test = _select_stratified_or_bounded_subset(
            test, y[test], q.n_test, q.min_test_fraud, seed + 1
        )
    if any(len(np.unique(y[part])) != 2 for part in (va, te)):
        raise ValueError("Both classes are required. Increase the evaluation cap before running.")
    indices = {
        "pool": pool,
        "train": train,
        "validation": val,
        "test": test,
        "subset_train": tr,
        "subset_validation": va,
        "subset_test": te,
    }
    profile = _describe(inputs, inputs.iloc[train], df, indices, y, config)
    X = inputs.to_numpy(dtype=float)
    n = config.preprocessing.n_selected_features
    if n > min(len(names), len(tr)):
        raise ValueError("Not enough features or rows for dimensionality reduction")
    if any(np.isnan(X[idx]).all(axis=0).any() for idx in (train, tr)):
        raise ValueError("A training feature is entirely missing.")

    def common_steps():
        return [
            ("imputer", SimpleImputer(strategy=config.preprocessing.imputation_strategy)),
            ("scaler", StandardScaler()),
        ]

    full = Pipeline(common_steps()).fit(X[train], y[train])
    method = config.preprocessing.feature_selection_method
    reducer = (
        PCA(n_components=n, random_state=seed)
        if method == "pca"
        else SelectKBest(score_func=f_classif, k=n)
    )
    reduced = Pipeline(
        [
            *common_steps(),
            ("reducer", reducer),
            (
                "angle_scaler",
                MinMaxScaler(feature_range=config.preprocessing.angle_scale_range, clip=True),
            ),
        ]
    )
    reduced.fit(X[tr], yt)
    selected = (
        [f"PC{i + 1}" for i in range(n)]
        if method == "pca"
        else list(np.array(names)[reducer.get_support()])
    )

    def counts(idx):
        return {c: int(np.sum(y[idx] == c)) for c in (0, 1)}

    metadata = {
        "n_train": len(tr),
        "n_test": len(te),
        "n_validation": len(va),
        "n_features": n,
        "feature_selection_method": method,
        "train_class_counts": counts(tr),
        "test_class_counts": counts(te),
        "full_fraud_ratio": float(y.mean()),
        "subset_train_fraud_ratio": float(yt.mean()),
        "subset_test_fraud_ratio": float(y[te].mean()),
        "base_rate_shifted": shift or shifted_test or len(pool) > len(train),
        "evaluation": evaluation,
        "caveat": f"Matched study with {len(tr)} training, {len(va)} validation and {len(te)} test rows ({y[te].sum()} positives). Limited evidence from one split.",
    }
    return PreparedSplits(
        X_train_full=full.transform(X[train]),
        X_validation_full=full.transform(X[val]),
        X_test_full=full.transform(X[test]),
        y_train_full=y[train],
        y_validation_full=y[val],
        y_test_full=y[test],
        X_train_reduced=reduced.transform(X[train]),
        X_test_reduced=reduced.transform(X[test]),
        X_train_subset=reduced.transform(X[tr]),
        X_validation_subset=reduced.transform(X[va]),
        X_test_subset=reduced.transform(X[te]),
        y_train_subset=yt,
        y_validation_subset=y[va],
        y_test_subset=y[te],
        feature_names_full=names,
        feature_names_selected=selected,
        full_pipeline=full,
        quantum_pipeline=reduced,
        subset_metadata=metadata,
        indices=indices,
        profile=profile,
    )
