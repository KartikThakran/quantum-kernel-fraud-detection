"""Dataset loading utilities with deterministic synthetic fallback.

Why this exists:
    Real financial fraud datasets (such as Kaggle's creditcard.csv) may require a separate
    download and must never be committed to Git. To make sure tests, CI, and
    interview demos always work out of the box, Q-FraudX loads creditcard.csv when
    present in data/raw/ and otherwise generates a clearly labeled, deterministic
    synthetic imbalanced dataset.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from qfraudx.config import DataConfig, SyntheticDataConfig
from qfraudx.logging_utils import get_logger

logger = get_logger(__name__)
ULB_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


@dataclass(frozen=True)
class DatasetBundle:
    """Container pairing a loaded DataFrame with honest provenance metadata."""

    df: pd.DataFrame
    # Historical loader key distinguishes CSV reader from generator.
    source: Literal["kaggle_creditcard", "synthetic"]
    is_synthetic: bool
    description: str
    sha256: str | None = None

    @property
    def provenance(self) -> str:
        """Use the file digest, never a file name or parser key, to attribute data."""
        if self.is_synthetic:
            return "synthetic"
        return "kaggle_creditcard" if self.sha256 == ULB_SHA256 else "local_csv"


def generate_synthetic_fraud_data(
    cfg: SyntheticDataConfig,
    random_seed: int = 42,
    target_column: str = "Class",
) -> pd.DataFrame:
    """Generate a deterministic, imbalanced tabular dataset resembling PCA-style features.

    Note:
        This is synthetic benchmark data for testing and feasibility demos.
        It does NOT represent real cardholder behavior or real-world fraud prevalence.
    """
    n_features = cfg.n_features
    n_informative = max(4, min(10, n_features // 3))
    n_redundant = max(0, min(6, n_features - n_informative - 2))

    X, y = make_classification(
        n_samples=cfg.n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_repeated=0,
        n_classes=2,
        weights=[1.0 - cfg.fraud_ratio, cfg.fraud_ratio],
        flip_y=0.005,
        class_sep=cfg.class_sep,
        random_state=random_seed,
    )

    # Use V1..V(k-1) + Amount naming convention so downstream schema matches creditcard.csv
    n_pca_like = n_features - 1
    columns = [f"V{i}" for i in range(1, n_pca_like + 1)] + ["Amount"]
    df = pd.DataFrame(X, columns=columns)

    # Transform synthetic Amount into realistic positive skewed transaction amounts
    rng = np.random.default_rng(random_seed)
    base_amounts = np.exp(df["Amount"].to_numpy() * 0.6 + 3.2)
    noise = rng.uniform(0.5, 15.0, size=len(df))
    df["Amount"] = np.round(np.clip(base_amounts + noise, 0.5, 25000.0), 2)
    df[target_column] = y.astype(int)
    return df


def load_dataset(
    data_cfg: DataConfig,
    random_seed: int = 42,
    prefer_real: bool = True,
) -> DatasetBundle:
    """Load Kaggle creditcard.csv if available; otherwise return synthetic fallback data."""
    csv_path = Path(data_cfg.raw_csv_path)
    if prefer_real and csv_path.exists():
        logger.info("Loading local CSV and checking provenance")
        with csv_path.open(encoding="utf-8-sig") as stream:
            header = next(csv.reader(stream), [])
        if len(set(header)) != len(header) or not all(header):
            raise ValueError("CSV columns must be unique and named")
        with csv_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        df = pd.read_csv(csv_path)
        return DatasetBundle(
            df=df,
            source="kaggle_creditcard",
            is_synthetic=False,
            description="ULB creditcard.csv v3"
            if digest == ULB_SHA256
            else "Local CSV (unverified origin)",
            sha256=digest,
        )

    logger.warning(
        "Real dataset not found at %s (or synthetic explicitly requested). "
        "Using deterministic SYNTHETIC fraud dataset (seed=%d).",
        csv_path,
        random_seed,
    )
    df = generate_synthetic_fraud_data(
        cfg=data_cfg.synthetic,
        random_seed=random_seed,
        target_column=data_cfg.target_column,
    )
    return DatasetBundle(
        df=df,
        source="synthetic",
        is_synthetic=True,
        description=(
            f"Deterministic SYNTHETIC imbalanced fraud dataset "
            f"({len(df):,} rows, seed={random_seed}; NOT real financial data)"
        ),
    )
