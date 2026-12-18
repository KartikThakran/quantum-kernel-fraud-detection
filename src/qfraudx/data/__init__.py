"""Data ingestion, validation, and leakage-free preprocessing for Q-FraudX."""

from qfraudx.data.loader import DatasetBundle, generate_synthetic_fraud_data, load_dataset
from qfraudx.data.preprocessor import PreparedSplits, prepare_fraud_splits
from qfraudx.data.validator import ValidationReport, validate_fraud_dataframe

__all__ = [
    "DatasetBundle",
    "PreparedSplits",
    "ValidationReport",
    "generate_synthetic_fraud_data",
    "load_dataset",
    "prepare_fraud_splits",
    "validate_fraud_dataframe",
]
