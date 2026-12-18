"""Centralized YAML + Pydantic configuration loader for Q-FraudX.

Why this exists:
    Keeping seeds, split ratios, qubit counts, and model hyperparameters in one
    validated configuration object ensures every experiment is reproducible and
    prevents silent typos in parameter names.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel as PydanticModel
from pydantic import ConfigDict, Field, field_validator, model_validator


class BaseModel(PydanticModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProjectConfig(BaseModel):
    name: str = "Q-FraudX"
    random_seed: int = Field(default=42, ge=0)


class SyntheticDataConfig(BaseModel):
    n_samples: int = Field(default=2000, ge=100)
    n_features: int = Field(default=29, ge=4)
    fraud_ratio: float = Field(default=0.03, gt=0.0, lt=0.5)
    class_sep: float = Field(default=1.2, gt=0.0)


class DataConfig(BaseModel):
    raw_csv_path: Path = Path("data/raw/creditcard.csv")
    target_column: str = "Class"
    drop_columns: list[str] = Field(default_factory=lambda: ["Time"])
    test_size: float = Field(default=0.2, gt=0.05, lt=0.5)
    validation_size: float = Field(default=0.2, gt=0.05, lt=0.5)
    max_train: int = Field(default=8000, ge=100, le=20000)
    synthetic: SyntheticDataConfig = Field(default_factory=SyntheticDataConfig)


class PreprocessingConfig(BaseModel):
    imputation_strategy: Literal["median", "mean"] = "median"
    n_selected_features: int = Field(default=4, ge=2, le=12)
    feature_selection_method: Literal["pca", "select_k_best"] = "pca"
    angle_scale_range: tuple[float, float] = (-3.141592653589793, 3.141592653589793)

    @field_validator("angle_scale_range")
    @classmethod
    def check_angle_range(cls, value: tuple[float, float]) -> tuple[float, float]:
        if value[0] >= value[1]:
            raise ValueError("angle_scale_range lower bound must be < upper bound.")
        return value


class QuantumSubsetConfig(BaseModel):
    n_train: int = Field(default=160, ge=10, le=512)
    max_evaluation: int = Field(default=8192, ge=20, le=10000)
    n_test: int = Field(default=80, ge=10)
    min_train_fraud: int = Field(default=16, ge=2)
    min_test_fraud: int = Field(default=8, ge=2)


class QuantumModelConfig(BaseModel):
    n_qubits: int = Field(default=4, ge=2, le=10)
    feature_map: Literal["zz_feature_map"] = "zz_feature_map"
    reps: int = Field(default=2, ge=1, le=5)
    entanglement: Literal["linear", "full", "circular"] = "linear"
    simulation_mode: Literal["statevector"] = "statevector"
    svm_c: float = Field(default=1.0, gt=0.0)


class LogisticRegressionConfig(BaseModel):
    c: float = Field(default=1.0, gt=0.0)
    max_iter: int = Field(default=1000, ge=100)


class RbfSvmConfig(BaseModel):
    c: float = Field(default=1.0, gt=0.0)
    gamma: str | float = "scale"


class RandomForestConfig(BaseModel):
    n_estimators: int = Field(default=200, ge=10)
    max_depth: int | None = Field(default=8, ge=2)


class ClassicalModelsConfig(BaseModel):
    logistic_regression: LogisticRegressionConfig = Field(default_factory=LogisticRegressionConfig)
    rbf_svm: RbfSvmConfig = Field(default_factory=RbfSvmConfig)
    random_forest: RandomForestConfig = Field(default_factory=RandomForestConfig)


class StorageConfig(BaseModel):
    sqlite_path: Path = Path("artifacts/qfraudx.db")


class ApiConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1024, le=65535)


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    quantum_subset: QuantumSubsetConfig = Field(default_factory=QuantumSubsetConfig)
    quantum_model: QuantumModelConfig = Field(default_factory=QuantumModelConfig)
    classical_models: ClassicalModelsConfig = Field(default_factory=ClassicalModelsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)

    @model_validator(mode="after")
    def check_design(self):
        if self.preprocessing.n_selected_features != self.quantum_model.n_qubits:
            raise ValueError("Selected features must match qubit count")
        q = self.quantum_subset
        if (
            q.n_train > self.data.max_train
            or q.min_train_fraud >= q.n_train
            or q.min_test_fraud >= q.n_test
        ):
            raise ValueError("Invalid subset sizes")
        if self.data.test_size + self.data.validation_size >= 0.95:
            raise ValueError("Too few training rows")
        return self


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate YAML configuration into an AppConfig instance."""
    path = Path(config_path or os.getenv("QFRAUDX_CONFIG_PATH", "configs/default.yaml"))
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f) or {}

    config = AppConfig(**raw_data)
    if "QFRAUDX_DB_PATH" in os.environ:
        config.storage.sqlite_path = Path(os.environ["QFRAUDX_DB_PATH"])
    return config
