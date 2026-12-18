"""Pydantic request and response schemas for Q-FraudX FastAPI endpoints."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_feature_dict(features: Any) -> dict[str, float]:
    """Reject non-dicts, empty maps, booleans, strings, NaN, and +/-infinity."""
    if not isinstance(features, dict) or not features:
        raise ValueError(
            "features must be a non-empty JSON object mapping feature names to numbers."
        )
    cleaned: dict[str, float] = {}
    for key, val in features.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError("Expected a finite numeric feature.")  # noqa: TRY004 - Pydantic converts ValueError to HTTP 422
        if abs(val) > 1e12 or (key == "Amount" and val < 0):
            raise ValueError("Feature outside supported range")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Feature '{key}' must be finite (no NaN or +/-inf).")
        cleaned[str(key)] = fval
    return cleaned


class ClassicalPredictRequest(BaseModel):
    """Input payload for classical fraud prediction."""

    model_name: Literal["logistic_regression", "rbf_svm", "random_forest"] = Field(
        default="random_forest",
        description="Classical baseline model key to run.",
    )
    model_config = ConfigDict(extra="forbid")
    features: dict[str, float] = Field(
        ...,
        description="Mapping of exact raw feature names (e.g. V1..V28, Amount) to finite numbers.",
    )

    @field_validator("features", mode="before")
    @classmethod
    def check_features(cls, value: Any) -> dict[str, float]:
        return _validate_feature_dict(value)


class QuantumPredictRequest(BaseModel):
    """Input payload for Quantum-Kernel SVM prediction."""

    model_config = ConfigDict(extra="forbid")
    features: dict[str, float] = Field(
        ...,
        description="Mapping of exact raw feature names (e.g. V1..V28, Amount) to finite numbers.",
    )

    @field_validator("features", mode="before")
    @classmethod
    def check_features(cls, value: Any) -> dict[str, float]:
        return _validate_feature_dict(value)


class PredictionResponse(BaseModel):
    """Standardized, honest prediction output distinguishing probabilities vs. SVM scores."""

    model_name: str
    model_type: Literal["classical", "quantum"]
    predicted_class: Literal[0, 1]
    predicted_label: Literal["Normal", "Fraud"]
    score_type: Literal["probability", "uncalibrated_decision_function"]
    fraud_probability: float | None = Field(
        default=None,
        description="Model class-1 estimate when legitimately available; null for uncalibrated SVMs.",
    )
    decision_score: float | None = Field(
        default=None,
        description="Signed SVM decision_function score when applicable; null for probability models.",
    )
    threshold: float
    dataset_source: str
    is_synthetic: bool
    explanation: str
    caveats: list[str] = Field(default_factory=list)


class ModelInfo(BaseModel):
    """Public metadata for a loaded model artifact."""

    model_key: str
    model_name: str
    model_type: Literal["classical", "quantum"]
    feature_set: str
    n_input_features: int
    score_type: str
    threshold: float
    dataset_source: str
    is_synthetic: bool
    metrics: dict[str, Any]
    caveats: list[str] = Field(default_factory=list)


class ModelsResponse(BaseModel):
    """Response for GET /models."""

    expected_raw_features: list[str]
    models: list[ModelInfo]


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    preprocessing_loaded: bool
    loaded_models: list[str]
    quantum_available: bool
    database_connected: bool
    prediction_logging: bool


class ShapContributionItem(BaseModel):
    """Single feature's SHAP contribution for UI plotting."""

    feature_name: str
    feature_value: float | None
    shap_value: float


class IndividualShapResponse(BaseModel):
    """Individual Random Forest SHAP explanation response."""

    sample_label: str
    base_value: float
    predicted_fraud_prob: float
    dataset_source: str
    is_synthetic: bool
    contributions: list[ShapContributionItem]


class SamplePreset(BaseModel):
    """Non-sensitive sample input row for live prediction demos."""

    label: str
    true_class: int
    features: dict[str, float]


class GlobalShapResponse(BaseModel):
    """Global Random Forest SHAP feature importance plus sample presets."""

    model_name: str
    n_samples_explained: int
    dataset_source: str
    is_synthetic: bool
    feature_importances: list[dict[str, Any]]
    error_analysis: dict[str, Any]
    sample_explanation: IndividualShapResponse | None
    sample_presets: list[SamplePreset]


class QuantumLabResponse(BaseModel):
    """Circuit metadata, timings, diagram, and sample kernel matrix for Quantum Lab."""

    available: bool
    circuit_info: dict[str, Any]
    circuit_diagram_text: str
    kernel_time_sec: float
    fit_time_sec: float
    dataset_source: str
    is_synthetic: bool
    caveat: str
    sample_kernel_matrix: list[list[float]]
    sample_labels: list[int]


class ModelComparisonResponse(BaseModel):
    """Full-feature vs. fair 4-feature subset model comparison metadata."""

    dataset_source: str
    is_synthetic: bool
    full_feature_models: list[ModelInfo]
    subset_models: list[ModelInfo]
    caveats: list[str]


class SensitivityEffect(BaseModel):
    feature: str
    angle_change: float
    score_change: float


class SensitivityResponse(BaseModel):
    score: float
    effects: list[SensitivityEffect]


class DatasetProfile(BaseModel):
    run_group_id: str
    dataset_source: str
    is_synthetic: bool
    seed: int
    sha256: str | None
    method: str
    imputation: str
    reduction: str
    angles: list[float]
    rows: int
    frauds: int
    duplicates: int
    repeated_inputs: int
    partitions: dict[str, dict[str, int]]
    features: list[dict[str, Any]]
