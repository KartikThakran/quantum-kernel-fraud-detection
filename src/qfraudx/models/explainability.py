"""SHAP TreeExplainer utilities for Random Forest fraud explanations.

Why this exists:
    In financial fraud detection, stakeholders and regulators need to know WHY
    a transaction was flagged. TreeExplainer computes exact Shapley values for
    tree ensembles like Random Forest, showing both global feature importance and
    individual transaction-level push-factors (on the exact scaled model inputs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import shap


@dataclass(frozen=True)
class FeatureContribution:
    """Single feature contribution for one transaction."""

    feature_name: str
    feature_value: float
    shap_value: float


@dataclass(frozen=True)
class GlobalShapSummary:
    """Mean absolute SHAP importance across a sample of transactions."""

    feature_importances: list[tuple[str, float]]
    n_samples_explained: int


@dataclass(frozen=True)
class IndividualShapExplanation:
    """Local SHAP explanation for a single transaction."""

    sample_index: int
    base_value: float
    predicted_fraud_prob: float
    contributions: list[FeatureContribution]


def _extract_positive_class_shap(
    explainer: shap.TreeExplainer,
    X_input: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Handle SHAP's 2D, 3D, or list-based binary-classification outputs uniformly."""
    raw_values = explainer.shap_values(X_input)
    if isinstance(raw_values, list):
        shap_matrix = np.asarray(raw_values[1], dtype=float)
    else:
        arr = np.asarray(raw_values, dtype=float)
        if arr.ndim == 3:
            shap_matrix = arr[:, :, 1]
        elif arr.ndim == 2:
            shap_matrix = arr
        else:
            raise ValueError(f"Unexpected SHAP values array shape: {arr.shape}")

    exp_val = explainer.expected_value
    if isinstance(exp_val, (list, tuple, np.ndarray)):
        exp_arr = np.asarray(exp_val, dtype=float).ravel()
        base_value = float(exp_arr[1] if len(exp_arr) > 1 else exp_arr[0])
    else:
        base_value = float(exp_val)

    return shap_matrix, base_value


def explain_random_forest_global(
    rf_estimator: Any,
    X_input: np.ndarray,
    feature_names: list[str],
    max_samples: int = 200,
) -> GlobalShapSummary:
    """Compute global feature importance as mean(|SHAP|) over X_input."""
    if X_input.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: X_input has {X_input.shape[1]} columns, "
            f"but {len(feature_names)} feature names were provided."
        )

    X_eval = X_input[:max_samples]
    explainer = shap.TreeExplainer(rf_estimator)
    shap_matrix, _ = _extract_positive_class_shap(explainer, X_eval)

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    ranked = sorted(
        zip(feature_names, [float(v) for v in mean_abs]),
        key=lambda item: item[1],
        reverse=True,
    )
    return GlobalShapSummary(
        feature_importances=ranked,
        n_samples_explained=len(X_eval),
    )


def explain_random_forest_individual(
    rf_estimator: Any,
    X_input: np.ndarray,
    feature_names: list[str],
    sample_index: int = 0,
) -> IndividualShapExplanation:
    """Explain one specific transaction using the exact model input representation."""
    if X_input.shape[1] != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: X_input has {X_input.shape[1]} columns, "
            f"but {len(feature_names)} feature names were provided."
        )
    if not (0 <= sample_index < len(X_input)):
        raise IndexError(f"sample_index={sample_index} out of range for {len(X_input)} rows.")

    row = X_input[sample_index : sample_index + 1]
    explainer = shap.TreeExplainer(rf_estimator)
    shap_matrix, base_value = _extract_positive_class_shap(explainer, row)
    fraud_prob = float(rf_estimator.predict_proba(row)[0, 1])

    contributions = [
        FeatureContribution(
            feature_name=name,
            feature_value=float(val),
            shap_value=float(sv),
        )
        for name, val, sv in zip(feature_names, row[0], shap_matrix[0])
    ]
    contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)

    return IndividualShapExplanation(
        sample_index=int(sample_index),
        base_value=base_value,
        predicted_fraud_prob=fraud_prob,
        contributions=contributions,
    )


def build_shap_report(forest, splits, raw, synthetic, seed):
    """Summarize error cohorts. Only generated demo rows may leave the training process."""
    from dataclasses import asdict

    X, y, names = splits.X_test_full, splits.y_test_full, splits.feature_names_full
    model = forest.estimator
    rng = np.random.default_rng(seed)
    summary = explain_random_forest_global(
        model, X[rng.choice(len(y), min(200, len(y)), replace=False)], names
    )
    flagged = model.predict_proba(X)[:, 1] >= forest.threshold
    errors = {}
    for label, mask in (
        ("False positives", flagged & (y == 0)),
        ("False negatives", ~flagged & (y == 1)),
    ):
        indices = np.flatnonzero(mask)
        if len(indices):
            sample = rng.choice(indices, min(100, len(indices)), replace=False)
            values, _ = _extract_positive_class_shap(shap.TreeExplainer(model), X[sample])
            mean = values.mean(axis=0)
            errors[label] = {
                "count": len(indices),
                "sampled": len(sample),
                "drivers": [
                    {"feature": names[j], "mean_shap": float(mean[j])}
                    for j in np.argsort(-np.abs(mean))[:6]
                ],
            }
    presets = []
    local = None
    if synthetic:
        for label in (0, 1):
            i = int(np.flatnonzero(y == label)[0])
            row = raw.iloc[int(splits.indices["test"][i])]
            presets.append(
                {
                    "label": ("Normal" if not label else "Fraud") + " · synthetic test example",
                    "true_class": label,
                    "features": {k: float(row[k]) for k in names},
                }
            )
        local = asdict(explain_random_forest_individual(model, X, names, i))
        local.pop("sample_index")
        local["sample_label"] = "Synthetic fraud example"
    return {
        "feature_importances": [
            {"feature": f, "mean_abs_shap": v} for f, v in summary.feature_importances
        ],
        "n_samples_explained": summary.n_samples_explained,
        "error_analysis": errors,
        "sample_presets": presets,
        "sample_explanation": local,
    }
