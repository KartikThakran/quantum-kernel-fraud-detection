"""Shared evaluation metrics, threshold selection, and scoring helpers.

Why this exists:
    In the ULB source data, over 99% of transactions are normal. A model that predicts
    "normal" for everything gets 99%+ accuracy while catching zero fraud.
    This module enforces imbalance-aware metrics (Precision, Recall, F1, PR-AUC,
    ROC-AUC, Confusion Matrix) and leak-free threshold selection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True)
class EvaluationResult:
    """Standardized evaluation metrics for both classical and quantum models."""

    model_name: str
    feature_set: str
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float
    threshold: float
    tn: int
    fp: int
    fn: int
    tp: int
    fpr: float
    fnr: float
    curves: dict[str, list[list[float]]]
    fit_time_sec: float
    predict_time_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_ranking_scores(estimator: Any, X: np.ndarray) -> tuple[np.ndarray, str]:
    """Extract continuous fraud ranking scores from an estimator.

    Prefers `decision_function` for SVMs (no arbitrary probability calibration needed
    for ranking metrics) and `predict_proba[:, 1]` for probabilistic models.
    """
    if not hasattr(estimator, "predict_proba") and hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=float).ravel()
        return scores, "decision_function"
    if hasattr(estimator, "predict_proba"):
        probs = np.asarray(estimator.predict_proba(X), dtype=float)
        return probs[:, 1], "predict_proba"
    raise TypeError(
        f"Estimator {type(estimator).__name__} must implement decision_function or predict_proba."
    )


def select_optimal_threshold_f1(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> float:
    """Select the decision threshold maximizing F1-score on validation/OOF scores.

    Important:
        Always pass training out-of-fold or validation scores here — NEVER test set
        scores — to prevent threshold overfitting / data leakage.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5

    # precision_recall_curve returns len(thresholds) + 1 elements for precision/recall
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1_scores = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def compute_classification_metrics(
    model_name: str,
    feature_set: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    fit_time_sec: float,
    predict_time_sec: float,
) -> EvaluationResult:
    """Compute all imbalance-aware metrics from continuous scores and a frozen threshold."""
    if (
        set(np.unique(y_true)) != {0, 1}
        or not np.isfinite(scores).all()
        or not np.isfinite(threshold)
    ):
        raise ValueError("Metrics require both classes and finite scores and threshold.")
    y_pred = (scores >= threshold).astype(int)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, scores))
    roc_auc = float(roc_auc_score(y_true, scores))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    p, r, _ = precision_recall_curve(y_true, scores, drop_intermediate=True)
    fpr, tpr, _ = roc_curve(y_true, scores)

    def points(x, y):
        idx = np.linspace(0, len(x) - 1, min(300, len(x)), dtype=int)
        return np.column_stack((x[idx], y[idx])).tolist()

    return EvaluationResult(
        model_name=model_name,
        feature_set=feature_set,
        precision=precision,
        recall=recall,
        f1=f1,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        threshold=float(threshold),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        fpr=float(fp / (tn + fp)),
        fnr=float(fn / (fn + tp)),
        curves={"pr": points(r, p), "roc": points(fpr, tpr)},
        fit_time_sec=float(fit_time_sec),
        predict_time_sec=float(predict_time_sec),
    )


def tune_on_validation(estimator, grid, X_train, y_train, validation):
    """Select by validation AP. Keep the fitted winner and freeze its validation F1 cutoff."""
    from sklearn.base import clone
    from sklearn.model_selection import ParameterGrid

    X_val, y_val = validation
    if set(np.unique(y_val)) != {0, 1}:
        raise ValueError("Validation needs both classes")
    best_score = -1.0
    for params in ParameterGrid(grid):
        model = clone(estimator).set_params(**params).fit(X_train, y_train)
        scores, _ = get_ranking_scores(model, X_val)
        score = float(average_precision_score(y_val, scores))
        if score > best_score:
            best_score = score
            best = model, params, score, select_optimal_threshold_f1(y_val, scores)
    return best
