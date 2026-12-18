"""Balanced baselines with independent validation or training-only OOF fallback."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC

from qfraudx.config import AppConfig
from qfraudx.logging_utils import get_logger
from qfraudx.models.base import (
    EvaluationResult,
    compute_classification_metrics,
    get_ranking_scores,
    select_optimal_threshold_f1,
    tune_on_validation,
)

logger = get_logger(__name__)


@dataclass
class TrainedClassicalModel:
    """Trained classical model paired with its frozen threshold and test metrics."""

    model_name: str
    estimator: Any
    best_params: dict[str, Any]
    score_type: str
    threshold: float
    metrics: EvaluationResult
    cv_pr_auc: float


def _build_search_specs(
    config: AppConfig,
) -> list[tuple[str, Any, dict[str, list[Any]]]]:
    """Define estimators and compact hyperparameter grids suitable for M1 CPU."""
    seed = config.project.random_seed
    lr_cfg = config.classical_models.logistic_regression
    svm_cfg = config.classical_models.rbf_svm
    rf_cfg = config.classical_models.random_forest

    return [
        (
            "Logistic Regression",
            LogisticRegression(
                max_iter=lr_cfg.max_iter,
                class_weight="balanced",
                random_state=seed,
            ),
            {
                "alpha": sorted({0.1, 1.0 / float(lr_cfg.c), 10.0}),
            },
        ),
        (
            "RBF-SVM",
            SVC(
                kernel="rbf",
                class_weight="balanced",
                random_state=seed,
            ),
            {
                "C": sorted({0.5, float(svm_cfg.c), 5.0}),
                "gamma": list(dict.fromkeys([svm_cfg.gamma, "scale", "auto"])),
            },
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=rf_cfg.n_estimators,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
            {
                "max_depth": sorted({4, rf_cfg.max_depth or 8, 12}),
                "min_samples_leaf": [1, 3],
            },
        ),
    ]


def train_and_evaluate_classical_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: AppConfig,
    feature_set: str = "full",
    cv_folds: int = 3,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, TrainedClassicalModel]:
    """Tune and set thresholds on independent validation or training OOF scores."""
    seed = config.project.random_seed
    min_class_count = int(min(np.sum(y_train == 0), np.sum(y_train == 1)))
    effective_folds = max(2, min(cv_folds, min_class_count))
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)

    results: dict[str, TrainedClassicalModel] = {}

    for model_name, base_estimator, param_grid in _build_search_specs(config):
        t_fit_start = time.perf_counter()
        if validation is not None:
            best_estimator, params, ap, threshold = tune_on_validation(
                base_estimator, param_grid, X_train, y_train, validation
            )
        else:
            if min_class_count < 2:
                raise ValueError("Cross-validation needs at least two examples per class")
            grid = GridSearchCV(
                estimator=base_estimator,
                param_grid=param_grid,
                scoring="average_precision",  # PR-AUC is ideal for imbalanced fraud detection
                cv=cv,
                n_jobs=1,
                refit=True,
            )
            grid.fit(X_train, y_train)
            best_estimator = grid.best_estimator_

            # Compute out-of-fold validation scores on X_train ONLY for threshold selection
            oof_method = (
                "decision_function"
                if not hasattr(best_estimator, "predict_proba")
                else "predict_proba"
            )
            oof_raw = cross_val_predict(
                best_estimator,
                X_train,
                y_train,
                cv=cv,
                method=oof_method,
                n_jobs=1,
            )
            oof_scores = (
                oof_raw[:, 1] if oof_method == "predict_proba" else np.asarray(oof_raw).ravel()
            )
            threshold = select_optimal_threshold_f1(y_train, oof_scores)
            params, ap = dict(grid.best_params_), float(grid.best_score_)
        fit_time = time.perf_counter() - t_fit_start

        # Final unbiased evaluation on held-out X_test
        t_pred_start = time.perf_counter()
        test_scores, score_type = get_ranking_scores(best_estimator, X_test)
        predict_time = time.perf_counter() - t_pred_start

        metrics = compute_classification_metrics(
            model_name=model_name,
            feature_set=feature_set,
            y_true=y_test,
            scores=test_scores,
            threshold=threshold,
            fit_time_sec=fit_time,
            predict_time_sec=predict_time,
        )

        logger.info(
            "[%s | %s] PR-AUC=%.4f | ROC-AUC=%.4f | F1=%.4f | Recall=%.4f | Precision=%.4f | fit=%.2fs",
            feature_set,
            model_name,
            metrics.pr_auc,
            metrics.roc_auc,
            metrics.f1,
            metrics.recall,
            metrics.precision,
            fit_time,
        )

        results[model_name] = TrainedClassicalModel(
            model_name=model_name,
            estimator=best_estimator,
            best_params=params,
            score_type=score_type,
            threshold=threshold,
            metrics=metrics,
            cv_pr_auc=ap,
        )

    return results


def compare_imbalance_strategies(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_seed: int = 42,
    cv_folds: int = 3,
) -> list[dict[str, Any]]:
    """Compare imbalance handling strategies on training CV folds ONLY (never touching test).

    Compares:
        1. unweighted: standard LogisticRegression (class_weight=None)
        2. class_weight_balanced: LogisticRegression(class_weight="balanced")
        3. train_only_random_oversample: random minority oversampling applied strictly
           inside each training fold, keeping validation folds untouched.
    """
    min_class = int(min(np.sum(y_train == 0), np.sum(y_train == 1)))
    effective_folds = max(2, min(cv_folds, min_class))
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_seed)

    strategies = ["unweighted", "class_weight_balanced", "train_only_random_oversample"]
    summary: list[dict[str, Any]] = []

    for strategy in strategies:
        oof_scores = np.zeros(len(y_train), dtype=float)
        rng = np.random.default_rng(random_seed)

        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr, y_tr = X_train[train_idx], y_train[train_idx]
            X_va = X_train[val_idx]

            if strategy == "train_only_random_oversample":
                maj_idx = np.where(y_tr == 0)[0]
                min_idx = np.where(y_tr == 1)[0]
                sampled_min = rng.choice(min_idx, size=len(maj_idx), replace=True)
                comb = np.concatenate([maj_idx, sampled_min])
                rng.shuffle(comb)
                X_tr, y_tr = X_tr[comb], y_tr[comb]
                clf = LogisticRegression(max_iter=1000, random_state=random_seed)
            elif strategy == "class_weight_balanced":
                clf = LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=random_seed
                )
            else:
                clf = LogisticRegression(max_iter=1000, random_state=random_seed)

            clf.fit(X_tr, y_tr)
            oof_scores[val_idx] = clf.predict_proba(X_va)[:, 1]

        threshold = select_optimal_threshold_f1(y_train, oof_scores)
        res = compute_classification_metrics(
            model_name=f"LogReg ({strategy})",
            feature_set="cv_oof_train_only",
            y_true=y_train,
            scores=oof_scores,
            threshold=threshold,
            fit_time_sec=0.0,
            predict_time_sec=0.0,
        )
        summary.append(
            {
                "strategy": strategy,
                "pr_auc": res.pr_auc,
                "roc_auc": res.roc_auc,
                "f1": res.f1,
                "recall": res.recall,
                "precision": res.precision,
            }
        )

    return summary


def save_model_artifact(
    trained_model: TrainedClassicalModel,
    output_dir: str | Path,
    dataset_source: str,
    is_synthetic: bool,
    feature_names: list[str],
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save trained estimator (.joblib) and honest metadata (.json) to disk."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    slug = trained_model.model_name.lower().replace(" ", "_").replace("-", "_")
    feature_slug = trained_model.metrics.feature_set.lower().replace(" ", "_")
    model_file = out_path / f"{slug}_{feature_slug}.joblib"
    meta_file = out_path / f"{slug}_{feature_slug}_meta.json"

    joblib.dump(
        {
            "run_group_id": (extra_metadata or {}).get("run_group_id"),
            "estimator": trained_model.estimator,
            "threshold": trained_model.threshold,
            "score_type": trained_model.score_type,
            "feature_names": feature_names,
        },
        model_file,
    )

    metadata = {
        "model_name": trained_model.model_name,
        "dataset_source": dataset_source,
        "is_synthetic": is_synthetic,
        "best_params": trained_model.best_params,
        "selection_ap": trained_model.cv_pr_auc,
        "threshold": trained_model.threshold,
        "metrics": trained_model.metrics.to_dict(),
        "saved_at_utc": datetime.now(UTC).isoformat(),
    }
    if extra_metadata:
        metadata["extra"] = extra_metadata

    with meta_file.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return model_file


def load_model_artifact(model_path: str | Path) -> dict[str, Any]:
    """Load a saved model bundle (.joblib) from disk."""
    return joblib.load(Path(model_path))
