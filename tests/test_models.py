"""Tests for Phase 2: classical baselines, metrics, threshold selection, SHAP, and artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qfraudx.config import AppConfig
from qfraudx.data import load_dataset, prepare_fraud_splits
from qfraudx.models import (
    compare_imbalance_strategies,
    compute_classification_metrics,
    explain_random_forest_global,
    explain_random_forest_individual,
    load_model_artifact,
    save_model_artifact,
    select_optimal_threshold_f1,
    train_and_evaluate_classical_models,
)


def test_metrics_and_threshold_selection() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    thr = select_optimal_threshold_f1(y_true, scores)
    assert 0.4 < thr <= 0.8

    res = compute_classification_metrics(
        model_name="TestModel",
        feature_set="unit",
        y_true=y_true,
        scores=scores,
        threshold=thr,
        fit_time_sec=0.1,
        predict_time_sec=0.01,
    )
    assert res.tp == 2
    assert res.fp == 0
    assert res.fn == 0
    assert res.tn == 4
    assert res.f1 == 1.0
    assert res.pr_auc == 1.0
    assert res.roc_auc == 1.0


def test_classical_models_train_evaluate_and_reproduce(default_config: AppConfig) -> None:
    bundle = load_dataset(default_config.data, random_seed=42, prefer_real=False)
    splits = prepare_fraud_splits(bundle.df, default_config)

    res1 = train_and_evaluate_classical_models(
        splits.X_train_subset,
        splits.y_train_subset,
        splits.X_test_subset,
        splits.y_test_subset,
        config=default_config,
        feature_set="subset_4f",
        cv_folds=3,
    )
    res2 = train_and_evaluate_classical_models(
        splits.X_train_subset,
        splits.y_train_subset,
        splits.X_test_subset,
        splits.y_test_subset,
        config=default_config,
        feature_set="subset_4f",
        cv_folds=3,
    )

    assert set(res1.keys()) == {"Logistic Regression", "RBF-SVM", "Random Forest"}
    assert res1["RBF-SVM"].score_type == "decision_function"

    for name in res1:
        m1 = res1[name].metrics
        m2 = res2[name].metrics
        assert 0.0 <= m1.pr_auc <= 1.0
        assert 0.0 <= m1.roc_auc <= 1.0
        assert 0.0 <= m1.f1 <= 1.0
        assert m1.tn + m1.fp + m1.fn + m1.tp == len(splits.y_test_subset)
        assert res1[name].threshold == res2[name].threshold
        assert m1.f1 == m2.f1


def test_classical_tuning_and_threshold_have_zero_test_leakage(
    default_config: AppConfig,
) -> None:
    """Mutating X_test must never affect tuned hyperparameters, CV score, or threshold."""
    bundle = load_dataset(default_config.data, random_seed=42, prefer_real=False)
    splits = prepare_fraud_splits(bundle.df, default_config)

    clean = train_and_evaluate_classical_models(
        splits.X_train_subset,
        splits.y_train_subset,
        splits.X_test_subset,
        splits.y_test_subset,
        config=default_config,
        feature_set="subset_4f",
    )

    X_test_corrupted = splits.X_test_subset + 50.0
    perturbed = train_and_evaluate_classical_models(
        splits.X_train_subset,
        splits.y_train_subset,
        X_test_corrupted,
        splits.y_test_subset,
        config=default_config,
        feature_set="subset_4f",
    )

    for name in clean:
        assert clean[name].best_params == perturbed[name].best_params
        assert clean[name].threshold == perturbed[name].threshold
        assert clean[name].cv_pr_auc == perturbed[name].cv_pr_auc


def test_imbalance_strategy_comparison(default_config: AppConfig) -> None:
    bundle = load_dataset(default_config.data, random_seed=42, prefer_real=False)
    splits = prepare_fraud_splits(bundle.df, default_config)

    rows = compare_imbalance_strategies(
        splits.X_train_full,
        splits.y_train_full,
        random_seed=default_config.project.random_seed,
    )
    assert len(rows) == 3
    assert {r["strategy"] for r in rows} == {
        "unweighted",
        "class_weight_balanced",
        "train_only_random_oversample",
    }
    for r in rows:
        assert 0.0 <= r["pr_auc"] <= 1.0


def test_shap_tree_explainer_global_and_individual(default_config: AppConfig) -> None:
    bundle = load_dataset(default_config.data, random_seed=42, prefer_real=False)
    splits = prepare_fraud_splits(bundle.df, default_config)

    models = train_and_evaluate_classical_models(
        splits.X_train_subset,
        splits.y_train_subset,
        splits.X_test_subset,
        splits.y_test_subset,
        config=default_config,
        feature_set="subset_4f",
    )
    rf = models["Random Forest"].estimator

    global_summary = explain_random_forest_global(
        rf,
        splits.X_test_subset,
        splits.feature_names_selected,
        max_samples=40,
    )
    assert global_summary.n_samples_explained == 40
    assert len(global_summary.feature_importances) == 4
    importances = [val for _, val in global_summary.feature_importances]
    assert importances == sorted(importances, reverse=True)

    indiv = explain_random_forest_individual(
        rf,
        splits.X_test_subset,
        splits.feature_names_selected,
        sample_index=0,
    )
    assert len(indiv.contributions) == 4
    # Shapley additivity: base_value + sum(SHAP) == predicted probability
    reconstructed = indiv.base_value + sum(c.shap_value for c in indiv.contributions)
    np.testing.assert_allclose(reconstructed, indiv.predicted_fraud_prob, atol=1e-4)

    # Verify feature values correspond to exact scaled input row
    expected_map = dict(zip(splits.feature_names_selected, splits.X_test_subset[0]))
    for c in indiv.contributions:
        np.testing.assert_allclose(c.feature_value, expected_map[c.feature_name], atol=1e-8)


def test_save_and_load_model_artifact(tmp_path: Path, default_config: AppConfig) -> None:
    bundle = load_dataset(default_config.data, random_seed=42, prefer_real=False)
    splits = prepare_fraud_splits(bundle.df, default_config)

    models = train_and_evaluate_classical_models(
        splits.X_train_subset,
        splits.y_train_subset,
        splits.X_test_subset,
        splits.y_test_subset,
        config=default_config,
        feature_set="subset_4f",
    )
    rf_trained = models["Random Forest"]
    model_path = save_model_artifact(
        rf_trained,
        output_dir=tmp_path,
        dataset_source=bundle.source,
        is_synthetic=bundle.is_synthetic,
        feature_names=splits.feature_names_selected,
    )
    assert model_path.exists()

    meta_path = tmp_path / "random_forest_subset_4f_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["is_synthetic"] is True
    assert meta["dataset_source"] == "synthetic"

    loaded = load_model_artifact(model_path)
    np.testing.assert_allclose(
        loaded["estimator"].predict_proba(splits.X_test_subset[:5]),
        rf_trained.estimator.predict_proba(splits.X_test_subset[:5]),
    )
