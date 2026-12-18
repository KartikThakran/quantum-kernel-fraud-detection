"""Recompute metrics from trusted local models without tuning or refitting them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from qfraudx.config import load_config
from qfraudx.data import load_dataset, prepare_fraud_splits
from qfraudx.models import (
    FidelityQuantumKernelEngine,
    compute_classification_metrics,
    get_ranking_scores,
    select_optimal_threshold_f1,
)


def verify(root: Path, reference: Path):
    report = json.loads(reference.read_text())
    cfg = load_config()
    prep = joblib.load(root / "preprocessing_bundle.joblib")
    assert (
        prep["dataset_source"] == report["dataset_source"]
        and prep["is_synthetic"] == report["is_synthetic"]
    )
    source = load_dataset(cfg.data, cfg.project.random_seed, prefer_real=not report["is_synthetic"])
    assert source.sha256 == report["profile"]["sha256"]
    split = prepare_fraud_splits(source.df, cfg, evaluation="natural")
    assert split.profile["partitions"] == report["profile"]["partitions"]
    for expected in report["models"]:
        slug = expected["model_name"].lower().replace(" ", "_").replace("-", "_")
        model = joblib.load(root / f"{slug}_{expected['feature_set']}.joblib")
        assert model["run_group_id"] == prep["run_group_id"]
        cohort = "full" if expected["feature_set"] == "full" else "subset"
        estimator = model["estimator"]
        if "circuit_info" in model:
            info = model["circuit_info"]
            engine = FidelityQuantumKernelEngine(
                info["n_qubits"], info["reps"], info["entanglement"]
            )
            np.testing.assert_allclose(model["X_train_subset"], split.X_train_subset, atol=1e-9)
        for name in ("validation", "test"):
            X = getattr(split, f"X_{name}_{cohort}")
            y = getattr(split, f"y_{name}_{cohort}")
            if "circuit_info" in model:
                X = engine.compute_kernel_matrix(X, model["X_train_subset"])
            scores, kind = get_ranking_scores(estimator, X)
            assert kind == model["score_type"]
            if name == "validation":
                threshold = select_optimal_threshold_f1(y, scores)
                np.testing.assert_allclose(threshold, model["threshold"], atol=1e-8)
            else:
                actual = compute_classification_metrics(
                    slug, cohort, y, scores, model["threshold"], 0, 0
                )
                for key in (
                    "tn",
                    "fp",
                    "fn",
                    "tp",
                    "precision",
                    "recall",
                    "f1",
                    "pr_auc",
                    "roc_auc",
                    "fpr",
                    "fnr",
                    "threshold",
                ):
                    np.testing.assert_allclose(
                        getattr(actual, key), expected[key], atol=1e-8, err_msg=f"{slug} {key}"
                    )
        print(f"Verified {cohort} {slug}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--reference", type=Path, default=Path("docs/results/ulb-v3.json"))
    args = parser.parse_args()
    verify(args.models, args.reference)
