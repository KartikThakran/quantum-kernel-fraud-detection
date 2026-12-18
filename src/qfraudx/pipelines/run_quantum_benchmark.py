"""Train, evaluate and persist a coherent benchmark from one split."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib

from qfraudx.config import load_config
from qfraudx.data import load_dataset, prepare_fraud_splits
from qfraudx.data.loader import ULB_SHA256
from qfraudx.models import train_and_evaluate_quantum_svm
from qfraudx.models.explainability import build_shap_report
from qfraudx.pipelines.run_classical import train_cohort
from qfraudx.storage import ExperimentRecord, SQLiteExperimentStore


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_fair_quantum_comparison(
    config_path: str | Path | None = None,
    artifacts_dir: str | Path = "artifacts/models",
    *,
    synthetic=False,
    include_quantum=True,
    require_real=False,
    db_path=None,
):
    cfg = load_config(config_path)
    seed = cfg.project.random_seed
    if require_real and (synthetic or not cfg.data.raw_csv_path.is_file()):
        raise ValueError("Verified creditcard.csv required for this run.")
    bundle = load_dataset(cfg.data, random_seed=seed, prefer_real=not synthetic)
    if require_real and bundle.sha256 != ULB_SHA256:
        raise ValueError("Expected the verified ULB v3 file. Check its SHA-256.")
    splits = prepare_fraud_splits(bundle.df, cfg, evaluation="natural")
    source = bundle.provenance
    provenance = {
        "run_group_id": uuid.uuid4().hex[:12],
        "dataset_source": source,
        "is_synthetic": bundle.is_synthetic,
    }
    out = Path(artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = SQLiteExperimentStore(db_path or cfg.storage.sqlite_path)
    print(bundle.description, provenance, splits.profile["partitions"], flush=True)
    full = train_cohort(splits, cfg, False, out, provenance)
    matched = train_cohort(splits, cfg, True, out, provenance)
    explanation = build_shap_report(
        full["Random Forest"], splits, bundle.df, bundle.is_synthetic, seed
    )
    size = len(splits.feature_names_selected)
    circuit = None
    if include_quantum:
        q = train_and_evaluate_quantum_svm(
            splits.X_train_subset,
            splits.y_train_subset,
            splits.X_test_subset,
            splits.y_test_subset,
            cfg,
            feature_set=f"subset_{size}f",
            validation=(splits.X_validation_subset, splits.y_validation_subset),
        )
        matched[q.model_name] = q
        circuit = q.circuit_info
        total_k = (
            q.kernel_train_time_sec + q.kernel_test_time_sec + circuit["validation_kernel_sec"]
        )
        stem = f"quantum_kernel_svm_subset_{size}f"
        joblib.dump(
            {
                **provenance,
                "estimator": q.estimator,
                "X_train_subset": splits.X_train_subset,
                "threshold": q.threshold,
                "score_type": "decision_function",
                "feature_names": splits.feature_names_selected,
                "circuit_info": circuit,
            },
            out / f"{stem}.joblib",
        )
        _json(
            out / f"{stem}_meta.json",
            {
                **provenance,
                "model_name": q.model_name,
                "best_params": q.best_params,
                "selection_ap": q.cv_pr_auc,
                "threshold": q.threshold,
                "kernel_time_sec": total_k,
                "metrics": q.metrics.to_dict(),
                "circuit_info": circuit,
                "caveat": splits.subset_metadata["caveat"],
            },
        )
    profile = {**provenance, **splits.profile, "seed": seed, "sha256": bundle.sha256}
    report = {
        **provenance,
        "profile": profile,
        "circuit": circuit,
        "created_utc": datetime.now(UTC).isoformat(),
        "versions": {k: version(k) for k in ("numpy", "scikit-learn", "qiskit", "shap", "pandas")},
        "shap": {
            k: explanation[k]
            for k in ("feature_importances", "n_samples_explained", "error_analysis")
        },
        "models": [],
    }
    for cohort, models in (("full", full), ("subset", matched)):
        train = splits.profile["partitions"]["train" if cohort == "full" else "subset_train"]
        test = splits.profile["partitions"]["test" if cohort == "full" else "subset_test"]
        for model in models.values():
            quantum = hasattr(model, "circuit_info")
            metrics = model.metrics.to_dict()
            metrics.pop("curves")
            kt = total_k if quantum else 0.0
            report["models"].append(
                {
                    **metrics,
                    "params": model.best_params,
                    "validation_ap": model.cv_pr_auc,
                    "kernel_time_sec": kt,
                }
            )
            for name in ("fpr", "fnr"):
                metrics.pop(name)
            store.log_experiment(
                ExperimentRecord(
                    **provenance,
                    random_seed=seed,
                    n_train=train["rows"],
                    n_test=test["rows"],
                    n_features=size if cohort == "subset" else len(splits.feature_names_full),
                    train_fraud_count=train["frauds"],
                    test_fraud_count=test["frauds"],
                    kernel_config=circuit if quantum else None,
                    best_params=model.best_params,
                    kernel_time_sec=kt,
                    caveat=splits.subset_metadata["caveat"]
                    if cohort == "subset"
                    else "Full-feature classical cohort.",
                    **metrics,
                )
            )
    _json(out / "report.json", report)
    # The serving manifest is written last. A mixed or interrupted run is rejected on load.
    joblib.dump(
        {
            **provenance,
            "full_pipeline": splits.full_pipeline,
            "quantum_pipeline": splits.quantum_pipeline,
            "feature_names_full": splits.feature_names_full,
            "feature_names_selected": splits.feature_names_selected,
            "angle_scale_range": cfg.preprocessing.angle_scale_range,
            "profile": profile,
            "shap": explanation,
            "include_quantum": include_quantum,
            "caveat": splits.subset_metadata["caveat"],
        },
        out / "preprocessing_bundle.joblib",
    )
    print(f"Saved {len(report['models'])} models and report in {out}.", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--require-real", action="store_true")
    parser.add_argument("--output", default=os.getenv("QFRAUDX_MODELS_DIR", "artifacts/models"))
    parser.add_argument("--database")
    args = parser.parse_args()
    run_fair_quantum_comparison(
        args.config,
        args.output,
        synthetic=args.synthetic,
        require_real=args.require_real,
        db_path=args.database,
    )
