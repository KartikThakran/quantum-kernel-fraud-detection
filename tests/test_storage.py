"""Tests for SQLite experiment logging."""

from __future__ import annotations

from pathlib import Path

from qfraudx.storage import ExperimentRecord, SQLiteExperimentStore


def test_sqlite_experiment_store_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "test_experiments.db"
    store = SQLiteExperimentStore(db_path)

    rec = ExperimentRecord(
        run_group_id="grp_001",
        dataset_source="synthetic",
        is_synthetic=True,
        random_seed=42,
        model_name="Quantum-Kernel SVM",
        feature_set="subset_4f",
        n_train=160,
        n_test=80,
        n_features=4,
        train_fraud_count=16,
        test_fraud_count=8,
        kernel_config={"feature_map": "zz_feature_map", "n_qubits": 4, "reps": 2},
        best_params={"C": 1.0},
        threshold=0.15,
        precision=0.5,
        recall=0.6,
        f1=0.545,
        pr_auc=0.52,
        roc_auc=0.81,
        tn=67,
        fp=5,
        fn=3,
        tp=5,
        kernel_time_sec=0.45,
        fit_time_sec=0.05,
        predict_time_sec=0.01,
        caveat="Small 160/80 feasibility subset.",
    )
    row_id = store.log_experiment(rec)
    assert row_id == 1

    rows = store.list_experiments(limit=10, dataset_source="synthetic")
    assert len(rows) == 1
    assert rows[0]["model_name"] == "Quantum-Kernel SVM"
    assert rows[0]["is_synthetic"] is True
    assert rows[0]["kernel_config"]["n_qubits"] == 4
    assert rows[0]["best_params"]["C"] == 1.0
    assert store.list_experiments(limit=10, dataset_source="kaggle_creditcard") == []
