"""Tests for Phase 4: FastAPI endpoints, Pydantic validation, missing artifacts, and SQLite logs."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from qfraudx.api.main import create_app
from qfraudx.config import AppConfig
from qfraudx.data import load_dataset, prepare_fraud_splits
from qfraudx.models import (
    save_model_artifact,
    train_and_evaluate_classical_models,
    train_and_evaluate_quantum_svm,
)
from qfraudx.storage import SQLiteExperimentStore


@pytest.fixture()
def populated_api_env(
    tmp_path: Path, default_config: AppConfig
) -> tuple[Path, Path, dict[str, float]]:
    """Create lightweight trained classical + quantum artifacts in tmp_path for fast API tests."""
    artifacts_dir = tmp_path / "models"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test_api.db"

    bundle = load_dataset(default_config.data, random_seed=42, prefer_real=False)
    splits = prepare_fraud_splits(bundle.df, default_config)

    # Train classical baselines on a small slice for fast test setup
    classical = train_and_evaluate_classical_models(
        splits.X_train_full[:240],
        splits.y_train_full[:240],
        splits.X_test_full[:80],
        splits.y_test_full[:80],
        config=default_config,
        feature_set="full",
        cv_folds=2,
    )
    for trained in classical.values():
        save_model_artifact(
            trained,
            output_dir=artifacts_dir,
            dataset_source=bundle.source,
            is_synthetic=bundle.is_synthetic,
            feature_names=splits.feature_names_full,
        )

    # Train Q-SVM on a compact 40/20 slice for fast test setup
    X_q_tr = splits.X_train_subset[:40]
    y_q_tr = splits.y_train_subset[:40]
    X_q_te = splits.X_test_subset[:20]
    y_q_te = splits.y_test_subset[:20]
    q_res = train_and_evaluate_quantum_svm(
        X_q_tr, y_q_tr, X_q_te, y_q_te, config=default_config, cv_folds=2
    )

    joblib.dump(
        {
            "full_pipeline": splits.full_pipeline,
            "quantum_pipeline": splits.quantum_pipeline,
            "feature_names_full": splits.feature_names_full,
            "feature_names_selected": splits.feature_names_selected,
            "angle_scale_range": default_config.preprocessing.angle_scale_range,
            "dataset_source": bundle.source,
            "is_synthetic": bundle.is_synthetic,
        },
        artifacts_dir / "preprocessing_bundle.joblib",
    )
    joblib.dump(
        {
            "estimator": q_res.estimator,
            "X_train_subset": X_q_tr,
            "threshold": q_res.threshold,
            "score_type": "decision_function",
            "feature_names": splits.feature_names_selected,
            "circuit_info": q_res.circuit_info,
        },
        artifacts_dir / "quantum_kernel_svm_subset_4f.joblib",
    )
    (artifacts_dir / "quantum_kernel_svm_subset_4f_meta.json").write_text(
        json.dumps(
            {
                "model_name": q_res.model_name,
                "dataset_source": bundle.source,
                "is_synthetic": bundle.is_synthetic,
                "threshold": q_res.threshold,
                "metrics": q_res.metrics.to_dict(),
                "circuit_info": q_res.circuit_info,
                "caveat": "Small feasibility subset; cannot establish real-world superiority.",
            }
        ),
        encoding="utf-8",
    )

    sample_row = bundle.df.drop(columns=["Class"]).iloc[0].to_dict()
    sample_features = {str(k): float(v) for k, v in sample_row.items()}
    return artifacts_dir, db_path, sample_features


def test_missing_artifacts_returns_503_and_degraded_health(tmp_path: Path) -> None:
    app = create_app(
        artifacts_dir=tmp_path / "nonexistent_models",
        db_path=tmp_path / "empty.db",
    )
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "degraded"
        assert body["preprocessing_loaded"] is False
        assert body["quantum_available"] is False

        assert client.get("/models").status_code == 503
        assert (
            client.post(
                "/predict/classical",
                json={"model_name": "random_forest", "features": {"V1": 0.1}},
            ).status_code
            == 503
        )
        assert client.post("/predict/quantum", json={"features": {"V1": 0.1}}).status_code == 503


def test_api_health_models_and_predictions(
    populated_api_env: tuple[Path, Path, dict[str, float]],
) -> None:
    artifacts_dir, db_path, sample_features = populated_api_env
    app = create_app(artifacts_dir=artifacts_dir, db_path=db_path)

    with TestClient(app) as client:
        # 1. Health
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["quantum_available"] is True

        # 2. Models list
        m = client.get("/models")
        assert m.status_code == 200
        m_data = m.json()
        assert len(m_data["models"]) == 4
        assert len(m_data["expected_raw_features"]) == len(sample_features)

        # 3. Classical Random Forest -> calibrated/tree probability
        rf_resp = client.post(
            "/predict/classical",
            json={"model_name": "random_forest", "features": sample_features},
        )
        assert rf_resp.status_code == 200
        rf_data = rf_resp.json()
        assert rf_data["score_type"] == "probability"
        assert 0.0 <= rf_data["fraud_probability"] <= 1.0
        assert rf_data["decision_score"] is None
        assert "Top SHAP drivers" in rf_data["explanation"]

        # 4. Classical RBF-SVM -> uncalibrated decision_function (never disguised as probability)
        svm_resp = client.post(
            "/predict/classical",
            json={"model_name": "rbf_svm", "features": sample_features},
        )
        assert svm_resp.status_code == 200
        svm_data = svm_resp.json()
        assert svm_data["score_type"] == "uncalibrated_decision_function"
        assert svm_data["fraud_probability"] is None
        assert isinstance(svm_data["decision_score"], float)

        # 5. Quantum-Kernel SVM
        q_resp = client.post("/predict/quantum", json={"features": sample_features})
        assert q_resp.status_code == 200
        q_data = q_resp.json()
        assert q_data["model_type"] == "quantum"
        assert q_data["score_type"] == "uncalibrated_decision_function"
        assert q_data["fraud_probability"] is None
        assert isinstance(q_data["decision_score"], float)
        assert q_data["is_synthetic"] is True

    # 6. Verify SQLite logged 3 predictions without storing raw feature values
    logs = SQLiteExperimentStore(db_path).list_predictions(limit=10)
    assert len(logs) == 3
    assert {row["endpoint"] for row in logs} == {"/predict/classical", "/predict/quantum"}


def test_api_input_validation_rejects_bad_payloads(
    populated_api_env: tuple[Path, Path, dict[str, float]],
) -> None:
    artifacts_dir, db_path, sample_features = populated_api_env
    app = create_app(artifacts_dir=artifacts_dir, db_path=db_path)

    with TestClient(app) as client:
        # Missing one feature
        missing_one = dict(sample_features)
        missing_one.pop("Amount")
        r1 = client.post(
            "/predict/classical",
            json={"model_name": "random_forest", "features": missing_one},
        )
        assert r1.status_code == 422
        assert str(artifacts_dir) not in r1.text  # Never leak internal paths

        # Extra unexpected feature
        extra_one = dict(sample_features)
        extra_one["ExtraCol"] = 1.0
        r2 = client.post("/predict/quantum", json={"features": extra_one})
        assert r2.status_code == 422

        # NaN / Infinity via raw JSON string
        nan_payload = dict(sample_features)
        nan_payload["V1"] = "NaN"
        r3 = client.post(
            "/predict/classical",
            json={"model_name": "logistic_regression", "features": nan_payload},
        )
        assert r3.status_code == 422

        # Boolean value rejected
        bool_payload = dict(sample_features)
        bool_payload["V1"] = True
        r4 = client.post("/predict/quantum", json={"features": bool_payload})
        assert r4.status_code == 422

        # Unknown model name
        r5 = client.post(
            "/predict/classical",
            json={"model_name": "xgboost", "features": sample_features},
        )
        assert r5.status_code == 422
