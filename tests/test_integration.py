"""Cross-layer assertions on a fresh synthetic run with isolated writes."""

import json
import shutil
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from qfraudx.api.main import create_app
from qfraudx.models import (
    FidelityQuantumKernelEngine,
    compute_classification_metrics,
    validate_kernel_matrix,
)


def test_reported_rates_and_curves():
    result = compute_classification_metrics(
        "demo", "full", np.array([0, 0, 1, 1, 1]), np.array([0.1, 0.7, 0.1, 0.8, 0.2]), 0.5, 0, 0
    )
    assert result.fpr == 0.5 and result.fnr == pytest.approx(2 / 3)
    assert set(result.curves) == {"pr", "roc"}
    with pytest.raises(ValueError):
        compute_classification_metrics("demo", "full", np.array([0]), np.array([0.2]), 0.5, 0, 0)


def test_quantum_validation_and_request_cache():
    engine = FidelityQuantumKernelEngine()
    X = np.eye(4)
    engine.compute_kernel_matrix(X)
    for x in (0.4, 0.5, 0.6):
        engine.compute_kernel_matrix(X[:1] * x, X)
    assert len(engine._statevector_cache) == 4
    for invalid in [np.ones((4, 5)), np.empty((0, 4)), np.full((3, 4), np.nan)]:
        with pytest.raises(ValueError):
            engine.compute_kernel_matrix(invalid)
    assert not validate_kernel_matrix(np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1.0]])).is_psd
    assert not validate_kernel_matrix(np.array([[1, np.nan], [1, 1.0]])).is_finite
    with pytest.raises(ValueError):
        validate_kernel_matrix(np.ones((2, 4)))


def test_saved_run_and_api_consistency(benchmark_dir, tmp_path):
    db = tmp_path / "new.db"
    shutil.copy(benchmark_dir / "history.db", db)
    with TestClient(create_app(benchmark_dir, db)) as client:
        assert client.get("/docs").is_success
        assert len(client.get("/openapi.json").json()["paths"]) == 12
        profile = client.get("/dataset").json()
        assert profile["partitions"]["subset_test"] == profile["partitions"]["test"]
        for endpoint in ("experiments", "predictions"):
            assert client.get("/" + endpoint + "?limit=0").status_code == 422
        assert len(client.get("/experiments?dataset_source=synthetic").json()) == 7
        assert not client.get("/experiments?dataset_source=local_csv").json()
        features = client.get("/explain/shap").json()["sample_presets"][0]["features"]
        rf = client.post("/predict/classical", json={"features": features}).json()
        lr = client.post(
            "/predict/classical", json={"features": features, "model_name": "logistic_regression"}
        ).json()
        assert lr["fraud_probability"] is not None and "SHAP" not in lr["explanation"]
        local = client.post("/explain/individual", json={"features": features}).json()
        assert local["base_value"] + sum(
            row["shap_value"] for row in local["contributions"]
        ) == pytest.approx(rf["fraud_probability"], abs=1e-5)
        assert all(c["feature_value"] is None for c in local["contributions"])
        prediction = client.post("/predict/quantum", json={"features": features}).json()
        effects = client.post("/explain/quantum", json={"features": features}).json()
        assert len(effects["effects"]) == 4
        assert effects["score"] == pytest.approx(prediction["decision_score"])
        assert client.get("/quantum/lab").json()["circuit_info"]["minimum_eigenvalue"] >= -1e-8
        logs = client.get("/predictions").json()
        assert len(logs) == 3 and logs[0]["id"] == 3
        assert logs[0]["score_value"] == prediction["decision_score"]
        assert set(logs[0]) == {
            "id",
            "created_at_utc",
            "endpoint",
            "model_name",
            "predicted_class",
            "score_type",
            "score_value",
            "threshold",
            "latency_ms",
        }
        for payload in (
            {"features": features, "private": "hidden_marker"},
            {"features": dict(features, Amount=-10)},
            {"features": dict(features, hidden_marker=1)},
            {"features": dict(features, V5=10**350)},
        ):
            res = client.post("/predict/quantum", json=payload)
            assert res.status_code == 422 and "hidden_marker" not in res.text
        assert (
            client.post(
                "/explain/individual",
                content='{"features":{"x":NaN}}',
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )
        with sqlite3.connect(db) as conn:
            conn.execute("DROP TABLE prediction_logs")
        assert client.get("/predictions").status_code == 503
        assert client.get("/health").json()["status"] == "degraded"
        assert client.post("/predict/classical", json={"features": features}).status_code == 200


def test_inconsistent_or_corrupt_models_fail_closed(benchmark_dir, tmp_path):
    dest = tmp_path / "models"
    shutil.copytree(benchmark_dir, dest)
    path = dest / "rbf_svm_full_meta.json"
    meta = json.loads(path.read_text())
    meta["extra"]["run_group_id"] = "wrong"
    path.write_text(json.dumps(meta))
    for corrupt in (False, True):
        if corrupt:
            (dest / "preprocessing_bundle.joblib").write_bytes(b"invalid")
        with TestClient(create_app(dest, tmp_path / "bad.db")) as client:
            assert client.get("/health").json()["status"] == "degraded"
            assert client.get("/models/comparison").status_code == 503
            assert client.get("/dataset").status_code == 503
            assert client.post("/explain/quantum", json={"features": {"V1": 1}}).status_code == 503


def test_non_synthetic_presets_suppressed(benchmark_dir, tmp_path):
    with TestClient(create_app(benchmark_dir, tmp_path / "test.db")) as client:
        service = client.app.state.prediction_service
        service.preprocessing["is_synthetic"] = False
        report = client.get("/explain/shap").json()
        assert not report["sample_presets"] and report["sample_explanation"] is None


def test_public_demo_disables_prediction_history(benchmark_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("QFRAUDX_PUBLIC_DEMO", "1")
    db = tmp_path / "demo.db"
    with TestClient(create_app(benchmark_dir, db)) as client:
        assert not client.get("/health").json()["prediction_logging"]
        features = client.get("/explain/shap").json()["sample_presets"][0]["features"]
        assert client.post("/predict/classical", json={"features": features}).is_success
        assert client.get("/predictions").json() == []
    with sqlite3.connect(db) as conn:
        assert conn.execute("select count(*) from prediction_logs").fetchone()[0] == 0


def test_streamlit_navigation_and_prediction(benchmark_dir, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from app.api_client import QFraudXApiClient

    db = tmp_path / "demo.db"
    shutil.copy(benchmark_dir / "history.db", db)
    monkeypatch.setenv("QFRAUDX_API_URL", "http://testserver")
    original = QFraudXApiClient._request
    with TestClient(create_app(benchmark_dir, db)) as client:

        def use_transport(self, *args, **kwargs):
            self.transport = client._transport
            return original(self, *args, **kwargs)

        monkeypatch.setattr(QFraudXApiClient, "_request", use_transport)
        app = AppTest.from_file("../app/streamlit_app.py", default_timeout=20).run()
        assert len(app.sidebar.radio[0].options) == 10
        for page in app.sidebar.radio[0].options:
            app.sidebar.radio[0].set_value(page).run()
            assert not app.exception and not app.error, page
            if page == "Fraud prediction":
                next(b for b in app.button if b.label.startswith("Load: Fraud")).click().run()
                next(b for b in app.button if b.label == "Run Fraud Prediction").click().run()
                assert not app.exception and not app.error
                assert (
                    app.session_state["last_predicted_features"]
                    == client.get("/explain/shap").json()["sample_presets"][1]["features"]
                )
            if page == "Explainable AI":
                next(
                    b for b in app.button if b.label == "Measure quantum sensitivity"
                ).click().run()
                assert not app.exception and len(app.dataframe) >= 1
            if page == "Prediction history":
                assert len(app.dataframe[0].value) == 1


def test_independent_validation_reproduces_frozen_decisions(default_config):
    from qfraudx.data import load_dataset, prepare_fraud_splits
    from qfraudx.models import (
        get_ranking_scores,
        select_optimal_threshold_f1,
        train_and_evaluate_classical_models,
        train_and_evaluate_quantum_svm,
    )

    cfg = default_config
    cfg.classical_models.random_forest.n_estimators = 10
    splits = prepare_fraud_splits(load_dataset(cfg.data, prefer_real=False).df, cfg)
    X, y = splits.X_train_subset, splits.y_train_subset
    v, w = splits.X_validation_subset, splits.y_validation_subset
    a, b = splits.X_test_subset, splits.y_test_subset
    assert len(a) == 400 and len(v) == 400

    def fit(test):
        models = train_and_evaluate_classical_models(X, y, test, b, cfg, validation=(v, w))
        models["quantum"] = train_and_evaluate_quantum_svm(X, y, test, b, cfg, validation=(v, w))
        return models

    real, changed = fit(a), fit(a + 0.25)
    kernel = FidelityQuantumKernelEngine()
    for name, result in real.items():
        val = v if name != "quantum" else kernel.compute_kernel_matrix(v, X)
        scores, _ = get_ranking_scores(result.estimator, val)
        assert select_optimal_threshold_f1(w, scores) == pytest.approx(result.threshold)
        assert changed[name].threshold == result.threshold
        assert changed[name].best_params == result.best_params


def test_dashboard_offline_and_private_url(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from app.api_client import ApiResult, QFraudXApiClient
    from app.config import get_dashboard_settings

    monkeypatch.setenv("QFRAUDX_API_URL", "https://example.org/?unwanted=123")
    assert get_dashboard_settings().api_base_url == "http://127.0.0.1:8000"
    monkeypatch.setenv("QFRAUDX_API_URL", "http://offline.invalid")
    monkeypatch.setattr(
        QFraudXApiClient, "_request", lambda *a, **kw: ApiResult(ok=False, error="offline")
    )
    app = AppTest.from_file("../app/streamlit_app.py", default_timeout=10).run()
    assert app.error and not app.exception
    app.sidebar.radio[0].set_value("Prediction history").run()
    assert app.error and not app.exception
