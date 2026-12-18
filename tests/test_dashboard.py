"""Tests for Phase 5: Streamlit client, validation helpers, error handling, and dashboard endpoints."""

from __future__ import annotations

import math

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient

from app.api_client import QFraudXApiClient
from app.components import (
    build_confusion_matrix_figure,
    build_kernel_heatmap,
    build_metrics_comparison_chart,
    build_shap_global_chart,
    build_shap_individual_chart,
)
from app.config import get_dashboard_settings, validate_transaction_features
from qfraudx.api.main import create_app


def test_dashboard_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QFRAUDX_API_URL", raising=False)
    monkeypatch.delenv("QFRAUDX_API_TIMEOUT", raising=False)
    default_s = get_dashboard_settings()
    assert default_s.api_base_url == "http://127.0.0.1:8000"
    assert default_s.request_timeout_sec == 15.0

    monkeypatch.setenv("QFRAUDX_API_URL", "http://127.0.0.1:9001/")
    monkeypatch.setenv("QFRAUDX_API_TIMEOUT", "25")
    custom_s = get_dashboard_settings()
    assert custom_s.api_base_url == "http://127.0.0.1:9001"
    assert custom_s.request_timeout_sec == 25.0


def test_validate_transaction_features() -> None:
    ok, msg = validate_transaction_features({"V1": 0.5, "Amount": 12.3}, ["V1", "Amount"])
    assert ok is True
    assert msg == ""

    for bad in [
        {},
        {"V1": math.nan, "Amount": 1.0},
        {"V1": math.inf, "Amount": 1.0},
        {"V1": True, "Amount": 1.0},
        {"V1": 0.5},  # missing Amount
        {"V1": 0.5, "Amount": 1.0, "Extra": 2.0},  # extra field
    ]:
        valid, err = validate_transaction_features(bad, ["V1", "Amount"])
        assert valid is False
        assert len(err) > 0


def test_api_client_handles_unavailable_timeout_and_http_errors() -> None:
    def raise_connect(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    c_down = QFraudXApiClient(transport=httpx.MockTransport(raise_connect))
    res_down = c_down.get_health()
    assert res_down.ok is False
    assert "Cannot reach Q-FraudX API" in res_down.error

    def raise_timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    c_to = QFraudXApiClient(timeout_sec=2.0, transport=httpx.MockTransport(raise_timeout))
    res_to = c_to.predict_quantum({"V1": 0.1})
    assert res_to.ok is False
    assert "timed out" in res_to.error

    def return_503(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "Model unavailable"})

    c_503 = QFraudXApiClient(transport=httpx.MockTransport(return_503))
    res_503 = c_503.get_models()
    assert res_503.ok is False
    assert res_503.status_code == 503
    assert "Model unavailable" in res_503.error


def test_api_client_parses_real_fastapi_endpoints_and_plotly_charts(
    benchmark_dir, tmp_path
) -> None:
    """Verify full HTTP roundtrip against real saved artifacts + chart builders."""
    with TestClient(create_app(benchmark_dir, tmp_path / "test.db")) as tc:
        # Use FastAPI TestClient's ASGI transport inside QFraudXApiClient
        client = QFraudXApiClient(base_url="http://testserver", transport=tc._transport)

        health = client.get_health()
        assert health.ok and health.data["status"] == "ok"

        comp = client.get_model_comparison()
        assert comp.ok
        assert len(comp.data["subset_models"]) == 4
        assert len(comp.data["full_feature_models"]) == 3

        fig_cmp = build_metrics_comparison_chart(comp.data["subset_models"], "Subset")
        assert len(fig_cmp.data) == 5
        fig_cm = build_confusion_matrix_figure(comp.data["subset_models"][0]["metrics"], "Test CM")
        assert len(fig_cm.data) == 1

        shap_res = client.get_global_shap()
        assert shap_res.ok
        assert len(shap_res.data["feature_importances"]) > 0
        assert len(shap_res.data["sample_presets"]) >= 1
        fig_global = build_shap_global_chart(shap_res.data["feature_importances"])
        assert len(fig_global.data) == 1
        fig_indiv = build_shap_individual_chart(
            shap_res.data["sample_explanation"]["contributions"]
        )
        assert len(fig_indiv.data) == 1

        q_lab = client.get_quantum_lab()
        assert q_lab.ok
        assert q_lab.data["circuit_info"]["n_qubits"] == 4
        fig_k = build_kernel_heatmap(
            q_lab.data["sample_kernel_matrix"], q_lab.data["sample_labels"]
        )
        assert len(fig_k.data) == 1

        # Also test prediction parsing preserving probability vs decision score
        sample_feats = shap_res.data["sample_presets"][0]["features"]
        rf_pred = client.predict_classical("random_forest", sample_feats)
        assert rf_pred.ok and rf_pred.data["score_type"] == "probability"
        assert rf_pred.data["fraud_probability"] is not None
        assert rf_pred.data["decision_score"] is None

        q_pred = client.predict_quantum(sample_feats)
        assert q_pred.ok and q_pred.data["score_type"] == "uncalibrated_decision_function"
        assert q_pred.data["fraud_probability"] is None
        assert isinstance(q_pred.data["decision_score"], float)
