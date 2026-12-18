"""HTTP client communicating with the Q-FraudX FastAPI backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx2 as httpx


@dataclass(frozen=True)
class ApiResult:
    """Uniform wrapper for HTTP calls so UI handles errors without crashing."""

    ok: bool
    data: Any = None
    error: str = ""
    status_code: int | None = None


class QFraudXApiClient:
    """Thin HTTP client wrapping Q-FraudX FastAPI endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout_sec: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.transport = transport

    def _request(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> ApiResult:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(
                timeout=self.timeout_sec,
                transport=self.transport,
            ) as client:
                resp = client.request(method=method, url=url, json=json_body, params=params)
        except httpx.TimeoutException:
            return ApiResult(
                ok=False,
                error=f"Request to {path} timed out after {self.timeout_sec:.1f}s.",
            )
        except httpx.RequestError as exc:
            return ApiResult(
                ok=False,
                error=f"Cannot reach Q-FraudX API ({type(exc).__name__}).",
            )

        if 200 <= resp.status_code < 300:
            try:
                return ApiResult(ok=True, data=resp.json(), status_code=resp.status_code)
            except ValueError:
                return ApiResult(
                    ok=False,
                    error="Backend returned invalid JSON.",
                    status_code=resp.status_code,
                )

        detail = f"HTTP {resp.status_code}"
        try:
            payload = resp.json()
            if isinstance(payload, dict) and "detail" in payload:
                detail = f"HTTP {resp.status_code}: {payload['detail']}"
        except ValueError:
            pass
        return ApiResult(ok=False, error=detail, status_code=resp.status_code)

    def get_health(self) -> ApiResult:
        return self._request("GET", "/health")

    def get_models(self) -> ApiResult:
        return self._request("GET", "/models")

    def get_model_comparison(self) -> ApiResult:
        return self._request("GET", "/models/comparison")

    def get_experiments(
        self,
        limit: int = 50,
        dataset_source: str | None = None,
    ) -> ApiResult:
        params: dict[str, Any] = {"limit": limit}
        if dataset_source:
            params["dataset_source"] = dataset_source
        return self._request("GET", "/experiments", params=params)

    def get_predictions(self, limit: int = 50) -> ApiResult:
        return self._request("GET", "/predictions", params={"limit": limit})

    def get_global_shap(self) -> ApiResult:
        return self._request("GET", "/explain/shap")

    def explain_individual(self, features: dict[str, float]) -> ApiResult:
        return self._request("POST", "/explain/individual", json_body={"features": features})

    def get_quantum_lab(self) -> ApiResult:
        return self._request("GET", "/quantum/lab")

    def predict_classical(self, model_name: str, features: dict[str, float]) -> ApiResult:
        return self._request(
            "POST",
            "/predict/classical",
            json_body={"model_name": model_name, "features": features},
        )

    def predict_quantum(self, features: dict[str, float]) -> ApiResult:
        return self._request(
            "POST",
            "/predict/quantum",
            json_body={"features": features},
        )

    def get_dataset(self) -> ApiResult:
        return self._request("GET", "/dataset")

    def quantum_sensitivity(self, features: dict[str, float]) -> ApiResult:
        return self._request("POST", "/explain/quantum", json_body={"features": features})
