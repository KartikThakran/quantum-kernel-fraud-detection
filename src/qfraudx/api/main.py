"""FastAPI application entry point for Q-FraudX.

Run locally via:
    uvicorn qfraudx.api.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from qfraudx import __version__
from qfraudx.api.schemas import (
    ClassicalPredictRequest,
    DatasetProfile,
    GlobalShapResponse,
    HealthResponse,
    IndividualShapResponse,
    ModelComparisonResponse,
    ModelsResponse,
    PredictionResponse,
    QuantumLabResponse,
    QuantumPredictRequest,
    SensitivityResponse,
)
from qfraudx.api.service import (
    FraudPredictionService,
    InputValidationError,
    ModelUnavailableError,
)
from qfraudx.logging_utils import get_logger

logger = get_logger(__name__)


def create_app(
    artifacts_dir: str | Path | None = None,
    db_path: str | Path | None = None,
) -> FastAPI:
    """Create and configure the Q-FraudX FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.prediction_service = FraudPredictionService(
            artifacts_dir=artifacts_dir or os.getenv("QFRAUDX_MODELS_DIR", "artifacts/models"),
            db_path=db_path or os.getenv("QFRAUDX_DB_PATH", "artifacts/qfraudx.db"),
        )
        yield

    app = FastAPI(
        title="Q-FraudX API",
        description=(
            "Hybrid Quantum-Classical Financial Fraud Detection REST API. "
            "Exposes classical baselines (Logistic Regression, RBF-SVM, Random Forest) "
            "and a simulated Qiskit Quantum-Kernel SVM feasibility model."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @app.exception_handler(ModelUnavailableError)
    async def handle_model_unavailable(
        _request: Request, exc: ModelUnavailableError
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(InputValidationError)
    async def handle_input_validation(_request: Request, exc: InputValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Invalid request. Check field names, numeric ranges and required values."
            },
        )

    @app.exception_handler(sqlite3.Error)
    async def database_error(_request: Request, exc: sqlite3.Error):
        logger.warning("Database read failed (%s)", type(exc).__name__)
        return JSONResponse(
            status_code=503, content={"detail": "History is temporarily unavailable."}
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled API error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check server logs for details."},
        )

    def get_service(request: Request) -> FraudPredictionService:
        return request.app.state.prediction_service

    service_dependency = Depends(get_service)

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health(service: FraudPredictionService = service_dependency) -> HealthResponse:
        """Check API readiness, loaded models, and SQLite connection."""
        return service.health(version=__version__)

    @app.get("/models", response_model=ModelsResponse, tags=["Models"])
    def list_models(
        service: FraudPredictionService = service_dependency,
    ) -> ModelsResponse:
        """List available classical and quantum models with metrics and caveats."""
        return service.list_models()

    @app.post("/predict/classical", response_model=PredictionResponse, tags=["Predictions"])
    def predict_classical(
        payload: ClassicalPredictRequest,
        service: FraudPredictionService = service_dependency,
    ) -> PredictionResponse:
        """Run fraud prediction using a trained classical baseline model."""
        return service.predict_classical(
            model_key=payload.model_name,
            features=payload.features,
        )

    @app.post("/predict/quantum", response_model=PredictionResponse, tags=["Predictions"])
    def predict_quantum(
        payload: QuantumPredictRequest,
        service: FraudPredictionService = service_dependency,
    ) -> PredictionResponse:
        """Run fraud prediction using the simulated Qiskit Quantum-Kernel SVM."""
        return service.predict_quantum(features=payload.features)

    @app.get("/experiments", tags=["Experiments"])
    def list_experiments(
        limit: int = Query(default=50, ge=1, le=200),
        dataset_source: str | None = Query(default=None),
        service: FraudPredictionService = service_dependency,
    ) -> list[dict[str, Any]]:
        """List stored benchmark experiment records from SQLite."""
        return service.get_experiments(limit=limit, dataset_source=dataset_source)

    @app.get("/predictions", tags=["Experiments"])
    def list_predictions(
        limit: int = Query(default=50, ge=1, le=200),
        service: FraudPredictionService = service_dependency,
    ) -> list[dict[str, Any]]:
        """List recent non-sensitive prediction metadata logs from SQLite."""
        return service.get_predictions(limit=limit)

    @app.get("/models/comparison", response_model=ModelComparisonResponse, tags=["Models"])
    def model_comparison(
        service: FraudPredictionService = service_dependency,
    ) -> ModelComparisonResponse:
        """Return full-feature classical metrics separately from matched subset metrics."""
        return service.get_model_comparison()

    @app.get("/explain/shap", response_model=GlobalShapResponse, tags=["Explainability"])
    def global_shap(
        service: FraudPredictionService = service_dependency,
    ) -> GlobalShapResponse:
        """Return Random Forest global SHAP importances and sample test presets."""
        return service.get_global_shap_and_samples()

    @app.post("/explain/individual", response_model=IndividualShapResponse, tags=["Explainability"])
    def individual_shap(
        payload: QuantumPredictRequest,
        service: FraudPredictionService = service_dependency,
    ) -> IndividualShapResponse:
        """Explain a single validated transaction with Random Forest SHAP TreeExplainer."""
        return service.explain_individual_transaction(features=payload.features)

    @app.get("/quantum/lab", response_model=QuantumLabResponse, tags=["Quantum"])
    def quantum_lab(
        service: FraudPredictionService = service_dependency,
    ) -> QuantumLabResponse:
        """Return simulated zz_feature_map circuit info, timings, and sample kernel slice."""
        return service.get_quantum_lab_info()

    @app.get("/dataset", response_model=DatasetProfile, tags=["Experiments"])
    def dataset(service: FraudPredictionService = service_dependency):
        """Training summaries and partition counts. No raw rows."""
        return service.dataset_profile()

    @app.post("/explain/quantum", response_model=SensitivityResponse, tags=["Explainability"])
    def sensitivity(
        payload: QuantumPredictRequest, service: FraudPredictionService = service_dependency
    ):
        """Change one encoded angle at a time and return the signed margin difference."""
        return service.quantum_sensitivity(payload.features)

    return app


app = create_app()
