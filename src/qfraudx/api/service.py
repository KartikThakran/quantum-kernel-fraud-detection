"""Inference service managing loaded artifacts, preprocessing, and SQLite logging."""

from __future__ import annotations

import json
import os
import pickle
import sqlite3
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from qfraudx.api.schemas import (
    GlobalShapResponse,
    HealthResponse,
    IndividualShapResponse,
    ModelComparisonResponse,
    ModelInfo,
    ModelsResponse,
    PredictionResponse,
    QuantumLabResponse,
    ShapContributionItem,
)
from qfraudx.logging_utils import get_logger
from qfraudx.models.explainability import (
    explain_random_forest_individual,
)
from qfraudx.models.quantum import FidelityQuantumKernelEngine, build_zz_feature_map
from qfraudx.storage import PredictionLogRecord, SQLiteExperimentStore

logger = get_logger(__name__)


class ModelUnavailableError(RuntimeError):
    """Raised when a requested model or preprocessing artifact is missing."""


class InputValidationError(ValueError):
    """Raised when input feature names or dimensions do not match training schema."""


class FraudPredictionService:
    """Loads saved Q-FraudX models once and serves validated predictions."""

    CLASSICAL_KEYS = ("logistic_regression", "rbf_svm", "random_forest")

    def __init__(
        self,
        artifacts_dir: str | Path = "artifacts/models",
        db_path: str | Path = "artifacts/qfraudx.db",
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.public_demo = os.environ.get("QFRAUDX_PUBLIC_DEMO") == "1"
        self.db_path = Path(db_path)
        self.preprocessing: dict[str, Any] | None = None
        self.classical_models: dict[str, dict[str, Any]] = {}
        self.classical_meta: dict[str, dict[str, Any]] = {}
        self.quantum_model: dict[str, Any] | None = None
        self.quantum_meta: dict[str, Any] | None = None
        self.quantum_engine: FidelityQuantumKernelEngine | None = None
        self.store: SQLiteExperimentStore | None = None
        self.subsets = []
        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load preprocessing pipelines, trained models, and initialize SQLite."""
        self.preprocessing = None
        self.classical_models.clear()
        self.classical_meta.clear()
        self.quantum_model = None
        self.quantum_meta = None
        self.quantum_engine = None

        self.subsets = []
        try:
            self._read_models()
        except (
            OSError,
            ValueError,
            ImportError,
            KeyError,
            TypeError,
            AttributeError,
            IndexError,
            EOFError,
            pickle.UnpicklingError,
        ) as exc:
            logger.error(
                "Could not load a consistent model set (%s). Retrain locally.", type(exc).__name__
            )
            self.preprocessing = None
            self.classical_models.clear()
            self.classical_meta.clear()
            self.quantum_engine = self.quantum_model = self.quantum_meta = None
            self.subsets = []
        try:
            self.store = SQLiteExperimentStore(self.db_path)
        except (OSError, sqlite3.Error) as exc:  # pragma: no cover - defensive DB init guard
            logger.warning("SQLite store initialization failed: %s", type(exc).__name__)
            self.store = None

    def _read_models(self):
        prep_path = self.artifacts_dir / "preprocessing_bundle.joblib"
        if not prep_path.exists():
            return
        prep = joblib.load(prep_path)
        self.preprocessing = prep
        if self.public_demo and not prep["is_synthetic"]:
            raise ValueError("Public demos require synthetic artifacts")
        run = prep.get("run_group_id")
        dim = len(prep["feature_names_selected"])
        subset = f"subset_{dim}f"

        def read(stem, names):
            path = self.artifacts_dir / f"{stem}.joblib"
            meta_path = self.artifacts_dir / f"{stem}_meta.json"
            if not path.exists() and not meta_path.exists() and not run:
                return None, None
            bundle = joblib.load(path)
            meta = json.loads(meta_path.read_text())
            if (
                bundle.get("run_group_id") != run
                or meta.get("run_group_id", meta.get("extra", {}).get("run_group_id")) != run
                or bundle["feature_names"] != names
                or meta["dataset_source"] != prep["dataset_source"]
                or meta["is_synthetic"] != prep["is_synthetic"]
                or bundle["threshold"] != meta["threshold"]
            ):
                raise ValueError("Inconsistent model bundle")
            return bundle, meta

        for key in self.CLASSICAL_KEYS:
            full, meta = read(f"{key}_full", prep["feature_names_full"])
            if full:
                self.classical_models[key] = full
                self.classical_meta[key] = meta
            sub, meta = read(f"{key}_{subset}", prep["feature_names_selected"])
            if sub:
                self.subsets.append(
                    ModelInfo(
                        model_key=f"{key}_{subset}",
                        model_name=meta["model_name"],
                        model_type="classical",
                        feature_set=subset,
                        n_input_features=dim,
                        score_type="probability"
                        if sub["score_type"] == "predict_proba"
                        else "uncalibrated_decision_function",
                        threshold=sub["threshold"],
                        dataset_source=meta["dataset_source"],
                        is_synthetic=meta["is_synthetic"],
                        metrics=meta["metrics"],
                    )
                )
        if prep.get("include_quantum", True):
            self.quantum_model, self.quantum_meta = read(
                f"quantum_kernel_svm_{subset}", prep["feature_names_selected"]
            )
            if self.quantum_model:
                info = self.quantum_model["circuit_info"]
                self.quantum_engine = FidelityQuantumKernelEngine(
                    info["n_qubits"], info["reps"], info["entanglement"]
                )
                if info["n_qubits"] != dim or self.quantum_model["estimator"].n_features_in_ != len(
                    self.quantum_model["X_train_subset"]
                ):
                    raise ValueError("Quantum dimensions do not match")

    def dataset_profile(self):
        if not self.preprocessing or not self.preprocessing.get("profile"):
            raise ModelUnavailableError("No dataset summary. Run the current benchmark first.")
        return self.preprocessing["profile"]

    def health(self, version: str) -> HealthResponse:
        loaded = list(self.classical_models.keys())
        if self.quantum_model is not None:
            loaded.append("quantum_kernel_svm")
        prep_ok = self.preprocessing is not None
        db_ok = self.store is not None and self.store.available()
        status = (
            "ok"
            if (prep_ok and len(self.classical_models) == len(self.CLASSICAL_KEYS) and db_ok)
            else "degraded"
        )
        return HealthResponse(
            status=status,
            service="Q-FraudX API",
            version=version,
            preprocessing_loaded=prep_ok,
            loaded_models=loaded,
            quantum_available=self.quantum_model is not None and prep_ok,
            database_connected=db_ok,
            prediction_logging=db_ok and not self.public_demo,
        )

    def list_models(self) -> ModelsResponse:
        if self.preprocessing is None:
            raise ModelUnavailableError(
                "Model artifacts are not loaded. Run the training benchmark pipeline first."
            )
        expected_features = list(self.preprocessing["feature_names_full"])
        items: list[ModelInfo] = []

        for key, meta in self.classical_meta.items():
            bundle = self.classical_models[key]
            score_type = (
                "probability"
                if bundle["score_type"] == "predict_proba"
                else "uncalibrated_decision_function"
            )
            caveats = []
            if meta.get("is_synthetic"):
                caveats.append("Trained on synthetic fallback data; not real financial findings.")
            if score_type == "uncalibrated_decision_function":
                caveats.append("Outputs uncalibrated decision_function score, not a probability.")

            items.append(
                ModelInfo(
                    model_key=key,
                    model_name=meta["model_name"],
                    model_type="classical",
                    feature_set=meta["metrics"]["feature_set"],
                    n_input_features=len(bundle["feature_names"]),
                    score_type=score_type,
                    threshold=float(bundle["threshold"]),
                    dataset_source=meta["dataset_source"],
                    is_synthetic=bool(meta["is_synthetic"]),
                    metrics=meta["metrics"],
                    caveats=caveats,
                )
            )

        if self.quantum_model is not None and self.quantum_meta is not None:
            q_caveats = [
                self.quantum_meta.get(
                    "caveat",
                    "Small feasibility subset; cannot establish real-world superiority.",
                ),
                "Outputs uncalibrated decision_function score, not a probability.",
            ]
            if self.quantum_meta.get("is_synthetic"):
                q_caveats.append("Trained on synthetic fallback data; not real financial findings.")

            items.append(
                ModelInfo(
                    model_key="quantum_kernel_svm",
                    model_name=self.quantum_meta["model_name"],
                    model_type="quantum",
                    feature_set=self.quantum_meta["metrics"]["feature_set"],
                    n_input_features=len(self.quantum_model["feature_names"]),
                    score_type="uncalibrated_decision_function",
                    threshold=float(self.quantum_model["threshold"]),
                    dataset_source=self.quantum_meta["dataset_source"],
                    is_synthetic=bool(self.quantum_meta["is_synthetic"]),
                    metrics={
                        **self.quantum_meta["metrics"],
                        "kernel_time_sec": self.quantum_meta.get("kernel_time_sec"),
                    },
                    caveats=q_caveats,
                )
            )

        return ModelsResponse(expected_raw_features=expected_features, models=items)

    def _order_and_validate_raw_features(self, features: dict[str, float]) -> np.ndarray:
        """Enforce exact training feature names and ordering without refitting."""
        if self.preprocessing is None:
            raise ModelUnavailableError(
                "Preprocessing artifacts are unavailable. Cannot transform request features."
            )
        expected: list[str] = list(self.preprocessing["feature_names_full"])
        expected_set = set(expected)
        provided_set = set(features.keys())

        missing = sorted(expected_set - provided_set)
        unexpected = sorted(provided_set - expected_set)
        if missing or unexpected:
            raise InputValidationError(
                f"Expected exactly {len(expected)} named features. See /models."
            )

        ordered_row = np.array([[features[name] for name in expected]], dtype=float)
        return ordered_row

    def _log_prediction_safely(
        self,
        endpoint: str,
        model_name: str,
        predicted_class: int,
        score_type: str,
        score_value: float,
        threshold: float,
        latency_ms: float,
    ) -> None:
        if self.store is None or self.public_demo:
            return
        try:
            self.store.log_prediction(
                PredictionLogRecord(
                    endpoint=endpoint,
                    model_name=model_name,
                    predicted_class=predicted_class,
                    score_type=score_type,
                    score_value=score_value,
                    threshold=threshold,
                    latency_ms=latency_ms,
                )
            )
        except (OSError, sqlite3.Error) as exc:  # pragma: no cover - defensive DB guard
            logger.warning("Failed to log prediction metadata: %s", type(exc).__name__)

    def predict_classical(self, model_key: str, features: dict[str, float]) -> PredictionResponse:
        t0 = time.perf_counter()
        if self.preprocessing is None or model_key not in self.classical_models:
            raise ModelUnavailableError(
                f"Classical model '{model_key}' is unavailable. Run the training pipeline first."
            )

        X_raw = self._order_and_validate_raw_features(features)
        X_scaled = self.preprocessing["full_pipeline"].transform(X_raw)

        bundle = self.classical_models[model_key]
        meta = self.classical_meta[model_key]
        estimator = bundle["estimator"]
        threshold = float(bundle["threshold"])

        if bundle["score_type"] == "predict_proba":
            prob = float(estimator.predict_proba(X_scaled)[0, 1])
            pred_class = 1 if prob >= threshold else 0
            score_type = "probability"
            fraud_prob: float | None = prob
            decision_score: float | None = None
            raw_score = prob

            explanation = f"{meta['model_name']} class-1 estimate {prob:.4f} vs threshold {threshold:.4f}. Class weighting can affect calibration."
            if model_key == "random_forest":
                # Add concise SHAP TreeExplainer top drivers for Random Forest
                expl = explain_random_forest_individual(
                    estimator,
                    X_scaled,
                    list(bundle["feature_names"]),
                    sample_index=0,
                )
                top3 = ", ".join(
                    f"{c.feature_name} ({c.shap_value:+.3f})" for c in expl.contributions[:3]
                )
                explanation += f" Top SHAP drivers: {top3}."
        else:
            dec = float(np.asarray(estimator.decision_function(X_scaled)).ravel()[0])
            pred_class = 1 if dec >= threshold else 0
            score_type = "uncalibrated_decision_function"
            fraud_prob = None
            decision_score = dec
            raw_score = dec
            explanation = (
                f"{meta['model_name']} produced an uncalibrated decision_function score of "
                f"{dec:+.4f} vs. threshold {threshold:+.4f} (not a probability)."
            )

        caveats: list[str] = []
        if meta.get("is_synthetic"):
            caveats.append("Model was trained on synthetic fallback data, not real transactions.")
        if score_type == "uncalibrated_decision_function":
            caveats.append(
                "Decision score is uncalibrated and should not be interpreted as probability."
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._log_prediction_safely(
            endpoint="/predict/classical",
            model_name=meta["model_name"],
            predicted_class=pred_class,
            score_type=score_type,
            score_value=raw_score,
            threshold=threshold,
            latency_ms=latency_ms,
        )

        return PredictionResponse(
            model_name=meta["model_name"],
            model_type="classical",
            predicted_class=1 if pred_class == 1 else 0,
            predicted_label="Fraud" if pred_class == 1 else "Normal",
            score_type=score_type,  # type: ignore[arg-type]
            fraud_probability=fraud_prob,
            decision_score=decision_score,
            threshold=threshold,
            dataset_source=meta["dataset_source"],
            is_synthetic=bool(meta["is_synthetic"]),
            explanation=explanation,
            caveats=caveats,
        )

    def get_experiments(
        self, limit: int = 50, dataset_source: str | None = None
    ) -> list[dict[str, Any]]:
        if self.store is None:
            raise ModelUnavailableError("Experiment database is currently unavailable.")
        return self.store.list_experiments(
            limit=limit, dataset_source="synthetic" if self.public_demo else dataset_source
        )

    def get_predictions(self, limit: int = 50) -> list[dict[str, Any]]:
        if self.public_demo:
            return []
        if self.store is None:
            raise ModelUnavailableError("Experiment database is currently unavailable.")
        return self.store.list_predictions(limit=limit)

    def get_model_comparison(self) -> ModelComparisonResponse:
        if self.preprocessing is None or not self.classical_meta:
            raise ModelUnavailableError(
                "Model artifacts are not loaded. Run the benchmark pipelines first."
            )

        full_models = [m for m in self.list_models().models if m.model_type == "classical"]
        subset_models = [
            *self.subsets,
            *[m for m in self.list_models().models if m.model_type == "quantum"],
        ]
        return ModelComparisonResponse(
            dataset_source=self.preprocessing["dataset_source"],
            is_synthetic=self.preprocessing["is_synthetic"],
            full_feature_models=full_models,
            subset_models=subset_models,
            caveats=[
                self.preprocessing.get(
                    "caveat", "Historical diagnostic. Retrain before comparing models."
                ),
                "Compare models only within a cohort. The training rows and input dimensions differ.",
            ],
        )

    def get_global_shap_and_samples(self) -> GlobalShapResponse:
        if (
            not self.preprocessing
            or "shap" not in self.preprocessing
            or "random_forest" not in self.classical_models
        ):
            raise ModelUnavailableError("No saved SHAP summary. Run the current benchmark first.")
        report = dict(self.preprocessing["shap"])
        provenance = {k: self.preprocessing[k] for k in ("dataset_source", "is_synthetic")}
        if not provenance["is_synthetic"]:
            report.update(sample_explanation=None, sample_presets=[])
        elif report["sample_explanation"]:
            report["sample_explanation"] = {**report["sample_explanation"], **provenance}
        return GlobalShapResponse(model_name="Random Forest", **provenance, **report)

    def explain_individual_transaction(self, features: dict[str, float]) -> IndividualShapResponse:
        if self.preprocessing is None or "random_forest" not in self.classical_models:
            raise ModelUnavailableError(
                "Random Forest artifact is unavailable for SHAP explanations."
            )

        X_raw = self._order_and_validate_raw_features(features)
        X_scaled = self.preprocessing["full_pipeline"].transform(X_raw)
        rf_bundle = self.classical_models["random_forest"]
        rf_meta = self.classical_meta["random_forest"]

        indiv = explain_random_forest_individual(
            rf_bundle["estimator"],
            X_scaled,
            list(rf_bundle["feature_names"]),
            sample_index=0,
        )
        return IndividualShapResponse(
            sample_label="Custom Transaction Input",
            base_value=indiv.base_value,
            predicted_fraud_prob=indiv.predicted_fraud_prob,
            dataset_source=rf_meta["dataset_source"],
            is_synthetic=bool(rf_meta["is_synthetic"]),
            contributions=[
                ShapContributionItem(
                    feature_name=c.feature_name,
                    feature_value=None,
                    shap_value=c.shap_value,
                )
                for c in indiv.contributions
            ],
        )

    def get_quantum_lab_info(self) -> QuantumLabResponse:
        if self.quantum_model is None or self.quantum_meta is None:
            raise ModelUnavailableError("Quantum-Kernel SVM artifact is unavailable.")

        cinfo = self.quantum_model["circuit_info"]
        qc = build_zz_feature_map(
            n_qubits=int(cinfo["n_qubits"]),
            reps=int(cinfo["reps"]),
            entanglement=str(cinfo["entanglement"]),
        )
        diagram_text = str(qc.decompose().draw(output="text", fold=100))

        # Compute a tiny 12x12 fidelity kernel slice from saved training subset for visualization
        X_slice = self.quantum_model["X_train_subset"][:12]
        engine = FidelityQuantumKernelEngine(
            n_qubits=int(cinfo["n_qubits"]),
            reps=int(cinfo["reps"]),
            entanglement=str(cinfo["entanglement"]),
        )
        K_slice = engine.compute_kernel_matrix(X_slice)

        return QuantumLabResponse(
            available=True,
            circuit_info=cinfo,
            circuit_diagram_text=diagram_text,
            kernel_time_sec=float(self.quantum_meta.get("kernel_time_sec", 0.0)),
            fit_time_sec=float(self.quantum_meta["metrics"]["fit_time_sec"]),
            dataset_source=self.quantum_meta["dataset_source"],
            is_synthetic=bool(self.quantum_meta["is_synthetic"]),
            caveat=self.quantum_meta.get(
                "caveat",
                "Small feasibility experiment; does not demonstrate quantum advantage.",
            ),
            sample_kernel_matrix=[[round(float(v), 4) for v in row] for row in K_slice],
            sample_labels=list(range(len(X_slice))),
        )

    def quantum_sensitivity(self, features):
        """Measure local response to one small angle change per dimension."""
        if not self.preprocessing or not self.quantum_model or not self.quantum_engine:
            raise ModelUnavailableError("Quantum model unavailable.")
        row = self._order_and_validate_raw_features(features)
        low, high = self.preprocessing["angle_scale_range"]
        x = np.clip(self.preprocessing["quantum_pipeline"].transform(row)[0], low, high)
        step = (high - low) * 0.01
        delta = np.where(x + step <= high, step, -step)
        rows = np.vstack([x, x + np.diag(delta)])
        gram = self.quantum_engine.compute_kernel_matrix(rows, self.quantum_model["X_train_subset"])
        scores = self.quantum_model["estimator"].decision_function(gram)
        return {
            "score": float(scores[0]),
            "effects": [
                {"feature": name, "angle_change": float(d), "score_change": float(v)}
                for name, d, v in zip(
                    self.preprocessing["feature_names_selected"], delta, scores[1:] - scores[0]
                )
            ],
        }

    def predict_quantum(self, features: dict[str, float]) -> PredictionResponse:
        t0 = time.perf_counter()
        if (
            self.preprocessing is None
            or self.quantum_model is None
            or self.quantum_meta is None
            or self.quantum_engine is None
        ):
            raise ModelUnavailableError(
                "Quantum-Kernel SVM artifact is unavailable. Run the quantum benchmark pipeline first."
            )

        X_raw = self._order_and_validate_raw_features(features)
        X_4f = self.preprocessing["quantum_pipeline"].transform(X_raw)
        low, high = self.preprocessing["angle_scale_range"]
        X_4f = np.clip(X_4f, low, high)

        X_train_sub = self.quantum_model["X_train_subset"]
        K_new = self.quantum_engine.compute_kernel_matrix(X_4f, X_train_sub)

        estimator = self.quantum_model["estimator"]
        threshold = float(self.quantum_model["threshold"])
        dec = float(np.asarray(estimator.decision_function(K_new)).ravel()[0])
        pred_class = 1 if dec >= threshold else 0

        cinfo = self.quantum_model["circuit_info"]
        explanation = (
            f"Quantum-Kernel SVM ({cinfo['n_qubits']} qubits, zz_feature_map reps={cinfo['reps']}, "
            f"statevector) produced an uncalibrated decision_function score of {dec:+.4f} vs. "
            f"threshold {threshold:+.4f}."
        )
        caveats = [
            self.quantum_meta.get(
                "caveat",
                "Small feasibility model; cannot establish real-world superiority.",
            ),
            "Decision score is uncalibrated and should not be interpreted as probability.",
        ]
        if self.quantum_meta.get("is_synthetic"):
            caveats.append("Model was trained on synthetic fallback data, not real transactions.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._log_prediction_safely(
            endpoint="/predict/quantum",
            model_name=self.quantum_meta["model_name"],
            predicted_class=pred_class,
            score_type="uncalibrated_decision_function",
            score_value=dec,
            threshold=threshold,
            latency_ms=latency_ms,
        )

        return PredictionResponse(
            model_name=self.quantum_meta["model_name"],
            model_type="quantum",
            predicted_class=1 if pred_class == 1 else 0,
            predicted_label="Fraud" if pred_class == 1 else "Normal",
            score_type="uncalibrated_decision_function",
            fraud_probability=None,
            decision_score=dec,
            threshold=threshold,
            dataset_source=self.quantum_meta["dataset_source"],
            is_synthetic=bool(self.quantum_meta["is_synthetic"]),
            explanation=explanation,
            caveats=caveats,
        )
