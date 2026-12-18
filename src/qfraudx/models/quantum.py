"""Genuine Qiskit quantum feature map, fidelity quantum kernel, and Q-SVM.

Why this exists:
    This module replaces the classical RBF similarity function with a genuine
    quantum circuit overlap (fidelity):
        K_Q(x, z) = |<phi(x) | phi(z)>|^2
    where |phi(x)> = U_ZZ(x)|0>^n is prepared by Qiskit's functional
    `zz_feature_map` and simulated via Qiskit's exact `Statevector` simulator.

    To avoid redundant circuit simulations on a MacBook Air M1, each unique
    training input state is cached and reused across
    K_train_train and K_test_train matrix construction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from qfraudx.config import AppConfig
from qfraudx.logging_utils import get_logger
from qfraudx.models.base import (
    EvaluationResult,
    compute_classification_metrics,
    select_optimal_threshold_f1,
    tune_on_validation,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class KernelValidationReport:
    """Numerical and structural checks on a computed quantum kernel matrix."""

    shape: tuple[int, int]
    is_finite: bool
    in_unit_interval: bool
    is_symmetric: bool | None
    diagonal_all_ones: bool | None
    min_eigenvalue: float | None
    is_psd: bool | None


@dataclass
class TrainedQuantumSVM:
    """Trained Quantum-Kernel SVM paired with kernel metadata and test metrics."""

    model_name: str
    estimator: SVC
    best_params: dict[str, Any]
    threshold: float
    metrics: EvaluationResult
    cv_pr_auc: float
    kernel_train_time_sec: float
    kernel_test_time_sec: float
    circuit_info: dict[str, Any]
    K_train_train: np.ndarray
    K_test_train: np.ndarray


def build_zz_feature_map(
    n_qubits: int = 4,
    reps: int = 2,
    entanglement: str = "linear",
) -> QuantumCircuit:
    """Create a parameterized ZZ feature map using Qiskit's current functional API."""
    if n_qubits < 2:
        raise ValueError("n_qubits must be >= 2 for entangling ZZ feature maps.")
    return zz_feature_map(
        feature_dimension=n_qubits,
        reps=reps,
        entanglement=entanglement,
    )


def validate_kernel_matrix(
    K: np.ndarray,
    is_square_train: bool = True,
    atol: float = 1e-8,
) -> KernelValidationReport:
    """Verify mathematical properties of a fidelity kernel matrix."""
    if K.ndim != 2 or not K.size:
        raise ValueError("Expected a non-empty 2-D kernel matrix")
    is_finite = bool(np.isfinite(K).all())
    in_unit_interval = bool((K >= -atol).all() and (K <= 1.0 + atol).all())

    if not is_square_train:
        return KernelValidationReport(
            shape=K.shape,
            is_finite=is_finite,
            in_unit_interval=in_unit_interval,
            is_symmetric=None,
            diagonal_all_ones=None,
            min_eigenvalue=None,
            is_psd=None,
        )

    if K.shape[0] != K.shape[1]:
        raise ValueError(f"Training kernel matrix must be square, got shape {K.shape}.")

    is_symmetric = bool(np.allclose(K, K.T, atol=atol, rtol=0))
    diagonal_all_ones = bool(np.allclose(np.diag(K), 1.0, atol=atol, rtol=0))
    eigvals = np.linalg.eigvalsh(0.5 * (K + K.T)) if is_finite else np.array([-np.inf])
    min_eig = float(np.min(eigvals))
    is_psd = bool(min_eig >= -atol)

    return KernelValidationReport(
        shape=K.shape,
        is_finite=is_finite,
        in_unit_interval=in_unit_interval,
        is_symmetric=is_symmetric,
        diagonal_all_ones=diagonal_all_ones,
        min_eigenvalue=min_eig,
        is_psd=is_psd,
    )


class FidelityQuantumKernelEngine:
    """Exact statevector quantum fidelity kernel with per-sample circuit caching."""

    def __init__(
        self,
        n_qubits: int = 4,
        reps: int = 2,
        entanglement: str = "linear",
    ) -> None:
        self.n_qubits = n_qubits
        self.reps = reps
        self.entanglement = entanglement
        self.feature_map = build_zz_feature_map(
            n_qubits=n_qubits,
            reps=reps,
            entanglement=entanglement,
        )
        # Cache simulated Statevector arrays keyed by exact input tuple
        self._statevector_cache: dict[tuple[float, ...], np.ndarray] = {}
        self.circuit_simulations_count: int = 0

    def circuit_metadata(self) -> dict[str, Any]:
        """Return circuit resource details for transparent experiment logging."""
        return {
            "feature_map": "zz_feature_map",
            "n_qubits": self.n_qubits,
            "reps": self.reps,
            "entanglement": self.entanglement,
            "simulation_mode": "statevector",
            "circuit_depth": int(self.feature_map.depth()),
            "gate_counts": {str(k): int(v) for k, v in self.feature_map.count_ops().items()},
            "circuit_simulations": int(self.circuit_simulations_count),
        }

    def _simulate_statevector(self, x: np.ndarray, cache: bool = True) -> np.ndarray:
        """Simulate |phi(x)> via Qiskit Statevector.from_instruction, using cache."""
        if len(x) != self.n_qubits:
            raise ValueError(
                f"Expected {self.n_qubits} features for {self.n_qubits}-qubit circuit, got {len(x)}."
            )
        key = tuple(map(float, x))
        if key not in self._statevector_cache:
            bound_circuit = self.feature_map.assign_parameters(x)
            sv = Statevector.from_instruction(bound_circuit)
            self.circuit_simulations_count += 1
            if not cache or len(self._statevector_cache) >= 512:
                return sv.data
            self._statevector_cache[key] = np.asarray(sv.data, dtype=np.complex128)
        return self._statevector_cache[key]

    def _encode_batch(self, X: np.ndarray, cache: bool = True) -> np.ndarray:
        """Return complex statevector matrix of shape (N, 2^n_qubits)."""
        if X.ndim != 2 or len(X) == 0 or X.shape[1] != self.n_qubits or not np.isfinite(X).all():
            raise ValueError("Expected finite, non-empty input with one column per qubit.")
        return np.vstack([self._simulate_statevector(row, cache) for row in X])

    def compute_kernel_matrix(
        self,
        X_left: np.ndarray,
        X_right: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute K[i, j] = |<phi(X_left[i]) | phi(X_right[j])>|^2."""
        psi_left = self._encode_batch(X_left, cache=X_right is None)
        if X_right is None:
            psi_right = psi_left
            is_square_self = True
        else:
            psi_right = self._encode_batch(X_right)
            is_square_self = False

        # Fidelity between statevectors: |<psi_left | psi_right>|^2
        overlaps = psi_left.conj() @ psi_right.T
        K = np.abs(overlaps) ** 2
        if (
            not np.isfinite(K).all()
            or np.max(K) > 1 + 1e-8
            or (is_square_self and not np.allclose(np.diag(K), 1, atol=1e-8, rtol=0))
        ):
            raise ValueError("Invalid state normalization or fidelity")
        K = np.clip(K, 0.0, 1.0)

        if is_square_self:
            # Enforce exact symmetry and unit diagonal against floating-point jitter
            K = 0.5 * (K + K.T)
            np.fill_diagonal(K, 1.0)

        return K


def train_and_evaluate_quantum_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: AppConfig,
    feature_set: str = "subset_4f",
    cv_folds: int = 3,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> TrainedQuantumSVM:
    """Compute quantum kernel matrices, tune C on validation scores, and evaluate Q-SVM."""
    qcfg = config.quantum_model
    seed = config.project.random_seed

    engine = FidelityQuantumKernelEngine(
        n_qubits=qcfg.n_qubits,
        reps=qcfg.reps,
        entanglement=qcfg.entanglement,
    )

    t_ktrain_start = time.perf_counter()
    K_train_train = engine.compute_kernel_matrix(X_train)
    kernel_train_time = time.perf_counter() - t_ktrain_start

    train_val = validate_kernel_matrix(K_train_train, is_square_train=True)
    if not (
        train_val.is_psd
        and train_val.in_unit_interval
        and train_val.is_finite
        and train_val.is_symmetric
        and train_val.diagonal_all_ones
    ):
        raise ValueError(f"Training quantum kernel validation failed: {train_val}")

    # The joint runner passes an independent validation block. Legacy calls use OOF.
    t_fit_start = time.perf_counter()
    min_class_count = int(min(np.sum(y_train == 0), np.sum(y_train == 1)))
    effective_folds = max(2, min(cv_folds, min_class_count))
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)

    candidate_cs = sorted({0.5, float(qcfg.svm_c), 5.0})
    validation_kernel_time = 0.0
    if validation is not None:
        X_val, y_val = validation
        start = time.perf_counter()
        K_val = engine.compute_kernel_matrix(X_val, X_train)
        validation_kernel_time = time.perf_counter() - start
        t_fit_start = time.perf_counter()
        final_qsvm, params, best_cv_pr_auc, threshold = tune_on_validation(
            SVC(kernel="precomputed", class_weight="balanced", random_state=seed),
            {"C": candidate_cs},
            K_train_train,
            y_train,
            (K_val, y_val),
        )
        best_c = params["C"]
    else:
        if min_class_count < 2:
            raise ValueError("Cross-validation needs at least two examples per class")
        best_c = float(qcfg.svm_c)
        best_cv_pr_auc = -1.0
        best_oof_scores = np.zeros(len(y_train), dtype=float)

        for c_val in candidate_cs:
            oof_scores = np.zeros(len(y_train), dtype=float)
            for tr_idx, va_idx in cv.split(X_train, y_train):
                K_tr = K_train_train[np.ix_(tr_idx, tr_idx)]
                K_va = K_train_train[np.ix_(va_idx, tr_idx)]
                clf = SVC(
                    kernel="precomputed",
                    C=c_val,
                    class_weight="balanced",
                    random_state=seed,
                )
                clf.fit(K_tr, y_train[tr_idx])
                oof_scores[va_idx] = clf.decision_function(K_va)

            cv_pr_auc = float(average_precision_score(y_train, oof_scores))
            if cv_pr_auc > best_cv_pr_auc:
                best_cv_pr_auc = cv_pr_auc
                best_c = c_val
                best_oof_scores = oof_scores

        threshold = select_optimal_threshold_f1(y_train, best_oof_scores)

        final_qsvm = SVC(
            kernel="precomputed",
            C=best_c,
            class_weight="balanced",
            random_state=seed,
        )
        final_qsvm.fit(K_train_train, y_train)
    fit_time = time.perf_counter() - t_fit_start

    # Compute K_test_train and evaluate on held-out X_test once
    t_ktest_start = time.perf_counter()
    K_test_train = engine.compute_kernel_matrix(X_test, X_train)
    kernel_test_time = time.perf_counter() - t_ktest_start

    test_val = validate_kernel_matrix(K_test_train, is_square_train=False)
    if not (test_val.is_finite and test_val.in_unit_interval):
        raise ValueError(f"Testing quantum kernel validation failed: {test_val}")

    t_pred_start = time.perf_counter()
    test_scores = np.asarray(final_qsvm.decision_function(K_test_train), dtype=float).ravel()
    predict_time = time.perf_counter() - t_pred_start

    metrics = compute_classification_metrics(
        model_name="Quantum-Kernel SVM",
        feature_set=feature_set,
        y_true=y_test,
        scores=test_scores,
        threshold=threshold,
        fit_time_sec=fit_time,
        predict_time_sec=predict_time,
    )

    logger.info(
        "[%s | Quantum-Kernel SVM] PR-AUC=%.4f | ROC-AUC=%.4f | F1=%.4f | "
        "Recall=%.4f | Precision=%.4f | K_train=%.3fs | K_test=%.3fs | fit=%.3fs",
        feature_set,
        metrics.pr_auc,
        metrics.roc_auc,
        metrics.f1,
        metrics.recall,
        metrics.precision,
        kernel_train_time,
        kernel_test_time,
        fit_time,
    )

    return TrainedQuantumSVM(
        model_name="Quantum-Kernel SVM",
        estimator=final_qsvm,
        best_params={"C": best_c, "kernel": "quantum_fidelity_zz"},
        threshold=threshold,
        metrics=metrics,
        cv_pr_auc=best_cv_pr_auc,
        kernel_train_time_sec=kernel_train_time,
        kernel_test_time_sec=kernel_test_time,
        circuit_info={
            **engine.circuit_metadata(),
            "minimum_eigenvalue": train_val.min_eigenvalue,
            "training_shape": list(K_train_train.shape),
            "test_shape": list(K_test_train.shape),
            "validation_kernel_sec": validation_kernel_time,
            "training_kernel_sec": kernel_train_time,
            "test_kernel_sec": kernel_test_time,
        },
        K_train_train=K_train_train,
        K_test_train=K_test_train,
    )
