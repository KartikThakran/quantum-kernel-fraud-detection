"""Tests for Phase 3: Qiskit zz_feature_map, fidelity kernel properties, caching, and Q-SVM."""

from __future__ import annotations

import numpy as np
from qiskit.quantum_info import Statevector, state_fidelity

from qfraudx.config import AppConfig
from qfraudx.data import load_dataset, prepare_fraud_splits
from qfraudx.models.quantum import (
    FidelityQuantumKernelEngine,
    build_zz_feature_map,
    train_and_evaluate_quantum_svm,
    validate_kernel_matrix,
)


def test_zz_feature_map_structure() -> None:
    qc = build_zz_feature_map(n_qubits=4, reps=2, entanglement="linear")
    assert qc.num_qubits == 4
    assert qc.num_parameters == 4
    assert qc.depth() > 0


def test_kernel_matches_qiskit_state_fidelity_and_properties() -> None:
    rng = np.random.default_rng(42)
    X_train = rng.uniform(-np.pi, np.pi, size=(10, 4))
    X_test = rng.uniform(-np.pi, np.pi, size=(5, 4))

    engine = FidelityQuantumKernelEngine(n_qubits=4, reps=2, entanglement="linear")
    K_train = engine.compute_kernel_matrix(X_train)
    assert engine.circuit_simulations_count == 10

    # Computing K_test_train must reuse all 10 cached training statevectors
    K_test = engine.compute_kernel_matrix(X_test, X_train)
    assert engine.circuit_simulations_count == 15

    # Validate matrix dimensions, symmetry, unit diagonal, [0,1] range, and PSD
    val_train = validate_kernel_matrix(K_train, is_square_train=True)
    assert val_train.shape == (10, 10)
    assert val_train.is_finite
    assert val_train.in_unit_interval
    assert val_train.is_symmetric
    assert val_train.diagonal_all_ones
    assert val_train.is_psd

    val_test = validate_kernel_matrix(K_test, is_square_train=False)
    assert val_test.shape == (5, 10)
    assert val_test.is_finite
    assert val_test.in_unit_interval

    # Cross-check against Qiskit's direct state_fidelity function
    qc = build_zz_feature_map(n_qubits=4, reps=2, entanglement="linear")
    sv_test0 = Statevector.from_instruction(qc.assign_parameters(X_test[0]))
    sv_train2 = Statevector.from_instruction(qc.assign_parameters(X_train[2]))
    expected_fid = state_fidelity(sv_test0, sv_train2)
    np.testing.assert_allclose(K_test[0, 2], expected_fid, atol=1e-10)


def test_quantum_svm_trains_reproduces_and_has_no_test_leakage(
    default_config: AppConfig,
) -> None:
    bundle = load_dataset(default_config.data, random_seed=42, prefer_real=False)
    splits = prepare_fraud_splits(bundle.df, default_config)

    # Use a compact slice for fast unit test execution
    X_tr = splits.X_train_subset[:60]
    y_tr = splits.y_train_subset[:60]
    X_te = splits.X_test_subset[:30]
    y_te = splits.y_test_subset[:30]

    res1 = train_and_evaluate_quantum_svm(X_tr, y_tr, X_te, y_te, config=default_config)
    res2 = train_and_evaluate_quantum_svm(X_tr, y_tr, X_te + 1.5, y_te, config=default_config)

    m1 = res1.metrics
    assert res1.K_train_train.shape == (60, 60)
    assert res1.K_test_train.shape == (30, 60)
    assert 0.0 <= m1.pr_auc <= 1.0
    assert 0.0 <= m1.roc_auc <= 1.0
    assert 0.0 <= m1.f1 <= 1.0
    assert m1.tn + m1.fp + m1.fn + m1.tp == 30
    assert res1.circuit_info["n_qubits"] == 4
    assert res1.circuit_info["reps"] == 2

    # Mutating X_test must not leak into training kernel, tuned C, or threshold
    np.testing.assert_allclose(res1.K_train_train, res2.K_train_train)
    assert res1.best_params == res2.best_params
    assert res1.threshold == res2.threshold
    assert res1.cv_pr_auc == res2.cv_pr_auc
