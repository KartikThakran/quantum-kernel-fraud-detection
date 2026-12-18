"""Shared pytest fixtures for Q-FraudX."""

from __future__ import annotations

import pytest

from qfraudx.config import AppConfig, load_config


@pytest.fixture()
def default_config() -> AppConfig:
    """Return validated default application configuration."""
    return load_config("configs/default.yaml")


@pytest.fixture(scope="session")
def benchmark_dir(tmp_path_factory):
    from qfraudx.pipelines.run_quantum_benchmark import run_fair_quantum_comparison

    path = tmp_path_factory.mktemp("benchmark")
    run_fair_quantum_comparison(artifacts_dir=path, synthetic=True, db_path=path / "history.db")
    return path
