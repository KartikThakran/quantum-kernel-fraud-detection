"""SQLite storage for reproducible experiment tracking.

Why this exists:
    Comparing classical and quantum runs across seeds, datasets, and kernel
    configurations requires an auditable experiment log. SQLite stores only
    aggregate metrics, hyperparameters, and timing metadata — never raw
    cardholder or sensitive transaction records.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentRecord:
    """Single logged model run within a benchmark group."""

    run_group_id: str
    dataset_source: str
    is_synthetic: bool
    random_seed: int
    model_name: str
    feature_set: str
    n_train: int
    n_test: int
    n_features: int
    train_fraud_count: int
    test_fraud_count: int
    kernel_config: dict[str, Any] | None
    best_params: dict[str, Any]
    threshold: float
    precision: float
    recall: float
    f1: float
    pr_auc: float
    roc_auc: float
    tn: int
    fp: int
    fn: int
    tp: int
    kernel_time_sec: float
    fit_time_sec: float
    predict_time_sec: float
    caveat: str


@dataclass(frozen=True)
class PredictionLogRecord:
    """Non-sensitive prediction metadata logged from API inference."""

    endpoint: str
    model_name: str
    predicted_class: int
    score_type: str
    score_value: float
    threshold: float
    latency_ms: float


class SQLiteExperimentStore:
    """Lightweight SQLite store for Q-FraudX experiment metadata."""

    def __init__(self, db_path: str | Path = "artifacts/qfraudx.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def available(self) -> bool:
        try:
            with closing(self._connect()) as conn:
                conn.execute("SELECT id FROM experiments LIMIT 1")
                conn.execute("SELECT id FROM prediction_logs LIMIT 1")
            return True
        except sqlite3.Error:
            return False

    def init_db(self) -> None:
        """Create experiments table if it does not already exist."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_group_id TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    dataset_source TEXT NOT NULL,
                    is_synthetic INTEGER NOT NULL,
                    random_seed INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    feature_set TEXT NOT NULL,
                    n_train INTEGER NOT NULL,
                    n_test INTEGER NOT NULL,
                    n_features INTEGER NOT NULL,
                    train_fraud_count INTEGER NOT NULL,
                    test_fraud_count INTEGER NOT NULL,
                    kernel_config_json TEXT,
                    best_params_json TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    precision REAL NOT NULL,
                    recall REAL NOT NULL,
                    f1 REAL NOT NULL,
                    pr_auc REAL NOT NULL,
                    roc_auc REAL NOT NULL,
                    tn INTEGER NOT NULL,
                    fp INTEGER NOT NULL,
                    fn INTEGER NOT NULL,
                    tp INTEGER NOT NULL,
                    kernel_time_sec REAL NOT NULL,
                    fit_time_sec REAL NOT NULL,
                    predict_time_sec REAL NOT NULL,
                    caveat TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at_utc TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    predicted_class INTEGER NOT NULL,
                    score_type TEXT NOT NULL,
                    score_value REAL NOT NULL,
                    threshold REAL NOT NULL,
                    latency_ms REAL NOT NULL
                )
                """
            )
            conn.commit()

    def log_experiment(self, record: ExperimentRecord) -> int:
        """Insert an experiment record and return its SQLite row ID."""
        now_utc = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                """
                INSERT INTO experiments (
                    run_group_id, created_at_utc, dataset_source, is_synthetic,
                    random_seed, model_name, feature_set, n_train, n_test,
                    n_features, train_fraud_count, test_fraud_count,
                    kernel_config_json, best_params_json, threshold,
                    precision, recall, f1, pr_auc, roc_auc,
                    tn, fp, fn, tp, kernel_time_sec, fit_time_sec,
                    predict_time_sec, caveat
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_group_id,
                    now_utc,
                    record.dataset_source,
                    int(record.is_synthetic),
                    record.random_seed,
                    record.model_name,
                    record.feature_set,
                    record.n_train,
                    record.n_test,
                    record.n_features,
                    record.train_fraud_count,
                    record.test_fraud_count,
                    json.dumps(record.kernel_config) if record.kernel_config else None,
                    json.dumps(record.best_params),
                    record.threshold,
                    record.precision,
                    record.recall,
                    record.f1,
                    record.pr_auc,
                    record.roc_auc,
                    record.tn,
                    record.fp,
                    record.fn,
                    record.tp,
                    record.kernel_time_sec,
                    record.fit_time_sec,
                    record.predict_time_sec,
                    record.caveat,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def list_experiments(
        self,
        limit: int = 50,
        dataset_source: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch recent experiment records ordered newest first."""
        query = "SELECT * FROM experiments"
        params: list[Any] = []
        if dataset_source is not None:
            query += " WHERE dataset_source = ?"
            params.append(dataset_source)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with closing(self._connect()) as conn, conn:
            rows = conn.execute(query, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["is_synthetic"] = bool(item["is_synthetic"])
            item["kernel_config"] = (
                json.loads(item["kernel_config_json"]) if item["kernel_config_json"] else None
            )
            item["best_params"] = json.loads(item["best_params_json"])
            results.append(item)
        return results

    def log_prediction(self, record: PredictionLogRecord) -> int:
        """Insert non-sensitive prediction metadata and return its SQLite row ID."""
        now_utc = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_logs (
                    created_at_utc, endpoint, model_name, predicted_class,
                    score_type, score_value, threshold, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_utc,
                    record.endpoint,
                    record.model_name,
                    int(record.predicted_class),
                    record.score_type,
                    float(record.score_value),
                    float(record.threshold),
                    float(record.latency_ms),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def list_predictions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch recent non-sensitive prediction logs ordered newest first."""
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
