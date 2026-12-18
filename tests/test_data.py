"""Tests for Phase 1: config, data loading, validation, and leakage-free preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qfraudx.config import AppConfig, DataConfig, SyntheticDataConfig, load_config
from qfraudx.data.loader import generate_synthetic_fraud_data, load_dataset
from qfraudx.data.preprocessor import prepare_fraud_splits
from qfraudx.data.validator import validate_fraud_dataframe


def test_load_default_config() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg.quantum_model.n_qubits == 4
    assert cfg.preprocessing.n_selected_features == 4
    assert cfg.quantum_model.reps == 2
    assert cfg.quantum_model.feature_map == "zz_feature_map"
    assert cfg.quantum_subset.n_train == 160
    assert cfg.quantum_subset.n_test == 80


def test_synthetic_data_is_deterministic() -> None:
    syn_cfg = SyntheticDataConfig(n_samples=300, n_features=10, fraud_ratio=0.1)
    df1 = generate_synthetic_fraud_data(syn_cfg, random_seed=42)
    df2 = generate_synthetic_fraud_data(syn_cfg, random_seed=42)
    df3 = generate_synthetic_fraud_data(syn_cfg, random_seed=99)

    pd.testing.assert_frame_equal(df1, df2)
    assert not df1.equals(df3)
    assert "Class" in df1.columns
    assert "Amount" in df1.columns
    assert (df1["Amount"] > 0).all()


def test_load_dataset_prefers_real_csv_when_present(tmp_path: Path) -> None:
    syn_cfg = SyntheticDataConfig(n_samples=120, n_features=6, fraud_ratio=0.15)
    sample_df = generate_synthetic_fraud_data(syn_cfg, random_seed=7)
    csv_path = tmp_path / "creditcard.csv"
    sample_df.to_csv(csv_path, index=False)

    data_cfg = DataConfig(raw_csv_path=csv_path, synthetic=syn_cfg)
    real_bundle = load_dataset(data_cfg, random_seed=7, prefer_real=True)
    assert real_bundle.source == "kaggle_creditcard"
    assert real_bundle.provenance == "local_csv"
    assert real_bundle.sha256 is not None
    assert real_bundle.is_synthetic is False
    assert len(real_bundle.df) == 120

    missing_cfg = DataConfig(raw_csv_path=tmp_path / "missing.csv", synthetic=syn_cfg)
    syn_bundle = load_dataset(missing_cfg, random_seed=7, prefer_real=True)
    assert syn_bundle.source == "synthetic"
    assert syn_bundle.is_synthetic is True


def test_validator_catches_bad_inputs_and_warns_on_missing() -> None:
    # Empty DataFrame
    assert not validate_fraud_dataframe(pd.DataFrame()).is_valid

    # Missing target column
    bad_target = pd.DataFrame({"V1": [1.0, 2.0], "Amount": [10.0, 20.0]})
    report_missing = validate_fraud_dataframe(bad_target)
    assert not report_missing.is_valid
    assert any("Class" in err for err in report_missing.errors)

    # Non-binary target and infinite feature
    bad_vals = pd.DataFrame({"V1": [1.0, np.inf, 3.0], "Class": [0, 1, 2]})
    report_bad = validate_fraud_dataframe(bad_vals)
    assert not report_bad.is_valid
    assert len(report_bad.errors) >= 2

    # Valid with missing feature values -> valid + warning
    syn_cfg = SyntheticDataConfig(n_samples=100, n_features=6, fraud_ratio=0.1)
    df = generate_synthetic_fraud_data(syn_cfg, random_seed=42)
    df.loc[0, "V1"] = np.nan
    report_ok = validate_fraud_dataframe(df)
    assert report_ok.is_valid
    assert report_ok.missing_counts == {"V1": 1}
    assert len(report_ok.warnings) == 1


def test_prepare_fraud_splits_shapes_bounds_and_imputation(default_config: AppConfig) -> None:
    bundle = load_dataset(default_config.data, random_seed=42, prefer_real=False)
    df = bundle.df.copy()
    # Inject a few missing values to verify train-only median imputation works
    df.loc[0, "V1"] = np.nan
    df.loc[5, "Amount"] = np.nan

    splits = prepare_fraud_splits(df, default_config, evaluation="historical")

    assert not np.isnan(splits.X_train_full).any()
    assert not np.isnan(splits.X_test_full).any()
    assert not np.isnan(splits.X_train_reduced).any()
    assert not np.isnan(splits.X_test_reduced).any()

    # Check exact 4-feature / 160-train / 80-test subset contract
    assert splits.X_train_subset.shape == (160, 4)
    assert splits.X_test_subset.shape == (80, 4)
    assert len(splits.feature_names_selected) == 4

    # Check verified fraud counts in both splits
    assert (
        splits.subset_metadata["train_class_counts"][1]
        >= default_config.quantum_subset.min_train_fraud
    )
    assert (
        splits.subset_metadata["test_class_counts"][1]
        >= default_config.quantum_subset.min_test_fraud
    )

    # Check angle scaling bounds [-pi, pi]
    low, high = default_config.preprocessing.angle_scale_range
    assert splits.X_train_reduced.min() >= low - 1e-9
    assert splits.X_train_reduced.max() <= high + 1e-9
    assert splits.X_test_reduced.min() >= low - 1e-9
    assert splits.X_test_reduced.max() <= high + 1e-9


def test_prepare_fraud_splits_has_zero_data_leakage(default_config: AppConfig) -> None:
    """Prove that mutating test-row values does NOT alter transformed training features."""
    bundle = load_dataset(default_config.data, random_seed=42, prefer_real=False)
    df_clean = bundle.df.copy()
    splits_clean = prepare_fraud_splits(df_clean, default_config)

    # Identify exact test indices produced by the same stratified split
    from sklearn.model_selection import train_test_split

    _, test_idx = train_test_split(
        np.arange(len(df_clean)),
        test_size=default_config.data.test_size,
        stratify=df_clean["Class"],
        random_state=default_config.project.random_seed,
    )

    df_perturbed = df_clean.copy()
    df_perturbed.loc[test_idx, "V1"] = 999999.0
    df_perturbed.loc[test_idx, "Amount"] = 500000.0
    splits_perturbed = prepare_fraud_splits(df_perturbed, default_config)

    np.testing.assert_allclose(splits_clean.X_train_full, splits_perturbed.X_train_full)
    np.testing.assert_allclose(splits_clean.X_train_reduced, splits_perturbed.X_train_reduced)
    np.testing.assert_allclose(splits_clean.X_train_subset, splits_perturbed.X_train_subset)


def test_extreme_imbalance_subset_flags_base_rate_shift(default_config: AppConfig) -> None:
    """Verify minimum fraud representation works and flags base_rate_shifted when needed."""
    # ~1% fraud over 4000 rows => 160 * 0.01 = 1.6 natural fraud < min_train_fraud=16
    syn_cfg = SyntheticDataConfig(n_samples=4000, n_features=12, fraud_ratio=0.015)
    df = generate_synthetic_fraud_data(syn_cfg, random_seed=11)
    splits = prepare_fraud_splits(df, default_config, evaluation="historical")

    assert splits.subset_metadata["base_rate_shifted"] is True
    assert (
        splits.subset_metadata["train_class_counts"][1]
        == default_config.quantum_subset.min_train_fraud
    )
    assert (
        splits.subset_metadata["test_class_counts"][1]
        == default_config.quantum_subset.min_test_fraud
    )


def test_temporal_integrity_and_training_only_fit(default_config):
    df = generate_synthetic_fraud_data(SyntheticDataConfig(fraud_ratio=0.12))
    df["Time"] = np.arange(len(df)) // 3
    df = (
        pd.concat([df, df.iloc[[7]]], ignore_index=True)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )
    split = prepare_fraud_splits(df, default_config)
    ids = split.indices
    assert split.profile["duplicates"] == split.profile["repeated_inputs"] == 1
    for left, right in [("pool", "validation"), ("validation", "test")]:
        assert df.Time.iloc[ids[left]].max() < df.Time.iloc[ids[right]].min()
        assert set(ids[left]).isdisjoint(ids[right])
    assert split.quantum_pipeline["scaler"].n_samples_seen_ == len(ids["subset_train"])
    changed = df.copy()
    changed.loc[ids["validation"], "V3"] += 50000
    other = prepare_fraud_splits(changed, default_config, evaluation="natural")
    np.testing.assert_array_equal(split.X_train_subset, other.X_train_subset)
    np.testing.assert_array_equal(split.X_train_full, other.X_train_full)


def test_invalid_csv_labels_and_time(tmp_path, default_config):
    path = tmp_path / "malformed.csv"
    path.write_text("V1,V1,Class\n1,2,0\n")
    with pytest.raises(ValueError, match="unique"):
        load_dataset(DataConfig(raw_csv_path=path))
    for df in (
        pd.DataFrame({"V1": [1, 2], "Class": [0, "invalid"]}),
        pd.DataFrame({"Time": [1, np.nan], "Amount": [-1, 4], "Class": [0, 1]}),
    ):
        with pytest.raises(ValueError, match="validation"):
            prepare_fraud_splits(df, default_config)


def test_label_blind_evaluation_and_training_cap(default_config):
    default_config.data.max_train = 500
    default_config.quantum_subset.max_evaluation = 200
    df = generate_synthetic_fraud_data(SyntheticDataConfig(fraud_ratio=0.12))
    df["Time"] = np.arange(len(df))
    split = prepare_fraud_splits(df, default_config)
    assert len(split.y_train_full) == 500
    for part in ("validation", "test"):
        idx = split.indices[part]
        assert len(idx) == 400
        np.testing.assert_array_equal(split.indices["subset_" + part], idx[::2])
