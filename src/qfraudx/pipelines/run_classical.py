"""Run both classical cohorts. The joint runner calls this stage exactly once."""

from __future__ import annotations

from pathlib import Path

from qfraudx.models import save_model_artifact, train_and_evaluate_classical_models


def train_cohort(splits, cfg, subset, output, provenance):
    suffix = "subset" if subset else "full"

    def partition(name):
        return (getattr(splits, f"X_{name}_{suffix}"), getattr(splits, f"y_{name}_{suffix}"))

    names = splits.feature_names_selected if subset else splits.feature_names_full
    feature_set = f"subset_{len(names)}f" if subset else "full"
    results = train_and_evaluate_classical_models(
        *partition("train"),
        *partition("test"),
        config=cfg,
        feature_set=feature_set,
        validation=partition("validation"),
    )
    for model in results.values():
        save_model_artifact(
            model,
            output,
            provenance["dataset_source"],
            provenance["is_synthetic"],
            names,
            extra_metadata={**provenance, **(splits.subset_metadata if subset else {})},
        )
    return results


def run_classical_benchmark(
    config_path: str | Path | None = None, artifacts_dir: str | Path = "artifacts/models"
):
    from qfraudx.pipelines.run_quantum_benchmark import run_fair_quantum_comparison

    return run_fair_quantum_comparison(config_path, artifacts_dir, include_quantum=False)


if __name__ == "__main__":
    run_classical_benchmark()
