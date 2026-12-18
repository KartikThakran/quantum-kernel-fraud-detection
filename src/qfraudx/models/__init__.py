"""Classical and quantum fraud detection models, metrics, and explainability."""

from qfraudx.models.base import (
    EvaluationResult,
    compute_classification_metrics,
    get_ranking_scores,
    select_optimal_threshold_f1,
)
from qfraudx.models.classical import (
    TrainedClassicalModel,
    compare_imbalance_strategies,
    load_model_artifact,
    save_model_artifact,
    train_and_evaluate_classical_models,
)
from qfraudx.models.explainability import (
    FeatureContribution,
    GlobalShapSummary,
    IndividualShapExplanation,
    explain_random_forest_global,
    explain_random_forest_individual,
)
from qfraudx.models.quantum import (
    FidelityQuantumKernelEngine,
    KernelValidationReport,
    TrainedQuantumSVM,
    build_zz_feature_map,
    train_and_evaluate_quantum_svm,
    validate_kernel_matrix,
)

__all__ = [
    "EvaluationResult",
    "FeatureContribution",
    "FidelityQuantumKernelEngine",
    "GlobalShapSummary",
    "IndividualShapExplanation",
    "KernelValidationReport",
    "TrainedClassicalModel",
    "TrainedQuantumSVM",
    "build_zz_feature_map",
    "compare_imbalance_strategies",
    "compute_classification_metrics",
    "explain_random_forest_global",
    "explain_random_forest_individual",
    "get_ranking_scores",
    "load_model_artifact",
    "save_model_artifact",
    "select_optimal_threshold_f1",
    "train_and_evaluate_classical_models",
    "train_and_evaluate_quantum_svm",
    "validate_kernel_matrix",
]
