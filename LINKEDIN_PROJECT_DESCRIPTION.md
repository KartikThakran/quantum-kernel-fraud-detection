# Quantum Kernel Learning for Financial Fraud Detection (Q-FraudX)

Built a reproducible Python benchmark comparing a four-qubit Qiskit fidelity kernel with logistic regression, Random Forest and RBF-SVM. Used chronological splits, training-only preprocessing and validation-selected thresholds on anonymized ULB and Worldline card data.

On 8,192 matched test rows with 14 frauds, logistic regression led on average precision (0.5445). RBF-SVM detected six frauds with zero false alarms. The simulated quantum SVM detected one with 352 false alarms. The study documents the limits of a single small comparison.

Developed a FastAPI service and Streamlit dashboard for model comparisons, SHAP explanations of Random Forest errors and local quantum score sensitivity. Added SQLite metadata logging, automated tests and a pinned GitHub Actions workflow.

[Project repository](https://github.com/KartikThakran/quantum-kernel-fraud-detection)
