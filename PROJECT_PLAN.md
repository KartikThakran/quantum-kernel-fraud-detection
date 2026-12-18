# Q-FraudX continuation plan

See [baseline audit](PROJECT_AUDIT.md) and [verified checkpoints](PROJECT_STATUS.md).

1. Preserve the baseline and verify the ULB source. Add temporal and seeded validation splits, duplicate handling, descriptive analysis and fit-only transformations.
2. Unify training, select settings and thresholds on validation, verify exact fidelity and evaluate all seven model configurations. Save aggregate evidence and private serving bundles separately.
3. Align SHAP, error analysis, quantum sensitivity, API, SQLite and the existing Streamlit pages to the same experiment. Test failure modes.
4. Verify a fresh installation and CI configuration. Run browser, API and regression checks. Prepare research documentation, deployment instructions, screenshots and portfolio text.
5. Review the exact Git index, licensing and checks before publishing. Verify the remote and CI if available. LinkedIn stays pending owner review.

## Historical design brief

The original proposal below records initial intentions and estimates. It predates the audit. Use the README for commands and EXPERIMENTS.md for measurements.

<details>
<summary>Original implementation roadmap and historical estimates</summary>


**Project Title:** Q-FraudX — Quantum Kernel Learning for Financial Fraud Detection
**Target Hardware:** MacBook Air M1 (8 cores, 8 GB RAM, macOS) — 100% local execution, zero paid APIs/cloud services
**Python Runtime:** Python 3.12 (`/opt/homebrew/bin/python3.12` detected; system `3.9.6` is too old for modern Qiskit/ML dependencies)

---

## 1. Workspace Inspection & Missing Information

### Current State of `PROJECT 1`
- **Directory contents:** Originally empty at project inception. See PROJECT_AUDIT.md for the continuation baseline.
- **Available system tools:** `git` (`/usr/bin/git`), Homebrew (`/opt/homebrew/bin/brew`), Python 3.12.16 (`/opt/homebrew/bin/python3.12`).
- **Not installed:** `uv`, `conda`, `docker` (Docker is optional for the final phase; Python's built-in `venv` works cleanly).

### Missing Information & Decisions Needed Before Coding
1. **Dataset Selection:** Approved — Support **Kaggle Credit Card Fraud Detection** (`data/raw/creditcard.csv`) when present locally, **AND** build a deterministic, reproducible synthetic imbalanced fraud dataset generator so tests, CI, and instant demos run without manual downloads. Synthetic data must always be clearly labeled and never presented as real-world findings.
2. **Third Classical Comparison Model:** Approved — Include **Logistic Regression**, **RBF-SVM**, and **Random Forest** (`RandomForestClassifier` from `scikit-learn`), using `SHAP TreeExplainer` for Random Forest explanations where appropriate.
3. **Quantum Experiment Size & Simulation Mode:** Approved — Start with **4 qubits**, **4 selected input features**, **2 feature-map repetitions** (`reps=2`), using the current Qiskit functional API **`zz_feature_map`** (not the deprecated `ZZFeatureMap` class). Use **exact statevector simulation** as the reproducible default, with shot-based simulation as an optional future experiment. Use **$N_{\text{train}} = 160$** and **$N_{\text{test}} = 80$** as a small feasibility experiment with stratified sampling, verified class counts, and documented minimum fraud representation. Explicitly document why a 160/80 subset cannot establish general real-world superiority.
4. **Python Environment:** Verified `arm64` Apple Silicon (`RELEASE_ARM64_T8103`) with Python `3.12.16` at `/opt/homebrew/bin/python3.12` (alongside macOS system Python `3.9.6`). Create an isolated `.venv` using Python 3.12, pin mutually compatible dependencies, and test imports before proceeding.
5. **Optional Final Stage (Docker & GitHub Actions):** Approved — Include GitHub Actions CI (`pytest`) in Phase 6; Docker remains optional and is added only after the local application and tests pass.

---

## 2. Realistic MVP Definition

The **Minimum Viable Product (MVP)** is an end-to-end, reproducible, honest hybrid quantum-classical fraud detection pipeline that you can run locally in under 2 minutes and walk through step-by-step in an interview:

1. **Reproducible Data Pipeline:** Validates schema, handles missing values, splits into stratified train/test sets *before* any scaling or dimensionality reduction (preventing data leakage), and creates a documented, seeded 160-train / 80-test feasibility subset with verified fraud class counts.
2. **Fair Classical vs. Quantum Benchmark:** Trains Logistic Regression, RBF-SVM, and Random Forest on the **exact same 4 features, splits, and class-weighting** as a **Qiskit Quantum Kernel SVM** (using Qiskit's functional `zz_feature_map(..., reps=2)` + fidelity kernel on 4 qubits). Logs Precision, Recall, F1, PR-AUC, ROC-AUC, Confusion Matrix, and runtime, while clearly documenting why a small feasibility sample cannot prove real-world superiority.
3. **Quantum Science Clarity:** Clear documentation and visual explanations of qubits, superposition, feature mapping, fidelity kernels, and why classical RBF-SVM vs. quantum kernel SVM is a fair apples-to-apples comparison—with zero hype or false claims of "quantum advantage."
4. **API + Storage + UI:**
   - **FastAPI** backend (`/health`, `/predict`, `/experiments`, `/predictions`) with Pydantic validation.
   - **SQLite** database storing experiment metadata and non-sensitive prediction logs (never real payment/PII data).
   - **Streamlit** dashboard with EDA, model comparison charts, PR curves, confusion matrices, `SHAP TreeExplainer` explanations for Random Forest, and a live transaction prediction demo.
5. **Automated Tests:** `pytest` suite covering data validation, zero-leakage preprocessing, quantum kernel mathematical properties (symmetry, unit diagonal, positive semi-definiteness), FastAPI endpoints, and model interfaces.

---

## 3. Proposed Folder Structure

```text
q-fraudx/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Automated pytest + lint checks on push/PR
├── configs/
│   └── default.yaml               # Central reproducible config (seeds, qubits, splits, hyperparams)
├── data/
│   ├── raw/                       # User-placed raw CSV (gitignored)
│   └── processed/                 # Cached splits/subsets (gitignored)
├── docs/
│   ├── quantum_concepts.md        # Beginner-friendly guide: qubits, feature maps, kernels
│   └── screenshots/               # Dashboard/API screenshots for README
├── notebooks/                     # Optional exploratory notebooks (kept clean)
├── src/
│   └── qfraudx/
│       ├── __init__.py
│       ├── config.py              # YAML + Pydantic configuration loader
│       ├── logging_utils.py       # Structured logging setup
│       ├── data/
│       │   ├── loader.py          # CSV ingestion + deterministic synthetic fallback
│       │   ├── validator.py       # Schema, types, missing-value & target checks
│       │   └── preprocessor.py    # Leakage-free scaling, PCA/feature selection, subsetting
│       ├── models/
│       │   ├── base.py            # Common FraudModel interface & metrics evaluator
│       │   ├── classical.py       # LogisticRegression, RBF-SVM, RandomForest + SHAP
│       │   └── quantum.py         # Qiskit FeatureMap, Fidelity Quantum Kernel, Q-SVM
│       ├── storage/
│       │   └── sqlite_store.py    # Experiment runs & prediction history (SQLite)
│       ├── pipelines/
│       │   └── run_experiment.py  # Reproducible end-to-end CLI benchmark runner
│       └── api/
│           ├── main.py            # FastAPI app, lifespan, error handlers
│           └── schemas.py         # Pydantic request/response models
├── app/
│   └── streamlit_app.py           # Interactive Streamlit dashboard (Plotly + SHAP)
├── tests/
│   ├── conftest.py                # Shared fixtures (tiny deterministic dataset)
│   ├── test_data.py               # Ingestion, validation, leakage-free splitting
│   ├── test_quantum_kernel.py     # Symmetry, diagonal=1, PSD, determinism tests
│   ├── test_models.py             # Classical & Q-SVM interfaces and metric calculation
│   ├── test_storage.py            # SQLite CRUD tests
│   └── test_api.py                # FastAPI TestClient validation & prediction tests
├── .gitignore
├── .env.example                   # Placeholder env config (no real secrets)
├── requirements.txt               # Pinned compatible dependencies
├── pyproject.toml                 # Package & pytest configuration
├── Dockerfile                     # Optional Phase 6 containerization
├── PROJECT_PLAN.md                # This file
├── ARCHITECTURE.md                # System & quantum-classical architecture
└── README.md                      # Portfolio documentation, results, limitations
```

---

## 4. Phased Implementation Roadmap

Each phase produces a working, verifiable milestone before moving to the next:

### Phase 1: Foundation, Environment & Data Pipeline
- Verify Mac architecture (`uname -m`), installed Python versions, and executable paths; initialize Git repo, `.gitignore`, isolated Python 3.12 `.venv`, and verified pinned `requirements.txt`. Test all key imports before proceeding.
- Build `config.py`, `logging_utils.py`, `data/loader.py`, `data/validator.py`, and `data/preprocessor.py`.
- Enforce strict zero-leakage preprocessing (split first, fit imputer/scaler/feature reducer only on training data).
- Create deterministic synthetic imbalanced fraud generator (clearly labeled as synthetic) + optional Kaggle `creditcard.csv` loader, plus stratified feasibility subsetting ($N_{\text{train}}=160, N_{\text{test}}=80$) with verified fraud class representation.
- **Verify:** Run `pytest tests/test_data.py` and verify imports.

### Phase 2: Classical Baselines, Metrics & Explainability
- Implement `models/base.py` with imbalance-aware evaluation (Precision, Recall, F1, PR-AUC, ROC-AUC, Confusion Matrix, runtime).
- Implement `models/classical.py` (Logistic Regression, RBF-SVM, Random Forest with `class_weight="balanced"`).
- Add `SHAP TreeExplainer` explanations for Random Forest.
- **Verify:** Run `pytest tests/test_models.py` (classical) and inspect baseline metrics on full and subset splits.

### Phase 3: Genuine Quantum Feature Map & Quantum Kernel SVM
- Implement `models/quantum.py` using Qiskit's current functional API `zz_feature_map(feature_dimension=4, reps=2)` (not the deprecated `ZZFeatureMap` class).
- Compute quantum kernel matrices $K_{ij} = |\langle \phi(x_i) | \phi(x_j) \rangle|^2$ using exact Qiskit statevector simulation (with shot-based simulation noted as an optional future experiment).
- Train `SVC(kernel="precomputed", class_weight="balanced", probability=True)` on the exact same 160-train / 80-test 4-feature subset as the classical comparison baselines.
- Build `pipelines/run_experiment.py` and `storage/sqlite_store.py` to log fair side-by-side runs and document subset limitations.
- **Verify:** Run `pytest tests/test_quantum_kernel.py` (verifying symmetry, unit diagonal, positive semi-definiteness, seed reproducibility) and execute one full benchmark run.

### Phase 4: FastAPI Backend & Prediction Service
- Implement `api/schemas.py` (Pydantic strict validation, range checks, non-sensitive feature schema) and `api/main.py` (`/health`, `/predict`, `/experiments`, `/predictions`).
- Save and load trained preprocessing + model artifacts cleanly; log predictions to SQLite.
- **Verify:** Run `pytest tests/test_api.py` and test endpoints via FastAPI Swagger `/docs`.

### Phase 5: Interactive Streamlit Dashboard & Quantum Guide
- Build `app/streamlit_app.py` with:
  1. Dataset overview & class imbalance visualization (Plotly)
  2. Fair Benchmark Comparison (metrics table, PR curves, ROC curves, confusion matrices, runtime)
  3. Quantum Kernel Matrix heatmap & circuit/quantum-concept explainer
  4. Classical SHAP feature importance & single-prediction waterfall/bar explanation
  5. Live Fraud Prediction Simulator (calling the model/API and recording to SQLite history)
- **Verify:** Launch Streamlit locally, click through every tab without errors, and capture screenshots.

### Phase 6: Documentation, CI/CD & Optional Docker
- Write portfolio-grade `README.md` (with genuine observed results, architecture diagram, setup guide, limitations, and future work) and `docs/quantum_concepts.md`.
- Add `.github/workflows/ci.yml` running `pytest` on push/PR.
- Optional: Add `Dockerfile` + `.dockerignore` for reproducible container execution.
- **Verify:** Full `pytest` pass on clean state and verified README instructions.

---

## 5. Technical Risks, Dependencies & Mitigations

| Risk | Why It Matters | Mitigation |
| :--- | :--- | :--- |
| **Qiskit / scikit-learn / NumPy version conflicts** | `qiskit-machine-learning` often lags behind Qiskit 2.x and NumPy 2.x, and `shap` can conflict with NumPy 2.x on some setups. | Use Python 3.12 and test-pin a compatible set (e.g., `numpy<2.0` or verified `numpy 2.x` + `qiskit 1.x` + `qiskit-machine-learning 0.8.x` + `scikit-learn 1.5.x`) in Phase 1 before writing model code. |
| **Quadratic Quantum Kernel Runtime $O(N^2)$** | Computing an $N \times N$ kernel matrix requires $\sim N^2/2$ pair evaluations. $N=2000$ would require ~2 million distinct pairs. The implemented simulator reuses statevectors. | Cap quantum benchmark subsets at $N_{\text{train}} \le 200, N_{\text{test}} \le 100$ by default; exploit kernel matrix symmetry; cache computed kernel matrices by config hash. |
| **8 GB RAM Limit on M1 Air** | Running Streamlit + FastAPI + large DataFrames + high-qubit statevectors simultaneously can cause memory pressure or swapping. | Keep qubit count at $4\text{–}6$ ($2^4=16$ to $2^6=64$ amplitudes—tiny in memory), downsample/stream large CSVs carefully, and avoid >10 qubits in statevector mode. |
| **Data Leakage in Fraud Detection** | Fitting `StandardScaler`, PCA, or SMOTE before train/test splitting artificially inflates metrics—a common red flag in interviews. | Fit all transformers strictly inside `sklearn` pipelines or explicitly on `X_train` only; add unit tests checking zero leakage. |
| **Extreme Class Imbalance (~0.17% fraud)** | Accuracy is misleading (predicting "all normal" gives 99.83% accuracy). | Track PR-AUC, F1, Recall, Precision, ROC-AUC, and Confusion Matrix; use `class_weight="balanced"` and stratified splits. |
| **Dataset Availability** | Kaggle `creditcard.csv` requires a Kaggle login to download. | Support `creditcard.csv` seamlessly if present, while providing a realistic deterministic synthetic fallback so the app and tests always work. |

---

## 6. Computational Requirements Estimate (MacBook Air M1, 8 GB RAM)

| Workload | Qubits / Dimensions | Sample Size | Estimated Time (M1 CPU) | Estimated RAM |
| :--- | :--- | :--- | :--- | :--- |
| Full classical preprocessing + baselines (LogReg, RF) | 30 features | ~284k rows (or 20k synthetic) | 2 – 15 sec | ~300 – 700 MB |
| Classical RBF-SVM on full 284k rows | 30 features | 284k rows | *Slow (minutes–hours, $O(N^2\text{–}N^3)$)* | 1 – 2 GB |
| Fair subset classical baselines (LogReg, RBF-SVM, RF) | 4 selected features | 160 train / 80 test | < 0.5 sec | < 150 MB |
| Quantum Kernel Matrix (Exact Statevector, 4 qubits, 2 reps) | 4 qubits | 160 train / 80 test | ~2 – 15 sec | ~200 – 400 MB |
| Quantum Kernel Matrix (Optional future shot-based `Sampler`) | 4 qubits | 160 train / 80 test | ~30 – 90 sec | ~300 – 500 MB |
| FastAPI + Streamlit running together | — | — | Instant UI response | ~400 – 600 MB |

*Note:* Computing exact statevectors $|\phi(x_i)\rangle$ on 4 qubits ($2^4 = 16$ complex amplitudes per sample) is lightweight on Apple Silicon M1. Even pairwise fidelity evaluation on 160 train / 80 test samples completes comfortably in seconds without straining 8 GB RAM.

---

## 7. Approved Specifications

All 5 core architectural decisions have been approved:
1. **Dataset strategy:** Support Kaggle `creditcard.csv` in `data/raw/` when available, plus a deterministic synthetic imbalanced fraud generator for tests, CI, and instant local runs (always clearly labeled synthetic).
2. **Classical models:** Logistic Regression, RBF-SVM, and Random Forest (`SHAP TreeExplainer` for Random Forest).
3. **Quantum defaults:** **4 qubits**, **4 selected input features**, **2 feature-map repetitions** via Qiskit's functional **`zz_feature_map`** API, **exact statevector simulation** default (shot-based optional future experiment), starting with **$N_{\text{train}}=160, N_{\text{test}}=80$** stratified feasibility subset with verified fraud class counts.
4. **Python environment:** Verify Mac architecture and installed Python 3.12 paths first, then create `.venv` with pinned compatible dependencies and verified imports.
5. **Final stage:** Include GitHub Actions (`pytest`); Docker is optional and only added after the local app and tests pass.

</details>
