# Q-FraudX: System & Quantum-Classical Architecture

## 1. Architectural Philosophy

Q-FraudX is designed as a **modular, hybrid quantum-classical ML system**. The quantum engine constructs the matrices passed to a classical SVC. The main design goals are
- **Fair benchmarking:** Identical data splits, identical reduced features, identical class weighting, and identical evaluation metrics.
- **Separation of concerns:** Data ingestion, ML/QML modeling, persistence, API serving, and visualization live in independent modules.
- **Reproducibility:** Every run reads from `configs/default.yaml`, fixes random seeds (`numpy`, `sklearn`, `qiskit`), and saves aggregate results in JSON and SQLite.

---

## 2. High-Level System Diagram

```mermaid
flowchart LR
    subgraph Data["1. Data & Preprocessing (No Leakage)"]
        RAW["CSV / Synthetic Fraud Data"] --> VAL["Validator (Schema & Nulls)"]
        VAL --> SPLIT["Time or stratified train, validation and test"]
        SPLIT --> PIPE["Fit on Train Only: Scaler + 4-Feature Reduction"]
    end

    subgraph Models["2. Fair Model Comparison"]
        PIPE --> CL["Classical Models\n(LogReg, RBF-SVM, RandomForest)"]
        PIPE --> QK["Qiskit Functional Feature Map\n(zz_feature_map, 4 qubits, reps=2)"]
        QK --> KMAT["Fidelity Kernel Matrix\nK(x,z) = |<phi(x)|phi(z)>|^2"]
        KMAT --> QSVM["Quantum-Kernel SVM\n(SVC precomputed)"]
    end

    subgraph Eval["3. Evaluation & Explainability"]
        CL --> MET["Metrics: PR-AUC, F1, Recall,\nPrecision, ROC-AUC, Runtime"]
        QSVM --> MET
        CL --> SHAP["SHAP TreeExplainer\n(Random Forest)"]
    end

    subgraph App["4. Persistence, API & UI"]
        MET --> DB[("SQLite Store\n(Experiments & Predictions)")]
        CL --> API["FastAPI Backend\n(health, prediction and history routes)"]
        QSVM --> API
        DB <--> API
        UI["Streamlit dashboard"]
        API <--> UI
    end
```

---

## 3. Quantum Computing Component Explained (Beginner-Friendly)

### Why Classical RBF-SVM vs. Quantum Kernel SVM?
In a standard **RBF-SVM**, classical data points $x$ and $z$ are implicitly mapped into a high-dimensional space where a linear boundary separates fraud from normal transactions. The RBF kernel measures similarity as $K_{\text{RBF}}(x, z) = \exp(-\gamma \|x - z\|^2)$.

In a **Quantum Kernel SVM**, we replace that mathematical similarity formula with a **quantum circuit**:
1. **Qubits & Superposition:** Instead of classical bits (`0` or `1`), we prepare $n$ qubits starting in $|0\rangle^{\otimes n}$ and apply Hadamard gates to place them in superposition (a linear combination of all $2^n$ basis states simultaneously).
2. **Quantum Feature Map ($U_\Phi(x)$):** The 4 selected classical features $x = (x_1, \dots, x_4)$ are encoded as rotation angles on 4 qubits using Qiskit's current functional **`zz_feature_map(feature_dimension=4, reps=2)`** API (avoiding the deprecated `ZZFeatureMap` class). Single-qubit rotations encode each feature and two-qubit entangling rotations encode pairwise feature interactions $(\pi-x_i)(\pi-x_j)$. This maps $x$ to a quantum state $|\phi(x)\rangle = U_\Phi(x)|0\rangle^{\otimes 4}$ in a $2^4 = 16$-dimensional Hilbert space.
3. **Fidelity-Based Quantum Kernel:** We measure how similar two data points $x_i$ and $x_j$ are in quantum state space using **state overlap (fidelity)**:
   $$K_Q(x_i, x_j) = |\langle \phi(x_i) | \phi(x_j) \rangle|^2$$
   On quantum hardware (or a shot-based simulator), this is estimated by running $U_\Phi(x_i)$ followed by the inverse circuit $U_\Phi^\dagger(x_j)$ and measuring the probability of observing the all-zero state $|0\dots 0\rangle$.
4. **Classical SVM Optimization:** Once the $N \times N$ kernel matrix $K_Q$ is computed, a **classical** convex optimizer (`sklearn.svm.SVC(kernel="precomputed")`) finds the optimal fraud/non-fraud decision boundary. This is why it is called a **hybrid quantum-classical** algorithm.

### Quantum Computing vs. Quantum-Inspired Algorithms
- **Qiskit statevector simulation** Builds actual parameterized quantum circuits with unitary gates, superposition, and entanglement, then computes state overlaps on the CPU.
- **Quantum-Inspired Classical Algorithms:** Purely classical math techniques (like tensor networks or simulated annealing) that borrow ideas from physics without defining quantum circuits or state overlaps.
- **Simulator Limitations & Small-Sample Scope:** Running Qiskit on a MacBook Air M1 simulates exact complex-valued vectors of size $2^n$ ($2^4 = 16$ amplitudes for our 4-qubit configuration). Memory and time grow exponentially with qubit count $n$, and kernel matrix evaluation grows quadratically ($O(N^2)$) with dataset size $N$. The real study limits training to 160 rows and evaluates 8,192 later rows. Real hardware would introduce gate and measurement noise absent here.

---

## 4. Data Flow & Leakage Prevention

1. **Raw Ingestion (`loader.py`):** Loads CSV or generates deterministic synthetic transactions. Drops or excludes raw timestamps/IDs that do not generalize.
2. **Validation (`validator.py`):** Checks required columns, numeric types, target binary values (`{0, 1}`), and missing-value ratios.
3. **Splitting (`preprocessor.py`):** Keeps the earliest instance of each input, then partitions rows by timestamp for ULB or seeded stratification for the demo.
4. **Fitting & Transformation (`preprocessor.py`):**
   - Imputes missing values (`SimpleImputer(strategy="median")` fit on train only).
   - Scales features (`StandardScaler` fit on train only).
   - Reduces or selects **4 features** (`n_qubits = 4`) fit on train only (e.g., `PCA(n_components=4)` or `SelectKBest`, fit strictly on `X_train`), and rescales/clips angles into $[-\pi, \pi]$ for stable quantum gate rotations.
5. **Training cohorts** use 8,000 rows for full-feature models on ULB and 160 for the matched run. Sampling occurs after partitioning and before fitting each branch's transformations. The matched validation and test blocks use up to 8,192 evenly spaced positions each. [Methodology](RESEARCH_METHODOLOGY.md) explains the sampling limits.
6. **Serving** reads locally fitted artifacts and run-specific explanations. FastAPI checks the run identifiers before using them. Streamlit makes HTTP requests and caches read-only summaries for 20 seconds. Predictions bypass the cache. The server can disable prediction logging for public synthetic demos.

---

## 5. Module Responsibilities

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| **Config** | `src/qfraudx/config.py` | Loads `configs/default.yaml` into validated Pydantic settings. |
| **Data** | `src/qfraudx/data/` | Ingestion, schema validation, leakage-free scaling & PCA angle encoding. |
| **Models** | `src/qfraudx/models/classical.py` and `models/explainability.py` | Logistic Regression, RBF-SVM, Random Forest, and `SHAP TreeExplainer`. |
| **Quantum** | `src/qfraudx/models/quantum.py` | Qiskit functional `zz_feature_map` (4 qubits, 2 reps), Fidelity Quantum Kernel, and Q-SVM. |
| **Storage** | `src/qfraudx/storage/sqlite_store.py` | Stores experiment configs, metrics, runtimes, and anonymized prediction logs. |
| **API** | `src/qfraudx/api/main.py` | FastAPI service with Pydantic validation, `/health`, `/predict/classical`, `/predict/quantum`, and `/experiments`. |
| **UI** | `app/streamlit_app.py` | Interactive dashboard for EDA, model comparisons, PR curves, quantum insights, and live demo. |
| **Tests** | `tests/` | Unit and integration tests for data integrity, kernel math, models, storage, and API. |
