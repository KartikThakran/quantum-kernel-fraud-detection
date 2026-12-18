# Q-FraudX · Quantum Kernel Learning for Financial Fraud Detection

[Explore the live benchmark](https://kartikthakran.github.io/quantum-kernel-fraud-detection/) · [GitHub Actions](https://github.com/KartikThakran/quantum-kernel-fraud-detection/actions/workflows/ci.yml)

What happens when the similarity function in an SVM comes from a quantum circuit? Q-FraudX compares a simulated four-qubit fidelity kernel against logistic regression, Random Forest and RBF-SVM on anonymized credit card transactions.

**The classical models ranked fraud better in this experiment.** On the same 8,192 later transactions, the RBF-SVM caught 6 of 14 frauds with no false alarms. The simulated quantum SVM caught 1 and raised 352 false alarms. Both thresholds were frozen on a separate validation block. The small number of positives limits how far these results generalize.

![Q-FraudX dashboard showing matched average precision and simulated state fidelities](LINKEDIN_ASSETS/overview.png)

## Why this comparison matters

The source data contains only 492 frauds among 284,807 transactions. A rule that clears every payment would appear 99.83% accurate. This project measures whether a model can rank fraud near the top of a review queue, how many cases it misses and how often it flags legitimate transactions. It also checks whether a quantum feature map helps when the data, features and evaluation procedure are held fixed.

## Run locally

Use Python 3.12 from the repository root. On a fresh checkout create the environment once with `python3.12 -m venv .venv`. Reuse an existing environment when available.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
pytest -q
```

The tests generate temporary artifacts. They need neither the CSV nor a running server.

### Train and start FastAPI

```bash
python -m qfraudx.pipelines.run_quantum_benchmark
uvicorn qfraudx.api.main:app --host 127.0.0.1 --port 8000
```

The benchmark runs both classical cohorts and the quantum SVM once. It uses a local CSV when present and a clearly labeled synthetic demo otherwise. Use `--synthetic` to force the demo or `--require-real` to require the verified v3 file. The separate `python -m qfraudx.pipelines.run_classical` command builds only the two classical cohorts. Training updates the selected model directory. Use `--output` and `--database` on the joint runner for separate studies.

### Launch Streamlit in a second terminal

```bash
source .venv/bin/activate
streamlit run app/streamlit_app.py
```

Open the [dashboard](http://localhost:8501), [API documentation](http://127.0.0.1:8000/docs) or [health check](http://127.0.0.1:8000/health). Try **Dataset explorer**, **Model comparison** and **Quantum lab**. Submit fictional inputs in **Fraud prediction** and inspect **Explainable AI**. Only synthetic runs offer example transactions. Restart the API and refresh the dashboard after training new models.

## Data and license

Obtain [Credit Card Fraud Detection v3 from the ULB Machine Learning Group and Worldline](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and extract `creditcard.csv` into `data/raw/` for the real study. The original database is offered under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and its contents under [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). See [methodology and attribution](RESEARCH_METHODOLOGY.md) for provenance, checksum and preprocessing. Raw files, databases and fitted artifacts stay local.

The [MIT license](LICENSE) covers the project's original code and documentation. It lets students and researchers reuse and modify the implementation with attribution. Third-party software and datasets retain their own terms.

## Results on the ULB data

Four PCA coordinates, 160 training rows, 8,192 validation rows and 8,192 test rows. AP is average precision. Higher AP indicates better ranking of frauds. The remaining columns describe decisions at the validation-selected F1 threshold.

| Matched model | AP | ROC-AUC | Precision | Recall | F1 | False alarms | Missed frauds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.5445 | 0.8512 | 1.0000 | 0.3571 | 0.5263 | 0 | 9 |
| RBF-SVM | 0.4867 | 0.8656 | 1.0000 | 0.4286 | 0.6000 | 0 | 8 |
| Random Forest | 0.4593 | 0.8730 | 0.8000 | 0.2857 | 0.4211 | 1 | 10 |
| Simulated quantum SVM | 0.0048 | 0.7430 | 0.0028 | 0.0714 | 0.0054 | 352 | 13 |

Logistic regression had the highest AP and RBF-SVM the highest F1. In a separate 29-feature experiment, Random Forest achieved 0.7971 AP on 55,135 test transactions. That experiment used more training rows and different inputs, so it cannot isolate the effect of kernel choice.

[All experiments, error rates and timings](EXPERIMENTS.md) · [Real aggregate report](docs/results/ulb-v3.json) · [Synthetic aggregate report](docs/results/synthetic.json)

## Architecture and methods

```mermaid
flowchart LR
    A["Local CSV or synthetic generator"] --> B["Validate, deduplicate and split"]
    B --> C["29 features · classical models"]
    B --> D["4 PCA coordinates · matched models"]
    D --> E["Qiskit ZZ map and state fidelity"]
    E --> F["Precomputed-kernel SVM"]
    C --> G["Validation, test metrics and forest SHAP"]
    D --> G
    F --> G
    G --> H["Local models and reports"]
    G --> I[("SQLite")]
    H --> J["FastAPI"]
    J <--> I
    J <--> K["Streamlit and Plotly"]
```

- **Data** uses pandas and NumPy. Rows are ordered by elapsed time on the real dataset. Training fits the imputer, scaling and PCA. Only the training pool is class-rebalanced.
- **Classical models** use scikit-learn. Logistic regression is linear, Random Forest averages trees and RBF-SVM compares distances.
- **Quantum model** uses Qiskit to simulate a ZZ feature map and compute squared state overlaps. A classical SVM uses the resulting similarity matrix. All execution was on a CPU.
- **Explanations** use SHAP TreeExplainer for the full-feature forest. The quantum sensitivity tool measures score changes from angle perturbations.
- **Serving** uses Pydantic, FastAPI and Uvicorn. SQLite records aggregate experiments and local prediction metadata. Streamlit calls the API over HTTP.

[System architecture](ARCHITECTURE.md) · [Quantum theory](docs/quantum_theory.md) · [Methodology](RESEARCH_METHODOLOGY.md)

## API example

With the server running, this numerical probe supplies every expected feature. Use fictional inputs only.

```python
import httpx2 as httpx

url = "http://127.0.0.1:8000"
names = httpx.get(f"{url}/models").json()["expected_raw_features"]
payload = {"features": {name: 0.0 for name in names}}
response = httpx.post(f"{url}/predict/quantum", json=payload, timeout=20)
response.raise_for_status()
print(response.json())
```

| Method | Routes | Purpose |
|---|---|---|
| GET | `/health`, `/models`, `/dataset` | Readiness, input schema and aggregate dataset profile |
| GET | `/models/comparison`, `/quantum/lab` | Separate cohorts, curves, circuit and kernel sample |
| POST | `/predict/classical`, `/predict/quantum` | Class and threshold with a model estimate or uncalibrated margin |
| GET | `/explain/shap`, `/experiments`, `/predictions` | Forest summaries and local histories |
| POST | `/explain/individual`, `/explain/quantum` | Forest contributions or quantum score sensitivity |

For classical predictions add `model_name` set to `random_forest`, `logistic_regression` or `rbf_svm`. Validation rejects extra keys, missing inputs, booleans, strings, non-finite numbers, magnitudes above 10¹² and negative Amount. Expect 422 for invalid input and 503 for missing resources. A degraded health response can still return HTTP 200. Load only locally trained, trusted joblib files.

## Boundaries and next steps

This is a research demo with no hardware execution or evidence of quantum advantage. The original anonymization, short time window, class weighting, training cap and small positive count limit interpretation. Never use it to approve or block real payments. Next experiments should repeat time windows and seeds, assess calibration on a separate block and vary the encoding using validation alone.

[Deployment](DEPLOYMENT.md) · [Contribution guide](CONTRIBUTING.md) · [Viva preparation](VIVA_PREPARATION.md) · [Status](PROJECT_STATUS.md) · [Audit](PROJECT_AUDIT.md)
