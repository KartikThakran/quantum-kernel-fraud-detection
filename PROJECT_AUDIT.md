# Q-FraudX baseline audit

Snapshot before implementation, 18 December 2026 UTC. For later fixes see [project status](PROJECT_STATUS.md). The existing checkout is PROJECT 1 in Downloads. The supplied path with two Users components was absent. No source files were replaced during inspection.

| Module | Status | Evidence | Required action |
|---|---|---|---|
| Data pipeline | Partial | Seven data tests. Both data folders contain only .gitkeep. The seed 42 generator gives 2,000 rows, 29 inputs, 62 positives, no nulls or duplicate rows. The loader labels any local CSV Kaggle. | Verify the source, handle duplicates and invalid labels, add EDA, chronology and independent validation. |
| Classical ML | Partial | Six model tests. Three balanced estimators in models/classical.py with GridSearchCV, training OOF thresholds, joblib and AP. Full RF AP 0.6422 in the old synthetic metadata. | Fit transforms without validation exposure, add FPR/FNR, fix F1 divide warning, limit nested workers and large SVM fits. |
| Quantum ML | Partial | Three quantum tests include Qiskit state_fidelity cross-check, caching, PSD and test mutation. models/quantum.py uses real ZZ circuit simulation and a classical precomputed SVC. Synthetic subset AP 0.0885 vs RBF 0.4694. | Enforce PSD and bounds during training, control cache growth, align tuning criteria and time accounting. |
| Explainability | Partial | TreeExplainer additivity covered in test_models.py. api/service.py reconstructs the dataset and refits transforms per request. It can serve raw real CSV rows or silently substitute synthetic data. | Save run-specific summaries, restrict presets to synthetic rows, add error analysis and quantum sensitivity. |
| FastAPI | Partial | Three API tests. Live health reported four models. Six duplicated methods in api/service.py starting at lines 326 and 625. Default validation can echo payloads. | Remove duplicates, protect error responses, validate run consistency, test all routes and DB failures. |
| SQLite | Partial | Read-only inspection found eight experiments and nine prediction logs, no raw feature columns. One storage test. | Close connections explicitly, exercise failures and isolate tests. |
| Streamlit | Partial | All seven pages rendered via AppTest with live API. Comparison hardcodes winner, dimensions and prevalence. Timings may come from a different run. | Derive displays from one run. Add dataset explorer, evaluation curves and method details. |
| Testing | Broken | With saved models, 24 passed with 73 warnings in 20.74 s. Without ignored artifacts test_api_client_parses_real_fastapi_endpoints_and_plotly_charts fails, expecting ok but getting degraded. | Build genuine temporary artifacts during tests and isolate SQLite. |
| GitHub readiness | Missing | Unborn main, no commits, branches with history or remotes. No CI or LICENSE. GitHub connector identified the account and listed no owned repositories. gh absent. | Review package availability, pin CI actions, scan index, commit, confirm target and publish if authenticated. |
| Documentation | Partial | README describes 20 tests and a future UI. PROJECT_PLAN still describes an empty folder. Architecture incorrectly connects UI directly to SQLite. | Preserve historical work, update commands, results, limits and diagrams. Add deployment, portfolio and viva material. |

## Inspection record

Reviewed the file tree, Python modules in src, app and tests, YAML, TOML, environment example, ignores, dependency pins, all four Markdown documents, SQLite schema/counts and the seven JSON model summaries. The Apple Silicon .venv has Python 3.12.16 and an editable package. pip check found no broken requirements. No configured lint or format command. No unfinished function stubs found. The apparent pass in app/api_client.py handles non-JSON error bodies.

The original pytest -q run used the existing tests and model files from a temporary working directory with a separate SQLite destination because the dashboard integration test writes predictions. The isolated reproduction ran pytest -q tests/test_dashboard.py -k real_fastapi without artifacts. The original API and dashboard returned healthy responses on loopback ports 18123 and 18501. Streamlit AppTest navigated every original page. This did not test every widget.

## Research risks

The outer test was separate, but the imputer, scaler and reducer saw inner validation folds. Subset PCA used more rows than the advertised 160. The original subset enforced minimum positive counts in the test slice, changing its prevalence. Classical tuning averaged fold AP while quantum tuning pooled scores. The classical runner trained the subset again and the quantum runner did not save those new classical models. A mixed set of files could therefore appear to represent one comparison. The simulated feature map was fixed but SVM C was tuned. The earlier word “untuned” was ambiguous.
