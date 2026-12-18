# Contributing to Q-FraudX

Use Python 3.12 and the [setup steps](README.md). Create a focused branch. For example, run `git switch -c codex/compare-feature-maps`. Describe the research question, affected components and test evidence in your pull request.

## Local checks

```bash
source .venv/bin/activate
python -m pip install ruff==0.17.8
python -m pip check
ruff check src app tests scripts
ruff format --check src app tests scripts
python -m compileall -q src app tests scripts
pytest -q
```

Tests build their own synthetic artifacts. Add regression coverage for every defect. Keep the circuit fidelity cross-check, test mutation checks and strict request validation. Run the two servers and exercise the affected pages for UI changes.

## Experimental changes

1. Define the question, sampling bounds, comparison cohort and selection rule before reading test results.
2. Keep the seed, train/validation/test positions and input representation identical when comparing kernels. Learn transformations on training data. Freeze settings and cutoff before reporting test results.
3. Record counts, average precision, ROC-AUC, precision, recall, F1, false-positive and false-negative rates, confusion counts and separate kernel cost. Include failures and limitations.
4. Save experiments under a new local directory. Check the provenance and metrics before proposing an aggregate report. Label simulations and generated data explicitly.

## Publication checklist

Review `git diff --cached` and `git diff --cached --check`. Keep CSV files, fitted models, databases, local environments, credentials and transaction-level output out of the index. Run `gitleaks git --staged --redact` before committing. On an unborn branch an exported index can also be scanned with `gitleaks dir --redact`. Check screenshot content and markdown links. Do not upload untrusted artifacts for others to deserialize.
