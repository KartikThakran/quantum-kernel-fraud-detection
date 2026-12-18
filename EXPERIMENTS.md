# Experiment record

## Real transaction study

Run `a43f61ecde05` used the verified [ULB and Worldline data](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), with [ODbL database](https://opendatacommons.org/licenses/odbl/1-0/) and [DbCL content](https://opendatacommons.org/licenses/dbcl/1-0/) attribution. See [the protocol](RESEARCH_METHODOLOGY.md) for selection rules and [the aggregate report](docs/results/ulb-v3.json) for hyperparameters, per-feature summaries, versions and full precision.

| Partition | Rows | Positive |
|---|---:|---:|
| Earlier training pool | 165,396 | 342 |
| Full-feature training | 8,000 | 342 |
| Full-feature validation | 55,132 | 57 |
| Full-feature test | 55,135 | 74 |
| Matched training | 160 | 16 |
| Matched validation | 8,192 | 10 |
| Matched test | 8,192 | 14 |

The matched samples come from the corresponding partitions. Do not sum the rows across cohorts. The unit of evaluation is a transaction. There is one seed and one time split. AP is average precision and CM is ordered TN, FP, FN, TP.

### Matched four-component results

| Model | Val AP | Test AP | ROC-AUC | Precision | Recall | F1 | FPR | FNR | CM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.71240 | 0.54447 | 0.85119 | 1.00000 | 0.35714 | 0.52632 | 0.00000 | 0.64286 | 8178, 0, 9, 5 |
| RBF-SVM | 0.67859 | 0.48667 | 0.86562 | 1.00000 | 0.42857 | 0.60000 | 0.00000 | 0.57143 | 8178, 0, 8, 6 |
| Random Forest | 0.40432 | 0.45927 | 0.87302 | 0.80000 | 0.28571 | 0.42105 | 0.00012 | 0.71429 | 8177, 1, 10, 4 |
| Quantum-Kernel SVM | 0.00376 | 0.00483 | 0.74304 | 0.00283 | 0.07143 | 0.00545 | 0.04304 | 0.92857 | 7826, 352, 13, 1 |

RBF-SVM recovered six frauds and missed eight. Logistic regression ranked positives better by AP but recovered only five at its own cutoff. Neither made a false-positive error in this sample. That observation does not establish a zero population false-positive rate. The simulated quantum SVM flagged 353 transactions, only one of which was fraud. An ROC-AUC of 0.743 alone obscures that poor precision. The small validation positive count makes cutoff selection uncertain.

### Separate 29-feature reference

| Model | Val AP | Test AP | ROC-AUC | Precision | Recall | F1 | FPR | FNR | CM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.64975 | 0.70253 | 0.97935 | 0.91489 | 0.58108 | 0.71074 | 0.00007 | 0.41892 | 55057, 4, 31, 43 |
| RBF-SVM | 0.28322 | 0.37448 | 0.97158 | 0.52273 | 0.31081 | 0.38983 | 0.00038 | 0.68919 | 55040, 21, 51, 23 |
| Random Forest | 0.75539 | 0.79713 | 0.98504 | 0.89655 | 0.70270 | 0.78788 | 0.00011 | 0.29730 | 55055, 6, 22, 52 |

Random Forest ranked highest in this cohort. Among its six false alarms, V14 and V10 had the largest mean positive contributions. Among 22 misses, V10 and V12 had negative mean contributions, while V14 partly offset those effects. These averages describe forest behavior. The hidden original feature meanings prevent a business interpretation.

### Measured time and circuit checks

Times are seconds from one local run. Fit includes the candidate search, validation scoring and threshold selection. Test scoring uses the winning estimator. Kernel construction is reported separately. Data loading, preprocessing, numerical validation, SHAP, persistence and service overhead are excluded. Timing is sensitive to other local processes.

| Cohort | Model | Fit and selection | Test scoring | All kernel matrices |
|---|---|---:|---:|---:|
| full | Logistic Regression | 0.084276 | 0.001054 | 0.000000 |
| full | RBF-SVM | 13.836318 | 1.717583 | 0.000000 |
| full | Random Forest | 12.302443 | 0.150990 | 0.000000 |
| subset_4f | Logistic Regression | 0.013073 | 0.000121 | 0.000000 |
| subset_4f | RBF-SVM | 0.104333 | 0.012347 | 0.000000 |
| subset_4f | Random Forest | 0.839581 | 0.034104 | 0.000000 |
| subset_4f | Quantum-Kernel SVM | 0.020450 | 0.005164 | 7.268299 |

The four-qubit circuit has depth 19 with 8 H, 14 phase and 12 CX gates. The statevector engine ran 16,544 simulations. The 160 × 160 training kernel took 0.0718 seconds, validation 3.6081 and test 3.5884. Both later matrices were 8,192 × 160. The training minimum eigenvalue was approximately 0.00002799. The matrix passed the symmetry, diagonal, finite, range and PSD checks. Simulation offers no evidence of hardware speedup.

## Synthetic smoke study

The [separate demo report](docs/results/synthetic.json) uses 2,000 generated rows, 62 positives and seed 42. Each 400-row evaluation block contains 12 positives. These figures only check the software and are unrelated to actual cardholder behavior.

### Matched synthetic rows

| Model | Val AP | Test AP | ROC-AUC | Precision | Recall | F1 | FPR | FNR | CM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.05575 | 0.03953 | 0.58140 | 0.02198 | 0.16667 | 0.03883 | 0.22938 | 0.83333 | 299, 89, 10, 2 |
| RBF-SVM | 0.20489 | 0.10500 | 0.74635 | 0.05263 | 0.08333 | 0.06452 | 0.04639 | 0.91667 | 370, 18, 11, 1 |
| Random Forest | 0.12958 | 0.14729 | 0.72723 | 0.02941 | 0.08333 | 0.04348 | 0.08505 | 0.91667 | 355, 33, 11, 1 |
| Quantum-Kernel SVM | 0.02729 | 0.03217 | 0.49162 | 0.02917 | 0.58333 | 0.05556 | 0.60052 | 0.41667 | 155, 233, 5, 7 |

### Full-feature synthetic rows

| Model | Val AP | Test AP | ROC-AUC | Precision | Recall | F1 | FPR | FNR | CM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.65618 | 0.26643 | 0.82174 | 0.37500 | 0.25000 | 0.30000 | 0.01289 | 0.75000 | 383, 5, 9, 3 |
| RBF-SVM | 0.75702 | 0.56453 | 0.90614 | 0.80000 | 0.33333 | 0.47059 | 0.00258 | 0.66667 | 387, 1, 8, 4 |
| Random Forest | 0.76326 | 0.48390 | 0.85009 | 0.50000 | 0.58333 | 0.53846 | 0.01804 | 0.41667 | 381, 7, 5, 7 |

## Reproduction

From an activated environment with the optional CSV installed, use the following commands. Use alternate output paths when retaining an earlier run.

```bash
python -m qfraudx.pipelines.run_quantum_benchmark --require-real
python scripts/verify_results.py
python -m qfraudx.pipelines.run_quantum_benchmark --synthetic --output artifacts/demo/models --database artifacts/demo/demo.db
python scripts/verify_results.py --models artifacts/demo/models --reference docs/results/synthetic.json
```

The verification script reconstructs the partitions and checks the saved models’ validation cutoffs, score types, confusion counts, rates and ranking metrics. It does not require identical timings or timestamps. Run IDs change by design. Small numerical differences across platforms can affect a nearly tied decision. Investigate any discrepancy before updating the reference.

## Historical synthetic pilot

The earlier pilot used an enriched 80-row test set with eight frauds and PCA fitted on the wider training partition. The original subset AP values were 0.3120 logistic, 0.4694 RBF, 0.3111 forest and 0.0885 quantum. The current study uses a different design. Comparing those values to the new estimates would conflate prevalence, data and fitting changes.
