# Q-FraudX viva and interview preparation

## A 45-second introduction

I investigated whether a quantum circuit could provide useful similarity scores for fraud detection. I compared a simulated four-qubit kernel with three classical baselines using identical training examples and four PCA coordinates. I kept later transactions separate for validation and testing. The RBF-SVM caught six of the 14 frauds on the matched test set. The quantum SVM caught one and raised 352 false alarms. The strongest result was a clear comparison of where this encoding struggled. I also built a separate full-feature benchmark, explained forest mistakes with SHAP and exposed the results through FastAPI and Streamlit.

## Problem and data

**1. Why is fraud detection hard?** Fraud is rare and its patterns can change. Missing fraud and inconveniencing a legitimate customer have different costs. A useful model must support a feasible review workload.

**2. Why would a model with 99.83% accuracy be useless?** Only 492 of 284,807 original transactions are frauds. Clearing everything correctly classifies all 284,315 normal rows and catches zero frauds.

**3. What do V1 to V28 mean?** The publisher applied PCA to confidential features. The original meanings are unavailable. We also have Amount, elapsed Time and Class. The project uses Time for ordering and Class as the label.

**4. Why remove repeated inputs?** Identical vectors in different periods could reward memorization. Keeping the earliest vector removed 9,144 rows, including 1,081 exact duplicates. Some repeats may be genuine transactions. This is a tradeoff worth testing.

**5. Why use chronology?** Deployment would see future transactions. Training on the earliest block and testing on the latest approximates that direction. Equal timestamps stay on one side of the boundary. Approximately two days of history are insufficient to measure long-term drift.

**6. What counts as leakage?** Fitting the scaler or PCA on future rows, tuning against test outcomes or oversampling before splitting can contaminate evaluation. I split first and fit transformations only on training rows. The publisher’s original PCA fit is outside my control.

**7. How did you address imbalance?** I limited the majority class inside training and used balanced class weights. The full-feature training sample kept 342 positives in 8,000 examples. The matched sample contained 16 positives in 160 examples. Neither validation nor test was balanced for the reported study. SMOTE was unnecessary for this design.

**8. Why treat missing values and outliers differently?** Missing feature values can be imputed from training medians. Extreme observations may signal fraud, so I count values beyond the quartile fences and retain them. The verified file had no missing cells.

## Models and quantum mechanics

**9. What are your baselines?** Logistic regression learns a linear log-odds function. Random Forest combines decision trees to capture interactions. RBF-SVM uses a smooth distance-based kernel. Each provides a different reference point.

**10. How does an SVM work?** It finds a separating boundary with a wide margin while penalizing training errors. Support vectors influence that boundary. Larger C puts more weight on avoiding errors.

**11. Why use a kernel?** A kernel provides an inner product between feature representations. This lets the SVM learn a nonlinear boundary in the original inputs using pairwise similarities. RBF similarity decreases with squared distance.

**12. What is a qubit?** It is a quantum state with complex amplitudes for zero and one. Their squared magnitudes sum to one. Measurement gives a classical outcome. Four qubits need 16 amplitudes in a statevector simulator.

**13. What are superposition and entanglement?** Superposition is a linear combination of basis states. Entanglement means the joint state cannot be factored into individual qubit states. The ZZ interactions can generate entanglement.

**14. What is the feature map?** A circuit encodes a classical vector as $|\phi(x)\rangle=U_\phi(x)|0\rangle^{\otimes 4}$. Four angles control single-qubit phases and pair interactions. The default linear map connects neighboring qubits and repeats twice.

**15. What did Qiskit do?** Its functional zz_feature_map built a depth-19 circuit with 8 Hadamards, 14 phase gates and 12 controlled-X gates. Statevector.from_instruction simulated each bound circuit on the CPU. I used no physical quantum processor.

**16. How is the kernel calculated?** $K(x,y)=|\langle\phi(x)|\phi(y)\rangle|^2$. Compute the complex inner product, then square its magnitude. Values range from zero to one. Equal states give one, including states differing only by global phase.

**17. How do you know the kernel is valid?** Compare entries to Qiskit state_fidelity and check shape, finite values, symmetry, diagonal and eigenvalues. The fidelity is an inner product of pure-state density matrices. That explains positive semidefiniteness. The training minimum eigenvalue was about 0.000028.

**18. Why is this a hybrid model?** The circuit supplies the similarity matrix. A classical scikit-learn SVC trains on that precomputed matrix. The training matrix is 160 × 160. Each later matrix is 8,192 × 160 because its columns must follow training order.

**19. Why just four qubits?** Each extra qubit doubles the statevector length. A training Gram matrix also grows quadratically with the number of training rows. Caching training states avoids simulating a circuit for every pair. Reducing to four features can discard useful signal.

**20. What does a shot-based device change?** Finite samples and hardware noise make overlaps uncertain. Estimated matrices can lose exact symmetry or PSD. The current study avoids those effects and provides no hardware speedup evidence.

## Evaluation and interpretation

**21. What is your contribution?** A reproducible matched comparison with chronological evaluation, circuit checks, error counts, timing, saved artifacts and an interactive inspection tool. The ZZ map and SVM are established methods. I did not invent a new quantum algorithm.

**22. Why use three splits?** Training learns the models. Validation chooses hyperparameters by average precision and sets the F1 cutoff. Test measures the frozen choices. The ten validation frauds in the matched study make those choices noisy.

**23. How do precision and recall differ?** Precision asks how many alerts really were fraud. Recall asks how much of all fraud the system caught. F1 is their harmonic mean. RBF found six frauds among six alerts, giving precision 1.0 and recall 6/14, about 0.429.

**24. What is the most important result to explain?** The simulated quantum model produced one true positive, 352 false positives, 13 false negatives and 7,826 true negatives. Its precision was about 0.28% and its recall was 7.14%. A single changed positive moves recall by 7.14 percentage points.

**25. Why report both ROC-AUC and average precision?** ROC-AUC summarizes ranking across positive-negative pairs. AP emphasizes precision as recall increases. In this rare-event setting, an ROC-AUC of 0.743 coexisted with AP of 0.0048. The test prevalence was about 0.0017.

**26. Which model won?** On the matched test set logistic regression led by AP at 0.5445. RBF-SVM led by F1 at 0.6000. The full-feature forest reached 0.7971 AP in a different experiment. It cannot support a kernel-only comparison.

**27. Why did the quantum model do worse?** Possible reasons include discarded information, periodic encoding, a small training sample and a poorly aligned similarity function. One experiment cannot identify a cause. I would vary one factor at a time and evaluate new windows.

**28. Does a high model score mean a calibrated probability?** SVM margins are uncalibrated. Even forest and logistic estimates can be distorted by class weighting and undersampling. A deployment study would reserve data for calibration and choose costs with reviewers.

**29. What does SHAP explain?** For the forest, a baseline plus individual feature contributions reconstructs the predicted estimate. Mean absolute contributions summarize global influence. V14 and V10 pushed the six false alarms upward on average. These are associations with a fitted model.

**30. How did you explain the quantum model?** I changed each encoded angle by 1% of its range and measured the change in the SVM score. That is local sensitivity to a particular step. It cannot recover causal effects or SHAP values for the raw transaction.

## Engineering walkthrough

**31. Why FastAPI and Streamlit?** FastAPI loads trusted artifacts once and validates the named numeric inputs through Pydantic. Streamlit handles the interactive views and calls the same endpoints as other clients. The user can inspect OpenAPI at /docs.

**32. What goes into SQLite?** Experiment metadata and aggregate metrics, plus local prediction IDs, timestamps, model names, labels, thresholds, scores and latency. Feature values are excluded. The synthetic public mode disables prediction history.

**33. How do you handle failures?** Missing or mixed artifacts degrade health, malformed requests return 422 and unavailable resources return 503. Database failure can interrupt history while leaving predictions usable. Tests exercise those conditions.

**34. What would you show live?** Open the overview and explain prevalence. Compare AP with F1. Inspect the diagonal in Quantum lab. Use a synthetic preset for a prediction, compare forest SHAP with angle sensitivity and show the limited prediction history. Finish by explaining why the study cannot establish quantum advantage.
