A fraud detector can be 99.83% accurate and still miss every fraud in the dataset I used.

That was the starting point for Q-FraudX, my BTech data science project. I wanted to see whether changing how an SVM measures similarity could help it find rare frauds.

I used Qiskit to simulate a four-qubit circuit. Each transaction became a quantum state, and the squared overlap between two states became their similarity score. A classical SVM then learned from that matrix.

For a fair comparison, I gave logistic regression, Random Forest, RBF-SVM and the quantum-kernel SVM the same four PCA features and the same 160 training rows. I chose thresholds on a separate validation period and tested on 8,192 later transactions from the ULB and Worldline credit card dataset.

Of the 14 frauds in that test sample, the RBF-SVM caught six with no false alarms. The simulated quantum SVM caught one and flagged 352 legitimate transactions. Logistic regression led on average precision at 0.5445.

The most useful lesson for me was seeing how a model with a 0.743 ROC-AUC could still create so much review work. Looking at the actual mistakes changed how I read the scores.

I built the comparison in Python with scikit-learn and Qiskit, used SHAP to examine the full-feature forest’s mistakes, and connected FastAPI, SQLite and Streamlit so others can explore the results.

This was a small CPU simulation with one time split. My next step would be to repeat the study across time windows and test how sensitive the kernel is to the choice of encoding.

#MachineLearning #QuantumComputing #FraudDetection #DataScience

Project code and experimental results
https://github.com/KartikThakran/quantum-kernel-fraud-detection
