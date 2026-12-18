# Quantum Kernel Learning for Fraud Detection: Beginner-Friendly Theory & Methodology

This guide explains the quantum computing concepts used in **Q-FraudX** in plain language, along with the exact mathematical formulas used in our code.

---

## 1. Classical Bits vs. Qubits & Superposition

- A **classical bit** is strictly `0` or `1`.
- A **qubit** (quantum bit) can exist in a **superposition** of $|0\rangle$ and $|1\rangle$:
  $$|\psi\rangle = \alpha|0\rangle + \beta|1\rangle, \quad |\alpha|^2 + |\beta|^2 = 1$$
- With **$n = 4$ qubits**, the joint quantum state lives in a complex vector space (Hilbert space) of dimension **$2^4 = 16$**. Adding 1 qubit doubles the state-space dimension ($2^n$).

---

## 2. Quantum State Encoding (`zz_feature_map`)

Classical tabular transactions have continuous numbers (e.g., 4 PCA features $x = (x_1, x_2, x_3, x_4)$ scaled into $[-\pi, \pi]$). To process them with a quantum circuit, we use a **Quantum Feature Map** $U_\Phi(x)$:

$$|\phi(x)\rangle = U_\Phi(x)|0\rangle^{\otimes 4}$$

In Q-FraudX, we use Qiskit's current functional API:
```python
from qiskit.circuit.library import zz_feature_map
qc = zz_feature_map(feature_dimension=4, reps=2, entanglement="linear")
```

### What happens inside `zz_feature_map`?
1. **Hadamard gates (`H`)** put all 4 qubits into equal superposition so every basis state is active.
2. **Single-qubit phase rotations (`P`)** encode each feature $x_i$ as a rotation angle on qubit $i$.
3. **Two-qubit entangling interactions (`CX` + `P` + `CX`)** correlate pairs of qubits $(i, j)$ using the product $(\pi - x_i)(\pi - x_j)$. This can create **entanglement**—correlations between features that cannot be written as independent single-qubit states.
4. **Repetitions (`reps=2`)** repeat this encode-and-entangle block twice, increasing the expressivity of the feature map.

---

## 3. Measurement vs. Exact Statevector Simulation

- **On a real quantum computer (or shot-based simulator):** You cannot directly read out the 16 complex amplitudes of $|\phi(x)\rangle$. You must **measure** the qubits, collapsing the superposition to a classical bitstring (e.g., `0101`) with probability $|\text{amplitude}|^2$. Repeating the circuit $S$ times ("shots") estimates probabilities with finite-shot sampling noise $\sim O(1/\sqrt{S})$.
- **In Q-FraudX's default exact statevector mode:** Qiskit's `Statevector.from_instruction(...)` simulates the exact unitary matrix evolution of the quantum circuit on your MacBook Air M1 CPU and returns the exact 16-dimensional complex statevector $|\phi(x)\rangle$ without shot noise or hardware decoherence.

---

## 4. Fidelity-Based Quantum Kernel & Q-SVM

A classical **RBF-SVM** measures similarity between two transactions $x$ and $z$ using:
$$K_{\text{RBF}}(x, z) = \exp(-\gamma \|x - z\|^2)$$

A **Quantum-Kernel SVM** replaces that formula with **quantum state fidelity** (the squared overlap between two encoded quantum states):
$$K_Q(x, z) = |\langle \phi(x) | \phi(z) \rangle|^2 \in [0, 1]$$

- If $x = z$, the states are identical, so $K_Q(x, x) = 1.0$ (unit diagonal).
- $K_Q(x, z) = K_Q(z, x)$ (symmetric) and the Gram matrix is positive semi-definite (PSD).
- Once $K_{\text{train\_train}}$ ($160 \times 160$) and $K_{\text{test\_train}}$ ($8192 \times 160$ for ULB) are computed, a **classical** Support Vector Machine (`SVC(kernel="precomputed", class_weight="balanced")`) solves the convex optimization problem to separate fraud from normal transactions.

---

## 5. Quantum Computing vs. Quantum-Inspired Classical Algorithms

- **Qiskit statevector simulation** Constructs real parameterized unitary quantum circuits (`zz_feature_map`) with Hadamard superposition and CNOT entanglement, then computes quantum state overlaps.
- **Quantum-Inspired Classical Algorithms:** Purely classical math algorithms (e.g., tensor networks, simulated annealing) that borrow physics terminology without building quantum circuits or computing quantum state overlaps.

---

## 6. Honest Limitations (Why This Is a Feasibility Study)

1. **Limited sample size.** The 160-row ULB training cohort is evaluated on 8,192 rows with 14 positive cases. One changed fraud prediction moves recall by 7.14 percentage points. This **cannot** establish statistical significance or real-world superiority over classical ML.
2. **Exponential Simulator Scaling ($2^n$):** Exact statevector simulation doubles in memory/time with each added qubit, limiting local CPU runs to small qubit counts ($n = 4$).
3. **Quadratic Kernel Scaling ($O(N^2)$):** Kernel SVMs require an $N \times N$ similarity matrix, making them unsuitable for 284,000+ raw transactions without subsampling.
4. **Noiseless Idealization:** Exact statevectors ignore real quantum hardware noise, gate errors, and shot-sampling variance.
