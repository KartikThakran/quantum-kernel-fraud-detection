"""Render functions for the pages of the Q-FraudX Streamlit dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.api_client import ApiResult, QFraudXApiClient
from app.components import (
    PLOTLY_LAYOUT_DEFAULTS,
    build_confusion_matrix_figure,
    build_kernel_heatmap,
    build_metrics_comparison_chart,
    build_shap_global_chart,
    build_shap_individual_chart,
    render_kpi_card,
    render_synthetic_disclaimer,
)
from app.config import DashboardSettings, validate_transaction_features


def _show_api_error(result: ApiResult, context: str) -> None:
    st.error(f"**{context} failed:** {result.error}")
    st.caption(
        "Verify the FastAPI server is running: `uvicorn qfraudx.api.main:app --host 127.0.0.1 --port 8000`"
    )


def render_executive_overview(dataset, comparison, lab):
    if not dataset.ok or not comparison.ok:
        st.header("Research overview")
        _show_api_error(dataset if not dataset.ok else comparison, "Benchmark")
        st.code("python -m qfraudx.pipelines.run_quantum_benchmark --synthetic")
        return
    d = dataset.data
    source = {
        "synthetic": "Synthetic demo",
        "kaggle_creditcard": "ULB · European cards",
        "local_csv": "Local CSV",
    }[d["dataset_source"]]
    parts = d["partitions"]
    test = parts["subset_test"]
    models = comparison.data["subset_models"]
    st.markdown(
        f"""
    <div class="qfx-kicker">{source} &nbsp; / &nbsp; {d["method"]} split</div>
    <div class="qfx-title">Quantum kernels for fraud detection</div>
    <div class="qfx-deck">How well does a simulated quantum kernel rank rare fraud cases compared with classical models on the same inputs?</div>
    """,
        unsafe_allow_html=True,
    )
    if d["is_synthetic"]:
        render_synthetic_disclaimer(True, "synthetic")
    cards = [
        ("Source rows", f"{d['rows']:,}", f"{d['frauds']:,} labeled frauds"),
        ("Fraud prevalence", f"{100 * d['frauds'] / d['rows']:.3f}%", "Before deduplication"),
        (
            "Matched training",
            f"{parts['subset_train']['rows']:,}",
            f"{parts['subset_train']['frauds']} positives",
        ),
        ("Matched test", f"{test['rows']:,}", f"{test['frauds']} positives"),
    ]
    for col, entry in zip(st.columns(4), cards):
        with col:
            render_kpi_card(*entry)
    left, right = st.columns([1.35, 1])
    with left, st.container(border=True):
        st.markdown("#### Average precision")
        st.caption("Matched test set · higher is better")
        if models:
            ranked = sorted(models, key=lambda m: m["metrics"]["pr_auc"])
            vals = [m["metrics"]["pr_auc"] for m in ranked]
            fig = go.Figure(
                go.Bar(
                    y=[
                        m["model_name"].replace("Quantum-Kernel SVM", "Quantum SVM") for m in ranked
                    ],
                    x=vals,
                    orientation="h",
                    marker_color=[
                        "#a699ff" if m["model_type"] == "quantum" else "#59dfcb" for m in ranked
                    ],
                    text=[f"{v:.4f}" for v in vals],
                    textposition="outside",
                    cliponaxis=False,
                    textfont={"color": "#f0f6ff", "size": 13},
                )
            )
            fig.update_layout(
                height=274,
                bargap=0.54,
                margin={"l": 146, "r": 48, "b": 26, "t": 5},
                font={"color": "#dce7f6", "size": 12},
                xaxis={
                    "range": [0, max(vals) * 1.28],
                    "gridcolor": "#29394d",
                    "nticks": 5,
                    "zeroline": False,
                },
                yaxis={"ticksuffix": "  ", "tickfont": {"size": 12}},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        else:
            st.info("No matched models loaded.")
    with right, st.container(border=True):
        st.markdown("#### State fidelity")
        if lab.ok:
            data = lab.data
            info = data["circuit_info"]
            st.caption(f"{info['n_qubits']} qubits · {info['reps']} ZZ repetitions · statevector")
            fig = build_kernel_heatmap(data["sample_kernel_matrix"], data["sample_labels"])
            fig.update_layout(
                height=274,
                title=None,
                margin={"l": 4, "r": 2, "t": 4, "b": 4},
                coloraxis_colorbar={"title": "", "thickness": 10, "len": 0.91},
            )
            fig.update_xaxes(showticklabels=False)
            fig.update_yaxes(showticklabels=False)
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        else:
            st.info("Run the quantum benchmark to inspect the kernel.")
    q = next((m["metrics"] for m in models if m["model_type"] == "quantum"), None)
    if q:
        st.markdown(
            f"""<div class="qfx-note"><b>At the validation threshold</b> &nbsp; The quantum SVM caught {q["tp"]} of {test["frauds"]} frauds and raised {q["fp"]:,} false alarms. One test split offers limited evidence about future performance.</div>""",
            unsafe_allow_html=True,
        )


def render_dataset(dataset):
    st.header("Dataset explorer")
    if not dataset.ok:
        _show_api_error(dataset, "Dataset")
        return
    d = dataset.data
    render_synthetic_disclaimer(d["is_synthetic"], d["dataset_source"])
    a, b, c = st.columns(3)
    for col, label, val, description in [
        (a, "Raw transactions", d["rows"], f"{d['frauds']} positive labels"),
        (b, "Exact duplicates", d["duplicates"], "Across all columns"),
        (c, "Repeated inputs", d["repeated_inputs"], "Includes exact duplicates"),
    ]:
        with col:
            render_kpi_card(label, f"{val:,}", description)
    st.subheader("Class distribution")
    st.caption(
        "The training pool precedes sampling. Matched sets overlap the corresponding larger blocks."
    )
    frame = pd.DataFrame(d["partitions"]).T
    frame["normal"] = frame.rows - frame.frauds
    frame["Fraud rate (%)"] = (100 * frame.frauds / frame.rows).round(4)
    st.dataframe(frame, width="stretch")
    st.subheader("Preprocessing")
    st.write(
        f"Keep the earliest copy of each input vector. Use a {d['method']} split, then fit {d['imputation']} imputation and standardization separately for each training set."
    )
    st.caption(
        "Missing counts cover the source. Quartiles and outliers use the full-feature training set. Values beyond the quartiles by 1.5 IQR are retained."
    )
    features = pd.DataFrame(d["features"])
    st.plotly_chart(
        px.bar(
            features,
            x="feature",
            y="train_outliers",
            color_discrete_sequence=["#59dfcb"],
            labels={"feature": "Feature", "train_outliers": "Flagged training values"},
        ),
        width="stretch",
    )
    st.dataframe(features, width="stretch", hide_index=True)


def render_methodology(dataset):
    st.header("Research methodology")
    if not dataset.ok:
        _show_api_error(dataset, "Protocol")
        return
    d = dataset.data
    st.caption(f"Run {d['run_group_id']} · seed {d['seed']} · {d['dataset_source']}")
    st.subheader("1   Separate future observations")
    st.write(
        f"The split is {d['method']}. The matched comparison uses the same rows, class weighting and {d['reduction'].upper()} coordinates. Sampling limits training cost. The evaluation cap uses evenly spaced positions independent of labels."
    )
    st.subheader("2   Build a similarity matrix")
    st.latex(
        r"|\phi(x)\rangle=U_\phi(x)|0\rangle^{\otimes n},\qquad K(x,y)=|\langle\phi(x)|\phi(y)\rangle|^2"
    )
    st.write(
        "A statevector simulator computes the squared overlap. A classical SVM uses those similarities. A larger overlap means the states are more alike. Simulation gives no evidence of a hardware speedup."
    )
    st.subheader("3   Measure ranking and errors")
    st.write(
        "Select hyperparameters by validation average precision, then choose the F1 threshold on validation. Freeze both before testing. Rare positives make every missed fraud consequential. Compare results only within a cohort."
    )
    st.caption("These scores support a research exercise. Keep real customer data out of the demo.")


def render_fraud_prediction(
    client: QFraudXApiClient,
    models_res: ApiResult,
    shap_res: ApiResult,
) -> None:
    st.header("Fraud prediction")
    st.caption(
        "Send validated transaction features to FastAPI (/predict/classical or /predict/quantum)."
    )

    if not models_res.ok:
        _show_api_error(models_res, "Loading available models")
        return

    models_data = models_res.data
    expected_features: list[str] = models_data.get("expected_raw_features", [])
    available_models = models_data.get("models", [])
    if not available_models or not expected_features:
        st.warning("No trained models or expected feature schemas are loaded on the backend.")
        return

    any_synthetic = any(m.get("is_synthetic", False) for m in available_models)
    render_synthetic_disclaimer(
        is_synthetic=any_synthetic,
        dataset_source=available_models[0].get("dataset_source", "synthetic"),
        extra="Live predictions below are for demonstration only.",
    )

    # Initialize editable transaction state from held-out test presets when available
    presets = shap_res.data.get("sample_presets", []) if shap_res.ok else []
    st.caption(
        "Use fictional values only. An all-zero vector is a numerical probe, not a real transaction."
    )
    if "tx_features" not in st.session_state or set(st.session_state["tx_features"]) != set(
        expected_features
    ):
        if presets:
            st.session_state["tx_features"] = dict(presets[0]["features"])
        else:
            st.session_state["tx_features"] = {name: 0.0 for name in expected_features}

    if presets:
        pcols = st.columns(len(presets) + 1)
        for idx, preset in enumerate(presets):
            with pcols[idx]:
                if st.button(f"Load: {preset['label']}", width="stretch"):
                    st.session_state["tx_features"] = dict(preset["features"])
                    for name, value in preset["features"].items():
                        st.session_state["inp_" + name] = value
                    st.session_state.pop("last_prediction_result", None)
                    st.rerun()
        with pcols[-1]:
            if st.button("Reset All to 0.0", width="stretch"):
                st.session_state["tx_features"] = {name: 0.0 for name in expected_features}
                for name in expected_features:
                    st.session_state["inp_" + name] = 0.0
                st.session_state.pop("last_prediction_result", None)
                st.rerun()

    model_choices = {
        m["model_key"]: f"{m['model_name']} ({m['model_type']})" for m in available_models
    }
    selected_key = st.selectbox(
        "Select Inference Model",
        options=list(model_choices.keys()),
        format_func=lambda k: model_choices[k],
    )

    current_vals: dict[str, float] = dict(st.session_state["tx_features"])
    primary_feats = [
        f for f in ["Amount", "V1", "V2", "V3", "V4", "V5", "V7", "V11"] if f in expected_features
    ]
    remaining_feats = [f for f in expected_features if f not in primary_feats]

    with st.form("prediction_form"):
        st.subheader("Transaction Feature Inputs")
        cols = st.columns(4)
        for i, feat in enumerate(primary_feats):
            with cols[i % 4]:
                current_vals[feat] = st.number_input(
                    feat,
                    value=float(current_vals.get(feat, 0.0)),
                    format="%.4f",
                    key=f"inp_{feat}",
                )

        with st.expander(f"Remaining Features ({len(remaining_feats)} fields)"):
            rcols = st.columns(4)
            for i, feat in enumerate(remaining_feats):
                with rcols[i % 4]:
                    current_vals[feat] = st.number_input(
                        feat,
                        value=float(current_vals.get(feat, 0.0)),
                        format="%.4f",
                        key=f"inp_{feat}",
                    )

        submitted = st.form_submit_button("Run Fraud Prediction", type="primary", width="stretch")

    if submitted:
        st.session_state["tx_features"] = dict(current_vals)
        is_valid, err_msg = validate_transaction_features(current_vals, expected_features)
        if not is_valid:
            st.error(f"Input validation error: {err_msg}")
            return

        with st.spinner("Sending validated request to FastAPI backend..."):
            if selected_key == "quantum_kernel_svm":
                pred_res = client.predict_quantum(current_vals)
            else:
                pred_res = client.predict_classical(selected_key, current_vals)

        if not pred_res.ok:
            _show_api_error(pred_res, "Prediction request")
            return

        st.session_state["last_prediction_result"] = pred_res.data
        st.session_state["last_predicted_features"] = dict(current_vals)

    if "last_prediction_result" in st.session_state and st.session_state["last_prediction_result"][
        "model_name"
    ] == next(m["model_name"] for m in available_models if m["model_key"] == selected_key):
        res = st.session_state["last_prediction_result"]
        is_fraud = res["predicted_class"] == 1
        badge_cls = "qfx-badge-danger" if is_fraud else "qfx-badge-ok"
        badge_txt = "FLAGGED: FRAUD (1)" if is_fraud else "CLEARED: NORMAL (0)"

        st.markdown(
            f'<div class="qfx-card"><span class="qfx-badge {badge_cls}">{badge_txt}</span> '
            f"&nbsp;<strong>{res['model_name']}</strong> ({res['model_type']})</div>",
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            if res["score_type"] == "probability" and res["fraud_probability"] is not None:
                render_kpi_card(
                    "Fraud Probability",
                    f"{res['fraud_probability']:.4f}",
                    "Class-weighted model estimate",
                )
            else:
                render_kpi_card(
                    "Decision Score",
                    f"{res['decision_score']:+.4f}",
                    "Uncalibrated SVM score (NOT a probability)",
                )
        with m2:
            render_kpi_card("Decision Threshold", f"{res['threshold']:+.4f}", res["score_type"])
        with m3:
            render_kpi_card(
                "Dataset Provenance",
                res["dataset_source"],
                "Synthetic" if res["is_synthetic"] else "Local CSV",
            )

        st.info(f"**Explanation:** {res['explanation']}")
        for caveat in res.get("caveats", []):
            st.caption(f"Caveat: {caveat}")


# ---------------------------------------------------------------------------
# PAGE 3 — MODEL COMPARISON
# ---------------------------------------------------------------------------
def render_model_comparison(comparison_res: ApiResult):
    st.header("Model comparison")
    if not comparison_res.ok:
        _show_api_error(comparison_res, "Model comparison")
        return
    comp = comparison_res.data
    render_synthetic_disclaimer(comp["is_synthetic"], comp["dataset_source"])
    matched = (
        st.radio(
            "Cohort",
            ["Matched features", "Full-feature classical"],
            horizontal=True,
            label_visibility="collapsed",
        )
        == "Matched features"
    )
    models = comp["subset_models"] if matched else comp["full_feature_models"]
    if not models:
        st.info("No models in this cohort.")
        return
    if matched:
        st.caption(comp["caveats"][0])
    st.caption(comp["caveats"][-1])
    st.plotly_chart(
        build_metrics_comparison_chart(models, "Test performance"), width="stretch", theme=None
    )
    rows = []
    for m in models:
        met = m["metrics"]
        rows.append(
            {
                "Model": m["model_name"],
                "AP": met["pr_auc"],
                "ROC AUC": met["roc_auc"],
                "F1": met["f1"],
                "Precision": met["precision"],
                "Recall": met["recall"],
                "FPR": met.get("fpr"),
                "FNR": met.get("fnr"),
                "Fit + selection (s)": met["fit_time_sec"],
                "Score (s)": met["predict_time_sec"],
                "Kernel (s)": met.get("kernel_time_sec", 0.0),
            }
        )
    st.dataframe(pd.DataFrame(rows).round(5), width="stretch", hide_index=True)
    st.caption(
        "AP averages precision across recall increments. FPR measures the share of normal rows flagged. FNR measures the share of frauds missed. Kernel time covers all three splits separately from estimator work."
    )
    left, right = st.columns(2)
    with left:
        name = st.selectbox("Confusion matrix", [m["model_name"] for m in models])
        metrics = next(m["metrics"] for m in models if m["model_name"] == name)
        st.plotly_chart(build_confusion_matrix_figure(metrics, name), width="stretch", theme=None)
    with right:
        pr = (
            st.radio("Ranking curve", ["Precision–recall", "ROC"], horizontal=True)
            == "Precision–recall"
        )
        fig = go.Figure()
        for m in models:
            points = m["metrics"].get("curves", {}).get("pr" if pr else "roc", [])
            if points:
                x, y = zip(*points)
                fig.add_scatter(x=x, y=y, name=m["model_name"], mode="lines")
        fig.update_layout(
            xaxis_title="Recall" if pr else "False positive rate",
            yaxis_title="Precision" if pr else "True positive rate",
            height=305,
            legend={"orientation": "h", "y": -0.3},
            margin={"t": 5, "b": 10, "l": 10, "r": 10},
        )
        st.plotly_chart(fig, width="stretch")


def render_explainable_ai(
    client: QFraudXApiClient,
    shap_res: ApiResult,
) -> None:
    st.header("Random Forest explanations")
    st.caption(
        "Understanding which scaled transaction features push Random Forest toward Fraud or Normal."
    )

    if not shap_res.ok:
        _show_api_error(shap_res, "Fetching SHAP explanations")
        return

    data = shap_res.data
    render_synthetic_disclaimer(
        is_synthetic=data["is_synthetic"],
        dataset_source=data["dataset_source"],
        extra="Contributions describe this fitted model. They cannot establish causes.",
    )

    st.caption(
        f"Mean absolute contribution over {data['n_samples_explained']} held-out rows. Positive contributions raise the forest estimate. Negative contributions lower it."
    )
    st.plotly_chart(
        build_shap_global_chart(data["feature_importances"]), width="stretch", theme=None
    )
    for col, (label, group) in zip(st.columns(2), data["error_analysis"].items()):
        with col:
            st.markdown(f"#### {label} · {group['count']}")
            st.caption(f"Signed mean contribution across {group['sampled']} errors")
            st.dataframe(pd.DataFrame(group["drivers"]).round(5), hide_index=True, width="stretch")
    st.subheader("Local explanations")
    indiv = data["sample_explanation"]
    if "last_predicted_features" in st.session_state:
        features = st.session_state["last_predicted_features"]
        if st.checkbox("Use last submission", value=True):
            if st.button("Measure quantum sensitivity"):
                result = client.quantum_sensitivity(features)
                if result.ok:
                    st.dataframe(
                        pd.DataFrame(result.data["effects"]), hide_index=True, width="stretch"
                    )
                    st.caption(
                        "One angle changes by 1% of its range. The signed SVM score change is local to this step. This probe does not estimate SHAP or causality."
                    )
                else:
                    _show_api_error(result, "Sensitivity")
            result = client.explain_individual(features)
            if not result.ok:
                _show_api_error(result, "Local SHAP")
                return
            indiv = result.data
    if not indiv:
        st.info(
            "Submit a fictional input under Fraud prediction to see local forest SHAP and quantum sensitivity. Real dataset rows remain private."
        )
        return
    st.caption(
        "The following explanation always uses the full-feature forest, whichever model made the original prediction."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Sample", indiv["sample_label"])
    with c2:
        render_kpi_card("Base Probability", f"{indiv['base_value']:.4f}")
    with c3:
        render_kpi_card("Predicted Fraud Prob", f"{indiv['predicted_fraud_prob']:.4f}")

    st.plotly_chart(
        build_shap_individual_chart(indiv["contributions"], top_k=10),
        width="stretch",
    )


# ---------------------------------------------------------------------------
# PAGE 5 — QUANTUM LAB
# ---------------------------------------------------------------------------
def render_quantum_lab(
    quantum_res: ApiResult,
    experiments_res: ApiResult,
) -> None:
    st.header("Quantum lab")
    st.caption("Inspect the Qiskit circuit, pairwise similarities and measured simulation cost.")

    if not quantum_res.ok:
        _show_api_error(quantum_res, "Loading Quantum Lab metadata")
        return

    qdata = quantum_res.data
    cinfo = qdata["circuit_info"]
    render_synthetic_disclaimer(
        is_synthetic=qdata["is_synthetic"],
        dataset_source=qdata["dataset_source"],
        extra=qdata["caveat"],
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(
            "Qubits",
            str(cinfo["n_qubits"]),
            f"Hilbert space dim = 2^{cinfo['n_qubits']} = {2 ** cinfo['n_qubits']}",
        )
    with col2:
        render_kpi_card(
            "Feature Map",
            str(cinfo["feature_map"]),
            f"reps={cinfo['reps']}, {cinfo['entanglement']}",
        )
    with col3:
        render_kpi_card(
            "Circuit Depth", str(cinfo["circuit_depth"]), f"Gates: {cinfo['gate_counts']}"
        )
    with col4:
        render_kpi_card(
            "Kernel + Fit Time",
            f"{qdata['kernel_time_sec'] + qdata['fit_time_sec']:.4f}s",
            f"Kernel={qdata['kernel_time_sec']:.4f}s | Fit={qdata['fit_time_sec']:.4f}s",
        )

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown(
            """
            <div class="qfx-card">
              <h4>From inputs to similarity</h4>
              <ol>
                <li><strong>Encoding:</strong> Reduced features scaled to angles parameterize rotations in Qiskit's functional <code>zz_feature_map</code>.</li>
                <li><strong>Superposition & Entanglement:</strong> Hadamard gates (<code>h</code>) create superposition across basis states. <code>cx</code> + phase gates (<code>p</code>) entangle feature pairs.</li>
                <li><strong>Fidelity Kernel:</strong> Similarity between two transactions <code>x</code> and <code>z</code> is their quantum state overlap:
                <code>K_Q(x, z) = |&lt;φ(x)|φ(z)&gt;|²</code>, computed using Qiskit's exact <code>Statevector</code> simulator.</li>
                <li><strong>Hybrid SVM:</strong> A classical SVM uses this quantum Gram matrix to find the separating boundary.</li>
              </ol>
              <p>Each diagonal entry compares a state with itself, giving a fidelity of one.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.plotly_chart(
            build_kernel_heatmap(qdata["sample_kernel_matrix"], qdata["sample_labels"]),
            width="stretch",
        )

    with st.expander("Decomposed Qiskit circuit"):
        st.code(qdata["circuit_diagram_text"], language="text")

    if experiments_res.ok:
        q_exps = [e for e in experiments_res.data if e["model_name"] == "Quantum-Kernel SVM"]
        if q_exps:
            st.subheader("Logged Quantum-Kernel SVM Runs (SQLite)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Run Group": e["run_group_id"],
                            "Timestamp (UTC)": e["created_at_utc"],
                            "Dataset": e["dataset_source"],
                            "Train/Test": f"{e['n_train']}/{e['n_test']}",
                            "AP": round(e["pr_auc"], 4),
                            "ROC-AUC": round(e["roc_auc"], 4),
                            "F1": round(e["f1"], 4),
                            "Kernel (s)": round(e["kernel_time_sec"], 4),
                            "Fit (s)": round(e["fit_time_sec"], 4),
                        }
                        for e in q_exps
                    ]
                ),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# PAGE 6 — EXPERIMENT HISTORY
# ---------------------------------------------------------------------------
def render_experiment_history(
    experiments_res: ApiResult,
) -> None:
    st.header("Experiment history")
    st.caption(
        "Up to 50 recent experiments stored in SQLite. Compare only runs with the same protocol and data source."
    )

    if not experiments_res.ok:
        _show_api_error(experiments_res, "Loading experiment history")
        return

    exps = experiments_res.data
    if not exps:
        st.info(
            "No experiments logged yet. Run `python -m qfraudx.pipelines.run_quantum_benchmark` first."
        )
        return

    df = pd.DataFrame(
        [
            {
                "id": e["id"],
                "run_group_id": e["run_group_id"],
                "created_at_utc": e["created_at_utc"],
                "dataset_source": e["dataset_source"],
                "is_synthetic": e["is_synthetic"],
                "model_name": e["model_name"],
                "feature_set": e["feature_set"],
                "n_train": e["n_train"],
                "n_test": e["n_test"],
                "pr_auc": round(float(e["pr_auc"]), 4),
                "roc_auc": round(float(e["roc_auc"]), 4),
                "f1": round(float(e["f1"]), 4),
                "precision": round(float(e["precision"]), 4),
                "recall": round(float(e["recall"]), 4),
                "kernel_time_sec": round(float(e["kernel_time_sec"]), 4),
                "fit_time_sec": round(float(e["fit_time_sec"]), 4),
                "seed": e["random_seed"],
            }
            for e in exps
        ]
    )

    df = df[df["feature_set"] == st.selectbox("Feature set", df.feature_set.unique())]
    f1, f2, f3 = st.columns(3)
    with f1:
        src_filter = st.multiselect(
            "Dataset Source",
            options=sorted(df["dataset_source"].unique().tolist()),
            default=sorted(df["dataset_source"].unique().tolist()),
        )
    with f2:
        model_filter = st.multiselect(
            "Model",
            options=sorted(df["model_name"].unique().tolist()),
            default=sorted(df["model_name"].unique().tolist()),
        )
    with f3:
        sort_by = st.selectbox("Sort By", options=["id", "pr_auc", "roc_auc", "f1"])

    filtered = df[df["dataset_source"].isin(src_filter) & df["model_name"].isin(model_filter)]
    filtered = filtered.sort_values(by=sort_by, ascending=False)
    st.dataframe(filtered, width="stretch", hide_index=True)

    if len(filtered) > 0:
        fig = px.bar(
            filtered,
            x="model_name",
            y="pr_auc",
            color="run_group_id",
            barmode="group",
            title="Average precision across runs",
        )
        fig.update_layout(**PLOTLY_LAYOUT_DEFAULTS, height=320)
        st.plotly_chart(fig, width="stretch")


def render_system_status(
    client: QFraudXApiClient,
    settings: DashboardSettings,
) -> None:
    st.header("System Status & Diagnostics")
    st.caption(f"Live connection diagnostics to FastAPI backend at `{settings.api_base_url}`.")

    if st.button("Refresh Live Status", type="primary"):
        st.cache_data.clear()

    health_res = client.get_health()
    models_res = client.get_models()

    if not health_res.ok:
        st.markdown(
            '<span class="qfx-badge qfx-badge-danger">BACKEND OFFLINE / UNREACHABLE</span>',
            unsafe_allow_html=True,
        )
        _show_api_error(health_res, "API health check")
        return

    health = health_res.data
    status_badge = "qfx-badge-ok" if health["status"] == "ok" else "qfx-badge-warn"
    st.markdown(
        f'<span class="qfx-badge {status_badge}">API STATUS: {health["status"].upper()}</span>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "API Endpoint", settings.api_base_url, f"Timeout: {settings.request_timeout_sec}s"
        )
    with c2:
        render_kpi_card("Preprocessing", "Loaded" if health["preprocessing_loaded"] else "Missing")
    with c3:
        render_kpi_card(
            "SQLite Database", "Connected" if health["database_connected"] else "Disconnected"
        )
    with c4:
        render_kpi_card("Quantum Engine", "Ready" if health["quantum_available"] else "Unavailable")

    if models_res.ok:
        st.subheader("Loaded Artifact Checklist")
        st.json(
            {
                "loaded_models": health["loaded_models"],
                "expected_raw_feature_count": len(models_res.data.get("expected_raw_features", [])),
            }
        )
    else:
        st.warning(models_res.error)
