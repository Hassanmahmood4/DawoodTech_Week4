"""
Week 4 Advanced ML Optimization — Streamlit Application
Customer Churn Prediction with model comparison and real-time predictions.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_PATH = MODELS_DIR / "comparison_results.json"
REQUIRED_MODEL_FILES = [
    "feature_engineer.joblib",
    "best_tuned_model.joblib",
    "test_data.joblib",
    "logistic_regression.joblib",
]

st.set_page_config(
    page_title="Churn Prediction ML App",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1e3a5f; margin-bottom: 0.2rem; }
    .sub-header { color: #64748b; font-size: 1rem; margin-bottom: 1.5rem; }
    .metric-card { background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
                   padding: 1rem; border-radius: 10px; border-left: 4px solid #3b82f6; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    """Load trained models and comparison results."""
    fe = joblib.load(MODELS_DIR / "feature_engineer.joblib")
    tuned = joblib.load(MODELS_DIR / "best_tuned_model.joblib")
    test_data = joblib.load(MODELS_DIR / "test_data.joblib")

    with open(RESULTS_PATH) as f:
        results = json.load(f)

    models = {}
    for name in results["models"]:
        slug = name.lower().replace(" ", "_")
        path = MODELS_DIR / f"{slug}.joblib"
        if path.exists():
            models[name] = joblib.load(path)

    raw_df = pd.read_csv(PROJECT_ROOT / "data" / "telco_churn_raw.csv")
    engineered_df = pd.read_csv(PROJECT_ROOT / "data" / "telco_churn_engineered.csv")

    return fe, tuned, test_data, results, models, raw_df, engineered_df


def render_sidebar():
    st.sidebar.title("Navigation")
    return st.sidebar.radio(
        "Go to",
        ["Dataset Overview", "Model Comparison", "Predict Churn", "Performance Charts"],
        label_visibility="collapsed",
    )


def page_dataset_overview(raw_df: pd.DataFrame, engineered_df: pd.DataFrame, results: dict):
    st.markdown('<p class="main-header">Telco Customer Churn Dataset</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Real-world classification dataset for predicting customer churn</p>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(raw_df):,}")
    col2.metric("Features (Raw)", len(raw_df.columns) - 1)
    col3.metric("Features (Engineered)", len(engineered_df.columns) - 1)
    churn_rate = engineered_df["Churn"].mean() if "Churn" in engineered_df.columns else 0
    col4.metric("Churn Rate", f"{churn_rate:.1%}")

    tab1, tab2, tab3 = st.tabs(["Raw Data", "Engineered Data", "Feature Engineering"])

    with tab1:
        st.dataframe(raw_df.head(100), use_container_width=True)
        st.caption(f"Showing first 100 of {len(raw_df):,} rows")

    with tab2:
        st.dataframe(engineered_df.head(100), use_container_width=True)

    with tab3:
        st.markdown("""
        **Applied transformations:**
        - Missing value imputation (median for numeric, mode for categorical)
        - One-hot encoding for categorical variables
        - StandardScaler for numeric features
        - IQR-based outlier capping
        - New features: `ChargePerMonth`, `ChargeRatio`, `NumAddOnServices`, `IsMonthToMonth`, `TenureGroup`
        """)

        if "Churn" in engineered_df.columns:
            fig = px.histogram(
                engineered_df, x="tenure", color=engineered_df["Churn"].map({0: "No Churn", 1: "Churn"}),
                barmode="overlay", opacity=0.7, title="Tenure Distribution by Churn",
                color_discrete_map={"No Churn": "#22c55e", "Churn": "#ef4444"},
            )
            st.plotly_chart(fig, use_container_width=True)


def page_model_comparison(results: dict):
    st.markdown('<p class="main-header">Model Comparison</p>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="sub-header">Best model: <b>{results["best_model"]}</b> | '
        f'Tuned F1: <b>{results["tuned_model"]["f1_score"]:.4f}</b></p>',
        unsafe_allow_html=True,
    )

    rows = []
    for name, m in results["models"].items():
        rows.append({
            "Model": name,
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1 Score": m["f1_score"],
            "ROC AUC": m.get("roc_auc", 0),
            "CV F1 Mean": m["cv_f1_mean"],
            "CV F1 Std": m["cv_f1_std"],
        })

    df = pd.DataFrame(rows).sort_values("F1 Score", ascending=False)
    st.dataframe(
        df.style.highlight_max(axis=0, subset=["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]),
        use_container_width=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            df, x="Model", y="F1 Score", color="Model",
            title="F1 Score Comparison", text_auto=".3f",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            df, x="Model", y="ROC AUC", color="Model",
            title="ROC AUC Comparison", text_auto=".3f",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Tuned Model Details")
    tuned = results["tuned_model"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Base Model", tuned["base_model"])
    c2.metric("Best CV Score", f"{tuned['best_cv_score']:.4f}")
    c3.metric("Tuned F1", f"{tuned['f1_score']:.4f}")
    c4.metric("Tuned AUC", f"{tuned.get('roc_auc', 0):.4f}")

    st.json(tuned["best_params"])


def page_predict(fe, tuned_model, raw_df: pd.DataFrame):
    st.markdown('<p class="main-header">Churn Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enter customer details for a real-time prediction</p>', unsafe_allow_html=True)

    sample = raw_df.drop(columns=["customerID"], errors="ignore").iloc[0]

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"], index=0 if sample.get("gender") == "Male" else 1)
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, int(sample.get("tenure", 12)))
        phone = st.selectbox("Phone Service", ["Yes", "No"])

    with col2:
        multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_sec = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_bak = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

    with col3:
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_mov = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly = st.number_input("Monthly Charges ($)", 0.0, 200.0, float(sample.get("MonthlyCharges", 50)))
        total = st.number_input("Total Charges ($)", 0.0, 10000.0, float(sample.get("TotalCharges", 500) or 500))

    if st.button("Predict Churn", type="primary", use_container_width=True):
        input_df = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multiple, "InternetService": internet,
            "OnlineSecurity": online_sec, "OnlineBackup": online_bak,
            "DeviceProtection": device, "TechSupport": tech,
            "StreamingTV": streaming_tv, "StreamingMovies": streaming_mov,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
        }])

        X = fe.transform(input_df)
        pred = tuned_model.predict(X)[0]
        proba = tuned_model.predict_proba(X)[0]

        result_col1, result_col2 = st.columns(2)
        with result_col1:
            if pred == 1:
                st.error("⚠️ High Churn Risk — Customer likely to churn")
            else:
                st.success("✅ Low Churn Risk — Customer likely to stay")

        with result_col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba[1] * 100,
                title={"text": "Churn Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#ef4444" if pred == 1 else "#22c55e"},
                    "steps": [
                        {"range": [0, 30], "color": "#dcfce7"},
                        {"range": [30, 70], "color": "#fef9c3"},
                        {"range": [70, 100], "color": "#fee2e2"},
                    ],
                },
            ))
            fig.update_layout(height=250)
            st.plotly_chart(fig, use_container_width=True)

        st.info(f"Stay probability: {proba[0]:.1%} | Churn probability: {proba[1]:.1%}")


def page_performance_charts(results: dict, test_data: dict, models: dict):
    st.markdown('<p class="main-header">Performance Visualizations</p>', unsafe_allow_html=True)

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    tab1, tab2, tab3 = st.tabs(["ROC Curves", "Confusion Matrices", "Cross-Validation"])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="gray"), name="Random",
        ))

        colors = px.colors.qualitative.Set2
        for i, (name, model) in enumerate(models.items()):
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_proba)
                auc = results["models"][name].get("roc_auc", 0)
                fig.add_trace(go.Scatter(
                    x=fpr, y=tpr, mode="lines",
                    name=f"{name} (AUC={auc:.3f})",
                    line=dict(color=colors[i % len(colors)]),
                ))

        fig.update_layout(
            title="ROC Curves — All Models",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        selected = st.selectbox("Select model", list(results["models"].keys()))
        cm = np.array(results["models"][selected]["confusion_matrix"])
        fig = px.imshow(
            cm, text_auto=True, color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual"),
            x=["No Churn", "Churn"], y=["No Churn", "Churn"],
            title=f"Confusion Matrix — {selected}",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        cv_data = []
        for name, m in results["models"].items():
            for i, score in enumerate(m["cv_f1_scores"]):
                cv_data.append({"Model": name, "Fold": i + 1, "F1 Score": score})

        cv_df = pd.DataFrame(cv_data)
        fig = px.box(cv_df, x="Model", y="F1 Score", color="Model", title="K-Fold CV F1 Distribution")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)


def _missing_artifacts() -> list[str]:
    """Return list of missing required model artifacts."""
    missing = []
    if not RESULTS_PATH.exists():
        missing.append(str(RESULTS_PATH.relative_to(PROJECT_ROOT)))
    for filename in REQUIRED_MODEL_FILES:
        path = MODELS_DIR / filename
        if not path.exists():
            missing.append(str(path.relative_to(PROJECT_ROOT)))
    return missing


def main():
    missing = _missing_artifacts()
    if missing:
        st.error(
            "Required model artifacts are missing. Run the training pipeline first:\n\n"
            "```bash\ncd Week4-Advanced-ML-Optimization\nsource .venv/bin/activate\npython train_pipeline.py\n```\n\n"
            "Missing files:\n" + "\n".join(f"- `{f}`" for f in missing)
        )
        st.stop()

    fe, tuned, test_data, results, models, raw_df, engineered_df = load_artifacts()
    page = render_sidebar()

    if page == "Dataset Overview":
        page_dataset_overview(raw_df, engineered_df, results)
    elif page == "Model Comparison":
        page_model_comparison(results)
    elif page == "Predict Churn":
        page_predict(fe, tuned, raw_df)
    elif page == "Performance Charts":
        page_performance_charts(results, test_data, models)


if __name__ == "__main__":
    main()
