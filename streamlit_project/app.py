"""
app.py — ChurnLens: Customer Retention Analytics
Interactive Machine Learning Web Application (Streamlit)
Predicts telecom customer churn probability using a Joblib-serialized
scikit-learn Pipeline with full validation and explainability charts.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import (
    BINARY_OPTIONS,
    CONTRACT_OPTIONS,
    DEFAULT_INPUTS,
    INTERNET_OPTIONS,
    PAYMENT_OPTIONS,
    ModelLoadError,
    load_model_artifact,
    run_prediction,
    validate_inputs,
)

st.set_page_config(
    page_title="ChurnLens — Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle professional styling
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.75rem; padding-bottom: 2.5rem; }
      div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 14px 16px;
      }
      .result-banner {
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 20px 24px;
        background-color: #FFFFFF;
        margin-bottom: 1rem;
      }
      .disclaimer-box {
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 18px;
        background-color: #F8FAFC;
        color: #475569;
        font-size: 0.9rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained machine learning model...")
def get_cached_model():
    """Load the serialized Joblib artifact once per server lifecycle."""
    return load_model_artifact()


def init_session_state() -> None:
    for key, val in DEFAULT_INPUTS.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if "prediction_result" not in st.session_state:
        st.session_state["prediction_result"] = None
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "threshold" not in st.session_state:
        st.session_state["threshold"] = 0.50


def reset_inputs() -> None:
    for key, val in DEFAULT_INPUTS.items():
        st.session_state[key] = val
    st.session_state["prediction_result"] = None


def render_sidebar() -> str:
    with st.sidebar:
        st.title("ChurnLens")
        st.caption("Customer Retention Analytics · ML Studio")
        st.divider()

        page = st.radio(
            "Navigation",
            options=["Predict Churn", "Model Insights", "About & Architecture"],
            index=0,
        )

        st.divider()
        st.session_state["threshold"] = st.slider(
            "Classification threshold",
            min_value=0.20,
            max_value=0.80,
            value=float(st.session_state["threshold"]),
            step=0.05,
            help="Accounts with churn probability at or above this threshold are flagged as likely to churn.",
        )

        st.caption(
            "Privacy note: This educational app processes only non-identifying "
            "subscription parameters. No personal information is collected or stored."
        )
    return page


def render_predict_page(artifact: dict) -> None:
    st.header("Customer Churn Prediction")
    st.write(
        "Adjust subscription parameters below using sliders, dropdowns, and selection buttons, "
        "then click **Predict** to run the trained scikit-learn model."
    )

    col_left, col_right = st.columns([1.05, 1.0], gap="large")

    with col_left:
        st.subheader("Subscription Profile")

        tenure = st.slider(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            key="tenure",
        )
        monthly_charges = st.slider(
            "Monthly charges ($)",
            min_value=18.0,
            max_value=120.0,
            step=0.5,
            key="monthly_charges",
        )
        total_charges = st.number_input(
            "Total charges ($)",
            min_value=0.0,
            max_value=10000.0,
            step=25.0,
            key="total_charges",
            help="Cumulative billed amount. Typically close to tenure × monthly charges.",
        )
        support_tickets = st.slider(
            "Support tickets (last 90 days)",
            min_value=0,
            max_value=10,
            key="support_tickets",
        )

        c1, c2 = st.columns(2)
        with c1:
            contract = st.selectbox("Contract type", CONTRACT_OPTIONS, key="contract")
            payment_method = st.selectbox("Payment method", PAYMENT_OPTIONS, key="payment_method")
        with c2:
            internet_service = st.selectbox(
                "Internet service", INTERNET_OPTIONS, key="internet_service"
            )

        r1, r2, r3 = st.columns(3)
        with r1:
            tech_support = st.radio("Tech support", BINARY_OPTIONS, horizontal=True, key="tech_support")
        with r2:
            paperless_billing = st.radio(
                "Paperless billing", BINARY_OPTIONS, horizontal=True, key="paperless_billing"
            )
        with r3:
            senior_citizen = st.radio(
                "Senior citizen", BINARY_OPTIONS, horizontal=True, key="senior_citizen"
            )

        btn_predict, btn_reset = st.columns(2)
        with btn_predict:
            predict_clicked = st.button("Predict", type="primary", use_container_width=True)
        with btn_reset:
            st.button("Reset", on_click=reset_inputs, use_container_width=True)

        current_values = {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "support_tickets": support_tickets,
            "contract": contract,
            "internet_service": internet_service,
            "payment_method": payment_method,
            "tech_support": tech_support,
            "paperless_billing": paperless_billing,
            "senior_citizen": senior_citizen,
        }

        if predict_clicked:
            errors, warnings = validate_inputs(current_values)
            if errors:
                for err in errors:
                    st.error(err)
            else:
                for warn in warnings:
                    st.warning(warn)
                result = run_prediction(
                    artifact=artifact,
                    values=current_values,
                    threshold=float(st.session_state["threshold"]),
                )
                st.session_state["prediction_result"] = result
                st.session_state["history"].insert(
                    0,
                    {
                        "Contract": contract,
                        "Tenure (mo)": tenure,
                        "Monthly ($)": round(monthly_charges, 2),
                        "Tickets": support_tickets,
                        "Prediction": result["label"],
                        "Churn Prob (%)": round(result["churn_probability"] * 100, 1),
                    },
                )
                st.session_state["history"] = st.session_state["history"][:8]

    with col_right:
        st.subheader("Prediction Result")
        result = st.session_state.get("prediction_result")

        if result is None:
            st.info(
                "Configure the customer subscription profile on the left and click **Predict** "
                "to view classification probabilities and feature contributions."
            )
            return

        churn_pct = result["churn_probability"] * 100
        retain_pct = result["retain_probability"] * 100

        accent = "#B91C1C" if result["predicted_class"] == 1 else "#15803D"
        st.markdown(
            f"""
            <div class="result-banner">
              <div style="font-size:0.85rem;color:#64748B;">Classification · {result['risk_band']}</div>
              <div style="font-size:1.7rem;font-weight:700;color:{accent};margin-top:4px;">
                {result['label']}
              </div>
              <div style="font-size:0.9rem;color:#475569;margin-top:4px;">
                Evaluated at threshold {st.session_state['threshold']:.0%} · Log-odds {result['log_odds']:+.2f}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if result["proba_supported"]:
            m1, m2, m3 = st.columns(3)
            m1.metric("Churn probability", f"{churn_pct:.1f}%")
            m2.metric("Retention probability", f"{retain_pct:.1f}%")
            m3.metric("Predicted class", "Churn (1)" if result["predicted_class"] == 1 else "Stay (0)")

        prob_df = pd.DataFrame(
            {
                "Outcome": ["Likely to stay", "Likely to churn"],
                "Probability (%)": [round(retain_pct, 2), round(churn_pct, 2)],
            }
        )
        fig_prob = px.bar(
            prob_df,
            x="Probability (%)",
            y="Outcome",
            orientation="h",
            color="Outcome",
            color_discrete_map={"Likely to stay": "#15803D", "Likely to churn": "#B91C1C"},
            range_x=[0, 100],
            text="Probability (%)",
            height=190,
        )
        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_prob.update_layout(
            showlegend=False,
            margin=dict(l=10, r=24, t=10, b=10),
            yaxis_title="",
            xaxis_title="Predicted probability (%)",
        )
        st.plotly_chart(fig_prob, use_container_width=True)

        st.markdown("#### Key Factors Behind This Prediction")
        top_df = pd.DataFrame(result["contributions"][:7]).iloc[::-1]
        fig_contrib = px.bar(
            top_df,
            x="contribution",
            y="feature",
            orientation="h",
            color="direction",
            color_discrete_map={"Increases churn": "#B91C1C", "Reduces churn": "#0F4C81"},
            height=280,
        )
        fig_contrib.update_layout(
            margin=dict(l=10, r=16, t=10, b=10),
            legend_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_title="Contribution to churn log-odds",
            yaxis_title="",
        )
        st.plotly_chart(fig_contrib, use_container_width=True)

    if st.session_state["history"]:
        st.divider()
        st.subheader("Recent Session Predictions")
        st.dataframe(pd.DataFrame(st.session_state["history"]), use_container_width=True, hide_index=True)


def render_insights_page(artifact: dict) -> None:
    meta = artifact["metadata"]
    metrics = meta["metrics"]
    cm = metrics["confusion_matrix"]

    st.header("Model Performance & Dataset Insights")
    st.caption(
        f"{meta['algorithm']} · Trained on {meta['dataset']['train_samples']:,} accounts · "
        f"Evaluated on {meta['dataset']['test_samples']:,} held-out test accounts"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Test accuracy", f"{metrics['accuracy']*100:.1f}%")
    k2.metric("Precision", f"{metrics['precision']*100:.1f}%")
    k3.metric("Recall", f"{metrics['recall']*100:.1f}%")
    k4.metric("F1 score", f"{metrics['f1']*100:.1f}%")
    k5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    st.divider()
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.subheader("Confusion Matrix (Test Set)")
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z,
                x=["Pred: Stay", "Pred: Churn"],
                y=["Actual: Stay", "Actual: Churn"],
                text=[[f"TN: {cm['tn']}", f"FP: {cm['fp']}"], [f"FN: {cm['fn']}", f"TP: {cm['tp']}"]],
                texttemplate="%{text}",
                colorscale=[[0, "#EFF6FF"], [1, "#0F4C81"]],
                showscale=False,
            )
        )
        fig_cm.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_cm, use_container_width=True)

    with c2:
        st.subheader("ROC Curve")
        roc = meta["roc_curve"]
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"Logistic Regression (AUC {metrics['roc_auc']:.3f})",
                line=dict(color="#0F4C81", width=2.5),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random baseline (0.500)",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        fig_roc.update_layout(
            height=320,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(yanchor="bottom", y=0.05, xanchor="right", x=0.95),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    st.subheader("Global Standardized Coefficients")
    imp_df = pd.DataFrame(meta["feature_importance"]).head(12).iloc[::-1]
    imp_df["Direction"] = imp_df["coefficient"].apply(
        lambda v: "Increases churn" if v >= 0 else "Reduces churn"
    )
    fig_imp = px.bar(
        imp_df,
        x="coefficient",
        y="feature",
        orientation="h",
        color="Direction",
        color_discrete_map={"Increases churn": "#B91C1C", "Reduces churn": "#0F4C81"},
        height=380,
    )
    fig_imp.update_layout(margin=dict(l=10, r=20, t=10, b=10), yaxis_title="")
    st.plotly_chart(fig_imp, use_container_width=True)


def render_about_page(artifact: dict) -> None:
    meta = artifact["metadata"]
    st.header("About the Model & Architecture")

    st.markdown(
        """
        ### Workflow Overview
        1. **Dataset generation (`train_model.py`)** creates a deterministic 2,400-account synthetic telecom dataset with no personal identifiers.
        2. **Preprocessing pipeline** applies `StandardScaler` to numeric inputs and `OneHotEncoder(drop="first")` to categorical fields in a locked feature order.
        3. **Training & validation** fits an L2-regularized `LogisticRegression` classifier with a stratified 80/20 split and 5-fold cross-validation.
        4. **Serialization (`joblib.dump`)** writes the full scikit-learn pipeline and evaluation metadata to `model.joblib`.
        5. **Cached inference (`app.py`)** loads the model once via `@st.cache_resource`, validates user input, and returns `predict_proba` scores with local contribution charts.
        """
    )

    st.subheader("Exact Input Feature Order")
    st.code("\n".join(f"{idx + 1}. {col}" for idx, col in enumerate(meta["raw_feature_order"])))

    st.subheader("Dataset Summary")
    st.write(
        f"**{meta['dataset']['name']}** — {meta['dataset']['total_samples']:,} total rows "
        f"({meta['dataset']['train_samples']:,} train / {meta['dataset']['test_samples']:,} test), "
        f"overall churn rate **{meta['dataset']['churn_rate']*100:.1f}%**, "
        f"5-fold CV accuracy **{meta['metrics']['cv_accuracy_mean']*100:.1f}% ± {meta['metrics']['cv_accuracy_std']*100:.1f}%**."
    )

    st.markdown(
        """
        <div class="disclaimer-box">
          <strong>Educational Use Disclaimer:</strong> ChurnLens is an independent machine learning
          project demonstrating end-to-end classification with scikit-learn, Joblib, and Streamlit.
          Predictions are generated from a synthetic benchmark dataset and must not be used for real-world
          customer, financial, or automated decision-making.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    init_session_state()
    page = render_sidebar()

    try:
        artifact = get_cached_model()
    except ModelLoadError as exc:
        st.error(f"Model unavailable: {exc}")
        st.info(
            "To fix this locally, open your terminal inside the project folder and run:\n\n"
            "`python train_model.py`"
        )
        return

    if page == "Predict Churn":
        render_predict_page(artifact)
    elif page == "Model Insights":
        render_insights_page(artifact)
    else:
        render_about_page(artifact)


if __name__ == "__main__":
    main()
