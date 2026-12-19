import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import joblib
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Churn Intelligence | Rahma Ashraf",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_xgboost_pipeline.pkl"
THRESHOLD_PATH = ARTIFACTS_DIR / "churn_threshold.pkl"

DEFAULT_THRESHOLD = 0.54

# =========================================================
# MODEL LOADING
# =========================================================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(f"Threshold file not found: {THRESHOLD_PATH}")

    pipeline = joblib.load(MODEL_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))
    return pipeline, threshold


model = None
threshold = DEFAULT_THRESHOLD
model_error = None

try:
    model, threshold = load_model()
except Exception as exc:
    model_error = str(exc)

# =========================================================
# CONSTANTS / REFERENCE RESULTS
# =========================================================
NAVY = "#14213D"
BLUE = "#2878B5"
CYAN = "#55C8FF"
LIGHT_BG = "#F4F7FC"

TEST_METRICS = {
    "Accuracy": 0.7551,
    "Precision": 0.5265,
    "Recall": 0.7701,
    "F1-Score": 0.6254,
    "ROC-AUC": 0.8461,
    "PR-AUC": 0.6617,
}

# Cross-validation comparison (rounded CV results from the project analysis)
MODEL_COMPARISON = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest", "XGBoost", "CatBoost"],
    "Accuracy": [0.80, 0.77, 0.75, 0.75],
    "Precision": [0.65, 0.54, 0.52, 0.52],
    "Recall": [0.54, 0.76, 0.81, 0.81],
    "F1-Score": [0.59, 0.63, 0.63, 0.63],
    "ROC-AUC": [0.84, 0.84, 0.85, 0.85],
    "PR-AUC": [0.66, 0.65, 0.67, 0.66],
})

# Grouped global SHAP importance (%)
SHAP_IMPORTANCE = pd.DataFrame({
    "Feature": [
        "Contract", "tenure", "InternetService", "OnlineSecurity",
        "PaymentMethod", "MonthlyCharges", "TotalCharges",
        "MultipleLines", "StreamingMovies", "StreamingTV",
        "Dependents", "gender", "PhoneService", "Partner",
    ],
    "Importance": [
        29.83, 14.10, 11.42, 9.95, 7.73, 6.65, 5.31,
        4.11, 3.87, 3.25, 2.10, 0.79, 0.60, 0.30,
    ],
})

CONFUSION_MATRIX = [[776, 259], [86, 288]]

# =========================================================
# STYLING
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --navy: #10233F;
    --blue: #2563EB;
    --cyan: #22B8CF;
    --ink: #172B4D;
    --muted: #71839B;
    --line: #E3EBF5;
    --surface: #FFFFFF;
}
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: linear-gradient(135deg, #F4F8FD 0%, #EDF4FC 100%); color: var(--ink); }
[data-testid="stHeader"] { background: rgba(244,248,253,.88); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C1B32 0%, #142D50 55%, #173B63 100%);
    border-right: 1px solid rgba(255,255,255,.08);
}
[data-testid="stSidebar"] * { color: #F4F8FF !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 10px; border-radius: 9px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(65,160,230,.16); }
.main-title { font-size: 34px; font-weight: 900; letter-spacing: -.8px; color: #10233F; margin-bottom: 3px; }
.subtitle { color: #71839B; font-size: 14px; margin-bottom: 24px; }
h1, h2, h3 { color: #10233F !important; letter-spacing: -.35px; }
p, label, .stMarkdown { color: #334963; }
.metric-card {
    background: linear-gradient(145deg, #FFFFFF 0%, #F8FBFF 100%);
    padding: 21px; border-radius: 17px; border: 1px solid #E3EBF5;
    box-shadow: 0 8px 24px rgba(20,55,95,.055);
}
.metric-label { color: #71839B; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: .7px; }
.metric-value { color: #10233F; font-size: 29px; font-weight: 900; margin-top: 8px; }
.section-title { color: #10233F; font-size: 20px; font-weight: 800; margin-top: 22px; }
.footer { text-align: center; color: #8A9BB0; font-size: 11px; padding: 32px 0 10px; letter-spacing: .3px; }
div[data-testid="stForm"] {
    background: rgba(255,255,255,.94); border: 1px solid #DCE7F3;
    border-radius: 20px; padding: 22px 24px;
    box-shadow: 0 12px 35px rgba(24,58,96,.07);
}
div[data-testid="stForm"] [data-testid="stSelectbox"] > div > div,
div[data-testid="stForm"] [data-testid="stNumberInput"] input {
    background: #F7FAFE !important; color: #193451 !important;
    border: 1px solid #D7E3F0 !important; border-radius: 10px !important;
}
div[data-testid="stForm"] [data-testid="stSelectbox"] svg { fill: #3D5F83; }
div[data-testid="stForm"] [data-testid="stSelectbox"] * { color: #193451; }
.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg, #1D5FEA 0%, #168FCB 100%) !important;
    color: white !important; border: 0 !important; border-radius: 11px !important;
    min-height: 47px; font-weight: 800; letter-spacing: .2px;
    box-shadow: 0 7px 18px rgba(37,99,235,.22);
}
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    border: 0 !important; filter: brightness(1.06); transform: translateY(-1px);
}
div[data-testid="stAlert"] { border-radius: 12px; }
div[data-testid="stMetric"] { background: white; padding: 14px; border-radius: 13px; border: 1px solid #E3EBF5; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# HELPERS
# =========================================================
def metric_card(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def chart_layout(fig, height=380):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=55, b=20),
        font=dict(family="Inter, sans-serif", color=NAVY),
    )
    return fig


def show_footer():
    st.markdown("""
    <div class="footer">
        CHURN INTELLIGENCE · AI-POWERED CUSTOMER ANALYTICS<br>
        Developed by Rahma Ashraf Ali Faragallah · 2026
    </div>
    """, unsafe_allow_html=True)


def show_model_warning():
    if model_error:
        st.error(
            "The saved prediction model could not be loaded. "
            "Check that the required files exist inside the project's artifacts folder."
        )
        with st.expander("Technical details"):
            st.code(model_error)


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("# ◈ CHURN")
    st.markdown("### INTELLIGENCE")
    st.caption("TELECOM ANALYTICS PLATFORM")
    st.divider()
    st.markdown("### NAVIGATION")

    selected_page = st.radio(
        "Navigation",
        [
            "Executive Dashboard",
            "Customer Prediction",
            "Model Performance",
            "Explainable AI",
            "About Project",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### DEVELOPER")
    st.markdown("**Rahma Ashraf Ali Faragallah**")
    st.caption("AI / Machine Learning Engineer")
    st.markdown("---")
    st.caption("Version 1.1.0")
    st.caption("© 2026 Churn Intelligence")

# =========================================================
# HEADER
# =========================================================
st.markdown(
    '<div class="main-title">Customer Analytics Platform</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Predict customer churn. Understand customer behavior. '
    'Make smarter retention decisions.</div>',
    unsafe_allow_html=True,
)

# =========================================================
# 1. EXECUTIVE DASHBOARD
# =========================================================
if selected_page == "Executive Dashboard":
    st.header("Executive Overview")
    st.caption("A high-level overview of the Telecom Customer Churn Prediction model.")

    cols = st.columns(4)
    for col, (label, value) in zip(
        cols,
        [
            ("Test Accuracy", "75.51%"),
            ("Precision", "52.65%"),
            ("Recall", "77.01%"),
            ("PR-AUC", "66.17%"),
        ],
    ):
        with col:
            metric_card(label, value)

    st.markdown('<div class="section-title">Model Performance Insights</div>', unsafe_allow_html=True)
    left, right = st.columns(2)

    with left:
        metrics_df = pd.DataFrame({
            "Metric": list(TEST_METRICS.keys()),
            "Score": list(TEST_METRICS.values()),
        })
        fig = px.bar(metrics_df, x="Metric", y="Score", text="Score",
                     title="Final XGBoost Model Metrics")
        fig.update_traces(marker_color=BLUE, texttemplate="%{text:.1%}", textposition="outside")
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    with right:
        churn_df = pd.DataFrame({
            "Customer Status": ["No Churn", "Churn"],
            "Customers": [5174, 1869],
        })
        fig = px.pie(churn_df, names="Customer Status", values="Customers",
                     hole=0.65, title="Dataset Churn Distribution",
                     color="Customer Status",
                     color_discrete_map={"No Churn": BLUE, "Churn": CYAN})
        fig.update_traces(textinfo="label+percent")
        st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.markdown('<div class="section-title">Selected AI Model</div>', unsafe_allow_html=True)
    st.info(f"XGBoost Classifier | Optimized Threshold: {threshold:.2f} | SHAP Explainability")
    show_model_warning()

# =========================================================
# 2. CUSTOMER PREDICTION
# =========================================================
elif selected_page == "Customer Prediction":
    st.header("Customer Churn Prediction")
    st.write("Enter customer details to estimate the probability of churn.")
    show_model_warning()

    if model is not None:
        with st.form("customer_prediction_form"):
            st.subheader("Customer Profile")
            c1, c2, c3 = st.columns(3)

            with c1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
                partner = st.selectbox("Partner", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["Yes", "No"])
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)

            with c2:
                phone = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])

            with c3:
                streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                payment = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
                monthly = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
                total = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=840.0, step=10.0)

            submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

        if submitted:
            customer = pd.DataFrame([{
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple_lines,
                "InternetService": internet,
                "OnlineSecurity": online_security,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": total,
            }])

            try:
                churn_probability = float(model.predict_proba(customer)[0][1])
                prediction = churn_probability >= threshold

                st.markdown("---")
                st.markdown("## AI Prediction Result")
                st.caption("Customer-level churn probability generated by the trained XGBoost pipeline.")

                risk_color = "#E05268" if prediction else "#16A68A"
                risk_label = "HIGH CHURN RISK" if prediction else "LOWER CHURN RISK"
                decision_label = "Predicted to Churn" if prediction else "Predicted to Stay"
                probability_pct = churn_probability * 100

                result_left, result_right = st.columns([1.05, 1.35], gap="large")

                with result_left:
                    gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=probability_pct,
                        number={"suffix": "%", "font": {"size": 43, "color": NAVY, "family": "Inter"}},
                        title={"text": "CHURN PROBABILITY", "font": {"size": 13, "color": "#71839B", "family": "Inter"}},
                        gauge={
                            "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#8CA0B8"},
                            "bar": {"color": risk_color, "thickness": 0.27},
                            "bgcolor": "#F3F7FC",
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, threshold * 100], "color": "#DDF5EF"},
                                {"range": [threshold * 100, 100], "color": "#FCE8EC"},
                            ],
                            "threshold": {
                                "line": {"color": "#173B63", "width": 4},
                                "thickness": 0.85,
                                "value": threshold * 100,
                            },
                        },
                    ))
                    gauge.update_layout(
                        height=290, margin=dict(l=22, r=22, t=65, b=15),
                        paper_bgcolor="rgba(0,0,0,0)",
                        font={"family": "Inter"},
                    )
                    st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})

                with result_right:
                    st.markdown(
                        f"""
                        <div style="
                            background: linear-gradient(145deg, #FFFFFF 0%, #F7FAFE 100%);
                            border: 1px solid #DFE8F2; border-radius: 20px;
                            padding: 25px; min-height: 245px;
                            box-shadow: 0 10px 28px rgba(20,55,95,.06);">
                            <div style="font-size:11px; font-weight:800; letter-spacing:1.2px;
                                        color:#7A8DA5; margin-bottom:13px;">MODEL DECISION</div>
                            <div style="display:inline-block; padding:7px 12px; border-radius:30px;
                                        background:{risk_color}18; color:{risk_color};
                                        font-size:11px; font-weight:900; letter-spacing:.8px;">
                                {risk_label}
                            </div>
                            <div style="font-size:27px; font-weight:900; color:#10233F;
                                        margin-top:17px; line-height:1.2;">
                                {decision_label}
                            </div>
                            <div style="font-size:13px; color:#71839B; margin-top:10px; line-height:1.7;">
                                The model estimates a <b style="color:{risk_color};">{probability_pct:.1f}%</b>
                                probability that this customer will leave the service.
                            </div>
                            <div style="margin-top:20px; padding-top:14px; border-top:1px solid #E3EBF5;
                                        display:flex; justify-content:space-between; gap:10px;">
                                <span style="font-size:12px;color:#71839B;">Decision threshold</span>
                                <b style="font-size:13px;color:#173B63;">{threshold:.0%}</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown("### Retention Action Plan")
                if prediction:
                    recommendations = []
                    if contract == "Month-to-month":
                        recommendations.append("Offer a suitable longer-term contract with a clear retention incentive.")
                    if internet == "Fiber optic":
                        recommendations.append("Review service quality and connectivity experience.")
                    if payment == "Electronic check":
                        recommendations.append("Offer convenient automatic payment options.")
                    if tenure < 12:
                        recommendations.append("Provide onboarding support and early-tenure engagement.")
                    if monthly >= 80:
                        recommendations.append("Review plan value and offer a package aligned with usage.")
                    recommendations.append("Contact the customer proactively to understand dissatisfaction and prevent cancellation.")
                else:
                    recommendations = [
                        "Maintain service quality and monitor changes in customer engagement.",
                        "Continue relevant loyalty communication without unnecessary discounts.",
                    ]

                for idx, recommendation in enumerate(recommendations, start=1):
                    st.markdown(
                        f"""
                        <div style="background:#FFFFFF;border:1px solid #E3EBF5;border-radius:12px;
                                    padding:13px 16px;margin:8px 0;display:flex;gap:12px;align-items:flex-start;">
                            <span style="background:#EAF3FF;color:#2563EB;border-radius:8px;
                                         min-width:25px;height:25px;display:flex;align-items:center;
                                         justify-content:center;font-weight:800;font-size:12px;">{idx}</span>
                            <span style="color:#334963;font-size:13px;line-height:1.6;">{recommendation}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.caption(
                    f"Class decision uses the saved threshold ({threshold:.0%}). "
                    "The gauge shows the individual customer's predicted probability, not model accuracy or recall."
                )
            except Exception as exc:
                st.exception(exc)

# =========================================================
# 3. MODEL PERFORMANCE
# =========================================================
elif selected_page == "Model Performance":
    st.header("Model Performance")
    st.caption("Cross-validation comparison and final held-out test performance.")

    st.subheader("Cross-Validation Model Comparison")
    st.dataframe(
        MODEL_COMPARISON.style.format({
            "Accuracy": "{:.0%}", "Precision": "{:.0%}", "Recall": "{:.0%}",
            "F1-Score": "{:.0%}", "ROC-AUC": "{:.0%}", "PR-AUC": "{:.0%}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    metric_choice = st.selectbox(
        "Select metric to compare",
        ["PR-AUC", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1-Score"],
    )
    fig = px.bar(
        MODEL_COMPARISON, x="Model", y=metric_choice, text=metric_choice,
        title=f"Model Comparison — {metric_choice}",
        color="Model",
        color_discrete_sequence=[BLUE, CYAN, "#395B91", "#75AADB"],
    )
    fig.update_traces(texttemplate="%{text:.1%}", textposition="outside")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    st.plotly_chart(chart_layout(fig), use_container_width=True)

    st.subheader("Final XGBoost Test Metrics")
    metric_cols = st.columns(3)
    for col, (name, value) in zip(metric_cols * 2, TEST_METRICS.items()):
        with col:
            metric_card(name, f"{value:.2%}")

    st.subheader("Confusion Matrix — Held-out Test Set")
    cm = pd.DataFrame(
        CONFUSION_MATRIX,
        index=["Actual No Churn", "Actual Churn"],
        columns=["Predicted No Churn", "Predicted Churn"],
    )
    fig = px.imshow(
        cm, text_auto=True, aspect="auto",
        color_continuous_scale=[[0, "#EAF3FB"], [1, BLUE]],
        labels=dict(x="Predicted", y="Actual", color="Customers"),
        title="Confusion Matrix at Threshold 0.54",
    )
    st.plotly_chart(chart_layout(fig, 420), use_container_width=True)
    st.caption("True Negatives: 776 | False Positives: 259 | False Negatives: 86 | True Positives: 288")
    st.info("The cross-validation comparison is separate from the final held-out test results. Values in the comparison table are rounded.")

# =========================================================
# 4. EXPLAINABLE AI
# =========================================================
elif selected_page == "Explainable AI":
    st.header("Explainable AI")
    st.write("Global feature importance aggregated from the project's SHAP analysis.")

    shap_sorted = SHAP_IMPORTANCE.sort_values("Importance", ascending=True)
    fig = px.bar(
        shap_sorted, x="Importance", y="Feature", orientation="h",
        text="Importance", title="Global SHAP Feature Importance",
    )
    fig.update_traces(marker_color=BLUE, texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(xaxis_title="Mean absolute SHAP importance (%)", yaxis_title="")
    st.plotly_chart(chart_layout(fig, 560), use_container_width=True)

    top_four = SHAP_IMPORTANCE.nlargest(4, "Importance")["Importance"].sum()
    st.metric("Importance captured by top 4 features", f"{top_four:.2f}%")
    st.subheader("Key Insights")
    st.write("- Contract is the strongest global contributor in the reported SHAP analysis.")
    st.write("- Tenure, Internet Service, and Online Security are also among the most influential features.")
    st.write("- Global SHAP importance describes model contribution patterns; it does not establish causality.")
    st.warning(
        "This page displays the previously computed global SHAP summary. "
        "It does not calculate a new SHAP explanation for the customer entered in the prediction page."
    )

# =========================================================
# 5. ABOUT PROJECT
# =========================================================
elif selected_page == "About Project":
    st.header("About Churn Intelligence")
    st.markdown(
        """
        <div style="background:linear-gradient(120deg,#10233F 0%,#1D5FEA 65%,#168FCB 100%);
                    border-radius:20px;padding:28px 30px;margin:8px 0 22px 0;">
            <div style="color:#BDEBFF;font-size:11px;font-weight:800;letter-spacing:1.5px;">
                TELECOM CUSTOMER ANALYTICS · MACHINE LEARNING
            </div>
            <div style="color:#FFFFFF;font-size:30px;font-weight:900;margin:9px 0 8px 0;">
                Turning churn signals into retention actions
            </div>
            <div style="color:#F0F7FF;font-size:14px;line-height:1.8;max-width:900px;">
                Churn Intelligence is an AI-powered application that estimates the likelihood
                of a telecom customer leaving a service. It helps translate customer profile
                and service information into an interpretable risk signal that can support
                proactive customer-retention decisions.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Project at a Glance")
    overview_cols = st.columns(4)
    for col, (label, value) in zip(
        overview_cols,
        [("Dataset Records", "7,043"), ("Input Features", "15"),
         ("Churn Rate", "26.54%"), ("Final Model", "XGBoost")],
    ):
        with col:
            metric_card(label, value)

    st.markdown("### 1. Business Problem")
    st.write(
        "Customer churn occurs when a customer stops using a company's service. "
        "Losing customers can reduce recurring revenue and increase the effort and cost "
        "needed to acquire replacements. The project frames churn as a binary classification "
        "problem: estimate whether a customer is likely to leave (Churn = Yes) or stay (Churn = No)."
    )
    st.markdown("### 2. Dataset & Customer Information")
    data_left, data_right = st.columns([1, 1])
    with data_left:
        st.markdown("**Dataset profile**")
        st.write("- 7,043 customer records.")
        st.write("- 5,174 customers did not churn (73.46%).")
        st.write("- 1,869 customers churned (26.54%).")
        st.write("- Target variable: `Churn`.")
        st.write("- `customerID` is an identifier, not a predictive input.")
    with data_right:
        churn_mix = pd.DataFrame({"Customer Outcome": ["Stayed", "Churned"], "Customers": [5174, 1869]})
        mix_fig = px.pie(
            churn_mix, names="Customer Outcome", values="Customers", hole=0.62,
            color="Customer Outcome",
            color_discrete_map={"Stayed": BLUE, "Churned": CYAN},
            title="Customer Outcome Distribution",
        )
        mix_fig.update_traces(textinfo="label+percent", textfont=dict(color=NAVY, size=12))
        st.plotly_chart(chart_layout(mix_fig, 300), use_container_width=True)

    st.markdown("**Input feature groups**")
    feature_groups = pd.DataFrame({
        "Feature Group": ["Customer profile", "Account relationship", "Telecom services", "Billing & charges"],
        "Examples": [
            "Gender, Senior Citizen, Partner, Dependents",
            "Tenure, Contract",
            "Phone Service, Multiple Lines, Internet Service, Online Security, Streaming TV / Movies",
            "Payment Method, Monthly Charges, Total Charges",
        ],
    })
    st.dataframe(feature_groups, hide_index=True, use_container_width=True)

    st.markdown("### 3. Machine Learning Workflow")
    workflow = [
        ("01 · Data preparation", "Reviewed the customer data, converted TotalCharges to numeric, and handled its 11 blank values (associated with zero-tenure records) using 0."),
        ("02 · Train / test split", "Used a stratified 80/20 split: 5,634 records for training and 1,409 for the held-out test set."),
        ("03 · Preprocessing", "Applied StandardScaler to numeric features and OneHotEncoder to categorical features through a ColumnTransformer."),
        ("04 · Model evaluation", "Compared Logistic Regression, Random Forest, XGBoost, and CatBoost using cross-validation."),
        ("05 · Final decision rule", "Selected the tuned XGBoost pipeline and an operating threshold of 0.54 based on out-of-fold training predictions."),
    ]
    for heading, description in workflow:
        st.markdown(
            f"""<div style="background:#FFFFFF;border:1px solid #DCE7F3;border-left:4px solid #2878B5;
                        border-radius:12px;padding:14px 17px;margin:9px 0;">
                    <div style="font-weight:850;color:#10233F;font-size:14px;margin-bottom:5px;">{heading}</div>
                    <div style="color:#334963;font-size:13px;line-height:1.7;">{description}</div>
                </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("### 4. Final Model Performance")
    st.write(
        "The metrics below are measured on the held-out test set using the selected "
        "0.54 decision threshold. They are distinct from the rounded cross-validation "
        "comparison shown on the Model Performance page."
    )
    performance_cols = st.columns(3)
    for col, (name, value) in zip(performance_cols * 2, TEST_METRICS.items()):
        with col:
            metric_card(name, f"{value:.2%}")
    st.caption(
        "At this threshold, the test confusion matrix contains 776 true negatives, "
        "259 false positives, 86 false negatives, and 288 true positives."
    )

    st.markdown("### 5. Explainability with SHAP")
    shap_top = SHAP_IMPORTANCE.nlargest(6, "Importance").sort_values("Importance", ascending=True)
    shap_fig = px.bar(
        shap_top, x="Importance", y="Feature", orientation="h", text="Importance",
        title="Six Most Influential Features in the Global SHAP Summary",
    )
    shap_fig.update_traces(marker_color=BLUE, texttemplate="%{text:.2f}%", textposition="outside")
    shap_fig.update_layout(xaxis_title="Global importance (%)", yaxis_title="")
    st.plotly_chart(chart_layout(shap_fig, 360), use_container_width=True)
    st.write(
        "The global SHAP analysis highlights Contract, tenure, Internet Service, and "
        "Online Security among the strongest contributors to model predictions. These "
        "importance values describe model behavior across the analyzed data; they do "
        "not prove that a feature causes a customer to churn."
    )

    st.markdown("### 6. How the Application Can Support Retention")
    value_cols = st.columns(3)
    value_cards = [
        ("Identify risk", "Prioritize customers whose predicted churn probability crosses the selected decision threshold."),
        ("Understand signals", "Use the global explainability summary to understand which customer attributes influence model outputs."),
        ("Plan engagement", "Support targeted follow-up, service reviews, and relevant retention offers instead of relying on one-size-fits-all actions."),
    ]
    for col, (heading, body) in zip(value_cols, value_cards):
        with col:
            st.markdown(
                f"""<div style="height:160px;background:#FFFFFF;border:1px solid #DCE7F3;
                            border-radius:15px;padding:17px;box-shadow:0 7px 20px rgba(20,55,95,.04);">
                        <div style="font-size:15px;font-weight:850;color:#10233F;margin-bottom:9px;">{heading}</div>
                        <div style="font-size:13px;color:#334963;line-height:1.7;">{body}</div>
                    </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("### 7. Technology Stack")
    tech_cols = st.columns(4)
    for col, tech, detail in zip(
        tech_cols,
        ["Python", "Pandas", "Scikit-learn", "XGBoost"],
        ["Core development", "Data handling", "Preprocessing & evaluation", "Final classifier"],
    ):
        with col:
            st.markdown(
                f"""<div style="background:#EAF3FF;border:1px solid #D6E7FA;border-radius:12px;
                            padding:14px;text-align:center;">
                        <div style="font-weight:900;color:#173B63;font-size:15px;">{tech}</div>
                        <div style="color:#405A76;font-size:11px;margin-top:5px;">{detail}</div>
                    </div>""",
                unsafe_allow_html=True,
            )
    st.write("Additional tools: Streamlit for the application interface, Plotly for interactive charts, Joblib for loading saved model artifacts, and SHAP for model explainability.")

    st.markdown("### 8. Project Details & Developer")
    dev_left, dev_right = st.columns([1.2, 1])
    with dev_left:
        st.markdown(
            """<div style="background:#10233F;border-radius:16px;padding:20px 22px;">
                <div style="color:#BDEBFF;font-size:11px;font-weight:800;letter-spacing:1px;">DEVELOPED BY</div>
                <div style="color:#FFFFFF;font-size:21px;font-weight:900;margin:8px 0;">Rahma Ashraf Ali Faragallah</div>
                <div style="color:#E4F0FF;font-size:13px;line-height:1.7;">AI / Machine Learning · Model Development · Explainable AI · Streamlit Deployment</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with dev_right:
        st.markdown("**Project type**")
        st.write("End-to-end machine learning application")
        st.markdown("**Final classifier**")
        st.write("Tuned XGBoost pipeline")
        st.markdown("**Decision threshold**")
        st.write(f"{threshold:.0%}")
        st.markdown("**Application framework**")
        st.write("Streamlit")

    with st.expander("Methodology notes & limitations"):
        st.write(
            "The probability shown for an individual customer is the model's estimated "
            "probability of churn; it is not the model's accuracy or recall. The 54% "
            "threshold converts that probability into a class decision. Global SHAP "
            "importance is a summary of model behavior and is not a customer-specific "
            "explanation. Model outputs should support, not replace, human review and "
            "customer-context assessment."
        )

# =========================================================
# FOOTER
# =========================================================
show_footer()
