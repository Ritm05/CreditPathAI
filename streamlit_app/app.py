import streamlit as st
import pandas as pd

from explainability import show_explanation
from what_if import show_what_if_analysis
from batch_prediction import show_batch_prediction
from model_reliability import show_model_reliability

from utils import (
    load_model,
    predict_loan_default,
    get_available_models,
    get_model_performance,
    get_risk_level,
    get_recommendations
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CreditPathAI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-header {
    background: linear-gradient(
        135deg, #10233e, #24558c
    );
    padding: 28px;
    border-radius: 14px;
    color: white;
    margin-bottom: 25px;
}

.main-header h1 {
    color: white;
    margin: 0;
}

.main-header p {
    color: #dbeafe;
    margin-top: 8px;
}

div[data-testid="stMetric"] {
    border: 1px solid #94a3b850;
    border-radius: 12px;
    padding: 15px;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


def show_header(title, subtitle):

    st.markdown(
        f"""
        <div class="main-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 3. SESSION STATE
# ==========================================

if "assessment" not in st.session_state:

    st.session_state.assessment = None


# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("🏦 CreditPathAI")

st.sidebar.caption(
    "Intelligent Credit Risk Analytics"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Risk Assessment",
        "What-If Analysis",
        "Batch Prediction",
        "Model Analytics",
        "Model Reliability & Fairness",
        "About Project"
    ]
)

st.sidebar.divider()

available_models = get_available_models()

if not available_models:

    st.error(
        "No trained models found. "
        "Run train_models.py first."
    )

    st.stop()

default_index = (
    available_models.index("Random Forest")
    if "Random Forest" in available_models
    else 0
)

selected_model = st.sidebar.selectbox(
    "Machine Learning Model",
    available_models,
    index=default_index
)

st.sidebar.divider()

st.sidebar.info(
    "Academic machine learning prototype. "
    "Not intended for automated lending decisions."
)

performance = get_model_performance()


# ==========================================
# 5. RISK ASSESSMENT PAGE
# ==========================================

def risk_assessment_page():

    show_header(
        "Credit Risk Assessment",
        "Machine learning-powered loan default "
        "analysis with Explainable AI"
    )

    # MODEL PERFORMANCE

    if performance is not None:

        selected = performance[
            performance["Model"] == selected_model
        ]

        if not selected.empty:

            row = selected.iloc[0]

            a, b, c = st.columns(3)

            a.metric(
                "Test Accuracy",
                f"{row['Accuracy']:.2%}"
            )

            b.metric(
                "ROC-AUC",
                f"{row['ROC-AUC']:.4f}"
            )

            c.metric(
                "F1 Score",
                f"{row['F1 Score']:.2%}"
            )

    st.divider()

    # APPLICANT FORM

    with st.form("applicant_form"):

        st.subheader(
            "📋 Applicant Financial Details"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            loan_amount = st.number_input(
                "Loan Amount ($)",
                min_value=1000,
                max_value=10000000,
                value=150000,
                step=1000
            )

            income = st.number_input(
                "Monthly Income ($)",
                min_value=0,
                max_value=1000000,
                value=5000,
                step=100
            )

            credit_score = st.slider(
                "Credit Score",
                500,
                900,
                700
            )

        with col2:

            term = st.number_input(
                "Loan Term (Months)",
                min_value=12,
                max_value=480,
                value=360,
                step=12
            )

            property_value = st.number_input(
                "Property Value ($)",
                min_value=1000,
                max_value=20000000,
                value=250000,
                step=1000
            )

            dtir1 = st.slider(
                "Debt-to-Income Ratio (%)",
                0.0,
                100.0,
                36.0
            )

        with col3:

            loan_type = st.selectbox(
                "Loan Type",
                ["type1", "type2", "type3"]
            )

            loan_purpose = st.selectbox(
                "Loan Purpose",
                ["p1", "p2", "p3", "p4"]
            )

            credit_type = st.selectbox(
                "Credit Type",
                ["EXP", "EQUI", "CRIF", "CIB"]
            )

        col4, col5 = st.columns(2)

        with col4:

            credit_worthiness = st.selectbox(
                "Credit Worthiness",
                ["l1", "l2"]
            )

        with col5:

            occupancy_type = st.selectbox(
                "Occupancy Type",
                ["pr", "sr", "ir"]
            )

        submitted = st.form_submit_button(
            "Analyze Credit Risk",
            type="primary",
            use_container_width=True
        )

    # GENERATE PREDICTION

    if submitted:

        st.session_state.assessment = None

        ltv = (
            loan_amount / property_value
        ) * 100

        input_data = {

            "loan_amount": loan_amount,
            "income": income,
            "Credit_Score": credit_score,
            "term": term,
            "property_value": property_value,
            "dtir1": dtir1,
            "LTV": ltv,
            "loan_type": loan_type,
            "loan_purpose": loan_purpose,
            "credit_type": credit_type,
            "Credit_Worthiness": credit_worthiness,
            "occupancy_type": occupancy_type

        }

        try:

            with st.spinner(
                "Analyzing applicant data..."
            ):

                model = load_model(selected_model)

                result = predict_loan_default(
                    model,
                    input_data
                )

            score = result["probability_default"]

            risk_level = get_risk_level(score)

            st.session_state.assessment = {

                "model_name": selected_model,
                "input_data": input_data,
                "result": result,
                "score": score,
                "risk_level": risk_level,
                "ltv": ltv

            }

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

    # DISPLAY RESULTS

    assessment = st.session_state.assessment

    if assessment is None:

        return

    if assessment["model_name"] != selected_model:

        st.info(
            "You have selected a different model. "
            "Click Analyze Credit Risk to generate "
            "a new assessment."
        )

        return

    input_data = assessment["input_data"]

    result = assessment["result"]

    score = assessment["score"]

    risk_level = assessment["risk_level"]

    ltv = assessment["ltv"]

    st.divider()

    st.subheader("📊 Credit Risk Analysis")

    st.caption(
        f"Last submitted assessment | "
        f"Model: {selected_model}"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Model Default Score",
        f"{score:.2%}"
    )

    b.metric(
        "Risk Category",
        risk_level
    )

    c.metric(
        "Loan-to-Value Ratio",
        f"{ltv:.2f}%"
    )

    st.progress(
        float(max(0.0, min(1.0, score)))
    )

    if risk_level == "Low":

        st.success("Low estimated risk")

    elif risk_level == "Moderate":

        st.warning("Moderate estimated risk")

    else:

        st.error("High estimated risk")

    st.caption(
        "Risk bands are illustrative. "
        "Model scores are not calibrated "
        "real-world default probabilities."
    )

    st.write(
        "**Model classification:**",
        result["prediction_label"]
    )

    # EXPLAINABLE AI

    with st.expander(
        "🧠 Explainable AI — Risk Factors",
        expanded=True
    ):

        try:

            model = load_model(selected_model)

            show_explanation(
                model,
                input_data
            )

        except Exception as error:

            st.warning(
                f"SHAP explanation unavailable: "
                f"{error}"
            )

    # REVIEW RECOMMENDATIONS

    st.divider()

    st.subheader(
        "💡 Suggested Review Actions"
    )

    for recommendation in get_recommendations(
        risk_level
    ):

        st.write("•", recommendation)

    st.caption(
        "These suggestions are illustrative "
        "and require human review."
    )

    # WHAT-IF INFORMATION

    st.divider()

    st.subheader(
        "🔬 Explore Alternative Scenarios"
    )

    st.info(
        "Your assessment has been saved for "
        "this session. Select What-If Analysis "
        "from the sidebar to simulate changes "
        "in financial parameters."
    )

    # DOWNLOAD REPORT

    st.subheader(
        "📥 Download Assessment"
    )

    report = pd.DataFrame([{

        **input_data,

        "Model": selected_model,

        "Default Score": score,

        "Risk Category": risk_level,

        "Prediction":
            result["prediction_label"]

    }])

    st.download_button(

        label="Download Assessment Report",

        data=report.to_csv(index=False),

        file_name="credit_risk_report.csv",

        mime="text/csv",

        use_container_width=True,

        on_click="ignore"

    )


# ==========================================
# 6. WHAT-IF ANALYSIS PAGE
# ==========================================

def what_if_page():

    show_header(
        "What-If Risk Simulator",
        "Explore hypothetical financial scenarios "
        "using trained machine learning models"
    )

    assessment = st.session_state.assessment

    if assessment is None:

        st.warning(
            "No applicant assessment is available."
        )

        st.info(
            "Go to Risk Assessment and generate "
            "an assessment first."
        )

        return

    if assessment["model_name"] != selected_model:

        st.warning(
            "The selected model differs from "
            "the original assessment model."
        )

        st.info(
            f"Original model: "
            f"{assessment['model_name']}. "
            "Select that model or generate "
            "a new assessment."
        )

        return

    input_data = assessment["input_data"]

    st.subheader(
        "Original Applicant Assessment"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Default Score",
        f"{assessment['score']:.2%}"
    )

    b.metric(
        "Risk Category",
        assessment["risk_level"]
    )

    c.metric(
        "Monthly Income",
        f"${input_data['income']:,.0f}"
    )

    d.metric(
        "Loan Amount",
        f"${input_data['loan_amount']:,.0f}"
    )

    st.caption(
        f"Simulation model: {selected_model}"
    )

    with st.expander(
        "View Original Applicant Details"
    ):

        details = pd.DataFrame({

            "Feature": list(input_data.keys()),

            "Value": [
                str(value)
                for value in input_data.values()
            ]

        })

        st.dataframe(
            details,
            hide_index=True,
            use_container_width=True
        )

    try:

        model = load_model(selected_model)

        show_what_if_analysis(
            model,
            input_data
        )

    except Exception as error:

        st.error(
            f"What-If Analysis failed: {error}"
        )


# ==========================================
# 7. BATCH PREDICTION PAGE
# ==========================================

def batch_prediction_page():

    show_header(
        "Batch Loan Risk Prediction",
        "Analyze multiple applicants and explore "
        "portfolio-level credit risk"
    )

    st.caption(
        f"Selected prediction model: "
        f"{selected_model}"
    )

    try:

        model = load_model(selected_model)

        show_batch_prediction(
            model,
            selected_model
        )

    except Exception as error:

        st.error(
            f"Batch Prediction failed: {error}"
        )


# ==========================================
# 8. MODEL ANALYTICS PAGE
# ==========================================

def model_analytics_page():

    show_header(
        "Model Performance Analytics",
        "Compare machine learning algorithms "
        "and evaluation metrics"
    )

    st.caption(
        "Evaluation on the held-out test dataset"
    )

    if performance is None or performance.empty:

        st.warning(
            "Model performance report not found."
        )

        return

    best = performance.sort_values(
        "ROC-AUC",
        ascending=False
    ).iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Highest ROC-AUC Model",
        best["Model"]
    )

    b.metric(
        "Model Accuracy",
        f"{best['Accuracy']:.2%}"
    )

    c.metric(
        "ROC-AUC",
        f"{best['ROC-AUC']:.4f}"
    )

    st.divider()

    st.subheader("📋 Model Comparison")

    st.dataframe(
        performance.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader(
        "📊 Classification Metrics"
    )

    chart_data = performance.set_index(
        "Model"
    )[
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]
    ]

    st.bar_chart(chart_data)

    st.subheader(
        "📈 ROC-AUC Comparison"
    )

    st.bar_chart(
        performance.set_index("Model")[
            "ROC-AUC"
        ]
    )

    if "Average Precision" in performance.columns:

        st.subheader(
            "Average Precision Comparison"
        )

        st.bar_chart(
            performance.set_index("Model")[
                "Average Precision"
            ]
        )

    if "Training Time" in performance.columns:

        st.subheader(
            "⏱️ Training Time Comparison"
        )

        st.caption(
            "Training time measured in seconds"
        )

        st.bar_chart(
            performance.set_index("Model")[
                "Training Time"
            ]
        )

    st.download_button(

        label="Download Model Performance Report",

        data=performance.to_csv(index=False),

        file_name="model_performance_report.csv",

        mime="text/csv",

        use_container_width=True,

        on_click="ignore"

    )


# ==========================================
# 9. MODEL RELIABILITY AND FAIRNESS PAGE
# ==========================================

def model_reliability_page():

    show_header(
        "Model Reliability & Fairness",
        "Advanced classification evaluation, "
        "probability calibration and fairness auditing"
    )

    st.caption(
        f"Selected evaluation model: "
        f"{selected_model}"
    )

    try:

        show_model_reliability(
            selected_model
        )

    except Exception as error:

        st.error(
            f"Model reliability analysis failed: "
            f"{error}"
        )

        st.info(
            "Verify that all evaluation CSV files "
            "exist inside streamlit_app/evaluation. "
            "If necessary, run evaluate_models.py."
        )


# ==========================================
# 10. ABOUT PROJECT PAGE
# ==========================================

def about_project_page():

    show_header(
        "About CreditPathAI",
        "Intelligent Loan Default Prediction "
        "and Risk Analytics System"
    )

    st.write("""
    CreditPathAI is an academic machine learning
    project designed to analyze loan default risk
    using applicant financial information.

    The platform integrates machine learning,
    explainable AI, scenario simulation,
    batch prediction, portfolio analytics,
    advanced model evaluation and fairness
    auditing into an interactive dashboard.
    """)

    st.subheader("📊 Project Statistics")

    a, b, c, d = st.columns(4)

    a.metric(
        "Dataset Records",
        "148,670"
    )

    b.metric(
        "ML Models",
        len(available_models)
    )

    c.metric(
        "Input Features",
        "12"
    )

    d.metric(
        "Batch Limit",
        "10,000"
    )

    st.divider()

    st.subheader("🚀 Key Features")

    st.write("""
    - Interactive loan risk assessment
    - Multiple machine learning models
    - Automated preprocessing pipelines
    - Automatic loan-to-value calculation
    - Credit risk classification
    - SHAP-based Explainable AI
    - Individual feature contribution analysis
    - Interactive What-If Analysis
    - Original vs simulated score comparison
    - CSV-based batch prediction
    - Automated input validation
    - Portfolio risk distribution
    - Default score distribution
    - Risk category filtering
    - Model performance analytics
    - Confusion matrix visualization
    - ROC curve comparison
    - Precision-recall curve comparison
    - Probability calibration analysis
    - Brier score comparison
    - Gender and age-group fairness auditing
    - Group performance disparity analysis
    - Downloadable prediction and evaluation reports
    """)

    st.subheader("💻 Technology Stack")

    st.write("""
    - Python
    - Streamlit
    - Scikit-learn
    - Pandas
    - NumPy
    - SHAP
    - Matplotlib
    - Joblib
    - Git and GitHub
    """)

    st.subheader(
        "⚙️ Machine Learning Workflow"
    )

    st.write("""
    1. Data collection
    2. Exploratory data analysis
    3. Feature selection
    4. Train-test splitting
    5. Missing value imputation
    6. Categorical encoding
    7. Feature scaling
    8. Model training
    9. Model performance evaluation
    10. Loan risk prediction
    11. SHAP-based prediction explanation
    12. What-If scenario simulation
    13. Batch prediction
    14. Portfolio risk analysis
    15. Probability calibration assessment
    16. Fairness auditing
    17. Report generation
    """)

    st.subheader(
        "🧠 Explainable Artificial Intelligence"
    )

    st.write("""
    CreditPathAI uses SHAP
    (SHapley Additive exPlanations)
    to explain individual model predictions.

    SHAP estimates how input features contribute
    positively or negatively to the model's
    default score relative to a reference dataset.
    """)

    st.subheader(
        "🔬 What-If Risk Analysis"
    )

    st.write("""
    The What-If simulator allows users to modify
    financial parameters and compare the model's
    original and simulated default scores.

    These simulations describe model behavior,
    not causal effects or guaranteed outcomes.
    """)

    st.subheader(
        "📂 Batch Loan Risk Prediction"
    )

    st.write("""
    The batch prediction module processes
    multiple applicant records through
    a single CSV upload.

    It supports numerical and categorical
    validation, automatic LTV calculation,
    vectorized predictions, portfolio analytics,
    risk filtering and downloadable reports.

    The configured upload limit is 10,000 records.
    """)

    st.subheader(
        "📈 Model Reliability and Fairness"
    )

    st.write("""
    The advanced evaluation dashboard includes
    confusion matrices, ROC curves,
    precision-recall curves, calibration curves,
    Brier scores and demographic group analysis.

    Gender and age are used for descriptive
    fairness evaluation rather than as direct
    model input features.

    The fairness audit examines differences
    in true positive rates, false positive rates,
    accuracy and predicted default rates.
    """)

    st.subheader(
        "⚠️ Project Limitations"
    )

    st.write("""
    - This application is an educational prototype.
    - External dataset validation is pending.
    - Model probabilities are not recalibrated.
    - Fairness results are descriptive.
    - Historical bias and proxy variables may remain.
    - Input definitions require verification.
    - Additional data leakage checks are required.
    - Batch processing capacity requires benchmarking.
    - SHAP explanations do not establish causation.
    - Only synthetic or anonymized applicant
      information should be uploaded.
    - The system must not be used for automated
      loan approval or rejection.
    """)

    st.divider()

    st.subheader("👩‍💻 Developer")

    st.write("**Ritwika Mukherjee**")

    st.caption(
        "Computer Science and Business Systems | "
        "Aspiring Software Development Engineer"
    )

    st.markdown(
        "[GitHub Profile]"
        "(https://github.com/Ritm05)"
    )


# ==========================================
# 11. PAGE NAVIGATION
# ==========================================

if page == "Risk Assessment":

    risk_assessment_page()

elif page == "What-If Analysis":

    what_if_page()

elif page == "Batch Prediction":

    batch_prediction_page()

elif page == "Model Analytics":

    model_analytics_page()

elif page == "Model Reliability & Fairness":

    model_reliability_page()

elif page == "About Project":

    about_project_page()


# ==========================================
# 12. SIDEBAR FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "CreditPathAI | Version 6.0"
)

st.sidebar.caption(
    "Machine Learning + Explainable AI "
    "+ What-If Analysis + Batch Prediction "
    "+ Model Reliability"
)