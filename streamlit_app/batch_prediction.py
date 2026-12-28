import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from utils import get_risk_level


# ==========================================
# REQUIRED INPUT FEATURES
# ==========================================

NUMERIC_FEATURES = [
    "loan_amount",
    "income",
    "Credit_Score",
    "term",
    "property_value",
    "dtir1"
]

CATEGORY_OPTIONS = {
    "loan_type": ["type1", "type2", "type3"],
    "loan_purpose": ["p1", "p2", "p3", "p4"],
    "credit_type": ["EXP", "EQUI", "CRIF", "CIB"],
    "Credit_Worthiness": ["l1", "l2"],
    "occupancy_type": ["pr", "sr", "ir"]
}

REQUIRED_COLUMNS = (
    NUMERIC_FEATURES +
    list(CATEGORY_OPTIONS.keys())
)

MAX_ROWS = 10000


# ==========================================
# GENERATE SAMPLE DATASET
# ==========================================

def create_sample_dataset():

    sample = pd.DataFrame({

        "Applicant_ID": [
            "APP001",
            "APP002",
            "APP003",
            "APP004",
            "APP005"
        ],

        "loan_amount": [
            100000, 250000, 450000,
            150000, 200000
        ],

        "income": [
            12000, 5000, 2000,
            8000, 6000
        ],

        "Credit_Score": [
            850, 700, 500, 780, 680
        ],

        "term": [
            180, 360, 360, 240, 360
        ],

        "property_value": [
            400000, 350000, 500000,
            300000, 280000
        ],

        "dtir1": [
            15, 40, 75, 25, 45
        ],

        "loan_type": [
            "type1", "type1", "type1",
            "type2", "type1"
        ],

        "loan_purpose": [
            "p1", "p2", "p1", "p3", "p4"
        ],

        "credit_type": [
            "EXP", "EQUI", "CRIF",
            "EXP", "CIB"
        ],

        "Credit_Worthiness": [
            "l1", "l1", "l2", "l1", "l2"
        ],

        "occupancy_type": [
            "pr", "pr", "pr", "sr", "ir"
        ]

    })

    return sample


# ==========================================
# VALIDATE UPLOADED DATASET
# ==========================================

def validate_dataset(df):

    df = df.copy()

    df.columns = df.columns.str.strip()

    if df.columns.duplicated().any():

        raise ValueError(
            "Duplicate column names found."
        )

    if df.empty:

        raise ValueError(
            "The uploaded dataset is empty."
        )

    if len(df) > MAX_ROWS:

        raise ValueError(
            f"Maximum supported rows: {MAX_ROWS}"
        )

    missing_columns = [

        column for column in REQUIRED_COLUMNS

        if column not in df.columns

    ]

    if missing_columns:

        raise ValueError(
            "Missing required columns: " +
            ", ".join(missing_columns)
        )

    # Validate numerical features

    for column in NUMERIC_FEATURES:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if (
            df[column].isna().any()
            or not np.isfinite(df[column]).all()
        ):

            raise ValueError(
                f"Invalid numerical values "
                f"in column: {column}"
            )

    # Validate financial ranges

    ranges = {

        "loan_amount": (1000, 10000000),

        "income": (0, 1000000),

        "Credit_Score": (500, 900),

        "term": (12, 480),

        "property_value": (1000, 20000000),

        "dtir1": (0, 100)

    }

    for column, limits in ranges.items():

        minimum, maximum = limits

        invalid = ~df[column].between(
            minimum,
            maximum
        )

        if invalid.any():

            raise ValueError(
                f"{column} must be between "
                f"{minimum} and {maximum}."
            )

    # Validate categorical features

    for column, options in CATEGORY_OPTIONS.items():

        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
        )

        invalid = ~df[column].isin(options)

        if invalid.any():

            raise ValueError(
                f"Invalid categories in {column}. "
                f"Allowed values: {options}"
            )

    # Calculate LTV automatically

    df["LTV"] = (

        df["loan_amount"] /
        df["property_value"]

    ) * 100

    # Generate applicant IDs if missing

    if "Applicant_ID" not in df.columns:

        df.insert(

            0,

            "Applicant_ID",

            [
                f"APP{i + 1:05d}"
                for i in range(len(df))
            ]

        )

    return df


# ==========================================
# GENERATE BATCH PREDICTIONS
# ==========================================

def generate_batch_predictions(model, df):

    validated = validate_dataset(df)

    features = list(
        model.feature_names_in_
    )

    X = validated[features]

    predictions = model.predict(X)

    class_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        X
    )[:, class_index]

    results = validated[
        ["Applicant_ID"] + features
    ].copy()

    results["Default_Score"] = probabilities

    results["Default_Score_Percent"] = (
        probabilities * 100
    ).round(2)

    results["Prediction"] = [

        "Default" if value == 1
        else "No Default"

        for value in predictions

    ]

    results["Risk_Category"] = [

        get_risk_level(score)

        for score in probabilities

    ]

    return results


# ==========================================
# BATCH PREDICTION DASHBOARD
# ==========================================

def show_batch_prediction(model, model_name):

    st.subheader(
        "📂 Upload Applicant Dataset"
    )

    st.caption(
        "Upload a CSV file containing "
        "multiple applicant records."
    )

    st.info(
        "Use synthetic or anonymized data only. "
        "Do not upload confidential applicant "
        "information."
    )

    sample = create_sample_dataset()

    st.download_button(

        label="Download Sample CSV Template",

        data=sample.to_csv(index=False),

        file_name="sample_applicants.csv",

        mime="text/csv",

        on_click="ignore"

    )

    with st.expander(
        "View Sample Dataset"
    ):

        st.dataframe(
            sample,
            hide_index=True,
            use_container_width=True
        )

    uploaded_file = st.file_uploader(

        "Upload CSV File",

        type=["csv"]

    )

    if uploaded_file is None:

        return

    try:

        df = pd.read_csv(
            uploaded_file,
            dtype={"Applicant_ID": str}
        )

        st.success(
            f"File uploaded: {uploaded_file.name}"
        )

        a, b = st.columns(2)

        a.metric(
            "Uploaded Records",
            len(df)
        )

        b.metric(
            "Selected Model",
            model_name
        )

        with st.expander(
            "Preview Uploaded Dataset"
        ):

            st.dataframe(
                df.head(10),
                hide_index=True,
                use_container_width=True
            )

        # Associate saved results with
        # the current file and model.

        import hashlib

        file_hash = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        batch_key = (
            model_name,
            file_hash
        )

        if st.button(

            "Generate Batch Predictions",

            type="primary",

            use_container_width=True

        ):

            st.session_state.pop(
                "batch_results",
                None
            )

            with st.spinner(
                "Analyzing applicant records..."
            ):

                results = generate_batch_predictions(
                    model,
                    df
                )

            st.session_state.batch_results = {

                "key": batch_key,

                "data": results

            }

        saved = st.session_state.get(
            "batch_results"
        )

        if (
            saved is None
            or saved["key"] != batch_key
        ):

            return

        results = saved["data"]

        # ==================================
        # PORTFOLIO SUMMARY
        # ==================================

        st.divider()

        st.subheader(
            "📊 Portfolio Risk Summary"
        )

        total = len(results)

        average_score = results[
            "Default_Score"
        ].mean()

        risk_counts = results[
            "Risk_Category"
        ].value_counts()

        low = int(
            risk_counts.get("Low", 0)
        )

        moderate = int(
            risk_counts.get("Moderate", 0)
        )

        high = int(
            risk_counts.get("High", 0)
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Applicants",
            total
        )

        c2.metric(
            "Average Default Score",
            f"{average_score:.2%}"
        )

        c3.metric(
            "Low-Risk Applicants",
            low
        )

        c4.metric(
            "High-Risk Applicants",
            high
        )

        st.caption(
            "Risk categories use illustrative "
            "thresholds. Scores are not calibrated "
            "default probabilities."
        )

        # ==================================
        # RISK DISTRIBUTION CHART
        # ==================================

        st.subheader(
            "Portfolio Risk Distribution"
        )

        distribution = pd.DataFrame({

            "Risk Category": [
                "Low",
                "Moderate",
                "High"
            ],

            "Applicants": [
                low,
                moderate,
                high
            ]

        })

        chart_col, table_col = st.columns(2)

        with chart_col:

            fig, ax = plt.subplots(
                figsize=(6, 5)
            )

            ax.pie(

                [low, moderate, high],

                labels=[
                    "Low",
                    "Moderate",
                    "High"
                ],

                colors=[
                    "#16A34A",
                    "#EAB308",
                    "#DC2626"
                ],

                autopct=lambda p: (
                    f"{p:.1f}%"
                    if p > 0 else ""
                ),

                startangle=90,

                wedgeprops={
                    "width": 0.4,
                    "edgecolor": "white"
                }

            )

            ax.text(

                0, 0,

                str(total),

                ha="center",

                va="center",

                fontsize=22,

                fontweight="bold"

            )

            st.pyplot(fig)

            plt.close(fig)

        with table_col:

            distribution["Percentage"] = (

                distribution["Applicants"] /
                total * 100

            ).round(2)

            st.dataframe(

                distribution,

                hide_index=True,

                use_container_width=True

            )

        # ==================================
        # DEFAULT SCORE DISTRIBUTION
        # ==================================

        st.subheader(
            "Default Score Distribution"
        )

        fig, ax = plt.subplots(
            figsize=(10, 4)
        )

        ax.hist(

            results["Default_Score_Percent"],

            bins=np.linspace(0, 100, 21),

            color="#2563EB",

            edgecolor="white"

        )

        ax.set_xlabel(
            "Model Default Score (%)"
        )

        ax.set_ylabel(
            "Number of Applicants"
        )

        ax.set_xlim(0, 100)

        ax.spines["top"].set_visible(False)

        ax.spines["right"].set_visible(False)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # ==================================
        # FILTER PREDICTION RESULTS
        # ==================================

        st.divider()

        st.subheader(
            "📋 Applicant Prediction Results"
        )

        selected_risk = st.selectbox(

            "Filter by Risk Category",

            [
                "All Applicants",
                "Low",
                "Moderate",
                "High"
            ]

        )

        if selected_risk == "All Applicants":

            filtered = results.copy()

        else:

            filtered = results[

                results["Risk_Category"]
                == selected_risk

            ].copy()

        filtered = filtered.sort_values(

            "Default_Score",

            ascending=False

        )

        st.caption(
            f"Showing {len(filtered)} "
            f"of {total} applicants"
        )

        st.dataframe(

            filtered.round(4),

            hide_index=True,

            use_container_width=True

        )

        # ==================================
        # DOWNLOAD REPORTS
        # ==================================

        st.subheader(
            "📥 Download Prediction Reports"
        )

        download1, download2 = st.columns(2)

        with download1:

            st.download_button(

                label="Download Complete Report",

                data=results.to_csv(index=False),

                file_name="batch_predictions.csv",

                mime="text/csv",

                use_container_width=True,

                on_click="ignore"

            )

        with download2:

            st.download_button(

                label="Download Filtered Report",

                data=filtered.to_csv(index=False),

                file_name="filtered_predictions.csv",

                mime="text/csv",

                use_container_width=True,

                on_click="ignore"

            )

        st.info(
            "This batch analysis is intended "
            "for educational model evaluation. "
            "It must not be used for automated "
            "loan approval or rejection."
        )

    except Exception as error:

        st.error(
            f"Batch prediction failed: {error}"
        )