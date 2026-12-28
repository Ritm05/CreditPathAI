import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from utils import (
    predict_loan_default,
    get_risk_level
)


def show_what_if_analysis(model, input_data):

    st.divider()

    st.subheader("🔬 What-If Risk Analysis")

    st.caption(
        "Modify financial parameters and compare "
        "the original and simulated model scores."
    )

    original = input_data.copy()

    original_result = predict_loan_default(
        model,
        original
    )

    original_score = original_result[
        "probability_default"
    ]

    with st.form("what_if_form"):

        col1, col2 = st.columns(2)

        with col1:

            new_income = st.number_input(
                "Modified Monthly Income ($)",
                min_value=0,
                value=int(original["income"]),
                step=500
            )

            new_loan_amount = st.number_input(
                "Modified Loan Amount ($)",
                min_value=1000,
                value=int(original["loan_amount"]),
                step=5000
            )

            new_credit_score = st.slider(
                "Modified Credit Score",
                min_value=500,
                max_value=900,
                value=int(original["Credit_Score"])
            )

        with col2:

            new_dti = st.slider(
                "Modified Debt-to-Income Ratio (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(original["dtir1"])
            )

            new_term = st.number_input(
                "Modified Loan Term (Months)",
                min_value=12,
                max_value=480,
                value=int(original["term"]),
                step=12
            )

            new_property_value = st.number_input(
                "Modified Property Value ($)",
                min_value=1000,
                value=int(original["property_value"]),
                step=5000
            )

        simulate = st.form_submit_button(
            "Simulate New Scenario",
            type="primary",
            use_container_width=True
        )

    if simulate:

        modified = original.copy()

        modified.update({

            "income": new_income,

            "loan_amount": new_loan_amount,

            "Credit_Score": new_credit_score,

            "dtir1": new_dti,

            "term": new_term,

            "property_value": new_property_value,

            "LTV": (
                new_loan_amount /
                new_property_value
            ) * 100

        })

        try:

            modified_result = predict_loan_default(
                model,
                modified
            )

            modified_score = modified_result[
                "probability_default"
            ]

            difference = (
                modified_score - original_score
            ) * 100

            original_risk = get_risk_level(
                original_score
            )

            modified_risk = get_risk_level(
                modified_score
            )

            st.subheader("Simulation Results")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Original Default Score",
                f"{original_score:.2%}"
            )

            c2.metric(
                "Simulated Default Score",
                f"{modified_score:.2%}"
            )

            c3.metric(
                "Score Change",
                f"{difference:+.2f} pp",
                delta=f"{difference:+.2f} pp",
                delta_color="inverse"
            )

            r1, r2 = st.columns(2)

            r1.metric(
                "Original Risk Category",
                original_risk
            )

            r2.metric(
                "Simulated Risk Category",
                modified_risk
            )

            if difference < -0.000001:

                st.success(
                    f"The simulated model score "
                    f"decreased by "
                    f"{abs(difference):.2f} "
                    f"percentage points."
                )

            elif difference > 0.000001:

                st.warning(
                    f"The simulated model score "
                    f"increased by "
                    f"{difference:.2f} "
                    f"percentage points."
                )

            else:

                st.info(
                    "No significant change "
                    "in the model score."
                )

            # ==================================
            # SCORE COMPARISON CHART
            # ==================================

            fig, ax = plt.subplots(
                figsize=(8, 3)
            )

            labels = [
                "Original Scenario",
                "Modified Scenario"
            ]

            scores = [
                original_score * 100,
                modified_score * 100
            ]

            modified_color = (
                "#16A34A"
                if difference < 0
                else "#DC2626"
                if difference > 0
                else "#64748B"
            )

            bars = ax.barh(
                labels,
                scores,
                color=[
                    "#2563EB",
                    modified_color
                ]
            )

            ax.set_xlim(0, 110)

            ax.set_xlabel(
                "Model Default Score (%)"
            )

            ax.set_title(
                "Original vs Modified Scenario"
            )

            for bar, score in zip(
                bars,
                scores
            ):

                ax.text(
                    bar.get_width() + 1,
                    bar.get_y() +
                    bar.get_height() / 2,
                    f"{score:.2f}%",
                    va="center"
                )

            ax.spines["top"].set_visible(False)

            ax.spines["right"].set_visible(False)

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

            # ==================================
            # PARAMETER COMPARISON
            # ==================================

            st.subheader(
                "Financial Parameter Comparison"
            )

            comparison = pd.DataFrame({

                "Parameter": [

                    "Monthly Income",
                    "Loan Amount",
                    "Credit Score",
                    "Debt-to-Income Ratio",
                    "Loan Term",
                    "Property Value",
                    "Loan-to-Value Ratio"

                ],

                "Original": [

                    original["income"],
                    original["loan_amount"],
                    original["Credit_Score"],
                    original["dtir1"],
                    original["term"],
                    original["property_value"],
                    original["LTV"]

                ],

                "Modified": [

                    modified["income"],
                    modified["loan_amount"],
                    modified["Credit_Score"],
                    modified["dtir1"],
                    modified["term"],
                    modified["property_value"],
                    modified["LTV"]

                ]

            })

            comparison["Change"] = (
                comparison["Modified"] -
                comparison["Original"]
            )

            st.dataframe(
                comparison.round(2),
                hide_index=True,
                use_container_width=True
            )

            # ==================================
            # DOWNLOAD SIMULATION REPORT
            # ==================================

            report = pd.DataFrame([

                {
                    "Scenario": "Original",
                    **original,
                    "Default Score": original_score,
                    "Risk Category": original_risk
                },

                {
                    "Scenario": "Modified",
                    **modified,
                    "Default Score": modified_score,
                    "Risk Category": modified_risk
                }

            ])

            st.download_button(

                label="Download Simulation Report",

                data=report.to_csv(index=False),

                file_name="what_if_analysis.csv",

                mime="text/csv",

                use_container_width=True,

                on_click="ignore"

            )

            st.info(
                "This simulation explains how the "
                "trained model responds to hypothetical "
                "input changes. It does not establish "
                "causation or guarantee repayment outcomes."
            )

        except Exception as error:

            st.error(
                f"Simulation failed: {error}"
            )