
import shap
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from synthetic_background import (
    generate_synthetic_background
)


FEATURE_LABELS = {
    "loan_amount": "Loan Amount",
    "income": "Monthly Income",
    "Credit_Score": "Credit Score",
    "term": "Loan Term",
    "property_value": "Property Value",
    "dtir1": "Debt-to-Income Ratio",
    "LTV": "Loan-to-Value Ratio",
    "loan_type": "Loan Type",
    "loan_purpose": "Loan Purpose",
    "credit_type": "Credit Type",
    "Credit_Worthiness": "Credit Worthiness",
    "occupancy_type": "Occupancy Type"
}


@st.cache_data
def load_background(features):

    background = generate_synthetic_background(
        n_samples=50,
        random_state=42
    )

    return background[list(features)]


def explain_prediction(model, input_data):

    features = list(model.feature_names_in_)

    input_df = pd.DataFrame(
        [input_data]
    )[features]

    background = load_background(
        tuple(features)
    )

    categorical_features = list(
        background.select_dtypes(
            include=["object", "string", "category"]
        ).columns
    )

    category_maps = {}

    encoded_background = background.copy()

    encoded_input = input_df.copy()

    for feature in categorical_features:

        categories = sorted(
            set(background[feature].astype(str))
            | set(input_df[feature].astype(str))
        )

        mapping = {
            category: index
            for index, category
            in enumerate(categories)
        }

        category_maps[feature] = {
            index: category
            for category, index
            in mapping.items()
        }

        encoded_background[feature] = (
            background[feature]
            .astype(str)
            .map(mapping)
        )

        encoded_input[feature] = (
            input_df[feature]
            .astype(str)
            .map(mapping)
        )

    class_index = list(
        model.classes_
    ).index(1)

    def predict_default(data):

        decoded = pd.DataFrame(
            data,
            columns=features
        )

        for feature in features:

            if feature in category_maps:

                decoded[feature] = (
                    decoded[feature]
                    .round()
                    .astype(int)
                    .map(category_maps[feature])
                )

            else:

                decoded[feature] = pd.to_numeric(
                    decoded[feature]
                )

        return model.predict_proba(
            decoded
        )[:, class_index]

    masker = shap.maskers.Independent(
        encoded_background.astype(float),
        max_samples=50
    )

    explainer = shap.Explainer(
        predict_default,
        masker,
        algorithm="permutation",
        feature_names=features,
        seed=42
    )

    explanation = explainer(
        encoded_input.astype(float),
        max_evals=251,
        silent=True
    )

    shap_values = np.asarray(
        explanation.values[0]
    ).reshape(-1)

    base_value = float(
        np.asarray(
            explanation.base_values
        ).reshape(-1)[0]
    )

    result = pd.DataFrame({

        "Feature": [
            FEATURE_LABELS.get(feature, feature)
            for feature in features
        ],

        "Contribution": shap_values
    })

    result["Impact"] = (
        result["Contribution"].abs()
    )

    result = result.sort_values(
        "Impact",
        ascending=False
    )

    return result, base_value


def show_explanation(model, input_data):

    st.divider()

    st.subheader(
        "Explainable AI - Risk Factors"
    )

    st.caption(
        "Understand how individual features "
        "influence the model's default score."
    )

    st.info(
        "Explanations use 50 synthetic reference "
        "applicant profiles. The baseline is "
        "illustrative and does not represent "
        "the actual borrower population."
    )

    try:

        with st.spinner(
            "Generating SHAP explanation..."
        ):

            result, base_value = explain_prediction(
                model,
                input_data
            )

        features = list(
            model.feature_names_in_
        )

        input_df = pd.DataFrame(
            [input_data]
        )[features]

        score = float(
            model.predict_proba(input_df)[
                0,
                list(model.classes_).index(1)
            ]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Synthetic Baseline",
            f"{base_value:.2%}"
        )

        c2.metric(
            "Applicant Score",
            f"{score:.2%}"
        )

        c3.metric(
            "Score Difference",
            f"{(score - base_value) * 100:+.2f} pp"
        )

        chart_data = result.sort_values(
            "Impact",
            ascending=True
        )

        colors = [

            "#DC2626" if value > 0
            else "#16A34A" if value < 0
            else "#94A3B8"

            for value in
            chart_data["Contribution"]
        ]

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.barh(
            chart_data["Feature"],
            chart_data["Contribution"] * 100,
            color=colors
        )

        ax.axvline(
            0,
            color="gray",
            linewidth=1
        )

        ax.set_xlabel(
            "Contribution (percentage points)"
        )

        ax.set_title(
            "Individual Feature Contributions"
        )

        ax.spines["top"].set_visible(False)

        ax.spines["right"].set_visible(False)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "Red: increases model score. "
            "Green: decreases model score."
        )

        left, right = st.columns(2)

        increasing = result[
            result["Contribution"] > 0
        ].head(3)

        decreasing = result[
            result["Contribution"] < 0
        ].head(3)

        with left:

            st.markdown(
                "#### Risk-Increasing Factors"
            )

            if increasing.empty:

                st.write(
                    "No positive contributions."
                )

            for _, row in increasing.iterrows():

                st.warning(
                    f"{row['Feature']}: "
                    f"+{row['Contribution'] * 100:.2f} pp"
                )

        with right:

            st.markdown(
                "#### Risk-Decreasing Factors"
            )

            if decreasing.empty:

                st.write(
                    "No negative contributions."
                )

            for _, row in decreasing.iterrows():

                st.success(
                    f"{row['Feature']}: "
                    f"{row['Contribution'] * 100:.2f} pp"
                )

        with st.expander(
            "View Detailed SHAP Values"
        ):

            display = result.copy()

            display["Contribution"] *= 100

            display = display.rename(
                columns={
                    "Contribution":
                    "Contribution (pp)"
                }
            )

            st.dataframe(
                display[
                    [
                        "Feature",
                        "Contribution (pp)"
                    ]
                ].round(4),
                hide_index=True,
                use_container_width=True
            )

        reconstructed_score = (
            base_value
            + result["Contribution"].sum()
        )

        difference = abs(
            score - reconstructed_score
        )

        with st.expander(
            "Explanation Consistency Check"
        ):

            st.write(
                f"Model score: {score:.6f}"
            )

            st.write(
                f"Reconstructed score: "
                f"{reconstructed_score:.6f}"
            )

            st.write(
                f"Absolute difference: "
                f"{difference:.8f}"
            )

            if difference < 0.0001:

                st.success(
                    "SHAP additivity check passed."
                )

            else:

                st.warning(
                    "Explanation consistency "
                    "requires further review."
                )

        st.info(
            "SHAP describes model behavior relative "
            "to synthetic reference profiles. "
            "Independent feature masking can create "
            "unrealistic combinations of correlated "
            "financial variables. Explanations do "
            "not establish causation or guarantee "
            "real-world lending outcomes."
        )

    except Exception as error:

        st.error(
            f"Explanation failed: {error}"
        )
