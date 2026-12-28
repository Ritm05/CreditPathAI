from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# FILE PATHS
# ==========================================

EVALUATION_DIR = (
    Path(__file__).resolve().parent
    / "evaluation"
)

MODEL_COLORS = {
    "Random Forest": "#2563EB",
    "Decision Tree": "#16A34A",
    "Logistic Regression": "#EA580C"
}


# ==========================================
# LOAD EVALUATION REPORTS
# ==========================================

@st.cache_data
def load_evaluation_report(filename):

    path = EVALUATION_DIR / filename

    if not path.exists():

        return None

    return pd.read_csv(path)


# ==========================================
# MAIN RELIABILITY DASHBOARD
# ==========================================

def show_model_reliability(selected_model):

    st.subheader(
        "Advanced Model Evaluation"
    )

    st.caption(
        "Analyze classification performance, "
        "probability reliability and group-level "
        "performance differences."
    )

    metrics = load_evaluation_report(
        "advanced_metrics.csv"
    )

    confusion = load_evaluation_report(
        "confusion_matrices.csv"
    )

    roc_data = load_evaluation_report(
        "roc_curves.csv"
    )

    pr_data = load_evaluation_report(
        "precision_recall_curves.csv"
    )

    calibration = load_evaluation_report(
        "calibration_curves.csv"
    )

    fairness = load_evaluation_report(
        "fairness_report.csv"
    )

    reports = [
        metrics,
        confusion,
        roc_data,
        pr_data,
        calibration,
        fairness
    ]

    if any(report is None for report in reports):

        st.error(
            "Evaluation reports are missing. "
            "Run python evaluate_models.py first."
        )

        return

    selected = metrics[
        metrics["Model"] == selected_model
    ]

    if selected.empty:

        st.warning(
            "Evaluation results are unavailable "
            "for the selected model."
        )

        return

    row = selected.iloc[0]

    # ======================================
    # SUMMARY METRICS
    # ======================================

    st.subheader(
        f"Performance Overview — {selected_model}"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Accuracy",
        f"{row['Accuracy']:.2%}"
    )

    b.metric(
        "ROC-AUC",
        f"{row['ROC-AUC']:.4f}"
    )

    c.metric(
        "Recall",
        f"{row['Recall']:.2%}"
    )

    d.metric(
        "Brier Score",
        f"{row['Brier Score']:.4f}"
    )

    st.caption(
        "Lower Brier scores indicate better "
        "overall probabilistic prediction quality."
    )

    st.divider()

    # ======================================
    # EVALUATION TABS
    # ======================================

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([

        "Confusion Matrix",

        "ROC Curves",

        "Precision-Recall",

        "Calibration",

        "Fairness Audit",

        "Evaluation Reports"

    ])


    # ======================================
    # TAB 1 — CONFUSION MATRIX
    # ======================================

    with tab1:

        st.subheader(
            "Confusion Matrix"
        )

        matrix_row = confusion[
            confusion["Model"] == selected_model
        ]

        if not matrix_row.empty:

            values = matrix_row.iloc[0]

            tn = int(values["True Negative"])

            fp = int(values["False Positive"])

            fn = int(values["False Negative"])

            tp = int(values["True Positive"])

            matrix = np.array([

                [tn, fp],

                [fn, tp]

            ])

            a, b, c, d = st.columns(4)

            a.metric("True Negative", tn)

            b.metric("False Positive", fp)

            c.metric("False Negative", fn)

            d.metric("True Positive", tp)

            fig, ax = plt.subplots(
                figsize=(6, 5)
            )

            image = ax.imshow(
                matrix,
                cmap="Blues"
            )

            ax.set_xticks([0, 1])

            ax.set_yticks([0, 1])

            ax.set_xticklabels([
                "No Default",
                "Default"
            ])

            ax.set_yticklabels([
                "No Default",
                "Default"
            ])

            ax.set_xlabel(
                "Predicted Class"
            )

            ax.set_ylabel(
                "Actual Class"
            )

            ax.set_title(
                selected_model
            )

            for i in range(2):

                for j in range(2):

                    color = (
                        "white"
                        if matrix[i, j] >
                        matrix.max() / 2
                        else "black"
                    )

                    ax.text(

                        j,

                        i,

                        f"{matrix[i, j]:,}",

                        ha="center",

                        va="center",

                        color=color,

                        fontsize=16,

                        fontweight="bold"

                    )

            fig.colorbar(image, ax=ax)

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

            st.subheader(
                "Classification Error Analysis"
            )

            x, y, z = st.columns(3)

            x.metric(

                "Specificity",

                f"{row['Specificity']:.2%}"

            )

            y.metric(

                "False Positive Rate",

                f"{row['False Positive Rate']:.2%}"

            )

            z.metric(

                "False Negative Rate",

                f"{row['False Negative Rate']:.2%}"

            )

            st.info(
                f"The selected model classified "
                f"{fn:,} actual default cases "
                f"as non-default cases."
            )


    # ======================================
    # TAB 2 — ROC CURVES
    # ======================================

    with tab2:

        st.subheader(
            "Receiver Operating Characteristic"
        )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        for model_name in roc_data[
            "Model"
        ].unique():

            data = roc_data[
                roc_data["Model"] == model_name
            ]

            auc = metrics.loc[

                metrics["Model"] == model_name,

                "ROC-AUC"

            ].iloc[0]

            ax.plot(

                data["False Positive Rate"],

                data["True Positive Rate"],

                label=(
                    f"{model_name} "
                    f"(AUC = {auc:.4f})"
                ),

                color=MODEL_COLORS.get(
                    model_name
                ),

                linewidth=2

            )

        ax.plot(

            [0, 1],

            [0, 1],

            linestyle="--",

            color="gray",

            label="Random Classifier"

        )

        ax.set_xlabel(
            "False Positive Rate"
        )

        ax.set_ylabel(
            "True Positive Rate"
        )

        ax.set_xlim(0, 1)

        ax.set_ylim(0, 1.02)

        ax.legend()

        ax.grid(alpha=0.2)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "Higher ROC-AUC indicates stronger "
            "ranking ability across classification "
            "thresholds."
        )


    # ======================================
    # TAB 3 — PRECISION-RECALL CURVES
    # ======================================

    with tab3:

        st.subheader(
            "Precision-Recall Comparison"
        )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        for model_name in pr_data[
            "Model"
        ].unique():

            data = pr_data[
                pr_data["Model"] == model_name
            ]

            ap = metrics.loc[

                metrics["Model"] == model_name,

                "Average Precision"

            ].iloc[0]

            ax.step(

                data["Recall"],

                data["Precision"],

                where="post",

                label=(
                    f"{model_name} "
                    f"(AP = {ap:.4f})"
                ),

                color=MODEL_COLORS.get(
                    model_name
                ),

                linewidth=2

            )

        if not confusion.empty:

            first = confusion.iloc[0]

            positives = (
                first["True Positive"]
                + first["False Negative"]
            )

            total = (
                positives
                + first["True Negative"]
                + first["False Positive"]
            )

            if total > 0:

                ax.axhline(

                    positives / total,

                    color="gray",

                    linestyle="--",

                    label="Default prevalence"

                )

        ax.set_xlabel("Recall")

        ax.set_ylabel("Precision")

        ax.set_xlim(0, 1)

        ax.set_ylim(0, 1.02)

        ax.legend()

        ax.grid(alpha=0.2)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.info(
            "Precision-recall analysis is useful "
            "when the positive class is less "
            "frequent than the negative class."
        )


    # ======================================
    # TAB 4 — PROBABILITY CALIBRATION
    # ======================================

    with tab4:

        st.subheader(
            "Probability Calibration Analysis"
        )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.plot(

            [0, 1],

            [0, 1],

            linestyle="--",

            color="gray",

            label="Perfect Calibration"

        )

        for model_name in calibration[
            "Model"
        ].unique():

            data = calibration[
                calibration["Model"]
                == model_name
            ]

            ax.plot(

                data[
                    "Mean Predicted Probability"
                ],

                data[
                    "Observed Default Frequency"
                ],

                marker="o",

                linewidth=2,

                color=MODEL_COLORS.get(
                    model_name
                ),

                label=model_name

            )

        ax.set_xlabel(
            "Mean Predicted Probability"
        )

        ax.set_ylabel(
            "Observed Default Frequency"
        )

        ax.set_xlim(0, 1)

        ax.set_ylim(0, 1)

        ax.legend()

        ax.grid(alpha=0.2)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.subheader(
            "Brier Score Comparison"
        )

        st.bar_chart(

            metrics.set_index("Model")[
                "Brier Score"
            ]

        )

        st.dataframe(

            metrics[
                ["Model", "Brier Score"]
            ].sort_values(
                "Brier Score"
            ).round(4),

            hide_index=True,

            use_container_width=True

        )

        st.warning(
            "This analysis evaluates calibration "
            "but does not recalibrate the models. "
            "Predicted scores should not be treated "
            "as validated real-world probabilities."
        )


    # ======================================
    # TAB 5 — FAIRNESS AUDIT
    # ======================================

    with tab5:

        st.subheader(
            "Demographic Group Fairness Audit"
        )

        st.info(
            "Gender and age are used only for "
            "evaluation. They are not direct "
            "prediction features."
        )

        if fairness.empty:

            st.warning(
                "No fairness data is available."
            )

        else:

            attribute = st.selectbox(

                "Select Audit Attribute",

                fairness[
                    "Attribute"
                ].unique().tolist(),

                format_func=lambda x: (
                    x.capitalize()
                )

            )

            group_data = fairness[

                (fairness["Model"]
                 == selected_model)

                &

                (fairness["Attribute"]
                 == attribute)

            ].copy()

            if group_data.empty:

                st.warning(
                    "No matching group data."
                )

            else:

                st.dataframe(

                    group_data.round(4),

                    hide_index=True,

                    use_container_width=True

                )

                st.subheader(
                    "Group Performance Comparison"
                )

                chart_data = (
                    group_data.set_index(
                        "Group"
                    )[
                        [
                            "Accuracy",

                            "True Positive Rate",

                            "False Positive Rate"
                        ]
                    ]
                )

                st.bar_chart(chart_data)

                st.subheader(
                    "Predicted Default Rates"
                )

                st.bar_chart(

                    group_data.set_index(
                        "Group"
                    )[
                        [
                            "Actual Default Rate",

                            "Predicted Default Rate"
                        ]
                    ]

                )

                # Exclude groups with insufficient
                # samples from disparity summaries.

                warning_flags = (

                    group_data[
                        "Small Group Warning"
                    ]

                    .astype(str)

                    .str.lower()

                    .isin(["true", "1"])

                )

                eligible = group_data[
                    ~warning_flags
                ].copy()

                if len(eligible) >= 2:

                    tpr = eligible[
                        "True Positive Rate"
                    ].dropna()

                    fpr = eligible[
                        "False Positive Rate"
                    ].dropna()

                    a, b = st.columns(2)

                    if len(tpr) >= 2:

                        tpr_gap = (
                            tpr.max() - tpr.min()
                        )

                        a.metric(

                            "True Positive Rate Gap",

                            f"{tpr_gap * 100:.2f} pp"

                        )

                    if len(fpr) >= 2:

                        fpr_gap = (
                            fpr.max() - fpr.min()
                        )

                        b.metric(

                            "False Positive Rate Gap",

                            f"{fpr_gap * 100:.2f} pp"

                        )

                    st.caption(
                        "Gaps are the differences "
                        "between the highest and "
                        "lowest eligible group rates."
                    )

                else:

                    st.warning(
                        "Insufficient eligible groups "
                        "for disparity calculations."
                    )

                if warning_flags.any():

                    st.warning(
                        "Some groups have limited "
                        "sample sizes. Their metrics "
                        "may be statistically unstable."
                    )

                st.warning(
                    "This is a descriptive fairness "
                    "audit, not proof of fairness "
                    "or regulatory compliance. "
                    "Proxy variables, historical bias "
                    "and sampling bias may remain."
                )

                st.download_button(

                    "Download Fairness Report",

                    group_data.to_csv(index=False),

                    file_name="fairness_audit.csv",

                    mime="text/csv",

                    on_click="ignore"

                )


    # ======================================
    # TAB 6 — EVALUATION REPORTS
    # ======================================

    with tab6:

        st.subheader(
            "Complete Evaluation Summary"
        )

        st.dataframe(

            metrics.round(4),

            hide_index=True,

            use_container_width=True

        )

        st.subheader(
            "Download Evaluation Reports"
        )

        files = {

            "Advanced Metrics":
                "advanced_metrics.csv",

            "Confusion Matrices":
                "confusion_matrices.csv",

            "ROC Curves":
                "roc_curves.csv",

            "Precision-Recall Curves":
                "precision_recall_curves.csv",

            "Calibration Curves":
                "calibration_curves.csv",

            "Fairness Report":
                "fairness_report.csv"

        }

        for label, filename in files.items():

            report = load_evaluation_report(
                filename
            )

            if report is not None:

                st.download_button(

                    label=f"Download {label}",

                    data=report.to_csv(index=False),

                    file_name=filename,

                    mime="text/csv",

                    key=f"download_{filename}",

                    use_container_width=True,

                    on_click="ignore"

                )

        st.divider()

        st.subheader(
            "Model Reliability Limitations"
        )

        st.write("""
        - External dataset validation is pending.
        - Probability recalibration is pending.
        - Fairness results are descriptive.
        - Input availability and proxy variables
          require further investigation.
        - Direct target-column exclusion does not
          eliminate all forms of data leakage.
        - Evaluation assumes that the original
          train-test split was reproduced correctly.
        """)

        st.info(
            "CreditPathAI is an academic machine "
            "learning prototype and must not be "
            "used for automated lending decisions."
        )