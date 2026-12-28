from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    brier_score_loss
)

from sklearn.calibration import calibration_curve


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Loan_default.csv"

MODEL_DIR = (
    BASE_DIR / "streamlit_app" / "models"
)

OUTPUT_DIR = (
    BASE_DIR / "streamlit_app" / "evaluation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

df.columns = df.columns.str.strip()

df = df[df["Status"].isin([0, 1])].copy()

df = df.reset_index(drop=True)

y = df["Status"].astype(int)


# ==========================================
# RECREATE ORIGINAL TRAIN-TEST SPLIT
# ==========================================

train_indices, test_indices = train_test_split(

    np.arange(len(df)),

    test_size=0.20,

    random_state=42,

    stratify=y

)

test_df = df.iloc[test_indices].copy()

y_test = test_df["Status"].astype(int)

print("Total records:", len(df))

print("Training records:", len(train_indices))

print("Testing records:", len(test_indices))


# ==========================================
# MODEL FILES
# ==========================================

MODELS = {

    "Random Forest":
        "random_forest_pipeline.joblib",

    "Decision Tree":
        "decision_tree_pipeline.joblib",

    "Logistic Regression":
        "logistic_regression_pipeline.joblib"

}


# ==========================================
# RESULT STORAGE
# ==========================================

summary_rows = []

confusion_rows = []

roc_rows = []

pr_rows = []

calibration_rows = []

fairness_rows = []


# ==========================================
# EVALUATE EACH MODEL
# ==========================================

for model_name, filename in MODELS.items():

    print("\n" + "=" * 50)

    print("Evaluating:", model_name)

    model = joblib.load(
        MODEL_DIR / filename
    )

    features = list(
        model.feature_names_in_
    )

    X_test = test_df[features]

    predictions = model.predict(X_test)

    class_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        X_test
    )[:, class_index]


    # ======================================
    # CONFUSION MATRIX
    # ======================================

    tn, fp, fn, tp = confusion_matrix(

        y_test,

        predictions,

        labels=[0, 1]

    ).ravel()

    confusion_rows.append({

        "Model": model_name,

        "True Negative": tn,

        "False Positive": fp,

        "False Negative": fn,

        "True Positive": tp

    })


    # ======================================
    # PERFORMANCE METRICS
    # ======================================

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else np.nan
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else np.nan
    )

    summary = {

        "Model": model_name,

        "Accuracy": accuracy_score(
            y_test, predictions
        ),

        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_test,
            predictions,
            zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y_test,
            probabilities
        ),

        "Average Precision":
            average_precision_score(
                y_test,
                probabilities
            ),

        "Specificity": specificity,

        "False Positive Rate":
            false_positive_rate,

        "False Negative Rate":
            false_negative_rate,

        "Brier Score": brier_score_loss(
            y_test,
            probabilities
        )

    }

    summary_rows.append(summary)

    print(
        pd.Series(summary).to_string()
    )


    # ======================================
    # ROC CURVE
    # ======================================

    fpr, tpr, thresholds = roc_curve(

        y_test,

        probabilities

    )

    for x, y_value, threshold in zip(

        fpr, tpr, thresholds

    ):

        roc_rows.append({

            "Model": model_name,

            "False Positive Rate": x,

            "True Positive Rate": y_value,

            "Threshold": threshold

        })


    # ======================================
    # PRECISION-RECALL CURVE
    # ======================================

    precision, recall, thresholds = (
        precision_recall_curve(

            y_test,

            probabilities

        )
    )

    for p, r in zip(precision, recall):

        pr_rows.append({

            "Model": model_name,

            "Precision": p,

            "Recall": r

        })


    # ======================================
    # CALIBRATION CURVE
    # ======================================

    observed, predicted = calibration_curve(

        y_test,

        probabilities,

        n_bins=10,

        strategy="quantile"

    )

    for observed_value, predicted_value in zip(

        observed, predicted

    ):

        calibration_rows.append({

            "Model": model_name,

            "Mean Predicted Probability":
                predicted_value,

            "Observed Default Frequency":
                observed_value

        })


    # ======================================
    # GROUP FAIRNESS EVALUATION
    # ======================================

    audit_df = test_df.copy()

    audit_df["Actual"] = y_test.to_numpy()

    audit_df["Predicted"] = predictions

    audit_df["Default Score"] = probabilities

    for attribute in ["Gender", "age"]:

        if attribute not in audit_df.columns:

            continue

        groups = (
            audit_df[attribute]
            .fillna("Missing")
            .astype(str)
        )

        for group, group_df in audit_df.groupby(
            groups
        ):

            actual = group_df["Actual"]

            predicted_class = (
                group_df["Predicted"]
            )

            group_tn, group_fp, group_fn, group_tp = (
                confusion_matrix(

                    actual,

                    predicted_class,

                    labels=[0, 1]

                ).ravel()
            )

            positive_count = (
                group_tp + group_fn
            )

            negative_count = (
                group_tn + group_fp
            )

            group_tpr = (

                group_tp / positive_count

                if positive_count > 0

                else np.nan

            )

            group_fpr = (

                group_fp / negative_count

                if negative_count > 0

                else np.nan

            )

            fairness_rows.append({

                "Model": model_name,

                "Attribute": attribute,

                "Group": group,

                "Sample Count": len(group_df),

                "Actual Default Count":
                    positive_count,

                "Actual Non-Default Count":
                    negative_count,

                "Actual Default Rate":
                    actual.mean(),

                "Predicted Default Rate":
                    predicted_class.mean(),

                "Average Default Score":
                    group_df[
                        "Default Score"
                    ].mean(),

                "Accuracy": accuracy_score(

                    actual,

                    predicted_class

                ),

                "True Positive Rate": group_tpr,

                "False Positive Rate": group_fpr,

                "Small Group Warning":
                    len(group_df) < 100
                    or positive_count < 20
                    or negative_count < 20

            })


# ==========================================
# SAVE EVALUATION REPORTS
# ==========================================

reports = {

    "advanced_metrics.csv":
        summary_rows,

    "confusion_matrices.csv":
        confusion_rows,

    "roc_curves.csv":
        roc_rows,

    "precision_recall_curves.csv":
        pr_rows,

    "calibration_curves.csv":
        calibration_rows,

    "fairness_report.csv":
        fairness_rows

}

for filename, rows in reports.items():

    output_path = OUTPUT_DIR / filename

    pd.DataFrame(rows).to_csv(

        output_path,

        index=False

    )

    print("\nSaved:", output_path)


# ==========================================
# FEATURE LEAKAGE AUDIT
# ==========================================

print("\n" + "=" * 50)

print("FEATURE LEAKAGE AUDIT")

for model_name, filename in MODELS.items():

    model = joblib.load(
        MODEL_DIR / filename
    )

    features = list(
        model.feature_names_in_
    )

    print("\nModel:", model_name)

    print("Input features:", features)

    if "Status" in features:

        print(
            "WARNING: Target leakage detected!"
        )

    else:

        print(
            "Target column is not an input feature."
        )

print(
    "\nNOTE: This is only a direct target-column "
    "check. Other forms of data leakage require "
    "manual investigation."
)

print("\n" + "=" * 50)

print("ADVANCED MODEL EVALUATION COMPLETE")

print("=" * 50)