import pandas as pd
import numpy as np
import joblib
import time
import sklearn

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import clone

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Loan_default.csv"

MODEL_DIR = BASE_DIR / "streamlit_app" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CREDITPATH AI - MODEL TRAINING")
print("=" * 60)

print("Scikit-learn version:", sklearn.__version__)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

df.columns = df.columns.str.strip()

print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)

# ==========================================
# 3. FEATURE SELECTION
# ==========================================

TARGET = "Status"

numerical_features = [
    "loan_amount",
    "income",
    "Credit_Score",
    "term",
    "property_value",
    "dtir1",
    "LTV"
]

categorical_features = [
    "loan_type",
    "loan_purpose",
    "credit_type",
    "Credit_Worthiness",
    "occupancy_type"
]

FEATURES = numerical_features + categorical_features

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

df = df[required_columns].copy()

df = df.dropna(subset=[TARGET])

df[TARGET] = pd.to_numeric(
    df[TARGET], errors="raise"
)

if set(df[TARGET].unique()) != {0, 1}:
    raise ValueError("Target must contain classes 0 and 1.")

df[TARGET] = df[TARGET].astype(int)

for col in numerical_features:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

df[numerical_features] = df[
    numerical_features
].replace([np.inf, -np.inf], np.nan)

X = df[FEATURES]
y = df[TARGET]

print("\nSelected features:", len(FEATURES))

print("\nTarget distribution:")
print(y.value_counts())

# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# 5. PREPROCESSING PIPELINE
# ==========================================

numerical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    )
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])

preprocessor = ColumnTransformer([
    (
        "numerical",
        numerical_pipeline,
        numerical_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])

# ==========================================
# 6. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=2
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    )
}

# ==========================================
# 7. TRAIN AND EVALUATE MODELS
# ==========================================

results = []

for model_name, classifier in models.items():

    print("\n" + "=" * 60)
    print("Training:", model_name)
    print("=" * 60)

    start_time = time.time()

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, probabilities
    )

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    elapsed_time = time.time() - start_time

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print(f"Avg Prec.: {pr_auc:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print(f"\nTime taken: {elapsed_time:.2f} seconds")

    # Save complete pipeline

    filename = (
        model_name.lower().replace(" ", "_")
        + "_pipeline.joblib"
    )

    model_path = MODEL_DIR / filename

    joblib.dump(
        pipeline,
        model_path,
        compress=3
    )

    print("\nModel saved:", model_path)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "Average Precision": pr_auc,
        "Training Time": elapsed_time
    })

# ==========================================
# 8. SAVE MODEL PERFORMANCE
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC-AUC",
    ascending=False
)

results_path = (
    MODEL_DIR / "model_performance_summary.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

print("\n" + "=" * 60)
print("MODEL COMPARISON RESULTS")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nHighest test ROC-AUC:")
print(results_df.iloc[0]["Model"])

print("\nPerformance report saved:", results_path)

print("\nALL MODELS TRAINED SUCCESSFULLY!")