
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = (
    BASE_DIR / "streamlit_app" / "evaluation"
)

MAX_POINTS = 100

for filename in [
    "roc_curves.csv",
    "precision_recall_curves.csv"
]:

    path = REPORT_DIR / filename

    df = pd.read_csv(path)

    groups = []

    for model, group in df.groupby(
        "Model",
        sort=False
    ):

        group = group.reset_index(drop=True)

        indices = np.linspace(
            0,
            len(group) - 1,
            min(MAX_POINTS, len(group)),
            dtype=int
        )

        groups.append(
            group.iloc[indices].copy()
        )

    result = pd.concat(
        groups,
        ignore_index=True
    )

    if "Threshold" in result.columns:

        result = result.drop(
            columns=["Threshold"]
        )

    numeric_columns = result.select_dtypes(
        include="number"
    ).columns

    result[numeric_columns] = (
        result[numeric_columns].round(4)
    )

    result.to_csv(
        path,
        index=False
    )

    print(
        f"{filename}: "
        f"{len(df)} rows -> "
        f"{len(result)} rows"
    )

print("\nPublic evaluation curves prepared.")

