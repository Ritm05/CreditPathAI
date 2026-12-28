
import numpy as np
import pandas as pd


def generate_synthetic_background(
    n_samples=50,
    random_state=42
):

    rng = np.random.default_rng(random_state)

    property_value = np.round(
        rng.uniform(100000, 800000, n_samples),
        -3
    )

    ltv = rng.uniform(
        20, 95, n_samples
    )

    loan_amount = np.round(
        property_value * ltv / 100,
        -2
    )

    df = pd.DataFrame({

        "loan_amount": loan_amount,

        "income": np.round(
            rng.uniform(2000, 15000, n_samples),
            -2
        ),

        "Credit_Score": rng.integers(
            500, 901, n_samples
        ),

        "term": rng.choice(
            [120, 180, 240, 300, 360],
            n_samples
        ),

        "property_value": property_value,

        "dtir1": np.round(
            rng.uniform(10, 75, n_samples),
            2
        ),

        "LTV": np.round(
            loan_amount / property_value * 100,
            2
        ),

        "loan_type": rng.choice(
            ["type1", "type2", "type3"],
            n_samples
        ),

        "loan_purpose": rng.choice(
            ["p1", "p2", "p3", "p4"],
            n_samples
        ),

        "credit_type": rng.choice(
            ["EXP", "EQUI", "CRIF", "CIB"],
            n_samples
        ),

        "Credit_Worthiness": rng.choice(
            ["l1", "l2"],
            n_samples
        ),

        "occupancy_type": rng.choice(
            ["pr", "sr", "ir"],
            n_samples
        )
    })

    return df


if __name__ == "__main__":

    background = generate_synthetic_background()

    print("Synthetic background generated successfully")

    print("Dataset shape:", background.shape)

    print(background.head())

    print("\nMissing values:")

    print(background.isnull().sum())
