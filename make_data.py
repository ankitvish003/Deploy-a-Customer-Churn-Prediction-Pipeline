"""Creates a synthetic telecom churn dataset (data.csv)."""
import numpy as np
import pandas as pd


def make_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "tenure": rng.integers(1, 73, n),
        "MonthlyCharges": rng.uniform(20, 120, n).round(2),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .24, .21]),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n, p=[.35, .45, .20]),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n),
        "TechSupport": rng.choice(["Yes", "No"], n),
    })
    df["TotalCharges"] = (df.tenure * df.MonthlyCharges).round(2)
    score = (-1.0 - 0.04 * df.tenure + 0.025 * df.MonthlyCharges
             + 1.3 * (df.Contract == "Month-to-month") - 0.8 * (df.Contract == "Two year")
             + 0.5 * (df.InternetService == "Fiber optic")
             + 0.5 * (df.PaymentMethod == "Electronic check")
             - 0.5 * (df.TechSupport == "Yes"))
    churn = rng.random(n) < 1 / (1 + np.exp(-score))
    df["Churn"] = np.where(churn, "Yes", "No")
    return df


if __name__ == "__main__":
    make_data().to_csv("data.csv", index=False)
    print("data.csv saved")
