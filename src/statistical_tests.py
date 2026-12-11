
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import norm

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"

print("Loading Yahoo SI=F candidate predictions...")

files = {
    "ARIMA": "arima_predictions_yahoo_2012.csv",
    "SARIMA": "sarima_predictions_yahoo_2012.csv",
    "LSTM_Returns": "lstm_returns_predictions_yahoo_2012.csv",
    "XGBoost_Returns": "xgboost_returns_predictions_yahoo_2012.csv",
    "XGBoost_Absolute": "xgboost_predictions_yahoo_2012.csv",
    "Prophet": "prophet_predictions_yahoo_2012.csv",
    "Equal_Weight_Ensemble": "ensemble_predictions_yahoo_2012.csv"
}

required_columns = [
    "Target_Date",
    "Actual_Close",
    "Current_Close"
]

# --------------------------------------------------
# LOAD REFERENCE DATA
# --------------------------------------------------

baseline_df = pd.read_csv(
    REPORT_DIR / files["ARIMA"]
)

baseline_df["Target_Date"] = pd.to_datetime(
    baseline_df["Target_Date"]
)

if baseline_df["Target_Date"].duplicated().any():
    raise ValueError("Duplicate ARIMA target dates found.")

reference = baseline_df[
    ["Target_Date", "Actual_Close", "Current_Close"]
].copy()

reference = reference.rename(
    columns={"Current_Close": "Naive_Baseline"}
)

results = []

# --------------------------------------------------
# DIEBOLD-MARIANO TEST
# --------------------------------------------------

def calculate_dm_test(actual, prediction, baseline):

    model_errors = actual - prediction
    baseline_errors = actual - baseline

    model_loss = model_errors ** 2
    baseline_loss = baseline_errors ** 2

    d = baseline_loss - model_loss

    n = len(d)

    if n < 30:
        raise ValueError("Insufficient observations.")

    mean_d = np.mean(d)
    centered = d - mean_d

    lag = int(np.floor(4 * (n / 100) ** (2 / 9)))

    long_run_variance = np.dot(centered, centered) / n

    for k in range(1, lag + 1):

        gamma_k = np.dot(
            centered[k:],
            centered[:-k]
        ) / n

        weight = 1 - k / (lag + 1)

        long_run_variance += 2 * weight * gamma_k

    if long_run_variance <= 0:
        raise ValueError("Long-run variance is not positive.")

    dm_statistic = mean_d / np.sqrt(
        long_run_variance / n
    )

    p_value = 2 * norm.sf(abs(dm_statistic))

    return {
        "Observations": n,
        "Newey_West_Lag": lag,
        "Mean_Loss_Difference": mean_d,
        "DM_Statistic": dm_statistic,
        "P_Value": p_value,
        "Model_MAE": np.mean(np.abs(model_errors)),
        "Baseline_MAE": np.mean(np.abs(baseline_errors)),
        "Model_RMSE": np.sqrt(np.mean(model_loss)),
        "Baseline_RMSE": np.sqrt(np.mean(baseline_loss))
    }


# --------------------------------------------------
# TEST ALL MODELS
# --------------------------------------------------

print("\nRunning Diebold-Mariano tests...")

for model_name, filename in files.items():

    file_path = REPORT_DIR / filename

    if not file_path.exists():
        print(f"Skipping {model_name}: file not found.")
        continue

    df = pd.read_csv(file_path)

    # Handle different ensemble prediction column
    if model_name == "Equal_Weight_Ensemble":
        if "Ensemble_Predicted_Close" in df.columns:
            df = df.rename(
                columns={
                    "Ensemble_Predicted_Close": "Predicted_Close"
                }
            )

    if "Predicted_Close" not in df.columns:
        raise ValueError(
            f"{model_name} prediction column not found."
        )

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"{model_name} missing column: {column}"
            )

    df["Target_Date"] = pd.to_datetime(
        df["Target_Date"]
    )

    if df["Target_Date"].duplicated().any():
        raise ValueError(
            f"Duplicate dates in {model_name}."
        )

    merged = reference.merge(
        df[
            [
                "Target_Date",
                "Actual_Close",
                "Current_Close",
                "Predicted_Close"
            ]
        ],
        on="Target_Date",
        how="inner",
        suffixes=("_reference", "_model"),
        validate="one_to_one"
    )

    if merged.empty:
        print(f"Skipping {model_name}: no common dates.")
        continue

    if not np.allclose(
        merged["Actual_Close_reference"],
        merged["Actual_Close_model"],
        rtol=1e-6,
        atol=1e-5
    ):
        raise ValueError(
            f"Actual prices differ in {model_name}."
        )

    if not np.allclose(
        merged["Naive_Baseline"],
        merged["Current_Close"],
        rtol=1e-6,
        atol=1e-5
    ):
        raise ValueError(
            f"Baseline prices differ in {model_name}."
        )

    actual = merged["Actual_Close_reference"].to_numpy()
    baseline = merged["Naive_Baseline"].to_numpy()
    prediction = merged["Predicted_Close"].to_numpy()

    if not (
        np.isfinite(actual).all()
        and np.isfinite(baseline).all()
        and np.isfinite(prediction).all()
    ):
        raise ValueError(
            f"Non-finite values in {model_name}."
        )

    metrics = calculate_dm_test(
        actual,
        prediction,
        baseline
    )

    metrics["Model"] = model_name
    metrics["Comparison"] = (
        f"{model_name}_vs_Naive_Baseline"
    )

    if metrics["P_Value"] < 0.05:
        if metrics["Mean_Loss_Difference"] > 0:
            interpretation = "Model significantly better than baseline"
        else:
            interpretation = "Baseline significantly better than model"
    else:
        interpretation = "No statistically significant difference"

    metrics["Interpretation"] = interpretation

    results.append(metrics)

    print(f"\n{model_name}")
    print("-" * 45)
    print(f"Observations: {metrics['Observations']}")
    print(f"MAE:          {metrics['Model_MAE']:.6f}")
    print(f"RMSE:         {metrics['Model_RMSE']:.6f}")
    print(f"DM Statistic: {metrics['DM_Statistic']:.6f}")
    print(f"P-value:      {metrics['P_Value']:.8f}")
    print(f"Conclusion:   {interpretation}")


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

if not results:
    raise ValueError("No models were successfully evaluated.")

results_df = pd.DataFrame(results)

output_path = (
    REPORT_DIR / "statistical_test_results_yahoo_2012.csv"
)

results_df.to_csv(output_path, index=False)

print("\nFINAL STATISTICAL COMPARISON")
print("=" * 75)

print(
    results_df[
        [
            "Model",
            "Model_MAE",
            "Model_RMSE",
            "DM_Statistic",
            "P_Value",
            "Interpretation"
        ]
    ].to_string(index=False)
)

print(f"\nSaved: {output_path}")
print("\nStatistical comparison completed successfully!")
