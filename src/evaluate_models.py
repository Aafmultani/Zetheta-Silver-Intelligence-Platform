
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"

print("Loading prediction results...")

files = {
    "ARIMA": ("arima_predictions.csv", "Predicted_Close"),
    "SARIMA": ("sarima_predictions.csv", "Predicted_Close"),
    "LSTM": ("lstm_predictions.csv", "Predicted_Close"),
    "XGBoost": ("xgboost_predictions.csv", "Predicted_Close"),
    "Ensemble": ("ensemble_predictions.csv", "Ensemble_Predicted_Close")
}

baseline_df = pd.read_csv(REPORT_DIR / "arima_predictions.csv")

actual = baseline_df["Actual_Close"].to_numpy()
baseline = baseline_df["Current_Close"].to_numpy()

baseline_errors = actual - baseline
baseline_mae = np.mean(np.abs(baseline_errors))

evaluation = []

for model_name, (filename, prediction_column) in files.items():

    df = pd.read_csv(REPORT_DIR / filename)

    if len(df) != len(actual):
        print(f"Skipping {model_name}: prediction count mismatch")
        continue

    if not np.allclose(df["Actual_Close"].to_numpy(), actual):
        print(f"Skipping {model_name}: actual prices do not match")
        continue

    predicted = df[prediction_column].to_numpy()

    model_errors = actual - predicted

    model_mae = np.mean(np.abs(model_errors))
    model_rmse = np.sqrt(np.mean(model_errors ** 2))

    wins = np.sum(
        np.abs(model_errors) < np.abs(baseline_errors)
    )

    losses = np.sum(
        np.abs(model_errors) > np.abs(baseline_errors)
    )

    ties = len(actual) - wins - losses

    improvement = (
        (baseline_mae - model_mae) / baseline_mae
    ) * 100

    evaluation.append({
        "Model": model_name,
        "MAE": model_mae,
        "RMSE": model_rmse,
        "Baseline_MAE": baseline_mae,
        "Better_Predictions": int(wins),
        "Worse_Predictions": int(losses),
        "Ties": int(ties),
        "Win_Rate_Pct": wins / len(actual) * 100,
        "MAE_Improvement_Pct": improvement
    })

result = pd.DataFrame(evaluation)
result = result.sort_values("MAE")

result.to_csv(
    REPORT_DIR / "detailed_model_evaluation.csv",
    index=False
)

print("\nDETAILED MODEL EVALUATION")
print("=" * 90)
print(result.round(5).to_string(index=False))

print("\nBASELINE SUMMARY")
print("----------------")
print(f"Baseline MAE: {baseline_mae:.6f}")
print(f"Test observations: {len(actual)}")

print("\nSaved: reports/detailed_model_evaluation.csv")
