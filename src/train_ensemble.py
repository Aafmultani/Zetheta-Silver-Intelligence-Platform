
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"

print("Loading new Yahoo SI=F candidate predictions...")

# --------------------------------------------------
# LOAD MODEL PREDICTIONS
# --------------------------------------------------

files = {
    "ARIMA": "arima_predictions_yahoo_2012.csv",
    "SARIMA": "sarima_predictions_yahoo_2012.csv",
    "LSTM": "lstm_returns_predictions_yahoo_2012.csv",
    "XGBoost": "xgboost_returns_predictions_yahoo_2012.csv"
}

model_data = {}

for model_name, filename in files.items():

    path = REPORT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {path}"
        )

    df = pd.read_csv(path)

    required = [
        "Target_Date",
        "Actual_Close",
        "Current_Close",
        "Predicted_Close"
    ]

    missing = [
        col for col in required if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{model_name} file is missing columns: {missing}"
        )

    df["Target_Date"] = pd.to_datetime(
        df["Target_Date"]
    )

    df = df[required].copy()

    if df["Target_Date"].duplicated().any():
        raise ValueError(
            f"Duplicate target dates found in {model_name}"
        )

    model_data[model_name] = df

    print(
        f"{model_name}: {len(df)} predictions loaded"
    )

# --------------------------------------------------
# ALIGN PREDICTIONS BY TARGET DATE
# --------------------------------------------------

print("\nAligning model predictions...")

results = model_data["ARIMA"].rename(
    columns={
        "Actual_Close": "Actual_ARIMA",
        "Current_Close": "Current_ARIMA",
        "Predicted_Close": "ARIMA"
    }
)[[
    "Target_Date",
    "Actual_ARIMA",
    "Current_ARIMA",
    "ARIMA"
]]

for model_name in ["SARIMA", "LSTM", "XGBoost"]:

    df = model_data[model_name].rename(
        columns={
            "Actual_Close": f"Actual_{model_name}",
            "Current_Close": f"Current_{model_name}",
            "Predicted_Close": model_name
        }
    )

    results = results.merge(
        df[[
            "Target_Date",
            f"Actual_{model_name}",
            f"Current_{model_name}",
            model_name
        ]],
        on="Target_Date",
        how="inner",
        validate="one_to_one"
    )

if results.empty:
    raise ValueError(
        "No common target dates found across candidate models."
    )

# Verify actual prices and current prices agree
actual_columns = [
    "Actual_ARIMA",
    "Actual_SARIMA",
    "Actual_LSTM",
    "Actual_XGBoost"
]

current_columns = [
    "Current_ARIMA",
    "Current_SARIMA",
    "Current_LSTM",
    "Current_XGBoost"
]

if not np.allclose(
    results[actual_columns].values,
    results["Actual_ARIMA"].values[:, None],
    rtol=1e-6,
    atol=1e-5
):
    raise ValueError(
        "Actual prices differ between model prediction files."
    )

if not np.allclose(
    results[current_columns].values,
    results["Current_ARIMA"].values[:, None],
    rtol=1e-6,
    atol=1e-5
):
    raise ValueError(
        "Current prices differ between model prediction files."
    )

# Use common actual and current prices
results["Actual_Close"] = results["Actual_ARIMA"]
results["Current_Close"] = results["Current_ARIMA"]

# --------------------------------------------------
# CREATE EQUAL-WEIGHT ENSEMBLE
# --------------------------------------------------

model_columns = [
    "ARIMA",
    "SARIMA",
    "LSTM",
    "XGBoost"
]

results["Ensemble_Predicted_Close"] = (
    results[model_columns].mean(axis=1)
)

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

actual = results["Actual_Close"]
ensemble = results["Ensemble_Predicted_Close"]
baseline = results["Current_Close"]

ensemble_mae = mean_absolute_error(actual, ensemble)

ensemble_rmse = np.sqrt(
    mean_squared_error(actual, ensemble)
)

ensemble_r2 = r2_score(actual, ensemble)

baseline_mae = mean_absolute_error(actual, baseline)

baseline_rmse = np.sqrt(
    mean_squared_error(actual, baseline)
)

baseline_r2 = r2_score(actual, baseline)

print("\nENSEMBLE RESULTS")
print("----------------")
print(f"Common test observations: {len(results)}")
print(f"MAE:  {ensemble_mae:.6f}")
print(f"RMSE: {ensemble_rmse:.6f}")
print(f"R2:   {ensemble_r2:.6f}")

print("\nNAIVE BASELINE RESULTS")
print("----------------------")
print(f"MAE:  {baseline_mae:.6f}")
print(f"RMSE: {baseline_rmse:.6f}")
print(f"R2:   {baseline_r2:.6f}")

# --------------------------------------------------
# SAVE CANDIDATE REPORTS
# --------------------------------------------------

prediction_path = (
    REPORT_DIR / "ensemble_predictions_yahoo_2012.csv"
)

results.to_csv(
    prediction_path,
    index=False
)

metrics = pd.DataFrame([
    {
        "Model": "Equal_Weight_Ensemble_Yahoo_2012",
        "MAE": ensemble_mae,
        "RMSE": ensemble_rmse,
        "R2_Score": ensemble_r2
    },
    {
        "Model": "Naive_Baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2_Score": baseline_r2
    }
])

metrics_path = (
    REPORT_DIR / "ensemble_metrics_yahoo_2012.csv"
)

metrics.to_csv(
    metrics_path,
    index=False
)

# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\nEnsemble evaluation completed!")

print("\nSaved files:")
print(prediction_path)
print(metrics_path)

print("\nFirst five predictions:")
print(
    results[
        [
            "Target_Date",
            "Actual_Close",
            "Ensemble_Predicted_Close",
            "Current_Close"
        ]
    ].head().to_string(index=False)
)

print("\nLast five predictions:")
print(
    results[
        [
            "Target_Date",
            "Actual_Close",
            "Ensemble_Predicted_Close",
            "Current_Close"
        ]
    ].tail().to_string(index=False)
)
