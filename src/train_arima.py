
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import warnings

from statsmodels.tsa.arima.model import ARIMA

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "silver_model_dataset.csv"

MODEL_FILE = MODEL_DIR / "arima_model_yahoo_2012_candidate.pkl"
PREDICTION_FILE = REPORT_DIR / "arima_predictions_yahoo_2012.csv"
METRICS_FILE = REPORT_DIR / "arima_metrics_yahoo_2012.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading new Yahoo SI=F model dataset...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["Date", "Target_Date"]
)

df = df.sort_values("Date").reset_index(drop=True)

required_columns = [
    "Date",
    "Target_Date",
    "Close",
    "Target_Next_Close"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

if df[required_columns].isna().any().any():
    raise ValueError("Missing values found in ARIMA input data.")

# --------------------------------------------------
# CHRONOLOGICAL SPLIT
# --------------------------------------------------

split_index = int(len(df) * 0.80)

train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

train = train_df["Target_Next_Close"].astype(float)
test = test_df["Target_Next_Close"].astype(float)

# Current day's closing price is the naive forecast
current_close = test_df["Close"].astype(float).values

actual = test.values

print("\nDataset information")
print("-------------------")
print("Total observations:", len(df))
print("Training observations:", len(train))
print("Testing observations:", len(test))
print("Training period:", train_df["Date"].min(), "to", train_df["Date"].max())
print("Testing period:", test_df["Date"].min(), "to", test_df["Date"].max())

# --------------------------------------------------
# TRAIN ARIMA
# --------------------------------------------------

print("\nTraining ARIMA(5, 1, 2)...")

with warnings.catch_warnings():
    warnings.simplefilter("always")

    model = ARIMA(
        train,
        order=(5, 1, 2)
    )

    fitted_model = model.fit()

print("\nInitial ARIMA model fitted.")

# --------------------------------------------------
# ROLLING ONE-STEP FORECASTING
# --------------------------------------------------

print("\nStarting rolling one-step-ahead forecasting...")

predictions = []

for i, actual_value in enumerate(actual):

    forecast = fitted_model.forecast(steps=1)

    predicted_value = float(
        np.asarray(forecast).ravel()[0]
    )

    predictions.append(predicted_value)

    # Append actual observation before forecasting next day
    fitted_model = fitted_model.append(
        [actual_value],
        refit=False
    )

    if (i + 1) % 100 == 0 or (i + 1) == len(actual):
        print(
            f"Completed {i + 1}/{len(actual)} predictions"
        )

predictions = np.asarray(predictions)

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(actual, predictions)

rmse = np.sqrt(
    mean_squared_error(actual, predictions)
)

r2 = r2_score(actual, predictions)

# Naive persistence baseline
baseline = current_close

baseline_mae = mean_absolute_error(actual, baseline)

baseline_rmse = np.sqrt(
    mean_squared_error(actual, baseline)
)

baseline_r2 = r2_score(actual, baseline)

print("\nARIMA Rolling Evaluation")
print("------------------------")
print(f"MAE:      {mae:.6f}")
print(f"RMSE:     {rmse:.6f}")
print(f"R2 Score: {r2:.6f}")

print("\nNaive Baseline Evaluation")
print("-------------------------")
print(f"MAE:      {baseline_mae:.6f}")
print(f"RMSE:     {baseline_rmse:.6f}")
print(f"R2 Score: {baseline_r2:.6f}")

# --------------------------------------------------
# SAVE CANDIDATE MODEL
# --------------------------------------------------

joblib.dump(
    fitted_model,
    MODEL_FILE
)

# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

results = pd.DataFrame({
    "Date": test_df["Date"].values,
    "Target_Date": test_df["Target_Date"].values,
    "Actual_Close": actual,
    "Current_Close": current_close,
    "Predicted_Close": predictions,
    "ARIMA_Error": actual - predictions,
    "Baseline_Error": actual - baseline
})

results.to_csv(
    PREDICTION_FILE,
    index=False
)

# --------------------------------------------------
# SAVE METRICS
# --------------------------------------------------

metrics = pd.DataFrame([
    {
        "Model": "ARIMA_Rolling_Yahoo_2012",
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    },
    {
        "Model": "Naive_Baseline_Yahoo_2012",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2_Score": baseline_r2
    }
])

metrics.to_csv(
    METRICS_FILE,
    index=False
)

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\nARIMA EVALUATION COMPLETED SUCCESSFULLY")

print("\nSaved files:")
print("Candidate model:", MODEL_FILE)
print("Predictions:", PREDICTION_FILE)
print("Metrics:", METRICS_FILE)

print("\nFirst five predictions:")
print(results.head().to_string(index=False))

print("\nLast five predictions:")
print(results.tail().to_string(index=False))
