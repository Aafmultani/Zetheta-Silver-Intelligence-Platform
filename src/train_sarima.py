
import pandas as pd
import numpy as np
from pathlib import Path
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import joblib
import warnings

warnings.filterwarnings("ignore")

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("Loading new Yahoo SI=F datasets...")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

train_data = pd.read_csv(DATA_DIR / "silver_model_dataset.csv")
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

# Metadata contains actual current and next closing prices
train_size = len(X_train)

train_metadata = train_data.iloc[:train_size].reset_index(drop=True)
test_metadata = train_data.iloc[train_size:].reset_index(drop=True)

if len(test_metadata) != len(y_test):
    raise ValueError("Test metadata and target lengths do not match.")

if len(train_metadata) != len(y_train):
    raise ValueError("Training metadata and target lengths do not match.")

dates = pd.to_datetime(test_metadata["Date"])
target_dates = pd.to_datetime(test_metadata["Target_Date"])

current_close = test_metadata["Close"].astype(float).reset_index(drop=True)
actual = y_test.astype(float).reset_index(drop=True)

print("\nDataset information")
print("-------------------")
print(f"Training observations: {len(y_train)}")
print(f"Testing observations: {len(y_test)}")
print(f"Training period: {train_metadata['Date'].iloc[0]} to {train_metadata['Date'].iloc[-1]}")
print(f"Testing period: {dates.iloc[0].date()} to {dates.iloc[-1].date()}")

# --------------------------------------------------
# TRAIN SARIMA
# --------------------------------------------------

print("\nTraining SARIMA model...")

model = SARIMAX(
    y_train.astype(float).reset_index(drop=True),
    order=(2, 1, 1),
    seasonal_order=(1, 0, 1, 5),
    enforce_stationarity=False,
    enforce_invertibility=False
)

fitted_model = model.fit(disp=False)

print("\nStarting rolling one-step forecasts...")

rolling_model = fitted_model
predictions = []

for i in range(len(y_test)):

    forecast = rolling_model.forecast(steps=1)

    predicted_price = float(
        np.asarray(forecast).reshape(-1)[0]
    )

    predictions.append(predicted_price)

    # Append actual observed target after making prediction
    rolling_model = rolling_model.append(
        [float(y_test.iloc[i])],
        refit=False
    )

    if (i + 1) % 100 == 0:
        print(f"Completed {i + 1}/{len(y_test)} forecasts")

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

results = pd.DataFrame({
    "Date": dates,
    "Target_Date": target_dates,
    "Current_Close": current_close,
    "Actual_Close": actual,
    "Predicted_Close": predictions,
    "Baseline_Close": current_close
})

predicted = results["Predicted_Close"]

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

baseline_mae = mean_absolute_error(actual, current_close)
baseline_rmse = np.sqrt(
    mean_squared_error(actual, current_close)
)
baseline_r2 = r2_score(actual, current_close)

print("\nSARIMA RESULTS")
print("----------------")
print(f"MAE:  {mae:.6f}")
print(f"RMSE: {rmse:.6f}")
print(f"R2:   {r2:.6f}")

print("\nNAIVE BASELINE RESULTS")
print("----------------------")
print(f"MAE:  {baseline_mae:.6f}")
print(f"RMSE: {baseline_rmse:.6f}")
print(f"R2:   {baseline_r2:.6f}")

# --------------------------------------------------
# SAVE CANDIDATE MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "sarima_model_yahoo_2012_candidate.pkl"

joblib.dump(fitted_model, model_path)

# Save predictions
prediction_path = (
    REPORT_DIR / "sarima_predictions_yahoo_2012.csv"
)

results.to_csv(prediction_path, index=False)

# Save metrics
metrics = pd.DataFrame([
    {
        "Model": "SARIMA_Yahoo_2012",
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    },
    {
        "Model": "Naive_Baseline",
        "MAE": baseline_mae,
        "RMSE": baseline_rmse,
        "R2_Score": baseline_r2
    }
])

metrics_path = (
    REPORT_DIR / "sarima_metrics_yahoo_2012.csv"
)

metrics.to_csv(metrics_path, index=False)

print("\nSARIMA candidate training completed!")

print("\nSaved files:")
print(f"Model: {model_path}")
print(f"Predictions: {prediction_path}")
print(f"Metrics: {metrics_path}")

print("\nFirst five predictions:")
print(results.head().to_string(index=False))

print("\nLast five predictions:")
print(results.tail().to_string(index=False))
