
import pandas as pd
import numpy as np
from pathlib import Path
from prophet import Prophet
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

model_data = pd.read_csv(DATA_DIR / "silver_model_dataset.csv")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

train_size = len(X_train)

train_metadata = model_data.iloc[:train_size].reset_index(drop=True)
test_metadata = model_data.iloc[train_size:].reset_index(drop=True)

if len(train_metadata) != len(y_train):
    raise ValueError("Training metadata and target lengths do not match.")

if len(test_metadata) != len(y_test):
    raise ValueError("Testing metadata and target lengths do not match.")

# Prophet predicts the next-observation target.
# Use Target_Date, not the feature observation Date.

train_history = pd.DataFrame({
    "ds": pd.to_datetime(train_metadata["Target_Date"]),
    "y": y_train.astype(float).values
})

test_dates = pd.to_datetime(
    test_metadata["Target_Date"]
).reset_index(drop=True)

actual = y_test.astype(float).reset_index(drop=True)

current_close = (
    test_metadata["Close"].astype(float).reset_index(drop=True)
)

print("\nDataset information")
print("-------------------")
print(f"Training observations: {len(train_history)}")
print(f"Testing observations: {len(actual)}")
print(
    f"Training target period: "
    f"{train_history['ds'].min().date()} to "
    f"{train_history['ds'].max().date()}"
)
print(
    f"Testing target period: "
    f"{test_dates.min().date()} to {test_dates.max().date()}"
)

# --------------------------------------------------
# TRAIN PROPHET
# --------------------------------------------------

print("\nTraining Prophet model...")

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
    changepoint_prior_scale=0.05,
    uncertainty_samples=0
)

model.fit(train_history)

# --------------------------------------------------
# ROLLING ONE-STEP FORECAST
# --------------------------------------------------

print("\nStarting rolling Prophet forecasting...")

predictions = []

for i, next_date in enumerate(test_dates):

    future = pd.DataFrame({
        "ds": [next_date]
    })

    forecast = model.predict(future)

    predicted_price = float(
        forecast["yhat"].iloc[0]
    )

    predictions.append(predicted_price)

    # Update Prophet with actual observation only
    # after generating the current prediction.

    new_row = pd.DataFrame({
        "ds": [next_date],
        "y": [float(actual.iloc[i])]
    })

    updated_history = pd.concat(
        [model.history[["ds", "y"]], new_row],
        ignore_index=True
    )

    updated_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        uncertainty_samples=0
    )

    updated_model.fit(updated_history)

    model = updated_model

    if (i + 1) % 100 == 0:
        print(
            f"Completed {i + 1}/{len(test_dates)} forecasts"
        )

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

results = pd.DataFrame({
    "Date": pd.to_datetime(test_metadata["Date"]),
    "Target_Date": test_dates,
    "Current_Close": current_close,
    "Actual_Close": actual,
    "Predicted_Close": predictions,
    "Baseline_Close": current_close
})

predicted = results["Predicted_Close"]

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

baseline_mae = mean_absolute_error(
    actual, current_close
)

baseline_rmse = np.sqrt(
    mean_squared_error(actual, current_close)
)

baseline_r2 = r2_score(
    actual, current_close
)

print("\nPROPHET ROLLING RESULTS")
print("-----------------------")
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

print("\nFitting final Prophet candidate on all observations...")

final_history = pd.concat(
    [
        train_history,
        pd.DataFrame({
            "ds": test_dates,
            "y": actual
        })
    ],
    ignore_index=True
)

final_model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
    changepoint_prior_scale=0.05
)

final_model.fit(final_history)

model_path = (
    MODEL_DIR / "prophet_model_yahoo_2012_candidate.pkl"
)

joblib.dump(final_model, model_path)

prediction_path = (
    REPORT_DIR / "prophet_predictions_yahoo_2012.csv"
)

results.to_csv(
    prediction_path,
    index=False
)

metrics = pd.DataFrame([
    {
        "Model": "Prophet_Yahoo_2012",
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
    REPORT_DIR / "prophet_metrics_yahoo_2012.csv"
)

metrics.to_csv(
    metrics_path,
    index=False
)

print("\nProphet candidate training completed!")

print("\nSaved files:")
print(f"Model: {model_path}")
print(f"Predictions: {prediction_path}")
print(f"Metrics: {metrics_path}")

print("\nFirst five predictions:")
print(results.head().to_string(index=False))

print("\nLast five predictions:")
print(results.tail().to_string(index=False))
