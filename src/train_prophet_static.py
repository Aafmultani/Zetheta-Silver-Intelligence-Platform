
import pandas as pd
import numpy as np
from pathlib import Path
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("Loading silver price data...")

# Load original chronological datasets
train_dates = pd.read_csv(DATA_DIR / "train_dates.csv", parse_dates=["Date"])
test_dates = pd.read_csv(DATA_DIR / "test_dates.csv", parse_dates=["Date"])
y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0]
y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

# Prophet requires columns named ds and y
train_df = pd.DataFrame({
    "ds": train_dates["Date"],
    "y": y_train
})

test_df = pd.DataFrame({
    "ds": test_dates["Date"],
    "Actual_Close": y_test
})

print("Training Prophet model...")

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
    changepoint_prior_scale=0.05
)

model.fit(train_df)

print("Generating daily rolling forecasts...")

# Use only dates to generate predictions.
# No test actual prices are passed to Prophet.
future = test_df[["ds"]].copy()
forecast = model.predict(future)

predictions = test_df.copy()
predictions["Predicted_Close"] = forecast["yhat"].values

# Calculate evaluation metrics
actual = predictions["Actual_Close"]
predicted = predictions["Predicted_Close"]

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
r2 = r2_score(actual, predicted)

print("\nPROPHET MODEL RESULTS")
print("---------------------")
print(f"MAE:  {mae:.6f}")
print(f"RMSE: {rmse:.6f}")
print(f"R2:   {r2:.6f}")

# Save model
joblib.dump(model, MODEL_DIR / "prophet_model.pkl")

# Save predictions
predictions.to_csv(
    REPORT_DIR / "prophet_predictions.csv",
    index=False
)

# Save metrics
metrics = pd.DataFrame([{
    "Model": "Prophet",
    "MAE": mae,
    "RMSE": rmse,
    "R2_Score": r2
}])

metrics.to_csv(
    REPORT_DIR / "prophet_metrics.csv",
    index=False
)

print("\nSaved:")
print("models/prophet_model.pkl")
print("reports/prophet_predictions.csv")
print("reports/prophet_metrics.csv")
