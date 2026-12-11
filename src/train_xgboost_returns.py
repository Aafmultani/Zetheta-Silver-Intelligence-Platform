
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from xgboost import XGBRegressor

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

MODEL_FILE = MODEL_DIR / "xgboost_returns_yahoo_2012_candidate.pkl"
PREDICTION_FILE = REPORT_DIR / "xgboost_returns_predictions_yahoo_2012.csv"
METRICS_FILE = REPORT_DIR / "xgboost_returns_metrics_yahoo_2012.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading silver futures dataset...")

df = pd.read_csv(
    DATA_DIR / "silver_model_dataset.csv",
    parse_dates=["Date", "Target_Date"]
)

df = df.sort_values("Date").reset_index(drop=True)

feature_columns = [
    "Open", "High", "Low", "Volume",
    "Daily_Return", "MA_7", "MA_14", "MA_30",
    "EMA_12", "EMA_26", "MACD", "MACD_Signal",
    "Volatility_7", "Volatility_30", "RSI_14",
    "Close_Lag_1", "Close_Lag_2", "Close_Lag_3",
    "Close_Lag_7", "Volume_MA_7", "Daily_Range_Pct"
]

# --------------------------------------------------
# CREATE NEXT-DAY RETURN TARGET
# --------------------------------------------------

df["Next_Return"] = (
    df["Target_Next_Close"] / df["Close"]
) - 1

# Remove rows with missing values
df = df.dropna(
    subset=feature_columns + [
        "Next_Return",
        "Close",
        "Target_Next_Close"
    ]
).reset_index(drop=True)

# --------------------------------------------------
# CHRONOLOGICAL SPLIT
# --------------------------------------------------

split_index = int(len(df) * 0.80)

train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

X_train = train_df[feature_columns]
X_test = test_df[feature_columns]

y_train = train_df["Next_Return"].values
y_test = test_df["Next_Return"].values

current_close = test_df["Close"].values
actual = test_df["Target_Next_Close"].values

print("\nDataset information")
print("-------------------")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Features:", len(feature_columns))
print("Training period:", train_df["Date"].min(), "to", train_df["Date"].max())
print("Testing period:", test_df["Date"].min(), "to", test_df["Date"].max())

# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

print("\nTraining return-based XGBoost model...")

model = XGBRegressor(
    n_estimators=700,
    learning_rate=0.02,
    max_depth=3,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=5,
    objective="reg:squarederror",
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# --------------------------------------------------
# PREDICT RETURNS AND CONVERT TO PRICES
# --------------------------------------------------

print("\nGenerating next-day return predictions...")

predicted_returns = model.predict(X_test)

predicted_prices = current_close * (1 + predicted_returns)

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(actual, predicted_prices)

rmse = np.sqrt(
    mean_squared_error(actual, predicted_prices)
)

r2 = r2_score(actual, predicted_prices)

# Persistence baseline
baseline = current_close

baseline_mae = mean_absolute_error(actual, baseline)

baseline_rmse = np.sqrt(
    mean_squared_error(actual, baseline)
)

baseline_r2 = r2_score(actual, baseline)

print("\nReturn-Based XGBoost Evaluation")
print("--------------------------------")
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

joblib.dump(model, MODEL_FILE)

# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

results = pd.DataFrame({
    "Date": test_df["Date"].values,
    "Target_Date": test_df["Target_Date"].values,
    "Current_Close": current_close,
    "Actual_Close": actual,
    "Actual_Return": y_test,
    "Predicted_Return": predicted_returns,
    "Predicted_Close": predicted_prices,
    "Baseline_Close": baseline,
    "Prediction_Error": actual - predicted_prices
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
        "Model": "XGBoost_Returns_Yahoo_2012",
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
# FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    REPORT_DIR / "xgboost_returns_feature_importance_yahoo_2012.csv",
    index=False
)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\nReturn-based XGBoost evaluation completed.")

print("\nTop 10 features:")
print(importance.head(10).to_string(index=False))

print("\nFirst five predictions:")
print(results.head().to_string(index=False))

print("\nLast five predictions:")
print(results.tail().to_string(index=False))

print("\nSaved model:", MODEL_FILE)
print("Saved predictions:", PREDICTION_FILE)
print("Saved metrics:", METRICS_FILE)
