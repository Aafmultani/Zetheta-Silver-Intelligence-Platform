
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

MODEL_FILE = MODEL_DIR / "xgboost_model_yahoo_2012_candidate.pkl"
PREDICTION_FILE = REPORT_DIR / "xgboost_predictions_yahoo_2012.csv"
METRICS_FILE = REPORT_DIR / "xgboost_metrics_yahoo_2012.csv"
IMPORTANCE_FILE = REPORT_DIR / "xgboost_feature_importance_yahoo_2012.csv"

# --------------------------------------------------
# LOAD NEW DATASETS
# --------------------------------------------------

print("Loading new Yahoo SI=F datasets...")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").values.ravel()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

model_df = pd.read_csv(
    DATA_DIR / "silver_model_dataset.csv",
    parse_dates=["Date", "Target_Date"]
)

# --------------------------------------------------
# VALIDATE DATA
# --------------------------------------------------

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing feature columns do not match.")

if len(X_train) != len(y_train):
    raise ValueError("Training feature and target lengths do not match.")

if len(X_test) != len(y_test):
    raise ValueError("Testing feature and target lengths do not match.")

if not np.isfinite(X_train.to_numpy(dtype=float)).all():
    raise ValueError("Non-finite values found in training features.")

if not np.isfinite(X_test.to_numpy(dtype=float)).all():
    raise ValueError("Non-finite values found in testing features.")

if not np.isfinite(y_train).all() or not np.isfinite(y_test).all():
    raise ValueError("Non-finite values found in target data.")

# Match metadata to the chronological 80/20 split
split_index = int(len(model_df) * 0.80)

train_df = model_df.iloc[:split_index].copy()
test_df = model_df.iloc[split_index:].copy()

if len(train_df) != len(X_train) or len(test_df) != len(X_test):
    raise ValueError("Dataset rows are not aligned with the prepared split.")

actual = y_test.astype(float)
current_close = test_df["Close"].astype(float).values

print("\nDataset information")
print("-------------------")
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))
print("Features:", len(X_train.columns))
print("Training period:", train_df["Date"].min(), "to", train_df["Date"].max())
print("Testing period:", test_df["Date"].min(), "to", test_df["Date"].max())

# --------------------------------------------------
# TRAIN XGBOOST
# --------------------------------------------------

print("\nTraining XGBoost model...")

model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("XGBoost training completed.")

# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

predictions = model.predict(X_test)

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

print("\nXGBoost Model Evaluation")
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

joblib.dump(model, MODEL_FILE)

# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

results = pd.DataFrame({
    "Date": test_df["Date"].values,
    "Target_Date": test_df["Target_Date"].values,
    "Actual_Close": actual,
    "Current_Close": current_close,
    "Predicted_Close": predictions,
    "XGBoost_Error": actual - predictions,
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
        "Model": "XGBoost_Yahoo_2012",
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
# SAVE FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(
    IMPORTANCE_FILE,
    index=False
)

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\nXGBoost evaluation completed successfully!")

print("\nSaved files:")
print("Candidate model:", MODEL_FILE)
print("Predictions:", PREDICTION_FILE)
print("Metrics:", METRICS_FILE)
print("Feature importance:", IMPORTANCE_FILE)

print("\nTop 10 important features:")
print(importance.head(10).to_string(index=False))

print("\nFirst five predictions:")
print(results.head().to_string(index=False))

print("\nLast five predictions:")
print(results.tail().to_string(index=False))
