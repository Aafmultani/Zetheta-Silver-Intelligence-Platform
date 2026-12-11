
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.preprocessing import StandardScaler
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

LOOKBACK = 30

MODEL_FILE = MODEL_DIR / "lstm_returns_yahoo_2012_candidate.keras"
FEATURE_SCALER_FILE = MODEL_DIR / "lstm_returns_feature_scaler_candidate.pkl"
TARGET_SCALER_FILE = MODEL_DIR / "lstm_returns_target_scaler_candidate.pkl"

PREDICTION_FILE = REPORT_DIR / "lstm_returns_predictions_yahoo_2012.csv"
METRICS_FILE = REPORT_DIR / "lstm_returns_metrics_yahoo_2012.csv"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading new Yahoo SI=F datasets...")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").iloc[:, 0].values
y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0].values

model_df = pd.read_csv(
    DATA_DIR / "silver_model_dataset.csv",
    parse_dates=["Date", "Target_Date"]
)

model_df = model_df.sort_values("Date").reset_index(drop=True)

# --------------------------------------------------
# VALIDATE DATA
# --------------------------------------------------

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing feature columns do not match.")

if len(X_train) != len(y_train):
    raise ValueError("Training features and targets are misaligned.")

if len(X_test) != len(y_test):
    raise ValueError("Testing features and targets are misaligned.")

split_index = int(len(model_df) * 0.80)

train_df = model_df.iloc[:split_index].copy()
test_df = model_df.iloc[split_index:].copy()

if len(train_df) != len(X_train) or len(test_df) != len(X_test):
    raise ValueError("Model dataset is not aligned with X_train and X_test.")

# Current and actual next-day prices
current_close_train = train_df["Close"].astype(float).values
current_close_test = test_df["Close"].astype(float).values

actual_train = y_train.astype(float)
actual_test = y_test.astype(float)

# --------------------------------------------------
# CREATE PERCENTAGE RETURN TARGET
# --------------------------------------------------

print("\nPreparing percentage return targets...")

return_train = (
    actual_train / current_close_train
) - 1

# --------------------------------------------------
# FEATURE SCALING
# --------------------------------------------------

print("Scaling features...")

feature_scaler = StandardScaler()

X_train_scaled = feature_scaler.fit_transform(
    X_train
)

X_test_scaled = feature_scaler.transform(
    X_test
)

target_scaler = StandardScaler()

return_train_scaled = target_scaler.fit_transform(
    return_train.reshape(-1, 1)
)

# --------------------------------------------------
# CREATE SEQUENCES
# --------------------------------------------------

def create_sequences(X, y, lookback):

    X_seq = []
    y_seq = []

    for i in range(lookback - 1, len(X)):

        X_seq.append(
            X[i - lookback + 1:i + 1]
        )

        y_seq.append(y[i])

    return np.asarray(X_seq), np.asarray(y_seq)


print("\nPreparing LSTM sequences...")

X_train_seq, y_train_seq = create_sequences(
    X_train_scaled,
    return_train_scaled,
    LOOKBACK
)

# Include previous training observations as test context
X_test_context = np.concatenate(
    [
        X_train_scaled[-(LOOKBACK - 1):],
        X_test_scaled
    ],
    axis=0
)

X_test_seq, _ = create_sequences(
    X_test_context,
    np.zeros(len(X_test_context)),
    LOOKBACK
)

if len(X_test_seq) != len(X_test):
    raise ValueError("Test sequence count does not match test observations.")

print("Training sequence shape:", X_train_seq.shape)
print("Testing sequence shape:", X_test_seq.shape)

# --------------------------------------------------
# BUILD LSTM MODEL
# --------------------------------------------------

print("\nBuilding LSTM model...")

model = Sequential([
    Input(shape=(LOOKBACK, X_train.shape[1])),

    LSTM(64, return_sequences=True),
    Dropout(0.2),

    LSTM(32),
    Dropout(0.2),

    Dense(16, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True
)

# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

print("\nTraining LSTM return model...")

history = model.fit(
    X_train_seq,
    y_train_seq,
    epochs=60,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stopping],
    shuffle=False,
    verbose=1
)

# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

predictions_scaled = model.predict(
    X_test_seq,
    verbose=0
)

predicted_returns = target_scaler.inverse_transform(
    predictions_scaled
).ravel()

# Convert predicted returns into prices
predictions = current_close_test * (
    1 + predicted_returns
)

actual = actual_test

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(actual, predictions)

rmse = np.sqrt(
    mean_squared_error(actual, predictions)
)

r2 = r2_score(actual, predictions)

# Naive persistence baseline
baseline = current_close_test

baseline_mae = mean_absolute_error(actual, baseline)

baseline_rmse = np.sqrt(
    mean_squared_error(actual, baseline)
)

baseline_r2 = r2_score(actual, baseline)

print("\nLSTM Return Model Evaluation")
print("----------------------------")
print(f"MAE:      {mae:.6f}")
print(f"RMSE:     {rmse:.6f}")
print(f"R2 Score: {r2:.6f}")

print("\nNaive Baseline Evaluation")
print("-------------------------")
print(f"MAE:      {baseline_mae:.6f}")
print(f"RMSE:     {baseline_rmse:.6f}")
print(f"R2 Score: {baseline_r2:.6f}")

# --------------------------------------------------
# SAVE CANDIDATE MODEL AND SCALERS
# --------------------------------------------------

model.save(MODEL_FILE)

joblib.dump(
    feature_scaler,
    FEATURE_SCALER_FILE
)

joblib.dump(
    target_scaler,
    TARGET_SCALER_FILE
)

# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

results = pd.DataFrame({
    "Date": test_df["Date"].values,
    "Target_Date": test_df["Target_Date"].values,
    "Current_Close": current_close_test,
    "Actual_Close": actual,
    "Predicted_Return": predicted_returns,
    "Predicted_Close": predictions,
    "Baseline_Close": baseline,
    "Prediction_Error": actual - predictions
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
        "Model": "LSTM_Returns_Yahoo_2012",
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

print("\nLSTM return model training completed!")

print("\nSaved files:")
print("Model:", MODEL_FILE)
print("Feature scaler:", FEATURE_SCALER_FILE)
print("Target scaler:", TARGET_SCALER_FILE)
print("Predictions:", PREDICTION_FILE)
print("Metrics:", METRICS_FILE)

print("\nFirst five predictions:")
print(results.head().to_string(index=False))

print("\nLast five predictions:")
print(results.tail().to_string(index=False))
