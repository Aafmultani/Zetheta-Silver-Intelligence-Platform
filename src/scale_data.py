
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("Loading training and testing datasets...")

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

# Scale input features
feature_scaler = MinMaxScaler()

X_train_scaled = feature_scaler.fit_transform(X_train)
X_test_scaled = feature_scaler.transform(X_test)

# Scale target separately
target_scaler = MinMaxScaler()

y_train_scaled = target_scaler.fit_transform(
    y_train.to_numpy().reshape(-1, 1)
)

y_test_scaled = target_scaler.transform(
    y_test.to_numpy().reshape(-1, 1)
)

# Save scaled datasets
pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns
).to_csv(DATA_DIR / "X_train_scaled.csv", index=False)

pd.DataFrame(
    X_test_scaled,
    columns=X_test.columns
).to_csv(DATA_DIR / "X_test_scaled.csv", index=False)

pd.DataFrame(
    y_train_scaled,
    columns=["Target_Next_Close"]
).to_csv(DATA_DIR / "y_train_scaled.csv", index=False)

pd.DataFrame(
    y_test_scaled,
    columns=["Target_Next_Close"]
).to_csv(DATA_DIR / "y_test_scaled.csv", index=False)

# Save scalers for future predictions
joblib.dump(feature_scaler, MODEL_DIR / "feature_scaler.pkl")
joblib.dump(target_scaler, MODEL_DIR / "target_scaler.pkl")

print("\nFeature scaling completed successfully!")

print("Training feature shape:", X_train_scaled.shape)
print("Testing feature shape:", X_test_scaled.shape)

print("\nTraining feature range:",
      X_train_scaled.min(), "to", X_train_scaled.max())

print("\nSaved both scalers in:", MODEL_DIR)
