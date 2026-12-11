
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

INPUT_FILE = DATA_DIR / "silver_features_dataset.csv"

OUTPUT_FILE = DATA_DIR / "silver_model_dataset.csv"
X_TRAIN_FILE = DATA_DIR / "X_train.csv"
X_TEST_FILE = DATA_DIR / "X_test.csv"
Y_TRAIN_FILE = DATA_DIR / "y_train.csv"
Y_TEST_FILE = DATA_DIR / "y_test.csv"

print("Loading feature-engineered dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE, parse_dates=["Date", "Target_Date"])

df = df.sort_values("Date").reset_index(drop=True)

# --------------------------------------------------
# FEATURE SELECTION
# --------------------------------------------------

feature_columns = [
    "Open",
    "High",
    "Low",
    "Volume",
    "Daily_Return",
    "MA_7",
    "MA_14",
    "MA_30",
    "EMA_12",
    "EMA_26",
    "MACD",
    "MACD_Signal",
    "Volatility_7",
    "Volatility_30",
    "RSI_14",
    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Lag_3",
    "Close_Lag_7",
    "Volume_MA_7",
    "Daily_Range_Pct"
]

# Verify required features
missing_features = [
    col for col in feature_columns if col not in df.columns
]

if missing_features:
    raise ValueError(f"Missing features: {missing_features}")

# --------------------------------------------------
# PREPARE MODEL DATA
# --------------------------------------------------

metadata_columns = [
    "Date",
    "Target_Date",
    "Close",
    "Target_Next_Close",
    "Outlier_Flag",
    "Outlier_Review_Status"
]

model_df = df[
    metadata_columns + feature_columns
].copy()

# Remove rows without a target or usable feature values
model_df = model_df.dropna(
    subset=feature_columns + ["Target_Next_Close"]
).reset_index(drop=True)

if model_df.empty:
    raise ValueError("No usable rows available for model training.")

# --------------------------------------------------
# CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

split_index = int(len(model_df) * 0.80)

train_df = model_df.iloc[:split_index].copy()
test_df = model_df.iloc[split_index:].copy()

# Features and target
X_train = train_df[feature_columns]
X_test = test_df[feature_columns]

y_train = train_df[["Target_Next_Close"]]
y_test = test_df[["Target_Next_Close"]]

# --------------------------------------------------
# SAVE DATASETS
# --------------------------------------------------

model_df.to_csv(OUTPUT_FILE, index=False)

X_train.to_csv(X_TRAIN_FILE, index=False)
X_test.to_csv(X_TEST_FILE, index=False)

y_train.to_csv(Y_TRAIN_FILE, index=False)
y_test.to_csv(Y_TEST_FILE, index=False)

# Save date metadata separately for verification
train_df[["Date", "Target_Date"]].to_csv(
    DATA_DIR / "train_dates.csv",
    index=False
)

test_df[["Date", "Target_Date"]].to_csv(
    DATA_DIR / "test_dates.csv",
    index=False
)

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("\nMODEL DATA PREPARATION COMPLETED")

print("\nPrepared dataset shape:", model_df.shape)
print("Number of features:", len(feature_columns))

print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))

print("\nTraining period:")
print(train_df["Date"].min(), "to", train_df["Date"].max())

print("\nTesting period:")
print(test_df["Date"].min(), "to", test_df["Date"].max())

print("\nTarget column: Target_Next_Close")

print("\nOutlier observations retained:")
print("Training:", train_df["Outlier_Flag"].sum())
print("Testing:", test_df["Outlier_Flag"].sum())

print("\nSaved files:")
for file in [
    OUTPUT_FILE,
    X_TRAIN_FILE,
    X_TEST_FILE,
    Y_TRAIN_FILE,
    Y_TEST_FILE
]:
    print(file)

print("\nRemaining missing values:", model_df.isnull().sum().sum())
