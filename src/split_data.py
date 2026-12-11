
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

print("Loading model dataset...")

df = pd.read_csv(
    DATA_DIR / "silver_model_dataset.csv",
    parse_dates=["Date"]
)

df = df.sort_values("Date").reset_index(drop=True)

# Separate features and target
X = df.drop(columns=["Date", "Target_Next_Close"])
y = df["Target_Next_Close"]

# Chronological 80/20 split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

y_train = y.iloc[:split_index].copy()
y_test = y.iloc[split_index:].copy()

# Save training and testing data
X_train.to_csv(DATA_DIR / "X_train.csv", index=False)
X_test.to_csv(DATA_DIR / "X_test.csv", index=False)

y_train.to_csv(DATA_DIR / "y_train.csv", index=False)
y_test.to_csv(DATA_DIR / "y_test.csv", index=False)

# Save corresponding dates for later evaluation
df.loc[:split_index - 1, ["Date"]].to_csv(
    DATA_DIR / "train_dates.csv", index=False
)

df.loc[split_index:, ["Date"]].to_csv(
    DATA_DIR / "test_dates.csv", index=False
)

print("\nData splitting completed successfully!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Training date range:",
      df["Date"].iloc[0], "to",
      df["Date"].iloc[split_index - 1])

print("Testing date range:",
      df["Date"].iloc[split_index], "to",
      df["Date"].iloc[-1])

print("\nSaved files:")
print("X_train.csv")
print("X_test.csv")
print("y_train.csv")
print("y_test.csv")
print("train_dates.csv")
print("test_dates.csv")
