
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORT_DIR = BASE_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "silver_yahoo_si_futures_2012_onward.csv"
OUTLIER_FILE = REPORT_DIR / "silver_price_outlier_review.csv"
OUTPUT_FILE = PROCESSED_DIR / "silver_features_dataset.csv"

print("Loading validated Yahoo SI=F dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
df = df.sort_values("Date").drop_duplicates(subset="Date").reset_index(drop=True)

required_columns = [
    "Date", "Open", "High", "Low", "Close", "Volume"
]

missing_columns = [c for c in required_columns if c not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# Keep the validated period
df = df[df["Date"] >= "2012-01-01"].copy()
df = df.reset_index(drop=True)

# --------------------------------------------------
# DATA QUALITY CHECKS
# --------------------------------------------------

print("\nChecking source data...")

if df[required_columns].isna().any().any():
    raise ValueError("Missing values found in source OHLCV data.")

if (df["Close"] <= 0).any():
    raise ValueError("Non-positive closing prices found.")

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates found.")

# --------------------------------------------------
# FLAG OUTLIER OBSERVATIONS
# --------------------------------------------------

df["Daily_Return"] = df["Close"].pct_change()

df["Outlier_Flag"] = (
    df["Daily_Return"].abs() > 0.10
).astype(int)

df["Outlier_Review_Status"] = np.where(
    df["Outlier_Flag"] == 1,
    "Requires independent verification",
    "Not flagged by 10% return rule"
)

# --------------------------------------------------
# TECHNICAL INDICATORS
# --------------------------------------------------

print("Creating technical indicators...")

# Moving averages
df["MA_7"] = df["Close"].rolling(7).mean()
df["MA_14"] = df["Close"].rolling(14).mean()
df["MA_30"] = df["Close"].rolling(30).mean()

# Exponential moving averages
df["EMA_12"] = df["Close"].ewm(
    span=12, adjust=False
).mean()

df["EMA_26"] = df["Close"].ewm(
    span=26, adjust=False
).mean()

# MACD
df["MACD"] = df["EMA_12"] - df["EMA_26"]

df["MACD_Signal"] = df["MACD"].ewm(
    span=9, adjust=False
).mean()

# Rolling volatility
df["Volatility_7"] = df["Daily_Return"].rolling(7).std()
df["Volatility_30"] = df["Daily_Return"].rolling(30).std()

# RSI
delta = df["Close"].diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.ewm(
    alpha=1 / 14,
    min_periods=14,
    adjust=False
).mean()

avg_loss = loss.ewm(
    alpha=1 / 14,
    min_periods=14,
    adjust=False
).mean()

rs = avg_gain / avg_loss.replace(0, np.nan)

df["RSI_14"] = 100 - (100 / (1 + rs))

df.loc[
    (avg_loss == 0) & (avg_gain > 0),
    "RSI_14"
] = 100

df.loc[
    (avg_loss == 0) & (avg_gain == 0),
    "RSI_14"
] = 50

# Lag features
for lag in [1, 2, 3, 7]:
    df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)

# Volume moving average
df["Volume_MA_7"] = df["Volume"].rolling(7).mean()

# Daily range
df["Daily_Range_Pct"] = (
    (df["High"] - df["Low"]) / df["Close"]
) * 100

# --------------------------------------------------
# NEXT-DAY PREDICTION TARGET
# --------------------------------------------------

df["Target_Next_Close"] = df["Close"].shift(-1)

# The next trading observation's date
df["Target_Date"] = df["Date"].shift(-1)

# --------------------------------------------------
# MERGE OUTLIER REVIEW INFORMATION
# --------------------------------------------------

if OUTLIER_FILE.exists():

    outliers = pd.read_csv(
        OUTLIER_FILE,
        parse_dates=["Date"]
    )

    outlier_dates = set(outliers["Date"].dt.normalize())

    df["Outlier_Review_Status"] = np.where(
        df["Date"].dt.normalize().isin(outlier_dates),
        "Requires independent verification",
        df["Outlier_Review_Status"]
    )

    print("Outlier review information loaded.")

# --------------------------------------------------
# SAVE DATASET
# --------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False)

print("\nFEATURE ENGINEERING COMPLETED")

print("Dataset shape:", df.shape)
print("Date range:", df["Date"].min(), "to", df["Date"].max())
print("Flagged observations:", df["Outlier_Flag"].sum())
print("Saved file:", OUTPUT_FILE)

print("\nMissing values in important features:")

important_features = [
    "Daily_Return",
    "MA_7",
    "MA_14",
    "MA_30",
    "RSI_14",
    "MACD",
    "Volatility_7",
    "Volatility_30",
    "Close_Lag_1",
    "Close_Lag_7",
    "Target_Next_Close"
]

print(df[important_features].isnull().sum().to_string())

print("\nLast 5 records:")
print(
    df[
        ["Date", "Close", "RSI_14",
         "MACD", "Target_Next_Close",
         "Outlier_Flag"]
    ].tail().to_string(index=False)
)
