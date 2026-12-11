
import pandas as pd
from pathlib import Path

# Define project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading silver commodity datasets...")

# 1. Load daily silver prices
daily = pd.read_csv(DATA_DIR / "silver_daily_ohlcv_2000_2025.csv")
daily["Date"] = pd.to_datetime(daily["Date"])
daily = daily.sort_values("Date")

# 2. Load futures contracts
futures = pd.read_csv(DATA_DIR / "silver_futures_contracts.csv")
futures["Trade_Date"] = pd.to_datetime(futures["Trade_Date"])

# Keep one representative contract per trading date
futures = futures.sort_values("Months_To_Expiry")
futures = futures.drop_duplicates(subset=["Trade_Date"], keep="first")

futures = futures.rename(columns={
    "Trade_Date": "Date"
})

# 3. Load macroeconomic data
macro = pd.read_csv(DATA_DIR / "silver_macroeconomic_monthly.csv")
macro["Date"] = pd.to_datetime(macro["Date"])

# Make monthly macroeconomic data available from the next month
macro["Date"] = macro["Date"] + pd.offsets.MonthBegin(1)

# 4. Load market sentiment data
sentiment = pd.read_csv(DATA_DIR / "silver_sentiment_weekly.csv")
sentiment["Week_Ending"] = pd.to_datetime(sentiment["Week_Ending"])

sentiment = sentiment.rename(columns={
    "Week_Ending": "Date"
})

# 5. Load supply and demand data
supply = pd.read_csv(DATA_DIR / "silver_supply_demand_annual.csv")

# Merge datasets using daily dates
print("Merging datasets...")

df = daily.copy()

df = pd.merge_asof(
    df.sort_values("Date"),
    futures.sort_values("Date"),
    on="Date",
    direction="backward"
)

df = pd.merge_asof(
    df.sort_values("Date"),
    macro.sort_values("Date"),
    on="Date",
    direction="backward",
    suffixes=("", "_Macro")
)

df = pd.merge_asof(
    df.sort_values("Date"),
    sentiment.sort_values("Date"),
    on="Date",
    direction="backward",
    suffixes=("", "_Sentiment")
)

# Add annual supply and demand information with a one-year lag
df["Year"] = df["Date"].dt.year

supply = supply.rename(columns={
    "Year": "Supply_Data_Year"
})

supply["Available_Year"] = supply["Supply_Data_Year"] + 1

df = pd.merge(
    df,
    supply,
    left_on="Year",
    right_on="Available_Year",
    how="left"
)

df = df.drop(columns=["Available_Year"])

# Clean the merged dataset
df = df.sort_values("Date")
df = df.ffill()

# Save processed dataset
output_file = OUTPUT_DIR / "silver_master_dataset.csv"

df.to_csv(output_file, index=False)

print("\nPreprocessing completed successfully!")
print("Final dataset shape:", df.shape)
print("Saved file:", output_file)
print("\nFirst five rows:")
print(df.head())
print("\nMissing values:")
print(df.isnull().sum().sum())
