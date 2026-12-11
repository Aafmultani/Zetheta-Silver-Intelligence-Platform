
import pandas as pd
from pathlib import Path

# Project data folder
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

datasets = {
    "Daily Silver OHLCV": "silver_daily_ohlcv_2000_2025.csv",
    "Futures Contracts": "silver_futures_contracts.csv",
    "Macroeconomic": "silver_macroeconomic_monthly.csv",
    "Market Sentiment": "silver_sentiment_weekly.csv",
    "Supply and Demand": "silver_supply_demand_annual.csv"
}

for name, filename in datasets.items():
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    file_path = DATA_DIR / filename

    try:
        df = pd.read_csv(file_path)

        print("Rows and columns:", df.shape)
        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nFirst 5 records:")
        print(df.head())

        print("\nMissing values:")
        print(df.isnull().sum())

    except Exception as error:
        print("Error:", error)
