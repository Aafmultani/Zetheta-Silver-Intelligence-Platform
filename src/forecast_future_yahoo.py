
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

INPUT_FILE = DATA_DIR / "silver_yahoo_si_futures_2012_onward.csv"
MODEL_FILE = MODEL_DIR / "arima_model_yahoo_2012_candidate.pkl"

FORECAST_FILE = REPORT_DIR / "future_silver_forecast_yahoo_2012.csv"
CHART_FILE = REPORT_DIR / "future_silver_forecast_yahoo_2012.png"

FORECAST_DAYS = 30

print("Loading validated Yahoo SI=F dataset...")

daily = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
daily = daily.sort_values("Date").reset_index(drop=True)

if daily.empty or daily["Close"].isna().any():
    raise ValueError("Historical dataset is empty or has missing closing prices.")

last_date = daily["Date"].iloc[-1]
last_close = float(daily["Close"].iloc[-1])

print("Latest historical date:", last_date.date())
print(f"Latest historical close: ${last_close:.4f}")

print("\nLoading updated ARIMA candidate...")

if not MODEL_FILE.exists():
    raise FileNotFoundError(
        f"ARIMA candidate not found: {MODEL_FILE}"
    )

model = joblib.load(MODEL_FILE)

print("\nGenerating 30-business-day forecast...")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    forecast_result = model.get_forecast(steps=FORECAST_DAYS)

predictions = np.asarray(
    forecast_result.predicted_mean
).reshape(-1)

confidence = np.asarray(
    forecast_result.conf_int()
)

if len(predictions) != FORECAST_DAYS:
    raise ValueError("Unexpected number of forecast predictions.")

future_dates = pd.bdate_range(
    start=last_date + pd.offsets.BDay(1),
    periods=FORECAST_DAYS
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted_Close": predictions,
    "Lower_95": confidence[:, 0],
    "Upper_95": confidence[:, 1]
})

forecast_df.insert(0, "Forecast_Model", "ARIMA(5,1,2)")
forecast_df.insert(1, "Historical_Source", "Yahoo SI=F validated 2012 onward")

forecast_df.to_csv(FORECAST_FILE, index=False)

print("\nFORECAST SUMMARY")
print("=" * 55)
print(f"Starting close: ${last_close:.4f}")
print("Forecast start:", future_dates.min().date())
print("Forecast end:", future_dates.max().date())
print(f"Forecast observations: {len(forecast_df)}")
print(f"Average predicted price: ${predictions.mean():.4f}")
print(f"Minimum predicted price: ${predictions.min():.4f}")
print(f"Maximum predicted price: ${predictions.max():.4f}")

print("\nFirst five forecast observations:")
print(forecast_df.head().round(4).to_string(index=False))

# Plot recent historical data and future forecast
recent = daily.tail(120)

plt.figure(figsize=(14, 6))

plt.plot(
    recent["Date"],
    recent["Close"],
    label="Validated Historical SI=F Close"
)

plt.plot(
    forecast_df["Date"],
    forecast_df["Predicted_Close"],
    linestyle="--",
    label="ARIMA Forecast"
)

plt.fill_between(
    forecast_df["Date"],
    forecast_df["Lower_95"],
    forecast_df["Upper_95"],
    alpha=0.2,
    label="95% Prediction Interval"
)

plt.title("Zetheta - Silver Futures Forecast (ARIMA)")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(alpha=0.2)
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(CHART_FILE, dpi=300)
plt.close()

print("\nForecast generation completed.")
print("Saved:", FORECAST_FILE)
print("Saved:", CHART_FILE)
