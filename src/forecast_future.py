
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

FORECAST_DAYS = 30

print("Loading trained ARIMA model...")

model = joblib.load(MODEL_DIR / "arima_model.pkl")

print("Loading latest silver price data...")

daily = pd.read_csv(
    BASE_DIR / "data" / "silver_daily_ohlcv_2000_2025.csv",
    parse_dates=["Date"]
)

daily = daily.sort_values("Date")

last_date = daily["Date"].iloc[-1]
last_close = daily["Close"].iloc[-1]

print(f"Latest available date: {last_date.date()}")
print(f"Latest closing price: {last_close:.4f}")

print("\nGenerating future forecasts...")

forecast_result = model.get_forecast(
    steps=FORECAST_DAYS
)

predictions = np.asarray(
    forecast_result.predicted_mean
).reshape(-1)

confidence = np.asarray(
    forecast_result.conf_int()
)

# Approximate weekdays; exchange holidays are not excluded.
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

forecast_df.to_csv(
    REPORT_DIR / "future_silver_forecast.csv",
    index=False
)

print("\nFUTURE SILVER PRICE FORECAST")
print("=" * 65)
print(forecast_df.head(10).round(4).to_string(index=False))

print("\nForecast summary:")
print(f"Forecast days: {FORECAST_DAYS}")
print(f"Average predicted price: {predictions.mean():.4f}")
print(f"Minimum predicted price: {predictions.min():.4f}")
print(f"Maximum predicted price: {predictions.max():.4f}")

# Plot historical prices and future forecasts
plt.figure(figsize=(14, 6))

recent = daily.tail(100)

plt.plot(
    recent["Date"],
    recent["Close"],
    label="Historical Silver Price"
)

plt.plot(
    forecast_df["Date"],
    forecast_df["Predicted_Close"],
    label="ARIMA Future Forecast",
    linestyle="--"
)

plt.fill_between(
    forecast_df["Date"],
    forecast_df["Lower_95"],
    forecast_df["Upper_95"],
    alpha=0.2,
    label="95% Prediction Interval"
)

plt.title("Zetheta - Future Silver Price Forecast")
plt.xlabel("Date")
plt.ylabel("Silver Price (USD)")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "future_silver_forecast.png",
    dpi=300
)

plt.close()

print("\nFuture forecasting completed successfully!")
print("Saved: reports/future_silver_forecast.csv")
print("Saved: reports/future_silver_forecast.png")
