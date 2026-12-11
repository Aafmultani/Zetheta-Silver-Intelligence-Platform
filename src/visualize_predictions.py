
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"
OUTPUT_DIR = REPORT_DIR / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading prediction data...")

arima = pd.read_csv(REPORT_DIR / "arima_predictions.csv")
sarima = pd.read_csv(REPORT_DIR / "sarima_predictions.csv")
lstm = pd.read_csv(REPORT_DIR / "lstm_predictions.csv")
xgboost = pd.read_csv(REPORT_DIR / "xgboost_predictions.csv")
ensemble = pd.read_csv(REPORT_DIR / "ensemble_predictions.csv")

actual = arima["Actual_Close"]

# 1. Actual vs predicted prices
plt.figure(figsize=(14, 6))

plt.plot(actual.values, label="Actual Price")
plt.plot(arima["Predicted_Close"], label="ARIMA")
plt.plot(sarima["Predicted_Close"], label="SARIMA")
plt.plot(lstm["Predicted_Close"], label="LSTM")
plt.plot(xgboost["Predicted_Close"], label="XGBoost")
plt.plot(
    ensemble["Ensemble_Predicted_Close"],
    label="Ensemble"
)

plt.title("Silver Price: Actual vs Model Predictions")
plt.xlabel("Test Observation")
plt.ylabel("Silver Price (USD)")
plt.legend()
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=300
)
plt.close()

# 2. Prediction error comparison
models = {
    "ARIMA": arima["Predicted_Close"],
    "SARIMA": sarima["Predicted_Close"],
    "LSTM": lstm["Predicted_Close"],
    "XGBoost": xgboost["Predicted_Close"],
    "Ensemble": ensemble["Ensemble_Predicted_Close"]
}

plt.figure(figsize=(14, 6))

for name, predictions in models.items():
    errors = actual - predictions
    plt.plot(errors.values, label=name, alpha=0.7)

plt.axhline(0, linestyle="--")
plt.title("Prediction Error Comparison")
plt.xlabel("Test Observation")
plt.ylabel("Actual - Predicted")
plt.legend()
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "prediction_errors.png",
    dpi=300
)
plt.close()

# 3. MAE comparison
mae_values = {}

for name, predictions in models.items():
    mae_values[name] = np.mean(
        np.abs(actual.values - predictions.values)
    )

plt.figure(figsize=(10, 6))

plt.bar(
    mae_values.keys(),
    mae_values.values()
)

plt.title("Model MAE Comparison")
plt.xlabel("Model")
plt.ylabel("Mean Absolute Error")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "model_mae_comparison.png",
    dpi=300
)
plt.close()

# 4. Detailed 100-observation comparison
start = 0
end = min(100, len(actual))

plt.figure(figsize=(14, 6))

plt.plot(
    actual.iloc[start:end].values,
    label="Actual Price",
    linewidth=2
)

plt.plot(
    arima["Predicted_Close"].iloc[start:end].values,
    label="ARIMA"
)

plt.plot(
    lstm["Predicted_Close"].iloc[start:end].values,
    label="LSTM"
)

plt.plot(
    arima["Current_Close"].iloc[start:end].values,
    label="Naive Baseline"
)

plt.title("Silver Price Prediction - First 100 Test Observations")
plt.xlabel("Test Observation")
plt.ylabel("Silver Price (USD)")
plt.legend()
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "first_100_predictions.png",
    dpi=300
)
plt.close()

print("\nAll visualizations created successfully!")

for file in OUTPUT_DIR.iterdir():
    if file.is_file():
        print(file.name)
