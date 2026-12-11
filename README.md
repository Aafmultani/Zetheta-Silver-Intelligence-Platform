# Zetheta – Silver Intelligence Platform
## Commodity Price Forecasting and Trading Arena

### 1. Project Overview
Zetheta is a data-driven silver commodity analysis platform that combines historical market data, machine learning, time-series forecasting, technical indicators, and a virtual trading environment.

The project aims to analyze silver futures price movements, evaluate forecasting models, generate experimental forecasts, and provide portfolio and risk analytics through an interactive Streamlit dashboard.

### 2. Key Features
- Historical silver futures price analysis
- Data preprocessing and feature engineering
- Technical indicators and market trend analysis
- Time-series and machine learning forecasting
- Model performance comparison
- Experimental future price forecasts
- Interactive Streamlit dashboard
- Virtual silver trading arena
- Portfolio performance and transaction tracking
- Risk analysis and portfolio analytics

### 3. Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow / Keras
- XGBoost
- ARIMA and SARIMA
- Prophet
- Statsmodels
- Streamlit
- Plotly
- SQLite
- Yahoo Finance (yfinance)

### 4. Dataset Description
The project contains:
- Historical daily silver price data
- Silver futures contract data
- Monthly macroeconomic indicators
- Weekly market sentiment data
- Annual silver supply and demand data
- Validated Yahoo Finance SI=F futures data

The validated Yahoo Finance dataset covers January 2012 to December 2026. SI=F represents silver futures and should not be interpreted as spot silver prices.

### 5. Forecasting Models
The project evaluates:
- Naive Baseline
- ARIMA
- SARIMA
- LSTM Returns
- XGBoost Returns
- XGBoost Absolute
- Prophet
- Equal-weight Ensemble

### 6. Model Evaluation
The models are evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Diebold-Mariano statistical testing

Latest validated Yahoo dataset benchmark:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive Baseline | 1.047627 | 2.177042 | 0.987427 |
| SARIMA | 1.050734 | 2.186589 | 0.987317 |
| ARIMA | 1.051156 | 2.172256 | 0.987483 |
| LSTM Returns | 1.052919 | 2.176843 | 0.987430 |
| Equal-weight Ensemble | 1.055105 | 2.172928 | 0.987475 |
| XGBoost Returns | 1.101902 | 2.224088 | 0.986878 |
| Prophet | 8.106115 | 12.819346 | 0.564065 |
| XGBoost Absolute | 13.582101 | 22.136050 | -0.299842 |

The naive baseline achieved the lowest MAE, while ARIMA achieved the lowest RMSE and highest R². Statistical testing did not establish a significant improvement over the naive baseline for the leading models.

### 7. Project Structure
```text
Silver_Commodity_Forecasting/
¦
+-- dashboard/
¦   +-- app.py
¦
+-- data/
¦   +-- processed/
¦   +-- [historical and market datasets]
¦
+-- models/
¦   +-- [trained model files]
¦
+-- reports/
¦   +-- [evaluation results, forecasts and charts]
¦
+-- src/
¦   +-- [data processing, feature engineering and model scripts]
¦
+-- trading_arena/
¦   +-- app.py
¦   +-- database.py
¦   +-- trading_engine.py
¦
+-- requirements.txt
+-- README.md
### 8. Installation
