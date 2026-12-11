# Zetheta – Silver Intelligence Platform
## Commodity Price Forecasting and Trading Arena

An integrated data analytics platform for silver futures price analysis, time-series forecasting, model evaluation, and virtual commodity trading.

---

## 1. Project Overview

Zetheta is a Python-based commodity analytics project combining historical market data, statistical analysis, machine learning, time-series forecasting, technical indicators, and a virtual trading environment.

The platform aims to:
- Analyze historical silver futures price movements.
- Identify market trends using technical indicators.
- Develop and evaluate forecasting models.
- Generate experimental future price forecasts.
- Simulate silver trading through a virtual trading arena.
- Monitor portfolio performance and risk metrics.

The application provides an interactive dashboard built using Streamlit and Plotly.

## 2. Key Features

### Market Analysis
- Historical silver futures price analysis.
- OHLCV market data visualization.
- Technical indicators and trend analysis.
- Market overview and price monitoring.

### Data Processing
- Data cleaning and preprocessing.
- Feature engineering.
- Historical and market indicator integration.
- Model-ready dataset preparation.

### Price Forecasting
- Statistical time-series forecasting.
- Machine learning-based forecasting.
- LSTM-based deep learning.
- Ensemble forecasting.
- Experimental future price projections.

### Model Evaluation
- Model performance comparison.
- MAE, RMSE, and R² evaluation.
- Actual-versus-predicted visualizations.
- Diebold-Mariano statistical testing.

### Virtual Trading Arena
- Simulated silver buy and sell transactions.
- Virtual trading portfolio.
- Transaction history.
- Cash and silver balance tracking.
- FIFO-based realized and unrealized profit/loss calculations.

### Portfolio and Risk Analytics
- Portfolio allocation analysis.
- Trading performance reports.
- Volatility analysis.
- Value at Risk (VaR).
- Conditional Value at Risk (CVaR).
- Maximum drawdown analysis.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow, Keras |
| Statistical Forecasting | ARIMA, SARIMA |
| Forecasting Library | Prophet |
| Statistical Analysis | Statsmodels, SciPy |
| Dashboard | Streamlit |
| Database | SQLite |
| Market Data | Yahoo Finance, yfinance |
| Model Persistence | Joblib |

## 4. Dataset Description

The project includes:
- Historical daily silver price data.
- Silver futures contract data.
- Monthly macroeconomic indicators.
- Weekly market sentiment data.
- Annual silver supply and demand information.
- Validated Yahoo Finance SI=F futures data.

### Validated Market Dataset

- Start Date: January 3, 2012
- End Date: December 4, 2026
- Observations: 3,752
- Missing Values: None
- Duplicate Records: None

**Important:** SI=F represents silver futures data, not spot silver prices. Forecasting and analysis should be interpreted in the context of futures market data.

## 5. Forecasting Models

The project evaluates:
1. Naive Baseline
2. ARIMA
3. SARIMA
4. LSTM Returns
5. XGBoost Returns
6. XGBoost Absolute
7. Prophet
8. Equal-weight Ensemble

## 6. Model Evaluation and Results

The forecasting models are evaluated using:

- MAE: Mean Absolute Error.
- RMSE: Root Mean Squared Error.
- R²: Coefficient of Determination.
- Diebold-Mariano Test: Statistical comparison of forecast accuracy.

### Latest Validated Dataset Benchmark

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

### Key Findings

- The Naive Baseline achieved the lowest MAE.
- ARIMA achieved the lowest RMSE and highest R².
- SARIMA and LSTM Returns also produced competitive results.
- Prophet and XGBoost Absolute performed comparatively poorly.
- Statistical testing did not establish a significant improvement over the naive baseline for the leading forecasting models.

These results demonstrate why a simple benchmark and statistical testing are important when evaluating forecasting systems.

## 7. Interactive Dashboard

The Streamlit dashboard provides seven main sections:

| Dashboard Page | Purpose |
|---|---|
| Market Overview | Silver market overview and price analysis |
| Price Forecast | Experimental future price forecasts |
| Model Performance | Forecasting model comparison |
| Trading Portfolio | Virtual portfolio management |
| Trading Performance Report | Trading activity and P/L analysis |
| Risk Analysis | Portfolio risk measurements |
| Portfolio Analytics | Allocation and trading analytics |

## 8. Project Structure

```text
Silver_Commodity_Forecasting/
|
+-- dashboard/
|   +-- app.py
|
+-- data/
|   +-- processed/
|   +-- historical and market datasets
|
+-- models/
|   +-- trained model files
|
+-- reports/
|   +-- evaluation results
|   +-- forecast reports
|   +-- visualizations/
|
+-- src/
|   +-- data processing scripts
|   +-- feature engineering scripts
|   +-- model training scripts
|   +-- forecasting scripts
|   +-- evaluation scripts
|
+-- trading_arena/
|   +-- __init__.py
|   +-- app.py
|   +-- database.py
|   +-- trading_engine.py
|
+-- requirements.txt
+-- README.md
+-- .gitignore
```

## 9. Installation and Setup

### Prerequisites

- Python 3.12
- pip
- Git
- Internet connection for live market data updates

### Step 1: Clone the Repository

```bash
git clone https://github.com/Aafmultani/Zetheta-Silver-Intelligence-Platform.git
```

### Step 2: Navigate to the Project

```bash
cd Zetheta-Silver-Intelligence-Platform
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 10. Running the Application

Start the Streamlit dashboard from the project root directory:

```bash
python -m streamlit run dashboard/app.py
```

The application normally opens at:

```text
http://localhost:8501
```

Use the dashboard sidebar to navigate between the available modules.

## 11. Reports and Outputs

The `reports/` directory contains:
- Model comparison results.
- Individual model evaluation metrics.
- Actual and predicted price comparisons.
- Forecast output files.
- Statistical testing results.
- Model visualization charts.
- Outlier review results.

The `models/` directory contains saved forecasting models, trained neural networks, and supporting scalers.

## 12. Important Limitations

- Silver futures prices are not identical to spot silver prices.
- Forecasting results depend on the selected dataset, features, and evaluation period.
- Strong historical R² values do not guarantee future predictive accuracy.
- Statistical testing did not demonstrate a significant forecasting improvement over the naive baseline for the leading models.
- Future price forecasts are experimental estimates, not guaranteed market outcomes.
- The trading arena is a virtual simulation and does not execute real commodity trades.

## 13. Future Enhancements

Potential future improvements include:
- Integration of additional real-time market data sources.
- More advanced forecasting and ensemble techniques.
- Enhanced macroeconomic and commodity fundamentals.
- Improved portfolio optimization.
- Additional trading strategies and backtesting.
- More comprehensive model monitoring.
- Expanded dashboard reporting and analytics.

## 14. Disclaimer

This project is developed for academic, educational, and experimental analytical purposes.

Forecasts and trading simulations are not financial recommendations. The platform does not guarantee future market performance or trading profits.

## 15. Author and Repository

**Project:** Zetheta – Silver Intelligence Platform  
**Domain:** Big Data Analytics, Machine Learning, and Commodity Forecasting  
**Application:** Python and Streamlit

**GitHub Repository:**  
https://github.com/Aafmultani/Zetheta-Silver-Intelligence-Platform

---

*Developed as an academic project exploring data-driven commodity price forecasting and virtual trading analytics.*

---

---
---

## 16. Dashboard Screenshots

### Market Overview
![Market Overview](screenshots/market_overview.png)

### Price Forecast
![Price Forecast](screenshots/price_forecast.png)

### Model Performance
![Model Performance](screenshots/model_performance.png)

### Trading Portfolio
![Trading Portfolio](screenshots/trading_portfolio.png)

### Trading Performance Report
![Trading Performance Report](screenshots/trading_performance_report.png)

### Risk Analysis
![Risk Analysis](screenshots/risk_analysis.png)

### Portfolio Analytics
![Portfolio Analytics](screenshots/portfolio_analytics.png)

### Market Intelligence
![Market Intelligence](screenshots/market_intelligence.png)
