
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf


# --------------------------------------------------
# PROJECT PATHS AND IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

sys.path.insert(0, str(BASE_DIR))

from trading_arena.database import (
    initialize_database,
    get_trader,
    get_transactions,
    STARTING_BALANCE
)

from trading_arena.trading_engine import (
    get_portfolio,
    calculate_trade_performance
)

initialize_database()

USERNAME = "Trader1"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Zetheta - Silver Intelligence",
    page_icon="🥈",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #243247;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data(ttl=300)
def load_data():

    historical = pd.read_csv(
        DATA_DIR / "silver_daily_ohlcv_2000_2025.csv",
        parse_dates=["Date"]
    )

    live_data = pd.read_csv(
        DATA_DIR / "silver_live_data.csv",
        parse_dates=["Date"]
    )

    # Dedicated, quality-checked SI=F history for futures risk calculations.
    # Keep this separate from the original 2000–2025 historical price series.
    risk_history_path = DATA_DIR / "silver_yahoo_si_futures_2012_onward.csv"
    risk_history = (
        pd.read_csv(risk_history_path, parse_dates=["Date"])
        if risk_history_path.exists()
        else pd.DataFrame()
    )

    # Use the newly validated Yahoo SI=F forecast and model evaluation.
    # Empty DataFrames allow the dashboard to open even before report files
    # have been generated; the relevant pages will show a clear warning.
    forecast_path = REPORT_DIR / "future_silver_forecast_yahoo_2012.csv"
    leaderboard_path = REPORT_DIR / "model_comparison_yahoo_2012.csv"

    forecast = (
        pd.read_csv(forecast_path, parse_dates=["Date"])
        if forecast_path.exists()
        else pd.DataFrame()
    )

    leaderboard = (
        pd.read_csv(leaderboard_path)
        if leaderboard_path.exists()
        else pd.DataFrame()
    )

    return historical, live_data, risk_history, forecast, leaderboard


historical, live_data, risk_history, forecast, leaderboard = load_data()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🥈 ZETHETA")
st.sidebar.caption("Silver Commodity Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Market Overview",
        "Price Forecast",
        "Model Performance",
        "Trading Portfolio",
        "Trading Performance Report",
        "Risk Analysis",
        "Portfolio Analytics",
        "Market Intelligence"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Experimental Research Platform")
st.sidebar.caption("Market data: Yahoo Finance")


# --------------------------------------------------
# MAIN TITLE
# --------------------------------------------------

st.title("Zetheta - Silver Intelligence Platform")
st.caption("Commodity Price Forecasting and Trading Arena")


# ==================================================
# PAGE 1: MARKET OVERVIEW
# ==================================================

if page == "Market Overview":

    st.subheader("Live Silver Futures Market")

    # REFRESH MARKET DATA

    if st.button("🔄 Refresh Market Data"):

        with st.spinner("Downloading up to 2 years of silver futures history..."):

            try:

                updated_data = yf.download(
                    "SI=F",
                    period="2y",
                    interval="1d",
                    progress=False
                )

                if not updated_data.empty:

                    if isinstance(updated_data.columns, pd.MultiIndex):

                        updated_data.columns = (
                            updated_data.columns.get_level_values(0)
                        )

                    updated_data = updated_data.reset_index()

                    updated_data["Date"] = pd.to_datetime(
                        updated_data["Date"]
                    ).dt.tz_localize(None)

                    updated_data = updated_data[
                        [
                            "Date",
                            "Open",
                            "High",
                            "Low",
                            "Close",
                            "Volume"
                        ]
                    ]

                    updated_data.to_csv(
                        DATA_DIR / "silver_live_data.csv",
                        index=False
                    )

                    st.cache_data.clear()

                    st.success("Market data updated successfully!")

                    st.rerun()

                else:

                    st.warning("No new market data available.")

            except Exception as e:

                st.error(f"Unable to update market data: {e}")

    # LIVE MARKET METRICS

    if not live_data.empty:

        live_data = live_data.sort_values("Date")

        latest = live_data.iloc[-1]

        previous = (
            live_data.iloc[-2]
            if len(live_data) > 1
            else latest
        )

        latest_price = float(latest["Close"])
        previous_price = float(previous["Close"])

        price_change = latest_price - previous_price

        percentage_change = (
            (price_change / previous_price) * 100
            if previous_price != 0 else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Latest Futures Price",
            f"${latest_price:.3f}",
            f"{price_change:+.3f}"
        )

        col2.metric(
            "Daily Change",
            f"{percentage_change:+.2f}%"
        )

        col3.metric(
            "Previous Close",
            f"${previous_price:.3f}"
        )

        col4.metric(
            "Latest Data Date",
            latest["Date"].strftime("%d %b %Y")
        )

        st.caption(
            "Source: Yahoo Finance (SI=F Silver Futures). "
            "This is futures pricing, not spot silver pricing. "
            "Data represents the latest available daily observation."
        )

        # LIVE FUTURES PRICE CHART

        st.subheader("Recent Silver Futures Prices")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=live_data["Date"],
                y=live_data["Close"],
                mode="lines+markers",
                name="Silver Futures Close"
            )
        )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Price (USD per troy ounce)",
            hovermode="x unified",
            template="plotly_white",
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # MARKET TREND ANALYSIS

        st.subheader("Market Trend Analysis")

        trend_data = live_data.copy()

        trend_data["MA_7"] = (
            trend_data["Close"].rolling(window=7).mean()
        )

        trend_data["MA_14"] = (
            trend_data["Close"].rolling(window=14).mean()
        )

        trend_data["Date"] = pd.to_datetime(
            trend_data["Date"]
        )

        trend_col1, trend_col2 = st.columns(2)

        latest_ma7 = trend_data["MA_7"].iloc[-1]
        latest_ma14 = trend_data["MA_14"].iloc[-1]

        if pd.notna(latest_ma7):

            trend_col1.metric(
                "7-Observation Moving Average",
                f"${latest_ma7:.3f}"
            )

        if pd.notna(latest_ma14):

            trend_col2.metric(
                "14-Observation Moving Average",
                f"${latest_ma14:.3f}"
            )

        if pd.notna(latest_ma7) and pd.notna(latest_ma14):

            if latest_ma7 > latest_ma14:

                st.success(
                    "Upward trend: the 7-observation average "
                    "is above the 14-observation average."
                )

            elif latest_ma7 < latest_ma14:

                st.warning(
                    "Downward trend: the 7-observation average "
                    "is below the 14-observation average."
                )

            else:

                st.info("The moving averages are equal.")

        else:

            st.info(
                "Not enough data to calculate both moving averages."
            )

        # MOVING AVERAGE CHART

        trend_fig = go.Figure()

        trend_fig.add_trace(
            go.Scatter(
                x=trend_data["Date"],
                y=trend_data["Close"],
                mode="lines",
                name="Closing Price"
            )
        )

        trend_fig.add_trace(
            go.Scatter(
                x=trend_data["Date"],
                y=trend_data["MA_7"],
                mode="lines",
                name="7-Observation MA"
            )
        )

        trend_fig.add_trace(
            go.Scatter(
                x=trend_data["Date"],
                y=trend_data["MA_14"],
                mode="lines",
                name="14-Observation MA"
            )
        )

        trend_fig.update_layout(
            title="Silver Futures Moving Average Analysis",
            xaxis_title="Date",
            yaxis_title="Price (USD per troy ounce)",
            template="plotly_white",
            hovermode="x unified",
            height=450
        )

        st.plotly_chart(
            trend_fig,
            use_container_width=True
        )

        # LIVE DATA TABLE

        st.subheader("Latest Market Data")

        st.dataframe(
            live_data.sort_values(
                "Date",
                ascending=False
            ).head(10),
            use_container_width=True
        )

    else:

        st.warning("Live market data is not available.")

    # HISTORICAL PRICE CHART

    st.divider()

    st.subheader("Historical Silver Price (2000–2025)")

    historical = historical.sort_values("Date")

    historical_fig = go.Figure()

    historical_fig.add_trace(
        go.Scatter(
            x=historical["Date"],
            y=historical["Close"],
            mode="lines",
            name="Historical Silver Price"
        )
    )

    historical_fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white",
        hovermode="x unified",
        height=450
    )

    st.plotly_chart(
        historical_fig,
        use_container_width=True
    )

    st.caption(
        "Historical dataset covers 2000–2025. "
        "Historical prices and futures prices are separate datasets."
    )


# ==================================================
# PAGE 2: PRICE FORECAST
# ==================================================

elif page == "Price Forecast":

    st.subheader("Silver Price Forecast")
    st.caption(
        "30-business-day experimental forecast using ARIMA(5,1,2) "
        "and the validated Yahoo Finance SI=F dataset from 2012 onward. "
        "This is futures pricing, not spot silver pricing."
    )

    if forecast.empty:
        st.warning(
            "The updated forecast is not available. Run "
            "src/forecast_future_yahoo.py to generate it."
        )
    else:
        forecast = forecast.copy()
        forecast["Date"] = pd.to_datetime(forecast["Date"], errors="coerce")
        for column in ["Predicted_Close", "Lower_95", "Upper_95"]:
            if column in forecast.columns:
                forecast[column] = pd.to_numeric(forecast[column], errors="coerce")
        forecast = forecast.dropna(subset=["Date", "Predicted_Close"]).sort_values("Date")

        if forecast.empty:
            st.warning("The forecast file does not contain valid forecast rows.")
        else:
            first_date = forecast["Date"].min()
            last_date = forecast["Date"].max()
            mean_forecast = forecast["Predicted_Close"].mean()

            k1, k2, k3 = st.columns(3)
            k1.metric("Forecast Observations", f"{len(forecast):,}")
            k2.metric("Average Predicted Close", f"${mean_forecast:.3f}")
            k3.metric("Forecast Horizon", f"{first_date:%d %b} – {last_date:%d %b %Y}")

            st.info(
                "Forecast origin: 4 December 2026, latest validated historical "
                "close $45.683/oz. Forecast values are model estimates, not guarantees."
            )

            # The live dashboard file has a different Dec 4 close ($43.580).
            # Keep both datasets intact and disclose the unresolved discrepancy.
            st.warning(
                "Data reconciliation note: the separate live market file used by "
                "Market Overview records $43.580 for 4 December 2026, while the "
                "validated 2012-onward forecasting file records $45.683 for that "
                "date. These source snapshots differ; they have not been merged or "
                "silently substituted. Interpret the forecast in the context of "
                "its stated historical source."
            )

            st.subheader("Forecast Values and 95% Prediction Interval")
            display_columns = [
                column for column in
                ["Date", "Predicted_Close", "Lower_95", "Upper_95"]
                if column in forecast.columns
            ]
            # Use a static table instead of Streamlit's interactive grid.
            # This avoids the frontend grid/canvas artifacts seen in this report.
            forecast_display = forecast[display_columns].copy()
            if "Date" in forecast_display.columns:
                forecast_display["Date"] = pd.to_datetime(
                    forecast_display["Date"], errors="coerce"
                ).dt.strftime("%d %b %Y")
            for column in ["Predicted_Close", "Lower_95", "Upper_95"]:
                if column in forecast_display.columns:
                    forecast_display[column] = forecast_display[column].map(
                        lambda value: f"${value:,.3f}" if pd.notna(value) else "—"
                    )
            st.table(forecast_display)

            forecast_fig = go.Figure()
            if {"Lower_95", "Upper_95"}.issubset(forecast.columns):
                forecast_fig.add_trace(go.Scatter(
                    x=forecast["Date"], y=forecast["Upper_95"],
                    mode="lines", line=dict(width=0),
                    showlegend=False, name="Upper 95%"
                ))
                forecast_fig.add_trace(go.Scatter(
                    x=forecast["Date"], y=forecast["Lower_95"],
                    mode="lines", line=dict(width=0),
                    fill="tonexty", name="95% Prediction Interval",
                    fillcolor="rgba(100, 149, 237, 0.18)"
                ))
            forecast_fig.add_trace(go.Scatter(
                x=forecast["Date"],
                y=forecast["Predicted_Close"],
                mode="lines+markers",
                name="ARIMA Predicted Close"
            ))
            forecast_fig.update_layout(
                title="ARIMA(5,1,2) – 30 Business-Day Silver Futures Forecast",
                xaxis_title="Forecast Date",
                yaxis_title="Predicted Price (USD per troy ounce)",
                template="plotly_white",
                hovermode="x unified",
                height=480
            )
            st.plotly_chart(
                forecast_fig, use_container_width=True,
                config={"responsive": True, "displaylogo": False}
            )

            st.caption(
                "The 95% interval represents model-based forecast uncertainty. "
                "The relatively flat central forecast should be interpreted as "
                "limited directional movement in this ARIMA specification, not "
                "as evidence that the market price will remain unchanged."
            )


# ==================================================
# PAGE 3: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.subheader("Machine Learning Model Performance")
    st.caption(
        "Out-of-sample evaluation on the validated Yahoo SI=F dataset. "
        "Metrics are calculated on the same held-out test period where available."
    )

    if leaderboard.empty:
        st.warning(
            "The updated model leaderboard is not available. Run "
            "src/build_dashboard_reports.py to generate it."
        )
    else:
        leaderboard = leaderboard.copy()
        required = ["Model", "MAE", "RMSE", "R2_Score"]
        missing = [column for column in required if column not in leaderboard.columns]
        if missing:
            st.error(f"Leaderboard is missing required columns: {', '.join(missing)}")
        else:
            for column in ["MAE", "RMSE", "R2_Score"]:
                leaderboard[column] = pd.to_numeric(leaderboard[column], errors="coerce")
            leaderboard = leaderboard.dropna(subset=["Model", "MAE", "RMSE", "R2_Score"])
            leaderboard = leaderboard.sort_values("MAE").reset_index(drop=True)

            if leaderboard.empty:
                st.warning("No valid model metric rows were found in the leaderboard.")
            else:
                mae_winner = leaderboard.loc[leaderboard["MAE"].idxmin()]
                rmse_winner = leaderboard.loc[leaderboard["RMSE"].idxmin()]
                r2_winner = leaderboard.loc[leaderboard["R2_Score"].idxmax()]

                w1, w2, w3 = st.columns(3)
                w1.metric("Lowest MAE", str(mae_winner["Model"]), f"{mae_winner['MAE']:.6f}")
                w2.metric("Lowest RMSE", str(rmse_winner["Model"]), f"{rmse_winner['RMSE']:.6f}")
                w3.metric("Highest R²", str(r2_winner["Model"]), f"{r2_winner['R2_Score']:.6f}")

                st.caption(
                    "The winner is identified independently for each metric. "
                    "Lower MAE/RMSE is better; higher R² is better."
                )

                st.divider()
                st.subheader("Model Leaderboard")
                display_data = leaderboard.copy()
                display_data.insert(0, "MAE Rank", range(1, len(display_data) + 1))
                # Format metrics and use a static table to avoid the interactive grid.
                for metric_column in ["MAE", "RMSE", "R2_Score"]:
                    display_data[metric_column] = display_data[metric_column].map(
                        lambda value: f"{value:.6f}" if pd.notna(value) else "—"
                    )
                st.table(display_data)

                for metric, title, direction in [
                    ("MAE", "Mean Absolute Error (Lower is Better)", True),
                    ("RMSE", "Root Mean Squared Error (Lower is Better)", True),
                    ("R2_Score", "R² Score (Higher is Better)", False),
                ]:
                    st.subheader(title)
                    chart_data = leaderboard.sort_values(metric, ascending=direction)
                    metric_fig = go.Figure(go.Bar(
                        x=chart_data["Model"], y=chart_data[metric], name=metric
                    ))
                    metric_fig.update_layout(
                        xaxis_title="Model", yaxis_title=metric,
                        template="plotly_white", height=420
                    )
                    st.plotly_chart(
                        metric_fig, use_container_width=True,
                        config={"responsive": True, "displaylogo": False}
                    )

                st.divider()
                st.subheader("Statistical Comparison Against Naive Baseline")
                test_path = REPORT_DIR / "statistical_test_results_yahoo_2012.csv"
                if test_path.exists():
                    tests = pd.read_csv(test_path)
                    if not tests.empty:
                        st.dataframe(tests, use_container_width=True, hide_index=True)
                        st.caption(
                            "Diebold–Mariano tests use Newey–West standard errors "
                            "with lag 6 and 745 test observations. A p-value above "
                            "0.05 means the test does not detect a statistically "
                            "significant difference from the naive baseline; it "
                            "does not prove the models are equivalent."
                        )
                    else:
                        st.info("The statistical test results file is empty.")
                else:
                    st.info("Statistical test results are not available yet.")

                st.divider()
                st.subheader("Model Evaluation Summary")
                st.write(
                    f"The Naive Baseline has the lowest MAE ({mae_winner['MAE']:.6f}). "
                    f"{rmse_winner['Model']} has the lowest RMSE "
                    f"({rmse_winner['RMSE']:.6f}), while {r2_winner['Model']} "
                    f"has the highest R² ({r2_winner['R2_Score']:.6f})."
                    if str(mae_winner["Model"]) == "Naive Baseline"
                    else
                    f"{mae_winner['Model']} has the lowest MAE "
                    f"({mae_winner['MAE']:.6f}); {rmse_winner['Model']} has "
                    f"the lowest RMSE ({rmse_winner['RMSE']:.6f}); and "
                    f"{r2_winner['Model']} has the highest R² "
                    f"({r2_winner['R2_Score']:.6f})."
                )
                st.write(
                    "The statistical tests found no significant difference from "
                    "the naive baseline for ARIMA, SARIMA, LSTM Returns, XGBoost "
                    "Returns, or the Equal-weight Ensemble. The baseline performed "
                    "significantly better than XGBoost Absolute and Prophet in this "
                    "evaluation. These conclusions apply to this test sample only."
                )


# ==================================================
# PAGE 4: TRADING PORTFOLIO
# ==================================================

elif page == "Trading Portfolio":

    st.subheader("Virtual Silver Trading Portfolio")

    st.caption(
        "Trader account: Trader1 | "
        "FIFO-based realized and unrealized profit/loss analysis"
    )

    if live_data.empty:

        st.error(
            "Live silver market data is unavailable. "
            "Portfolio valuation cannot be calculated."
        )

    else:

        latest_market_row = (
            live_data.sort_values("Date").iloc[-1]
        )

        market_price = float(latest_market_row["Close"])

        portfolio = get_portfolio(
            USERNAME,
            market_price
        )

        performance = calculate_trade_performance(
            USERNAME,
            market_price
        )

        if portfolio is None:

            st.error("Trader account not found.")

        elif performance is None:

            st.error("Unable to calculate trading performance.")

        elif "error" in performance:

            st.error(performance["error"])

        else:

            # PORTFOLIO SUMMARY

            st.subheader("Portfolio Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Available Cash",
                f"${portfolio['cash_balance']:,.2f}"
            )

            col2.metric(
                "Silver Holdings",
                f"{portfolio['silver_quantity']:.4f} oz"
            )

            col3.metric(
                "Silver Market Value",
                f"${portfolio['silver_value']:,.2f}"
            )

            col4.metric(
                "Total Portfolio Value",
                f"${portfolio['total_value']:,.2f}"
            )

            st.caption(
                f"Latest silver futures price: "
                f"${market_price:.3f} per troy ounce"
            )

            st.divider()

            # FIFO PROFIT AND LOSS

            st.subheader("Trading Profit & Loss Analysis")

            realized_pnl = performance["realized_pnl"]
            unrealized_pnl = performance["unrealized_pnl"]
            total_pnl = performance["total_pnl"]

            portfolio_return = (
                total_pnl / STARTING_BALANCE
            ) * 100

            pnl_col1, pnl_col2, pnl_col3, pnl_col4 = (
                st.columns(4)
            )

            pnl_col1.metric(
                "Realized P/L",
                f"${realized_pnl:+.6f}"
            )

            pnl_col2.metric(
                "Unrealized P/L",
                f"${unrealized_pnl:+.6f}"
            )

            pnl_col3.metric(
                "Total P/L",
                f"${total_pnl:+.6f}"
            )

            pnl_col4.metric(
                "Portfolio Return",
                f"{portfolio_return:+.6f}%"
            )

            st.caption(
                "Realized P/L: profit or loss from completed sales. "
                "Unrealized P/L: estimated profit or loss on silver "
                "still held. Both are calculated using FIFO "
                "(First In, First Out)."
            )

            fifo_quantity = performance["remaining_quantity"]

            if abs(
                fifo_quantity - portfolio["silver_quantity"]
            ) > 1e-6:

                st.warning(
                    "FIFO remaining quantity does not match the "
                    "current portfolio holdings. Please check the "
                    "transaction history."
                )

            st.divider()

            # PORTFOLIO ALLOCATION

            st.subheader("Portfolio Allocation")

            allocation_col1, allocation_col2 = st.columns(2)

            allocation_col1.metric(
                "Cash Allocation",
                f"{(portfolio['cash_balance'] / portfolio['total_value'] * 100):.2f}%"
                if portfolio["total_value"] > 0 else "0.00%"
            )

            allocation_col2.metric(
                "Silver Allocation",
                f"{(portfolio['silver_value'] / portfolio['total_value'] * 100):.2f}%"
                if portfolio["total_value"] > 0 else "0.00%"
            )

            if portfolio["total_value"] > 0:

                allocation_fig = go.Figure(
                    data=[
                        go.Pie(
                            labels=["Cash", "Silver"],
                            values=[
                                portfolio["cash_balance"],
                                portfolio["silver_value"]
                            ],
                            hole=0.45
                        )
                    ]
                )

                allocation_fig.update_layout(
                    title="Cash vs Silver Portfolio Allocation",
                    template="plotly_white",
                    height=400
                )

                st.plotly_chart(
                    allocation_fig,
                    use_container_width=True
                )

            st.divider()

            # TRANSACTION HISTORY

            st.subheader("Transaction History")

            trader = get_trader(USERNAME)

            if trader is not None:

                transactions = get_transactions(
                    trader["id"]
                )

                if transactions:

                    transaction_df = pd.DataFrame(
                        [dict(row) for row in transactions]
                    )

                    transaction_df = transaction_df.sort_values(
                        "id",
                        ascending=False
                    )

                    transaction_df["quantity"] = (
                        transaction_df["quantity"].map(
                            lambda value: f"{value:.6f}"
                        )
                    )

                    transaction_df["price"] = (
                        transaction_df["price"].map(
                            lambda value: f"${value:.5f}"
                        )
                    )

                    transaction_df["total_amount"] = (
                        transaction_df["total_amount"].map(
                            lambda value: f"${value:.6f}"
                        )
                    )

                    st.dataframe(
                        transaction_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    buy_count = sum(
                        1 for transaction in transactions
                        if transaction["transaction_type"] == "BUY"
                    )

                    sell_count = sum(
                        1 for transaction in transactions
                        if transaction["transaction_type"] == "SELL"
                    )

                    total_transactions = len(transactions)

                    stat_col1, stat_col2, stat_col3 = (
                        st.columns(3)
                    )

                    stat_col1.metric(
                        "Total Transactions",
                        total_transactions
                    )

                    stat_col2.metric(
                        "Buy Transactions",
                        buy_count
                    )

                    stat_col3.metric(
                        "Sell Transactions",
                        sell_count
                    )

                    transaction_chart = pd.DataFrame({
                        "Transaction Type": ["BUY", "SELL"],
                        "Count": [buy_count, sell_count]
                    })

                    transaction_fig = go.Figure()

                    transaction_fig.add_trace(
                        go.Bar(
                            x=transaction_chart["Transaction Type"],
                            y=transaction_chart["Count"],
                            name="Transactions"
                        )
                    )

                    transaction_fig.update_layout(
                        title="Buy vs Sell Transaction Count",
                        xaxis_title="Transaction Type",
                        yaxis_title="Number of Transactions",
                        template="plotly_white",
                        height=350
                    )

                    st.plotly_chart(
                        transaction_fig,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No trading transactions are available yet."
                    )

            st.divider()

            st.caption(
                "Portfolio values use the latest available Yahoo "
                "Finance SI=F silver futures price. This is a virtual "
                "trading simulation, not a real brokerage account."
            )


# ==================================================
# PAGE 5: TRADING PERFORMANCE REPORT
# ==================================================

elif page == "Trading Performance Report":

    st.subheader("Trading Performance Report")

    st.caption(
        "Detailed trading analytics for Trader1 using "
        "historical transactions and FIFO accounting."
    )

    trader = get_trader(USERNAME)

    if trader is None:

        st.error("Trader account not found.")

    else:

        transactions = get_transactions(trader["id"])

        if not transactions:

            st.info("No transactions available for analysis.")

        else:

            # PREPARE TRANSACTION DATA

            transaction_df = pd.DataFrame(
                [dict(row) for row in transactions]
            )

            transaction_df = transaction_df.sort_values(
                "id"
            ).reset_index(drop=True)

            buys = transaction_df[
                transaction_df["transaction_type"] == "BUY"
            ]

            sells = transaction_df[
                transaction_df["transaction_type"] == "SELL"
            ]

            total_buy_quantity = buys["quantity"].sum()
            total_sell_quantity = sells["quantity"].sum()

            total_buy_value = buys["total_amount"].sum()
            total_sell_value = sells["total_amount"].sum()

            average_buy_price = (
                total_buy_value / total_buy_quantity
                if total_buy_quantity > 0 else 0
            )

            average_sell_price = (
                total_sell_value / total_sell_quantity
                if total_sell_quantity > 0 else 0
            )

            # FIFO TRADE-BY-TRADE ANALYSIS

            lots = []
            completed_trades = []
            fifo_error = False

            for _, transaction in transaction_df.iterrows():

                transaction_type = transaction["transaction_type"]
                quantity = float(transaction["quantity"])
                price = float(transaction["price"])

                if transaction_type == "BUY":

                    lots.append({
                        "quantity": quantity,
                        "price": price,
                        "buy_id": int(transaction["id"])
                    })

                elif transaction_type == "SELL":

                    remaining_to_sell = quantity
                    sale_cost = 0.0
                    matched_quantity = 0.0

                    while remaining_to_sell > 1e-10 and lots:

                        lot = lots[0]

                        matched = min(
                            remaining_to_sell,
                            lot["quantity"]
                        )

                        sale_cost += matched * lot["price"]
                        matched_quantity += matched

                        lot["quantity"] -= matched
                        remaining_to_sell -= matched

                        if lot["quantity"] <= 1e-10:
                            lots.pop(0)

                    if remaining_to_sell > 1e-8:

                        fifo_error = True
                        break

                    realized_profit = (
                        price * matched_quantity - sale_cost
                    )

                    completed_trades.append({
                        "Sell Transaction ID": int(transaction["id"]),
                        "Sale Date": transaction["transaction_time"],
                        "Quantity Sold (oz)": matched_quantity,
                        "Selling Price ($/oz)": price,
                        "Cost Basis ($)": sale_cost,
                        "Realized P/L ($)": realized_profit
                    })

            # TRANSACTION VOLUME SUMMARY

            st.subheader("Transaction Volume Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Buy Quantity",
                f"{total_buy_quantity:.6f} oz"
            )

            col2.metric(
                "Total Sell Quantity",
                f"{total_sell_quantity:.6f} oz"
            )

            col3.metric(
                "Buy Transactions",
                len(buys)
            )

            col4.metric(
                "Sell Transactions",
                len(sells)
            )

            st.divider()

            # AVERAGE TRADE PRICES

            st.subheader("Average Trading Prices")

            price_col1, price_col2 = st.columns(2)

            price_col1.metric(
                "Average Buying Price",
                f"${average_buy_price:.5f}/oz"
            )

            price_col2.metric(
                "Average Selling Price",
                f"${average_sell_price:.5f}/oz"
            )

            st.caption(
                "Average prices are quantity-weighted, "
                "so larger transactions contribute proportionally more."
            )

            st.divider()

            # FIFO COMPLETED TRADE PERFORMANCE

            st.subheader("Completed Trade Performance")

            if fifo_error:

                st.error(
                    "FIFO analysis could not reconcile all sales "
                    "with the available purchase history."
                )

            elif completed_trades:

                completed_df = pd.DataFrame(completed_trades)

                best_trade = completed_df.loc[
                    completed_df["Realized P/L ($)"].idxmax()
                ]

                worst_trade = completed_df.loc[
                    completed_df["Realized P/L ($)"].idxmin()
                ]

                total_realized = completed_df[
                    "Realized P/L ($)"
                ].sum()

                best_profit = float(best_trade["Realized P/L ($)"])
                best_sale_id = int(best_trade["Sell Transaction ID"])
                worst_profit = float(worst_trade["Realized P/L ($)"])
                worst_sale_id = int(worst_trade["Sell Transaction ID"])

                best_col, worst_col, total_col = st.columns(3)

                best_col.metric(
                    "Best Completed Sale",
                    f"${best_profit:+.6f}",
                    f"Sale #{best_sale_id}"
                )

                worst_col.metric(
                    "Worst Completed Sale",
                    f"${worst_profit:+.6f}",
                    f"Sale #{worst_sale_id}"
                )

                total_col.metric(
                    "Total Realized P/L",
                    f"${total_realized:+.6f}"
                )

                st.subheader("Sale-by-Sale FIFO Analysis")

                display_completed = completed_df.copy()

                for column in [
                    "Quantity Sold (oz)",
                    "Selling Price ($/oz)",
                    "Cost Basis ($)",
                    "Realized P/L ($)"
                ]:

                    display_completed[column] = (
                        display_completed[column].map(
                            lambda value: f"{value:.6f}"
                        )
                    )

                # Use a static table for this small FIFO report.
                # This avoids Streamlit's interactive dataframe grid renderer.
                st.table(display_completed)

                # REALIZED P/L CHART

                st.subheader("Profit/Loss by Completed Sale")

                pnl_fig = go.Figure()

                pnl_fig.add_trace(
                    go.Bar(
                        x=[
                            f"Sale #{trade['Sell Transaction ID']}"
                            for trade in completed_trades
                        ],
                        y=[
                            trade["Realized P/L ($)"]
                            for trade in completed_trades
                        ],
                        name="Realized P/L"
                    )
                )

                pnl_fig.add_hline(
                    y=0,
                    line_dash="dash"
                )

                pnl_fig.update_layout(
                    title="FIFO Realized Profit/Loss per Sale",
                    xaxis_title="Sell Transaction",
                    yaxis_title="Profit/Loss (USD)",
                    template="plotly_white",
                    height=400
                )

                st.plotly_chart(
                    pnl_fig,
                    use_container_width=True
                )

                # EXPORT COMPLETED TRADES

                csv_data = completed_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Trading Performance CSV",
                    data=csv_data,
                    file_name="zetheta_trading_performance.csv",
                    mime="text/csv"
                )

            else:

                st.info(
                    "No completed sell transactions are available yet."
                )

            st.divider()

            # CURRENT HOLDINGS

            remaining_quantity = sum(
                lot["quantity"] for lot in lots
            )

            st.subheader("Remaining Silver Holdings")

            st.metric(
                "FIFO Remaining Quantity",
                f"{remaining_quantity:.6f} oz"
            )

            st.caption(
                "This report uses FIFO (First In, First Out) "
                "to match each sale against the oldest available "
                "silver purchases. It is a virtual trading analysis."
            )



# ==================================================
# PAGE 6: RISK ANALYSIS
# ==================================================

elif page == "Risk Analysis":

    st.subheader("Silver Futures Market Risk Analysis")
    st.caption(
        "Historical risk measurements are calculated from the validated Yahoo "
        "Finance SI=F silver futures dataset (2012 onward), matching the futures "
        "instrument used for current virtual portfolio valuation. These are "
        "research estimates, not guarantees of future losses."
    )

    if risk_history.empty:
        st.error(
            "The validated SI=F risk dataset is missing. Expected file: "
            "data/silver_yahoo_si_futures_2012_onward.csv. "
            "Risk metrics have not been calculated from the unrelated historical file."
        )
    else:
        # ----------------------------------------------
        # SELECT HISTORICAL LOOKBACK PERIOD
        # ----------------------------------------------

        lookback_options = {
            "30 observations": 30,
            "90 observations": 90,
            "252 observations (approximately 1 year)": 252,
            "Full validated SI=F dataset": None
        }

        selected_period = st.selectbox(
            "Historical analysis period",
            list(lookback_options.keys()),
            index=2
        )

        lookback = lookback_options[selected_period]

        risk_data = risk_history[["Date", "Close"]].copy()
        risk_data["Date"] = pd.to_datetime(risk_data["Date"], errors="coerce")
        risk_data["Close"] = pd.to_numeric(risk_data["Close"], errors="coerce")
        risk_data = (
            risk_data.dropna(subset=["Date", "Close"])
            .sort_values("Date")
            .drop_duplicates(subset=["Date"])
        )
        risk_data = risk_data[risk_data["Close"] > 0].reset_index(drop=True)

        if lookback is not None:
            # N daily returns require N+1 closing-price observations.
            risk_data = risk_data.tail(lookback + 1)

        risk_data["Daily Return"] = risk_data["Close"].pct_change()
        returns = risk_data["Daily Return"].dropna()

        if len(returns) < 2:
            st.warning("There is not enough valid SI=F history to calculate risk metrics.")
        else:
            # ------------------------------------------
            # CORE RISK METRICS
            # ------------------------------------------

            daily_volatility = returns.std(ddof=1)
            annualized_volatility = daily_volatility * (252 ** 0.5)
            average_daily_return = returns.mean()

            var_95_return = returns.quantile(0.05)
            cvar_95_return = returns[returns <= var_95_return].mean()
            var_99_return = returns.quantile(0.01)
            cvar_99_return = returns[returns <= var_99_return].mean()

            risk_data["Running Peak"] = risk_data["Close"].cummax()
            risk_data["Drawdown"] = (
                risk_data["Close"] / risk_data["Running Peak"]
            ) - 1
            maximum_drawdown = risk_data["Drawdown"].min()

            risk_col1, risk_col2, risk_col3, risk_col4 = st.columns(4)
            risk_col1.metric("Annualized Volatility", f"{annualized_volatility * 100:.2f}%")
            risk_col2.metric("Maximum Drawdown", f"{maximum_drawdown * 100:.2f}%")
            risk_col3.metric("95% Daily VaR", f"{abs(var_95_return) * 100:.2f}%")
            risk_col4.metric("95% Daily CVaR", f"{abs(cvar_95_return) * 100:.2f}%")

            st.caption(
                f"Calculated from {len(returns):,} daily SI=F return observations "
                f"({risk_data['Date'].min():%d %b %Y} to {risk_data['Date'].max():%d %b %Y})."
            )
            st.divider()

            # ------------------------------------------
            # VALUE AT RISK AND EXPECTED SHORTFALL
            # ------------------------------------------

            st.subheader("Value at Risk (VaR) and Conditional VaR")
            var_col1, var_col2, var_col3, var_col4 = st.columns(4)
            var_col1.metric("95% VaR", f"{abs(var_95_return) * 100:.3f}%")
            var_col2.metric("95% CVaR", f"{abs(cvar_95_return) * 100:.3f}%")
            var_col3.metric("99% VaR", f"{abs(var_99_return) * 100:.3f}%")
            var_col4.metric("99% CVaR", f"{abs(cvar_99_return) * 100:.3f}%")
            st.write(
                "VaR estimates a historical one-day loss threshold at a selected "
                "confidence level. CVaR estimates the average loss among returns "
                "at or below that threshold. These are historical estimates, not forecasts."
            )

            # ------------------------------------------
            # PRICE DRAWDOWN CHART
            # ------------------------------------------

            st.divider()
            st.subheader("Historical SI=F Drawdown Analysis")
            drawdown_fig = go.Figure()
            drawdown_fig.add_trace(go.Scatter(
                x=risk_data["Date"], y=risk_data["Drawdown"] * 100,
                mode="lines", fill="tozeroy", name="Drawdown"
            ))
            drawdown_fig.update_layout(
                title="Silver Futures Drawdown from Previous Peak",
                xaxis_title="Date", yaxis_title="Drawdown (%)",
                template="plotly_white", hovermode="x unified", height=400
            )
            st.plotly_chart(drawdown_fig, use_container_width=True)

            # ------------------------------------------
            # ROLLING VOLATILITY
            # ------------------------------------------

            st.subheader("Rolling 30-Observation Volatility")
            volatility_data = risk_data[["Date", "Daily Return"]].copy()
            volatility_data["Rolling Volatility"] = (
                volatility_data["Daily Return"].rolling(30).std()
                * (252 ** 0.5) * 100
            )
            volatility_fig = go.Figure()
            volatility_fig.add_trace(go.Scatter(
                x=volatility_data["Date"],
                y=volatility_data["Rolling Volatility"],
                mode="lines", name="Annualized Rolling Volatility"
            ))
            volatility_fig.update_layout(
                title="Rolling Annualized SI=F Volatility",
                xaxis_title="Date", yaxis_title="Volatility (%)",
                template="plotly_white", hovermode="x unified", height=400
            )
            st.plotly_chart(volatility_fig, use_container_width=True)

            # ------------------------------------------
            # DAILY RETURN DISTRIBUTION
            # ------------------------------------------

            st.subheader("Daily Return Distribution")
            distribution_fig = go.Figure()
            distribution_fig.add_trace(go.Histogram(
                x=returns * 100, nbinsx=40, name="Daily Returns"
            ))
            distribution_fig.add_vline(
                x=var_95_return * 100, line_dash="dash",
                annotation_text="95% VaR threshold"
            )
            distribution_fig.update_layout(
                title="Distribution of SI=F Daily Returns",
                xaxis_title="Daily Return (%)", yaxis_title="Frequency",
                template="plotly_white", height=400
            )
            st.plotly_chart(distribution_fig, use_container_width=True)

            st.divider()

            # ------------------------------------------
            # CURRENT VIRTUAL PORTFOLIO EXPOSURE
            # ------------------------------------------

            st.subheader("Current Virtual Portfolio Risk Exposure")
            if live_data.empty:
                st.warning("Live market data is unavailable. Portfolio exposure cannot be estimated.")
            else:
                latest_market_row = live_data.sort_values("Date").iloc[-1]
                market_price = float(latest_market_row["Close"])
                portfolio = get_portfolio(USERNAME, market_price)

                if portfolio is None:
                    st.warning("Trader account was not found.")
                else:
                    silver_exposure = float(portfolio["silver_value"])
                    portfolio_value = float(portfolio["total_value"])
                    exposure_pct = (
                        silver_exposure / portfolio_value * 100
                        if portfolio_value > 0 else 0
                    )
                    estimated_var_95 = silver_exposure * abs(var_95_return)
                    estimated_cvar_95 = silver_exposure * abs(cvar_95_return)

                    exposure_col1, exposure_col2, exposure_col3 = st.columns(3)
                    exposure_col1.metric("Silver Exposure", f"${silver_exposure:,.2f}")
                    exposure_col2.metric("Portfolio Silver Allocation", f"{exposure_pct:.3f}%")
                    exposure_col3.metric("Estimated 1-Day 95% VaR", f"${estimated_var_95:,.4f}")
                    st.metric("Estimated 1-Day 95% CVaR", f"${estimated_cvar_95:,.4f}")
                    st.caption(
                        "Portfolio VaR/CVaR are simple historical estimates calculated "
                        "by multiplying current SI=F silver exposure by the SI=F "
                        "historical return loss threshold. They exclude cash risk, fees, "
                        "slippage, leverage and changing market conditions."
                    )

                    # SIMPLE PRICE SHOCK SCENARIOS
                    st.subheader("Hypothetical Silver Futures Price Shock Scenarios")
                    stress_rows = []
                    for shock in [-0.01, -0.03, -0.05, -0.10, 0.01, 0.03, 0.05]:
                        estimated_change = silver_exposure * shock
                        stress_rows.append({
                            "Price Scenario": f"{shock * 100:+.0f}%",
                            "Estimated Change in Silver Value ($)": estimated_change,
                            "Estimated Portfolio Value ($)": portfolio_value + estimated_change
                        })
                    stress_df = pd.DataFrame(stress_rows)
                    st.dataframe(
                        stress_df.style.format({
                            "Estimated Change in Silver Value ($)": "${:,.4f}",
                            "Estimated Portfolio Value ($)": "${:,.2f}"
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

            # ------------------------------------------
            # RISK INTERPRETATION AND DATA NOTES
            # ------------------------------------------

            st.divider()
            st.subheader("Risk Interpretation")
            if annualized_volatility >= 0.30:
                st.warning("Historical annualized volatility is relatively high (30% or more).")
            elif annualized_volatility >= 0.15:
                st.info("Historical annualized volatility is moderate (15% to 30%).")
            else:
                st.success("Historical annualized volatility is below 15% for this selected sample.")

            st.write(
                f"The average daily SI=F return in this sample was {average_daily_return * 100:.4f}%. "
                f"The worst peak-to-trough drawdown observed was {maximum_drawdown * 100:.2f}%."
            )
            st.caption(
                "Methodology: daily percentage changes in the validated Yahoo Finance "
                "SI=F silver futures Close series; annualized volatility = daily sample "
                "standard deviation × √252; historical VaR = 5th/1st return percentile; "
                "CVaR = average return at or below the corresponding percentile. "
                "Current portfolio valuation uses the latest available SI=F live close. "
                "Both risk history and portfolio valuation therefore refer to silver futures, "
                "not spot silver."
            )


# ==================================================
# PAGE 7: PORTFOLIO ANALYTICS
# ==================================================

elif page == "Portfolio Analytics":

    st.subheader("Virtual Trading Portfolio Analytics")
    st.caption(
        "Transaction-based analysis of Trader1's virtual silver trading activity. "
        "Historical performance is not a prediction of future results."
    )

    trader = get_trader(USERNAME)

    if trader is None:
        st.error("Trader account was not found.")
    else:
        transactions = get_transactions(trader["id"])

        if not transactions:
            st.info("No trading transactions are available for analysis yet.")
        else:
            tx = pd.DataFrame([dict(row) for row in transactions])
            tx["transaction_time"] = pd.to_datetime(
                tx["transaction_time"], errors="coerce"
            )
            for column in ["quantity", "price", "total_amount"]:
                tx[column] = pd.to_numeric(tx[column], errors="coerce")
            tx = tx.dropna(
                subset=["transaction_time", "quantity", "price", "total_amount"]
            ).sort_values(["transaction_time", "id"]).reset_index(drop=True)

            buys = tx[tx["transaction_type"] == "BUY"].copy()
            sells = tx[tx["transaction_type"] == "SELL"].copy()
            buy_quantity = float(buys["quantity"].sum())
            sell_quantity = float(sells["quantity"].sum())
            buy_value = float(buys["total_amount"].sum())
            sell_value = float(sells["total_amount"].sum())
            average_buy = buy_value / buy_quantity if buy_quantity else 0.0
            average_sell = sell_value / sell_quantity if sell_quantity else 0.0

            # Reconstruct transaction-by-transaction cash, holdings and FIFO P/L.
            cash_balance = float(STARTING_BALANCE)
            silver_quantity = 0.0
            fifo_lots = []
            realized_total = 0.0
            timeline = []
            fifo_rows = []
            fifo_error = False

            for _, trade in tx.iterrows():
                quantity = float(trade["quantity"])
                price = float(trade["price"])
                amount = float(trade["total_amount"])
                trade_type = str(trade["transaction_type"]).upper()
                sale_realized = 0.0

                if trade_type == "BUY":
                    cash_balance -= amount
                    silver_quantity += quantity
                    fifo_lots.append([quantity, price])
                elif trade_type == "SELL":
                    cash_balance += amount
                    silver_quantity -= quantity
                    remaining = quantity
                    cost_basis = 0.0
                    matched = 0.0
                    while remaining > 1e-10 and fifo_lots:
                        lot_qty, lot_price = fifo_lots[0]
                        used = min(remaining, lot_qty)
                        cost_basis += used * lot_price
                        matched += used
                        remaining -= used
                        fifo_lots[0][0] -= used
                        if fifo_lots[0][0] <= 1e-10:
                            fifo_lots.pop(0)
                    if remaining > 1e-8:
                        fifo_error = True
                        break
                    sale_realized = amount - cost_basis
                    realized_total += sale_realized
                    fifo_rows.append({
                        "Transaction ID": int(trade["id"]),
                        "Date": trade["transaction_time"],
                        "Quantity Sold (oz)": matched,
                        "Selling Price ($/oz)": price,
                        "Cost Basis ($)": cost_basis,
                        "Realized P/L ($)": sale_realized,
                        "Cumulative Realized P/L ($)": realized_total
                    })

                timeline.append({
                    "Transaction ID": int(trade["id"]),
                    "Date": trade["transaction_time"],
                    "Type": trade_type,
                    "Quantity (oz)": quantity,
                    "Trade Value ($)": amount,
                    "Cash After Trade ($)": cash_balance,
                    "Silver Holdings After Trade (oz)": silver_quantity,
                    "Realized P/L on Sale ($)": sale_realized
                })

            if fifo_error:
                st.error(
                    "The transaction history could not be reconciled using FIFO. "
                    "Review the transaction records before relying on these analytics."
                )
            else:
                st.subheader("Trading Activity Summary")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Transactions", f"{len(tx):,}")
                m2.metric("Buy Volume", f"{buy_quantity:.6f} oz")
                m3.metric("Sell Volume", f"{sell_quantity:.6f} oz")
                m4.metric("Remaining Silver", f"{silver_quantity:.6f} oz")

                st.divider()
                st.subheader("Trading Value and Average Prices")
                v1, v2, v3, v4 = st.columns(4)
                v1.metric("Total Buy Value", f"${buy_value:,.4f}")
                v2.metric("Total Sell Value", f"${sell_value:,.4f}")
                v3.metric("Weighted Average Buy", f"${average_buy:.5f}/oz")
                v4.metric("Weighted Average Sell", f"${average_sell:.5f}/oz")

                if not live_data.empty:
                    latest_price = float(
                        live_data.sort_values("Date").iloc[-1]["Close"]
                    )
                    current_portfolio = get_portfolio(USERNAME, latest_price)
                    if current_portfolio is not None:
                        current_realized = realized_total
                        current_unrealized = sum(
                            (latest_price - lot_price) * lot_qty
                            for lot_qty, lot_price in fifo_lots
                        )
                        current_total_pnl = current_realized + current_unrealized
                        st.divider()
                        st.subheader("Current Portfolio Performance")
                        p1, p2, p3, p4 = st.columns(4)
                        p1.metric("Current Portfolio Value", f"${current_portfolio['total_value']:,.2f}")
                        p2.metric("Realized P/L", f"${current_realized:+.6f}")
                        p3.metric("Unrealized P/L", f"${current_unrealized:+.6f}")
                        p4.metric("Total P/L", f"${current_total_pnl:+.6f}")
                        st.caption(
                            f"Current valuation uses the latest available SI=F futures close: "
                            f"${latest_price:.3f}/oz."
                        )

                st.divider()
                st.subheader("Transaction Activity Over Time")
                timeline_df = pd.DataFrame(timeline)
                activity_fig = go.Figure()
                activity_fig.add_trace(go.Bar(
                    x=timeline_df["Date"],
                    y=timeline_df["Trade Value ($)"],
                    name="Transaction Value",
                    marker_color=[
                        "#2563eb" if kind == "BUY" else "#16a34a"
                        for kind in timeline_df["Type"]
                    ],
                    customdata=timeline_df[["Type", "Transaction ID"]],
                    hovertemplate=(
                        "Date: %{x}<br>Value: $%{y:.6f}<br>"
                        "Type: %{customdata[0]}<br>ID: %{customdata[1]}<extra></extra>"
                    )
                ))
                activity_fig.update_layout(
                    title="Buy and Sell Transaction Values",
                    xaxis_title="Transaction Date",
                    yaxis_title="Transaction Value (USD)",
                    template="plotly_white",
                    height=400
                )
                st.plotly_chart(activity_fig, use_container_width=True)

                holdings_fig = go.Figure()
                holdings_fig.add_trace(go.Scatter(
                    x=timeline_df["Date"],
                    y=timeline_df["Silver Holdings After Trade (oz)"],
                    mode="lines+markers",
                    name="Silver Holdings"
                ))
                holdings_fig.update_layout(
                    title="Silver Holdings After Each Transaction",
                    xaxis_title="Transaction Date",
                    yaxis_title="Silver Holdings (oz)",
                    template="plotly_white",
                    height=380
                )
                st.plotly_chart(holdings_fig, use_container_width=True)

                st.divider()
                st.subheader("Cumulative Realized Profit/Loss")
                if fifo_rows:
                    fifo_df = pd.DataFrame(fifo_rows)
                    realized_fig = go.Figure()
                    realized_fig.add_trace(go.Scatter(
                        x=fifo_df["Date"],
                        y=fifo_df["Cumulative Realized P/L ($)"],
                        mode="lines+markers",
                        name="Cumulative Realized P/L"
                    ))
                    realized_fig.add_hline(y=0, line_dash="dash")
                    realized_fig.update_layout(
                        title="Cumulative FIFO Realized P/L After Each Sale",
                        xaxis_title="Sale Date",
                        yaxis_title="Cumulative Realized P/L (USD)",
                        template="plotly_white",
                        height=380
                    )
                    st.plotly_chart(realized_fig, use_container_width=True)

                    st.subheader("Sale-by-Sale FIFO Performance")
                    st.dataframe(
                        fifo_df.style.format({
                            "Quantity Sold (oz)": "{:.6f}",
                            "Selling Price ($/oz)": "${:.5f}",
                            "Cost Basis ($)": "${:.6f}",
                            "Realized P/L ($)": "${:+.6f}",
                            "Cumulative Realized P/L ($)": "${:+.6f}"
                        }),
                        use_container_width=True,
                        hide_index=True
                    )
                    csv_bytes = fifo_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Portfolio Analytics CSV",
                        data=csv_bytes,
                        file_name="zetheta_portfolio_analytics.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("There are no completed sell transactions to chart yet.")

                st.divider()
                st.subheader("Transaction Ledger")
                st.dataframe(
                    timeline_df,
                    use_container_width=True,
                    hide_index=True
                )
                st.caption(
                    "Cash and holdings history is reconstructed from the starting virtual balance "
                    "and recorded transactions. The charts show transaction-level history, "
                    "not daily marked-to-market portfolio returns."
                )

# ==================================================
# PAGE 8: MARKET INTELLIGENCE
# ==================================================

elif page == "Market Intelligence":

    st.subheader("Silver Market Intelligence & Technical Insights")
    st.caption(
        "Technical indicators calculated from the available Yahoo Finance "
        "SI=F silver futures observations. Signals describe historical price "
        "behaviour and are not trading recommendations."
    )

    if live_data.empty or "Close" not in live_data.columns:
        st.error("Live silver futures price data is unavailable.")
    else:
        market_df = live_data.copy()
        market_df["Date"] = pd.to_datetime(market_df["Date"], errors="coerce")
        market_df["Close"] = pd.to_numeric(market_df["Close"], errors="coerce")
        market_df = (
            market_df.dropna(subset=["Date", "Close"])
            .sort_values("Date")
            .drop_duplicates(subset=["Date"])
            .reset_index(drop=True)
        )

        if len(market_df) < 26:
            st.warning(
                f"Only {len(market_df)} valid observations are available. "
                "At least 26 are needed for the EMA 12/26 MACD calculation. "
                "Refresh market data or load a longer SI=F history."
            )
        else:
            close = market_df["Close"]
            market_df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
            market_df["EMA_26"] = close.ewm(span=26, adjust=False).mean()
            market_df["MACD"] = market_df["EMA_12"] - market_df["EMA_26"]
            market_df["MACD_Signal"] = market_df["MACD"].ewm(span=9, adjust=False).mean()
            market_df["MACD_Histogram"] = market_df["MACD"] - market_df["MACD_Signal"]

            delta = close.diff()
            gains = delta.clip(lower=0)
            losses = -delta.clip(upper=0)
            avg_gain = gains.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
            avg_loss = losses.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
            relative_strength = avg_gain / avg_loss.replace(0, float("nan"))
            market_df["RSI_14"] = 100 - (100 / (1 + relative_strength))
            market_df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI_14"] = 100
            market_df.loc[(avg_gain == 0) & (avg_loss == 0), "RSI_14"] = 50

            market_df["SMA_7"] = close.rolling(7).mean()
            market_df["SMA_14"] = close.rolling(14).mean()
            market_df["Daily_Return_Pct"] = close.pct_change() * 100

            latest = market_df.iloc[-1]
            previous = market_df.iloc[-2]
            latest_price = float(latest["Close"])
            latest_rsi = float(latest["RSI_14"])
            latest_macd = float(latest["MACD"])
            latest_signal = float(latest["MACD_Signal"])
            latest_hist = float(latest["MACD_Histogram"])

            if latest_rsi >= 70:
                rsi_signal = "Potentially overbought"
                rsi_detail = "RSI is at or above 70. This can indicate strong recent upward momentum, but it is not a guaranteed reversal signal."
            elif latest_rsi <= 30:
                rsi_signal = "Potentially oversold"
                rsi_detail = "RSI is at or below 30. This can indicate strong recent downward momentum, but it is not a guaranteed reversal signal."
            else:
                rsi_signal = "Neutral range"
                rsi_detail = "RSI is between 30 and 70, with no conventional overbought or oversold reading."

            if latest_macd > latest_signal:
                macd_signal = "Bullish momentum"
                macd_detail = "MACD is above its signal line. Recent momentum is positive by this indicator."
            elif latest_macd < latest_signal:
                macd_signal = "Bearish momentum"
                macd_detail = "MACD is below its signal line. Recent momentum is negative by this indicator."
            else:
                macd_signal = "Neutral momentum"
                macd_detail = "MACD and its signal line are equal in the latest observation."

            if latest["EMA_12"] > latest["EMA_26"]:
                trend_signal = "Short-term bullish trend"
                trend_detail = "EMA 12 is above EMA 26. The shorter-term exponential average is higher than the longer-term average."
            elif latest["EMA_12"] < latest["EMA_26"]:
                trend_signal = "Short-term bearish trend"
                trend_detail = "EMA 12 is below EMA 26. The shorter-term exponential average is lower than the longer-term average."
            else:
                trend_signal = "Neutral trend"
                trend_detail = "EMA 12 and EMA 26 are equal in the latest observation."

            st.subheader("Latest Technical Indicators")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Latest Futures Close", f"${latest_price:.3f}/oz")
            m2.metric("RSI (14)", f"{latest_rsi:.2f}")
            m3.metric("MACD", f"{latest_macd:.5f}")
            m4.metric("MACD Signal", f"{latest_signal:.5f}")
            st.caption(f"Latest observation: {latest['Date'].strftime('%d %b %Y')} | Calculated from {len(market_df)} available SI=F observations.")

            st.divider()
            st.subheader("Technical Signal Interpretation")
            a, b, c = st.columns(3)
            a.metric("RSI Condition", rsi_signal)
            b.metric("MACD Condition", macd_signal)
            c.metric("Moving Average Trend", trend_signal)
            with st.expander("How to interpret these signals", expanded=True):
                st.write(f"**RSI:** {rsi_detail}")
                st.write(f"**MACD:** {macd_detail}")
                st.write(f"**EMA crossover:** {trend_detail}")

            # Moving-average crossover status
            prior_spread = float(previous["EMA_12"] - previous["EMA_26"])
            current_spread = float(latest["EMA_12"] - latest["EMA_26"])
            if prior_spread <= 0 and current_spread > 0:
                st.success("A bullish EMA crossover occurred in the latest observation.")
            elif prior_spread >= 0 and current_spread < 0:
                st.warning("A bearish EMA crossover occurred in the latest observation.")
            else:
                st.info("No new EMA 12/26 crossover occurred in the latest observation.")

            st.divider()
            st.subheader("Silver Price with Exponential Moving Averages")
            price_fig = go.Figure()
            price_fig.add_trace(go.Scatter(x=market_df["Date"], y=close, mode="lines", name="SI=F Close"))
            price_fig.add_trace(go.Scatter(x=market_df["Date"], y=market_df["EMA_12"], mode="lines", name="EMA 12"))
            price_fig.add_trace(go.Scatter(x=market_df["Date"], y=market_df["EMA_26"], mode="lines", name="EMA 26"))
            price_fig.update_layout(title="Silver Futures Price and EMA Trends", xaxis_title="Date", yaxis_title="USD per troy ounce", template="plotly_white", hovermode="x unified", height=430)
            st.plotly_chart(price_fig, use_container_width=True)

            st.subheader("Relative Strength Index (RSI)")
            rsi_fig = go.Figure()
            rsi_fig.add_trace(go.Scatter(x=market_df["Date"], y=market_df["RSI_14"], mode="lines", name="RSI 14"))
            rsi_fig.add_hline(y=70, line_dash="dash", annotation_text="Overbought 70")
            rsi_fig.add_hline(y=30, line_dash="dash", annotation_text="Oversold 30")
            rsi_fig.update_layout(title="14-Observation RSI", xaxis_title="Date", yaxis_title="RSI", yaxis=dict(range=[0, 100]), template="plotly_white", height=350)
            st.plotly_chart(rsi_fig, use_container_width=True)

            st.subheader("MACD Momentum Analysis")
            macd_fig = go.Figure()
            macd_fig.add_trace(go.Scatter(x=market_df["Date"], y=market_df["MACD"], mode="lines", name="MACD"))
            macd_fig.add_trace(go.Scatter(x=market_df["Date"], y=market_df["MACD_Signal"], mode="lines", name="Signal Line"))
            macd_fig.add_trace(go.Bar(x=market_df["Date"], y=market_df["MACD_Histogram"], name="Histogram", opacity=0.35))
            macd_fig.update_layout(title="MACD (12, 26, 9)", xaxis_title="Date", yaxis_title="MACD value", template="plotly_white", hovermode="x unified", height=400)
            st.plotly_chart(macd_fig, use_container_width=True)

            st.subheader("Technical Indicator Data")
            indicator_columns = ["Date", "Close", "EMA_12", "EMA_26", "RSI_14", "MACD", "MACD_Signal", "MACD_Histogram", "SMA_7", "SMA_14", "Daily_Return_Pct"]
            st.dataframe(market_df[indicator_columns].tail(20).sort_values("Date", ascending=False), use_container_width=True, hide_index=True)

            csv_output = market_df[indicator_columns].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Market Intelligence CSV",
                data=csv_output,
                file_name="zetheta_market_intelligence.csv",
                mime="text/csv"
            )

            st.caption("Methodology: RSI uses exponentially smoothed 14-observation gains and losses; MACD uses EMA 12 minus EMA 26 with a 9-observation EMA signal line. Indicators are calculated only from the available SI=F live-data file. They are descriptive technical measures, not guaranteed forecasts or personalized trading advice.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Zetheta | Silver Commodity Forecasting & "
    "Commodity Trading Arena | Experimental Research Platform"
)
