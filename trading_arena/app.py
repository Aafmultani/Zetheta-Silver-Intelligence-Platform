
import streamlit as st
import yfinance as yf
import pandas as pd

from trading_arena.database import (
    initialize_database,
    create_trader,
    get_trader,
    get_transactions
)

from trading_arena.trading_engine import (
    buy_silver,
    sell_silver,
    get_portfolio
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Zetheta Trading Arena",
    page_icon="🥈",
    layout="wide"
)

initialize_database()

st.title("🥈 Zetheta - Commodity Trading Arena")
st.caption("Virtual Silver Trading | Simulation Only")


# --------------------------------------------------
# TRADER ACCOUNT
# --------------------------------------------------

username = st.sidebar.text_input(
    "Enter Trader Username",
    value="Trader1"
).strip()

if not username:
    st.warning("Please enter a username.")
    st.stop()

create_trader(username)


# --------------------------------------------------
# LIVE SILVER FUTURES PRICE
# --------------------------------------------------

@st.cache_data(ttl=60)
def get_market_price():
    data = yf.download(
        "SI=F",
        period="5d",
        interval="1d",
        progress=False
    )

    if data.empty:
        return None

    close = data["Close"].dropna()

    if close.empty:
        return None

    latest = close.iloc[-1]

    if isinstance(latest, pd.Series):
        latest = latest.iloc[0]

    return float(latest)


market_price = get_market_price()

if market_price is None:
    st.error("Unable to fetch silver futures price. Please try again.")
    st.stop()

st.caption(
    f"Market reference: Yahoo Finance SI=F silver futures | "
    f"USD per troy ounce | Price: ${market_price:,.2f}"
)


# --------------------------------------------------
# PORTFOLIO OVERVIEW
# --------------------------------------------------

portfolio = get_portfolio(username, market_price)

st.subheader(f"Welcome, {username}")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Available Virtual Cash",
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

# Portfolio performance
profit_loss = portfolio["total_value"] - 100000.00

st.subheader("Portfolio Performance")

pnl_col1, pnl_col2 = st.columns(2)

pnl_col1.metric(
    "Total Profit / Loss",
    f"${profit_loss:,.2f}",
    delta=f"{profit_loss:,.2f}"
)

pnl_percentage = (profit_loss / 100000.00) * 100

pnl_col2.metric(
    "Portfolio Return",
    f"{pnl_percentage:.4f}%"
)

st.divider()


# --------------------------------------------------
# BUY AND SELL SILVER
# --------------------------------------------------

st.subheader("Execute Virtual Trade")

buy_tab, sell_tab = st.tabs(["Buy Silver", "Sell Silver"])


# BUY TAB
with buy_tab:

    buy_quantity = st.number_input(
        "Silver quantity to buy (troy ounces)",
        min_value=0.0001,
        value=1.0,
        step=0.1,
        format="%.4f",
        key="buy_quantity"
    )

    estimated_cost = buy_quantity * market_price

    st.write(f"Estimated cost: ${estimated_cost:,.2f}")

    if estimated_cost > portfolio["cash_balance"]:
        st.warning("Insufficient virtual cash balance.")

    if st.button("Buy Silver", type="primary"):

        success, message = buy_silver(
            username,
            buy_quantity,
            market_price
        )

        if success:
            st.success(message)
            st.rerun()
        else:
            st.error(message)


# SELL TAB
with sell_tab:

    trader = get_trader(username)
    available_silver = float(trader["silver_quantity"])

    if available_silver > 0:

        if "sell_quantity_fixed" not in st.session_state:
            st.session_state["sell_quantity_fixed"] = min(
                0.5, available_silver
            )

        # Keep the selected quantity within available holdings
        if st.session_state["sell_quantity_fixed"] > available_silver:
            st.session_state["sell_quantity_fixed"] = available_silver

        sell_quantity = st.number_input(
            "Silver quantity to sell (troy ounces)",
            min_value=0.0001,
            max_value=available_silver,
            step=0.1,
            format="%.4f",
            key="sell_quantity_fixed"
        )

        estimated_proceeds = sell_quantity * market_price

        st.write(
            f"Estimated proceeds: ${estimated_proceeds:,.2f}"
        )

        if st.button("Sell Silver"):

            success, message = sell_silver(
                username,
                sell_quantity,
                market_price
            )

            if success:
                st.success(message)

                # Reset widget for the next transaction
                del st.session_state["sell_quantity_fixed"]

                st.rerun()
            else:
                st.error(message)

    else:
        st.info("You currently have no silver holdings to sell.")


st.divider()


# --------------------------------------------------
# TRANSACTION HISTORY
# --------------------------------------------------

st.subheader("Transaction History")

trader = get_trader(username)

transactions = get_transactions(trader["id"])

if transactions:

    history = pd.DataFrame([
        dict(row) for row in transactions
    ])

    history["quantity"] = history["quantity"].round(4)
    history["price"] = history["price"].round(3)
    history["total_amount"] = history["total_amount"].round(2)

    st.dataframe(
        history,
        width="stretch",
        hide_index=True
    )

    st.caption(
        f"Total recorded transactions: {len(history)}"
    )

else:

    st.info(
        "No transactions yet. Make your first virtual trade!"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Zetheta Experimental Research Platform | "
    "All balances and trades are simulated. "
    "No real money is involved."
)
