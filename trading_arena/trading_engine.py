
from decimal import Decimal, InvalidOperation

from trading_arena.database import (
    get_connection,
    get_trader,
    get_transactions
)


# --------------------------------------------------
# FINANCIAL VALIDATION
# --------------------------------------------------

def _to_decimal(value, field_name):
    """
    Convert a value safely into Decimal.
    Reject invalid, non-finite and non-numeric inputs.
    """

    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a valid number.")

    try:
        number = Decimal(str(value))

    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"{field_name} must be a valid number.")

    if not number.is_finite():
        raise ValueError(f"{field_name} must be finite.")

    return number


def _validate_trade_inputs(quantity, market_price):

    quantity = _to_decimal(quantity, "Quantity")
    market_price = _to_decimal(market_price, "Market price")

    if quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")

    if market_price <= 0:
        raise ValueError("Market price must be greater than zero.")

    return quantity, market_price


# --------------------------------------------------
# BUY SILVER
# --------------------------------------------------

def buy_silver(username, quantity, market_price):

    try:
        quantity, market_price = _validate_trade_inputs(
            quantity,
            market_price
        )

    except ValueError as error:
        return False, str(error)

    if not isinstance(username, str) or not username.strip():
        return False, "Invalid trader username."

    username = username.strip()

    total = quantity * market_price

    try:
        with get_connection() as connection:

            # Acquire the write lock before checking the balance.
            connection.execute("BEGIN IMMEDIATE")

            trader = connection.execute(
                """
                SELECT id, cash_balance
                FROM traders
                WHERE username = ?
                """,
                (username,)
            ).fetchone()

            if trader is None:
                return False, "Trader account not found."

            total_float = float(total)

            # Conditional update prevents overspending.
            cursor = connection.execute(
                """
                UPDATE traders
                SET cash_balance = cash_balance - ?,
                    silver_quantity = silver_quantity + ?
                WHERE id = ?
                  AND cash_balance >= ?
                """,
                (
                    total_float,
                    float(quantity),
                    trader["id"],
                    total_float
                )
            )

            if cursor.rowcount != 1:
                return False, "Insufficient virtual cash balance."

            connection.execute(
                """
                INSERT INTO transactions (
                    trader_id,
                    transaction_type,
                    quantity,
                    price,
                    total_amount
                )
                VALUES (?, 'BUY', ?, ?, ?)
                """,
                (
                    trader["id"],
                    float(quantity),
                    float(market_price),
                    total_float
                )
            )

        return True, (
            f"Successfully bought {quantity} units of silver."
        )

    except Exception:
        return False, "Buy transaction failed. No changes were committed."


# --------------------------------------------------
# SELL SILVER
# --------------------------------------------------

def sell_silver(username, quantity, market_price):

    try:
        quantity, market_price = _validate_trade_inputs(
            quantity,
            market_price
        )

    except ValueError as error:
        return False, str(error)

    if not isinstance(username, str) or not username.strip():
        return False, "Invalid trader username."

    username = username.strip()

    total = quantity * market_price

    try:
        with get_connection() as connection:

            # Acquire the write lock before checking holdings.
            connection.execute("BEGIN IMMEDIATE")

            trader = connection.execute(
                """
                SELECT id, silver_quantity
                FROM traders
                WHERE username = ?
                """,
                (username,)
            ).fetchone()

            if trader is None:
                return False, "Trader account not found."

            total_float = float(total)

            # Conditional update prevents overselling.
            cursor = connection.execute(
                """
                UPDATE traders
                SET cash_balance = cash_balance + ?,
                    silver_quantity = silver_quantity - ?
                WHERE id = ?
                  AND silver_quantity >= ?
                """,
                (
                    total_float,
                    float(quantity),
                    trader["id"],
                    float(quantity)
                )
            )

            if cursor.rowcount != 1:
                return False, "Insufficient silver holdings."

            connection.execute(
                """
                INSERT INTO transactions (
                    trader_id,
                    transaction_type,
                    quantity,
                    price,
                    total_amount
                )
                VALUES (?, 'SELL', ?, ?, ?)
                """,
                (
                    trader["id"],
                    float(quantity),
                    float(market_price),
                    total_float
                )
            )

        return True, (
            f"Successfully sold {quantity} units of silver."
        )

    except Exception:
        return False, "Sell transaction failed. No changes were committed."


# --------------------------------------------------
# GET PORTFOLIO
# --------------------------------------------------

def get_portfolio(username, market_price):

    try:
        market_price = _to_decimal(
            market_price,
            "Market price"
        )

        if market_price <= 0:
            raise ValueError("Market price must be greater than zero.")

    except ValueError:
        return None

    trader = get_trader(username)

    if trader is None:
        return None

    cash_balance = Decimal(str(trader["cash_balance"]))
    silver_quantity = Decimal(str(trader["silver_quantity"]))

    silver_value = silver_quantity * market_price
    total_value = cash_balance + silver_value

    return {
        "username": username,
        "cash_balance": float(cash_balance),
        "silver_quantity": float(silver_quantity),
        "silver_value": float(silver_value),
        "total_value": float(total_value),
        "market_price": float(market_price)
    }


# --------------------------------------------------
# CALCULATE FIFO TRADE PERFORMANCE
# --------------------------------------------------

def calculate_trade_performance(username, market_price):

    try:
        market_price = _to_decimal(
            market_price,
            "Market price"
        )

        if market_price <= 0:
            return {
                "error": "Market price must be greater than zero."
            }

    except ValueError as error:
        return {"error": str(error)}

    trader = get_trader(username)

    if trader is None:
        return None

    transactions = get_transactions(trader["id"])

    # FIFO requires oldest transaction first.
    transactions = sorted(
        transactions,
        key=lambda transaction: transaction["id"]
    )

    # Each lot stores [remaining quantity, purchase price].
    lots = []

    realized_pnl = Decimal("0")

    try:
        for transaction in transactions:

            transaction_type = str(
                transaction["transaction_type"]
            ).upper()

            quantity = _to_decimal(
                transaction["quantity"],
                "Transaction quantity"
            )

            price = _to_decimal(
                transaction["price"],
                "Transaction price"
            )

            if quantity <= 0 or price <= 0:
                return {
                    "error": "Invalid quantity or price in transaction history."
                }

            if transaction_type == "BUY":

                lots.append([quantity, price])

            elif transaction_type == "SELL":

                remaining_to_sell = quantity

                while remaining_to_sell > 0 and lots:

                    lot_quantity, purchase_price = lots[0]

                    matched_quantity = min(
                        remaining_to_sell,
                        lot_quantity
                    )

                    realized_pnl += (
                        price - purchase_price
                    ) * matched_quantity

                    remaining_to_sell -= matched_quantity
                    lots[0][0] -= matched_quantity

                    if lots[0][0] <= Decimal("0.00000001"):
                        lots.pop(0)

                if remaining_to_sell > Decimal("0.00000001"):
                    return {
                        "error": (
                            "Transaction history does not reconcile "
                            "with FIFO purchase lots."
                        )
                    }

            else:
                return {
                    "error": (
                        f"Unknown transaction type: {transaction_type}"
                    )
                }

    except (ValueError, InvalidOperation, TypeError):
        return {
            "error": "Invalid financial data in transaction history."
        }

    # Calculate remaining holdings and unrealized P/L.
    remaining_quantity = sum(
        (quantity for quantity, price in lots),
        Decimal("0")
    )

    unrealized_pnl = sum(
        (
            market_price - purchase_price
        ) * quantity
        for quantity, purchase_price in lots
    )

    # Verify FIFO holdings against the trader account balance.
    actual_quantity = Decimal(
        str(trader["silver_quantity"])
    )

    tolerance = Decimal("0.00000001")

    if abs(remaining_quantity - actual_quantity) > tolerance:
        return {
            "error": (
                "FIFO remaining quantity does not match "
                "the trader's silver balance."
            )
        }

    total_pnl = realized_pnl + unrealized_pnl

    return {
        "realized_pnl": float(realized_pnl),
        "unrealized_pnl": float(unrealized_pnl),
        "total_pnl": float(total_pnl),
        "remaining_quantity": float(remaining_quantity)
    }
