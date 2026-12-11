
import sqlite3
from contextlib import contextmanager
from pathlib import Path


# --------------------------------------------------
# DATABASE CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = BASE_DIR / "trading_arena" / "trading_arena.db"

STARTING_BALANCE = 100000.00
SQLITE_TIMEOUT = 30


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

@contextmanager
def get_connection():
    """
    Open a database connection, enable foreign keys,
    commit successful operations, roll back failures,
    and always close the connection.
    """

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=SQLITE_TIMEOUT
    )

    connection.row_factory = sqlite3.Row

    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")

        yield connection

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# --------------------------------------------------
# INITIALIZE DATABASE
# --------------------------------------------------

def initialize_database():

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS traders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                cash_balance REAL NOT NULL,
                silver_quantity REAL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trader_id INTEGER NOT NULL,
                transaction_type TEXT NOT NULL,
                quantity REAL NOT NULL,
                price REAL NOT NULL,
                total_amount REAL NOT NULL,
                transaction_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (trader_id)
                    REFERENCES traders(id)
            )
        """)


# --------------------------------------------------
# CREATE TRADER
# --------------------------------------------------

def create_trader(username):

    if not isinstance(username, str) or not username.strip():
        raise ValueError("Username must not be empty.")

    username = username.strip()

    initialize_database()

    with get_connection() as connection:

        existing = connection.execute(
            """
            SELECT id
            FROM traders
            WHERE username = ?
            """,
            (username,)
        ).fetchone()

        if existing:
            return existing["id"]

        cursor = connection.execute(
            """
            INSERT INTO traders (
                username,
                cash_balance
            )
            VALUES (?, ?)
            """,
            (username, STARTING_BALANCE)
        )

        return cursor.lastrowid


# --------------------------------------------------
# GET TRADER
# --------------------------------------------------

def get_trader(username):

    with get_connection() as connection:

        return connection.execute(
            """
            SELECT *
            FROM traders
            WHERE username = ?
            """,
            (username,)
        ).fetchone()


# --------------------------------------------------
# GET TRANSACTIONS
# --------------------------------------------------

def get_transactions(trader_id):

    with get_connection() as connection:

        return connection.execute(
            """
            SELECT *
            FROM transactions
            WHERE trader_id = ?
            ORDER BY id DESC
            """,
            (trader_id,)
        ).fetchall()
