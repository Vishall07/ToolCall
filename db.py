import json
import re
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).parent / "store.db"


def init_db() -> None:
    """Create and seed the sample e-commerce SQLite database if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            country TEXT NOT NULL,
            tier TEXT NOT NULL CHECK(tier IN ('Free', 'Pro', 'Enterprise')),
            joined_date TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL,
            stock INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('completed', 'pending', 'refunded')),
            total_amount REAL NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(id)
        );

        CREATE TABLE IF NOT EXISTS order_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            FOREIGN KEY (order_id) REFERENCES orders(id),
            FOREIGN KEY (product_id) REFERENCES products(id)
        );
        """
    )

    cur.execute("SELECT COUNT(*) FROM customers")
    if cur.fetchone()[0] == 0:
        customers = [
            ("Aarav Mehta", "aarav@acme.in", "India", "Enterprise", "2025-02-14"),
            (" Elena Rostova", "elena@nordic.io", "Sweden", "Pro", "2025-04-03"),
            ("Marcus Vance", "marcus@vance.co", "USA", "Enterprise", "2025-05-19"),
            ("Sofia Chen", "sofia@pixelcraft.sg", "Singapore", "Pro", "2025-07-22"),
            ("Liam O'Connor", "liam@dublinlabs.ie", "Ireland", "Free", "2025-09-10"),
            ("Priya Nair", "priya@cloudstack.in", "India", "Pro", "2025-11-01"),
            ("Lucas Silva", "lucas@solartech.br", "Brazil", "Free", "2026-01-15"),
            ("Hannah Kim", "hannah@seoulai.kr", "South Korea", "Enterprise", "2026-02-28"),
        ]
        customers = [(c[0].strip(), c[1], c[2], c[3], c[4]) for c in customers]
        cur.executemany(
            "INSERT INTO customers (name, email, country, tier, joined_date) VALUES (?, ?, ?, ?, ?)",
            customers,
        )

        products = [
            ("Mechanical Keyboard Pro", "Peripherals", 149.00, 42),
            ("4K Ultrawide Monitor", "Displays", 599.00, 15),
            ("USB-C Docking Station", "Accessories", 89.00, 78),
            ("Noise-Cancelling Headphones", "Audio", 249.00, 31),
            ("Ergonomic Desk Chair", "Furniture", 429.00, 9),
            ("Wireless Vertical Mouse", "Peripherals", 69.00, 64),
            ("Webcam 4K HDR", "Video", 179.00, 23),
        ]
        cur.executemany(
            "INSERT INTO products (name, category, price, stock) VALUES (?, ?, ?, ?)",
            products,
        )

        # (customer_id, order_date, status, items: [(product_id, qty)])
        raw_orders = [
            (1, "2026-01-10", "completed", [(2, 2), (3, 2), (1, 2)]),
            (2, "2026-01-18", "completed", [(4, 1), (6, 1)]),
            (3, "2026-02-02", "completed", [(5, 3), (2, 3)]),
            (4, "2026-02-14", "completed", [(1, 1), (7, 1)]),
            (1, "2026-02-25", "completed", [(4, 2)]),
            (6, "2026-03-04", "pending", [(2, 1), (3, 1)]),
            (8, "2026-03-11", "completed", [(5, 2), (4, 2), (7, 2)]),
            (5, "2026-03-15", "refunded", [(6, 1)]),
            (3, "2026-03-21", "completed", [(3, 4), (1, 4)]),
            (7, "2026-03-28", "pending", [(1, 1)]),
        ]

        price_map = {idx + 1: p[2] for idx, p in enumerate(products)}
        for cust_id, o_date, status, items in raw_orders:
            total = sum(price_map[pid] * qty for pid, qty in items)
            cur.execute(
                "INSERT INTO orders (customer_id, order_date, status, total_amount) VALUES (?, ?, ?, ?)",
                (cust_id, o_date, status, total),
            )
            order_id = cur.lastrowid
            for pid, qty in items:
                cur.execute(
                    "INSERT INTO order_items (order_id, product_id, quantity, unit_price) VALUES (?, ?, ?, ?)",
                    (order_id, pid, qty, price_map[pid]),
                )

    conn.commit()
    conn.close()


def _get_ro_connection() -> sqlite3.Connection:
    """Open SQLite in strict read-only mode so LLM queries can never modify data."""
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Actual Python functions executed when the LLM makes a Tool Call
# ---------------------------------------------------------------------------

def list_tables() -> dict[str, Any]:
    """Return all user tables in the SQLite database."""
    with _get_ro_connection() as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return {"tables": [r["name"] for r in rows]}


def describe_table(table_name: str) -> dict[str, Any]:
    """Return column definitions and up to 3 sample rows for a given table."""
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", table_name):
        return {"error": f"Invalid table name: {table_name}"}

    with _get_ro_connection() as conn:
        tables = [
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ]
        if table_name not in tables:
            return {"error": f"Table '{table_name}' not found. Available tables: {tables}"}

        cols = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        sample = conn.execute(f"SELECT * FROM {table_name} LIMIT 3").fetchall()
        count = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table_name}").fetchone()["cnt"]

        return {
            "table": table_name,
            "row_count": count,
            "columns": [
                {
                    "name": c["name"],
                    "type": c["type"],
                    "not_null": bool(c["notnull"]),
                    "primary_key": bool(c["pk"]),
                }
                for c in cols
            ],
            "sample_rows": [dict(r) for r in sample],
        }


def run_sql_query(query: str) -> dict[str, Any]:
    """Execute a read-only SELECT SQL query and return columns + rows."""
    cleaned = query.strip().rstrip(";")
    first_word = cleaned.split()[0].upper() if cleaned.split() else ""
    if first_word not in ("SELECT", "WITH", "EXPLAIN"):
        return {
            "error": "Only read-only SELECT (or WITH ... SELECT) queries are permitted."
        }

    try:
        with _get_ro_connection() as conn:
            cur = conn.execute(cleaned)
            cols = [desc[0] for desc in cur.description] if cur.description else []
            rows = cur.fetchmany(100)
            return {
                "query": cleaned,
                "columns": cols,
                "row_count": len(rows),
                "rows": [dict(r) for r in rows],
            }
    except sqlite3.Error as exc:
        return {"error": f"SQL error: {exc}", "query": cleaned}


# ---------------------------------------------------------------------------
# OpenAI Tool Schemas (sent to the LLM so it knows what tools exist)
# ---------------------------------------------------------------------------

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_tables",
            "description": "List all available table names in the SQLite database. Call this first if you don't know the schema.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": "Inspect a table's columns, data types, row count, and 3 sample rows before writing SQL queries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table_name": {
                        "type": "string",
                        "description": "Exact name of the table to inspect (e.g. 'customers', 'orders').",
                    }
                },
                "required": ["table_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql_query",
            "description": "Execute a read-only SQLite SELECT query against the database and get the resulting rows.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A valid SQLite SELECT query (supports JOIN, GROUP BY, ORDER BY, CTEs).",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

TOOL_DISPATCH = {
    "list_tables": lambda args: list_tables(),
    "describe_table": lambda args: describe_table(args.get("table_name", "")),
    "run_sql_query": lambda args: run_sql_query(args.get("query", "")),
}


def execute_tool_call(name: str, arguments_json: str) -> dict[str, Any]:
    """Parse JSON arguments from the LLM and invoke the matching Python function."""
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as exc:
        return {"error": f"Invalid JSON arguments: {exc}"}

    handler = TOOL_DISPATCH.get(name)
    if not handler:
        return {"error": f"Unknown tool: {name}"}

    return handler(args)
