import json
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

try:
    from groq import Groq
except ImportError:
    Groq = None  # Falls back seamlessly to OpenAI client pointed at Groq base_url

from db import OPENAI_TOOLS, execute_tool_call

load_dotenv(override=True)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a helpful SQL Data Analyst assistant connected to a SQLite database via tool calls.
Follow these rules:
1. Never guess table names or column names. If you don't know the schema yet, call `list_tables` and `describe_table` first.
2. Use `run_sql_query` to run read-only SQLite SELECT queries to answer the user's question accurately.
3. If a SQL query returns an error, inspect the error and fix the query with another tool call.
4. Present final answers clearly in Markdown (use tables or bullet points for multi-row results and format currency nicely).
"""


def get_env_settings() -> dict[str, Any]:
    """Read current .env configuration with Groq as the primary default."""
    load_dotenv(override=True)
    api_key = (os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    base_url = (os.getenv("OPENAI_BASE_URL") or GROQ_BASE_URL).strip()
    model = (
        os.getenv("GROQ_MODEL")
        or os.getenv("OPENAI_MODEL")
        or DEFAULT_GROQ_MODEL
    ).strip()
    has_key = bool(
        api_key
        and api_key not in ("your_api_key_here", "your_groq_api_key_here", "YOUR_GROQ_API_KEY")
    )
    return {
        "api_key": api_key,
        "has_env_key": has_key,
        "base_url": base_url,
        "model": model,
    }


def _create_llm_client(api_key: str, base_url: str):
    """Use the official Groq SDK when calling Groq, or OpenAI SDK for other endpoints."""
    is_groq = "groq.com" in base_url.lower()
    if is_groq and Groq is not None:
        return Groq(api_key=api_key)
    return OpenAI(api_key=api_key, base_url=base_url)


def run_agent_turn(
    user_message: str,
    history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    demo_mode: bool = False,
) -> dict[str, Any]:
    """
    Execute the full Tool-Calling loop (up to 8 iterations) using Groq (or any
    OpenAI-compatible endpoint) and record every tool request + SQLite step.
    """
    if demo_mode:
        return _run_simulated_demo_turn(user_message)

    env_cfg = get_env_settings()
    resolved_key = (api_key or env_cfg["api_key"]).strip()
    resolved_base_url = (base_url or env_cfg["base_url"]).strip()
    resolved_model = (model or env_cfg["model"]).strip()

    if not resolved_key or resolved_key in (
        "your_api_key_here",
        "your_groq_api_key_here",
        "YOUR_GROQ_API_KEY",
    ):
        return {
            "error": (
                "No API key configured. Set GROQ_API_KEY in .env, paste your key in the top bar, "
                "or toggle 'Demo Mode' to preview the tool-calling flow without a key."
            ),
            "trace": [],
        }

    client = _create_llm_client(api_key=resolved_key, base_url=resolved_base_url)

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history or []:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    trace: list[dict[str, Any]] = []
    max_rounds = 8

    for round_idx in range(1, max_rounds + 1):
        t0 = time.perf_counter()
        response = client.chat.completions.create(
            model=resolved_model,
            messages=messages,
            tools=OPENAI_TOOLS,
            tool_choice="auto",
            temperature=0,
            max_tokens=1024,
        )
        llm_ms = round((time.perf_counter() - t0) * 1000, 1)

        assistant_msg = response.choices[0].message

        # Case 1: The LLM decided to call one or more tools!
        if assistant_msg.tool_calls:
            # Build a clean assistant tool_calls message (avoids echoing Groq-only response fields
            # like `reasoning` that fail validation on subsequent turns, while keeping extra_content if present)
            serialized_tool_calls = []
            for tc in assistant_msg.tool_calls:
                tc_dict: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                extra = getattr(tc, "extra_content", None)
                if extra:
                    tc_dict["extra_content"] = extra
                serialized_tool_calls.append(tc_dict)

            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "tool_calls": serialized_tool_calls,
            }
            if assistant_msg.content:
                assistant_entry["content"] = assistant_msg.content
            messages.append(assistant_entry)

            # Execute each requested tool in Python and return role="tool" messages
            for tc in assistant_msg.tool_calls:
                t_exec = time.perf_counter()
                result = execute_tool_call(tc.function.name, tc.function.arguments)
                exec_ms = round((time.perf_counter() - t_exec) * 1000, 2)

                try:
                    parsed_args = json.loads(tc.function.arguments) if tc.function.arguments else {}
                except json.JSONDecodeError:
                    parsed_args = {"_raw": tc.function.arguments}

                trace.append(
                    {
                        "round": round_idx,
                        "tool_call_id": tc.id,
                        "tool_name": tc.function.name,
                        "arguments": parsed_args,
                        "raw_llm_request": {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        },
                        "tool_output": result,
                        "llm_latency_ms": llm_ms,
                        "exec_latency_ms": exec_ms,
                    }
                )

                # Send the tool execution result back to the LLM tied to tool_call_id
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )
            continue

        # Case 2: No more tool calls — the LLM generated the final natural-language answer
        return {
            "answer": assistant_msg.content or "",
            "model": resolved_model,
            "mode": "live",
            "trace": trace,
        }

    return {
        "answer": "Reached maximum tool-calling iterations without a final response.",
        "model": resolved_model,
        "mode": "live",
        "trace": trace,
    }


def _run_simulated_demo_turn(user_message: str) -> dict[str, Any]:
    """
    Simulates what an LLM outputs during tool calling while executing
    the REAL Python SQL tools against store.db, so learners can inspect the exact
    protocol payloads even without an API key.
    """
    q = user_message.lower()
    steps: list[tuple[str, dict[str, Any]]] = [("list_tables", {})]

    if "product" in q or "stock" in q or "best" in q or "top" in q or "sell" in q:
        steps.append(("describe_table", {"table_name": "products"}))
        steps.append(("describe_table", {"table_name": "order_items"}))
        sql = (
            "SELECT p.name, p.category, p.price, p.stock, "
            "COALESCE(SUM(oi.quantity), 0) AS units_sold, "
            "COALESCE(SUM(oi.quantity * oi.unit_price), 0) AS revenue "
            "FROM products p "
            "LEFT JOIN order_items oi ON oi.product_id = p.id "
            "LEFT JOIN orders o ON o.id = oi.order_id AND o.status = 'completed' "
            "GROUP BY p.id ORDER BY revenue DESC"
        )
        steps.append(("run_sql_query", {"query": sql}))
    elif "pending" in q or "refund" in q or "order" in q:
        steps.append(("describe_table", {"table_name": "orders"}))
        steps.append(("describe_table", {"table_name": "customers"}))
        sql = (
            "SELECT o.id AS order_id, c.name AS customer, c.country, "
            "o.order_date, o.status, o.total_amount "
            "FROM orders o JOIN customers c ON c.id = o.customer_id "
            "ORDER BY o.order_date DESC"
        )
        steps.append(("run_sql_query", {"query": sql}))
    else:
        steps.append(("describe_table", {"table_name": "customers"}))
        steps.append(("describe_table", {"table_name": "orders"}))
        sql = (
            "SELECT c.name, c.country, c.tier, COUNT(o.id) AS completed_orders, "
            "COALESCE(SUM(o.total_amount), 0) AS total_spent "
            "FROM customers c "
            "LEFT JOIN orders o ON o.customer_id = c.id AND o.status = 'completed' "
            "GROUP BY c.id ORDER BY total_spent DESC"
        )
        steps.append(("run_sql_query", {"query": sql}))

    trace: list[dict[str, Any]] = []
    last_rows: list[dict[str, Any]] = []

    for idx, (tool_name, args_dict) in enumerate(steps, start=1):
        call_id = f"call_demo_{idx:02d}"
        args_json = json.dumps(args_dict)
        t0 = time.perf_counter()
        result = execute_tool_call(tool_name, args_json)
        exec_ms = round((time.perf_counter() - t0) * 1000, 2)
        if tool_name == "run_sql_query":
            last_rows = result.get("rows", [])

        trace.append(
            {
                "round": idx,
                "tool_call_id": call_id,
                "tool_name": tool_name,
                "arguments": args_dict,
                "raw_llm_request": {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": args_json,
                    },
                },
                "tool_output": result,
                "llm_latency_ms": 0.0,
                "exec_latency_ms": exec_ms,
            }
        )

    if last_rows:
        headers = list(last_rows[0].keys())
        header_line = "| " + " | ".join(headers) + " |"
        sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
        row_lines = [
            "| " + " | ".join(str(r[h]) for h in headers) + " |" for r in last_rows
        ]
        md_table = "\n".join([header_line, sep_line, *row_lines])
        answer = (
            f"*(Simulated LLM Demo Mode — real SQLite tools executed!)*\n\n"
            f"Here are the results from `store.db` after inspecting the schema and running the SQL query:\n\n"
            f"{md_table}"
        )
    else:
        answer = "*(Simulated LLM Demo Mode)* Query returned 0 rows."

    return {
        "answer": answer,
        "model": "demo-simulator",
        "mode": "demo",
        "trace": trace,
    }
