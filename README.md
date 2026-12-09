# Agentic SQL Lens — Autonomous Schema Discovery, Tool Calling & Live Execution Trace

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq%20%7C%20Gemini%20%7C%20OpenAI-F55036)
![SQLite Read-Only](https://img.shields.io/badge/SQLite-Strict%20Read--Only%20Guardrails-003B57?logo=sqlite&logoColor=white)

An end-to-end **Agentic Text-to-SQL** web application demonstrating production patterns for **LLM Tool Calling (Function Calling)**: autonomous schema discovery, multi-step tool orchestration, strict read-only database sandboxing, and real-time protocol telemetry.

Unlike brittle single-shot Text-to-SQL wrappers that stuff entire database schemas into a system prompt, **Agentic SQL Lens** gives the LLM a suite of discrete introspection and execution tools—allowing the model to discover tables, inspect column types and sample rows, execute `JOIN` / aggregation queries, and self-correct SQL syntax errors across an iterative agent loop.

---

## Key Engineering Highlights

- **Multi-Step Agentic Tool Loop (`agent.py`):** Implements an iterative function-calling runtime (up to 8 turns) correlating `assistant.tool_calls` requests with `role="tool"` execution payloads via `tool_call_id`.
- **Dynamic Schema Introspection (`db.py`):** Exposes three composable tools (`list_tables`, `describe_table`, `run_sql_query`) so the agent scales to unfamiliar schemas without blowing up prompt token budgets.
- **Defense-in-Depth SQL Safety:**
  1. **Driver-Level Read-Only Lock:** Opens SQLite connections using URI mode (`file:store.db?mode=ro`), making `DROP`, `DELETE`, `UPDATE`, or `INSERT` impossible at the engine level.
  2. **Query & Identifier Validation:** Enforces `SELECT` / `WITH` / `EXPLAIN` statement allowlisting, identifier regex checks, and bounded row fetching.
- **Provider-Agnostic LLM Layer:** Pre-configured for **Groq** (`openai/gpt-oss-120b` / `llama-3.3-70b-versatile`), **Google Gemini**, **OpenAI**, and **OpenRouter**—including cross-provider message sanitization (stripping non-echoable reasoning fields while preserving thinking signatures where required).
- **Live Protocol & Latency Inspector (`static/index.html`):** Split-pane UI displaying natural-language answers alongside raw JSON tool-call requests, generated SQL, result tables, and per-step LLM vs. SQLite latency (`ms`).
- **Zero-Key Deterministic Simulator:** Built-in **Demo Mode** executes real SQLite tool calls through a simulated tool-calling trace so anyone reviewing the repo can test the full UI immediately without an API key.

---

## Architecture & Tool-Calling Lifecycle

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Web UI & Inspector
    participant Agent as Agent Loop (FastAPI)
    participant LLM as LLM (Groq / Gemini / OpenAI)
    participant DB as SQLite (store.db ?mode=ro)

    User->>UI: "Who are our top 3 customers by completed order spend?"
    UI->>Agent: POST /api/chat
    Agent->>LLM: messages + OPENAI_TOOLS JSON Schema

    loop Iterative Tool-Calling Loop (up to 8 rounds)
        LLM-->>Agent: finish_reason="tool_calls" [list_tables / describe_table / run_sql_query]
        Agent->>DB: Execute read-only Python tool handler
        DB-->>Agent: Structured JSON rows / schema metadata
        Agent->>LLM: Append role="tool" (matched by tool_call_id)
    end

    LLM-->>Agent: Final synthesized Markdown answer
    Agent-->>UI: { answer, trace: [raw_llm_request, tool_output, latencies] }
    UI-->>User: Render Markdown table + Live Tool-Call Trace
```

---

## Registered Tool Contracts

The LLM is provided strict JSON Schema definitions (`OPENAI_TOOLS` in [`db.py`](./db.py)):

| Tool Name | Arguments | Purpose |
| :--- | :--- | :--- |
| `list_tables` | `{}` | Discovers all user tables in the target SQLite database. |
| `describe_table` | `{"table_name": "string"}` | Returns column names, types, primary keys, total row count, and 3 sample rows. |
| `run_sql_query` | `{"query": "string"}` | Executes a read-only `SELECT` / CTE query (`JOIN`, `GROUP BY`, `ORDER BY`) and returns rows. |

---

## Project Structure

```text
├── app.py               # FastAPI server (/api/chat, /api/schema, /api/config) & static hosting
├── agent.py             # Multi-round LLM tool-calling orchestrator, trace recorder & Demo Mode
├── db.py                # SQLite e-commerce seed data, read-only connection guardrails & tool schemas
├── static/
│   └── index.html       # Zero-build split-screen Chat + Live Tool-Call Protocol Inspector
├── requirements.txt     # Python dependencies (FastAPI, Uvicorn, Groq, OpenAI, Pydantic, dotenv)
└── .env.example         # Environment configuration template
```

---

## Quick Start

### 1. Clone & Set Up Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure API Key (Optional — Demo Mode Works Without a Key)

Copy `.env.example` to `.env` and add a free **Groq** API key from [console.groq.com/keys](https://console.groq.com/keys) (or configure Gemini / OpenAI directly in the Web UI top bar):

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=openai/gpt-oss-120b
```

### 3. Launch the Application

```powershell
.\.venv\Scripts\uvicorn app:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

---

## Example Prompts to Try

- *"Who are our top customers by completed order spend?"*
- *"Which products generate the most revenue and what is their current stock?"*
- *"List all pending and refunded orders with customer name and country."*
- *"Which Enterprise tier customers from India placed orders in 2026?"*

---

## Key Design Decisions

1. **Why 3 Tools Instead of Dumping DDL Into the System Prompt?**
   Real production databases often have dozens or hundreds of tables. Passing every `CREATE TABLE` statement on every turn wastes context tokens and degrades accuracy. Giving the agent `list_tables` → `describe_table` → `run_sql_query` lets it lazily load only relevant schemas—and inspect sample rows (`tier IN ('Free', 'Pro', 'Enterprise')`, `status = 'completed'`) before writing `WHERE` clauses.
2. **Why Self-Correcting Loops Matter:**
   If a generated SQLite query hits a syntax or column error, `run_sql_query` catches `sqlite3.Error` and returns `{"error": "SQL error: ..."}` as a normal `role="tool"` observation rather than crashing HTTP 500—allowing the LLM to repair and re-run the query automatically on the next round.
3. **Why OS/Driver-Level Read-Only (`?mode=ro`) Over Regex Alone:**
   Regex SQL filtering is notoriously easy to bypass with edge-case syntax. Combining statement allowlisting with SQLite's `mode=ro` URI flag guarantees immutability at the storage layer.
