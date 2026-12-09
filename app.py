from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import get_env_settings, run_agent_turn
from db import OPENAI_TOOLS, describe_table, init_db, list_tables

load_dotenv(override=True)

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Agentic SQL Lens — Autonomous Schema Discovery, Tool Calling & Live Execution Trace",
    lifespan=lifespan,
)
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    message: str
    history: list[dict[str, str]] = Field(default_factory=list)
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    demo_mode: bool = False


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    cfg = get_env_settings()
    return {
        "has_env_key": cfg["has_env_key"],
        "default_base_url": cfg["base_url"],
        "default_model": cfg["model"],
        "tools": OPENAI_TOOLS,
    }


@app.get("/api/schema")
def get_schema() -> dict[str, Any]:
    """Return database schema summary so users can browse what tables exist in store.db."""
    tables = list_tables().get("tables", [])
    details = [describe_table(t) for t in tables]
    return {"tables": details}


@app.post("/api/chat")
def chat(req: ChatRequest):
    try:
        result = run_agent_turn(
            user_message=req.message,
            history=req.history,
            api_key=req.api_key,
            base_url=req.base_url,
            model=req.model,
            demo_mode=req.demo_mode,
        )
        if "error" in result:
            return JSONResponse(status_code=400, content=result)
        return result
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"error": f"LLM / API Error: {exc}", "trace": []},
        )
