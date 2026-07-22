"""LangGraph orchestrator that routes business questions across SQL, pandas, RAG, and chart tools."""

from __future__ import annotations

# Keep a stable SQLite connection for checkpoint persistence.
import sqlite3

# Use pathlib for robust path handling across environments.
from pathlib import Path

# Typing helpers for clear return types.
from typing import Any

# Create the chat model used by the agent loop.
from langchain_openai import ChatOpenAI

# Build a ReAct-style graph with tool calling.
from langgraph.prebuilt import create_react_agent

# Persist and restore conversation state by thread_id.
from langgraph.checkpoint.sqlite import SqliteSaver

# Centralized app configuration values.
from app.config import (
    DATA_DIR,
    OPENAI_API_KEY,
    SAMPLE_DATA_DIR,
    SQLITE_DB_PATH,
    VECTORSTORE_DIR,
)

# Agent system instructions that drive tool-selection behavior.
from app.agent.prompts import SYSTEM_PROMPT

# CSV-to-SQL loader also registers in-memory dataframe copies for pandas tool usage.
from app.ingestion.tabular import LOADED_FRAMES, load_csv_to_sql

# Tool factories for chart generation, Python/pandas analysis, semantic search, and SQL.
from app.tools.chart_tool import get_chart_tool
from app.tools.python_tool import get_python_tool
from app.tools.rag_tool import get_rag_tool
from app.tools.sql_tool import get_sql_tools


def _ensure_default_sales_data() -> None:
    """Load sample sales data into SQLite and pandas memory if it is not already present."""
    if "sales" in LOADED_FRAMES:
        return

    sample_csv = SAMPLE_DATA_DIR / "sales.csv"
    if sample_csv.exists():
        load_csv_to_sql(sample_csv, table_name="sales", db_path=SQLITE_DB_PATH)


def _build_model(model_name: str = "gpt-4o-mini") -> ChatOpenAI:
    """Create the default chat model used by the orchestrator."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is missing. Set OPENAI_API_KEY before building the agent.")

    return ChatOpenAI(model=model_name, temperature=0, api_key=OPENAI_API_KEY)


def build_agent(
    *,
    model_name: str = "gpt-4o-mini",
    checkpoint_path: Path | str = DATA_DIR / "checkpoints.db",
):
    """Build and return the LangGraph ReAct agent plus attached SQLite resources.

    The returned agent is compiled with a SqliteSaver checkpointer so each
    `thread_id` conversation persists on disk.
    """
    _ensure_default_sales_data()

    model = _build_model(model_name=model_name)

    # SQL toolkit contributes multiple database-aware tools.
    sql_tools = get_sql_tools(llm=model, db_path=SQLITE_DB_PATH)

    # Add the remaining three primary analysis tools.
    tools = [
        *sql_tools,
        get_python_tool(),
        get_rag_tool(persist_dir=VECTORSTORE_DIR),
        get_chart_tool(),
    ]

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Keep the connection open for as long as the agent object is alive.
    connection = sqlite3.connect(checkpoint_path, check_same_thread=False)
    checkpointer = SqliteSaver(connection)
    checkpointer.setup()

    agent = create_react_agent(
        model=model,
        tools=tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )

    # Attach references so callers can close explicitly if desired.
    setattr(agent, "_checkpoint_connection", connection)
    setattr(agent, "_checkpointer", checkpointer)

    return agent


def ask(agent: Any, question: str, session_id: str) -> str:
    """Ask a question and return the final assistant response.

    `session_id` is mapped to LangGraph `thread_id`, which scopes and restores
    per-conversation history through the SQLite checkpointer.
    """
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": session_id}},
    )

    messages = result.get("messages", [])
    if not messages:
        return ""

    last = messages[-1]
    content = getattr(last, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                chunks.append(str(item.get("text", "")))
            else:
                chunks.append(str(item))
        return "\n".join(part for part in chunks if part).strip()

    return str(content)


def close_agent(agent: Any) -> None:
    """Close checkpoint resources attached by build_agent."""
    connection = getattr(agent, "_checkpoint_connection", None)
    if connection is not None:
        connection.close()
