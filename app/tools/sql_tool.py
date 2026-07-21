# Import path utilities so callers can pass either strings or Path objects.
from pathlib import Path

# Import sqlite3 so we can run direct SQL queries against the local database file.
import sqlite3

# Import typing helpers to make the return types explicit.
from typing import Union

# Import the LangChain SQL database wrapper used by the SQL toolkit.
from langchain_community.utilities import SQLDatabase

# Import the SQL toolkit that exposes database inspection/query tools.
from langchain_community.agent_toolkits import SQLDatabaseToolkit

# Import the OpenAI chat model for SQL checker / reasoning tools.
from langchain_openai import ChatOpenAI

# Import the project's centralized configuration values.
from app.config import OPENAI_API_KEY, SQLITE_DB_PATH


def _to_sqlite_uri(db_path: Union[str, Path]) -> str:
    # Normalize the database path to a Path object first.
    db_path = Path(db_path)

    # Resolve the absolute file path so LangChain can connect reliably.
    resolved_path = db_path.resolve()

    # Convert the local path into a SQLite URI.
    return f"sqlite:///{resolved_path.as_posix()}"


def get_sql_database(db_path: Union[str, Path] = SQLITE_DB_PATH) -> SQLDatabase:
    # Build the SQLite URI for the requested database file.
    database_uri = _to_sqlite_uri(db_path)

    # Create a LangChain SQLDatabase object around the SQLite file.
    database = SQLDatabase.from_uri(database_uri)

    # Return the wrapped database so other helpers can use it.
    return database


def run_sql_query(query: str, db_path: Union[str, Path] = SQLITE_DB_PATH):
    # Convert the database path into a LangChain SQLDatabase helper.
    database = get_sql_database(db_path)

    # Execute the SQL and return the formatted result text.
    # run_no_throw keeps the helper friendly during debugging by returning
    # error text instead of raising immediately.
    return database.run_no_throw(query)


def build_sql_toolkit(
    llm=None,
    db_path: Union[str, Path] = SQLITE_DB_PATH,
) -> SQLDatabaseToolkit:
    # Build the SQLDatabase wrapper around the local SQLite file.
    database = get_sql_database(db_path)

    # If a model was not provided, create one from the configured API key.
    # The toolkit needs an LLM for the query checker and related helpers.
    if llm is None:
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is missing. Provide llm=... or set OPENAI_API_KEY."
            )

        # Use a small, low-temperature model for database tool assistance.
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_API_KEY)

    # Create the toolkit that LangChain uses to expose SQL helper tools.
    toolkit = SQLDatabaseToolkit(db=database, llm=llm)

    # Return the toolkit so the orchestrator can pull out the individual tools.
    return toolkit


def get_sql_tools(llm=None, db_path: Union[str, Path] = SQLITE_DB_PATH):
    # Build the toolkit first so we can expose its individual tools list.
    toolkit = build_sql_toolkit(llm=llm, db_path=db_path)

    # Return the toolkit's LangChain tool objects.
    return toolkit.get_tools()