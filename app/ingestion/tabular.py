# Import path tools so callers can pass either strings or Path objects.
from pathlib import Path

# Import sqlite3 so we can write CSV data into a SQLite database file.
import sqlite3

# Import typing helpers to make function signatures easier to understand.
from typing import Union

# Import pandas because it reads CSV files and writes DataFrames to SQL tables.
import pandas as pd

# Import centralized paths so this file does not hardcode database locations.
from app.config import SQLITE_DB_PATH

# Keep loaded DataFrames in memory for tools that need live pandas objects.
# Key: table name (string)
# Value: pandas DataFrame
LOADED_FRAMES: dict[str, pd.DataFrame] = {}


def register_frame(table_name: str, frame: pd.DataFrame) -> None:
    # Save the DataFrame in memory using the table name as the key.
    LOADED_FRAMES[table_name] = frame


def load_csv_to_sql(
    csv_path: Union[str, Path],
    table_name: str,
    db_path: Union[str, Path] = SQLITE_DB_PATH,
) -> pd.DataFrame:
    # Convert incoming paths to Path objects so path handling is consistent.
    csv_path = Path(csv_path)
    db_path = Path(db_path)

    # Ensure the CSV file exists before trying to read it.
    if not csv_path.exists():
        # Raise a clear error so callers know exactly which file was missing.
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Ensure the database folder exists before opening a database connection.
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Read the CSV file into a pandas DataFrame.
    frame = pd.read_csv(csv_path)

    # Open a SQLite connection and write DataFrame rows into the requested table.
    # if_exists='replace' means re-running ingestion refreshes the table content.
    with sqlite3.connect(db_path) as connection:
        frame.to_sql(table_name, connection, if_exists="replace", index=False)

    # Keep a second in-memory copy for the Python/pandas tool pathway.
    register_frame(table_name, frame)

    # Return the DataFrame so callers can inspect what was loaded.
    return frame
