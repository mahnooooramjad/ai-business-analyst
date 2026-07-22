from __future__ import annotations

# Import JSON helpers so the LangChain tool can accept structured payloads.
import json

# Import a UUID helper so generated filenames stay unique.
import uuid

# Import filesystem and typing helpers for chart output and data coercion.
from pathlib import Path
from typing import Any, Mapping, Sequence

# Force a non-interactive backend before pyplot is imported.
import matplotlib

matplotlib.use("Agg")

# Import the plotting API used to render PNG charts.
import matplotlib.pyplot as plt

# Import pandas because chart input may already be a dataframe.
import pandas as pd

# Import the LangChain tool wrapper used by the agent layer.
from langchain_core.tools import Tool

# Reuse the project chart output directory from centralized config.
from app.config import CHARTS_DIR


def _sanitize_filename(value: str) -> str:
    # Replace unsafe characters so chart filenames remain portable.
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)

    # Avoid empty filenames if the supplied title is all punctuation.
    return cleaned.strip("_") or "chart"


def _rows_to_dataframe(
    rows: Sequence[Any],
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    # Normalize the incoming rows to a concrete list so we can inspect them.
    row_list = list(rows)

    # Return an empty dataframe when there are no rows to chart.
    if not row_list:
        return pd.DataFrame(columns=list(columns) if columns is not None else None)

    # Build from dictionaries directly when the query result already carries keys.
    if isinstance(row_list[0], Mapping):
        return pd.DataFrame(row_list)

    # Sequence-style rows need explicit column names to build a dataframe.
    if columns is None:
        raise ValueError("Column names are required when query results are row tuples.")

    # Convert tuple/list rows into a dataframe with the provided column labels.
    return pd.DataFrame(row_list, columns=list(columns))


def _coerce_dataframe(
    data: Any,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    # Accept a dataframe directly so callers can pass loaded pandas data.
    if isinstance(data, pd.DataFrame):
        return data.copy()

    # Accept JSON-encoded query results from the agent tool layer.
    if isinstance(data, str):
        text = data.strip()
        if not text:
            raise ValueError("Chart input cannot be empty.")

        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise TypeError(
                "String chart input must be JSON-encoded query results or a dataframe payload."
            ) from error

    # Accept a mapping payload such as {"rows": [...], "columns": [...]}.
    if isinstance(data, Mapping):
        payload = dict(data)

        # Support the common query-result shape returned by SQL helpers.
        if "rows" in payload:
            return _rows_to_dataframe(payload["rows"], payload.get("columns") or columns)

        # Allow callers to provide the dataset under a generic "data" key.
        if "data" in payload:
            data = payload["data"]
            columns = payload.get("columns") or columns
        else:
            return pd.DataFrame(payload)

    # Accept row-oriented sequences such as lists of dicts or lists of tuples.
    if isinstance(data, Sequence) and not isinstance(data, (bytes, bytearray, str)):
        return _rows_to_dataframe(data, columns)

    # Reject unsupported inputs early with a clear error message.
    raise TypeError("Unsupported chart input. Provide a dataframe or query result payload.")


def _render_chart(
    frame: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    chart_type: str = "line",
    title: str | None = None,
    output_name: str | None = None,
    output_dir: Path | str = CHARTS_DIR,
) -> Path:
    # Validate the dataframe before trying to render a chart.
    if frame.empty:
        raise ValueError("Chart input produced no rows.")

    # Normalize the output directory to a Path object.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Verify the requested columns exist before plotting.
    missing_columns = [column for column in (x_column, y_column) if column not in frame.columns]
    if missing_columns:
        raise KeyError(
            f"Missing chart columns: {', '.join(missing_columns)}. Available columns: {', '.join(map(str, frame.columns))}"
        )

    # Create the chart canvas.
    figure, axes = plt.subplots(figsize=(10, 6))

    # Plot the chosen chart type using the selected columns.
    if chart_type == "line":
        axes.plot(frame[x_column], frame[y_column], marker="o")
    elif chart_type == "bar":
        axes.bar(frame[x_column], frame[y_column])
    elif chart_type == "scatter":
        axes.scatter(frame[x_column], frame[y_column])
    else:
        plt.close(figure)
        raise ValueError("Unsupported chart type. Use line, bar, or scatter.")

    # Label the chart so the generated PNG is self-explanatory.
    axes.set_xlabel(x_column)
    axes.set_ylabel(y_column)
    if title:
        axes.set_title(title)

    # Make the layout compact before exporting the PNG.
    figure.tight_layout()

    # Build a portable filename and write the rendered image to disk.
    base_name = _sanitize_filename(output_name or title or f"{chart_type}_chart")
    file_path = output_path / f"{base_name}_{uuid.uuid4().hex[:8]}.png"
    figure.savefig(file_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    # Return the saved PNG path for downstream agent messages.
    return file_path


def save_chart_from_dataframe(
    frame: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    chart_type: str = "line",
    title: str | None = None,
    output_name: str | None = None,
    output_dir: Path | str = CHARTS_DIR,
) -> Path:
    # Render a chart directly from a pandas dataframe.
    return _render_chart(
        frame,
        x_column=x_column,
        y_column=y_column,
        chart_type=chart_type,
        title=title,
        output_name=output_name,
        output_dir=output_dir,
    )


def save_chart_from_query_result(
    query_result: Any,
    *,
    x_column: str,
    y_column: str,
    chart_type: str = "line",
    title: str | None = None,
    output_name: str | None = None,
    output_dir: Path | str = CHARTS_DIR,
    columns: Sequence[str] | None = None,
) -> Path:
    # Coerce query results into a dataframe before rendering.
    frame = _coerce_dataframe(query_result, columns=columns)

    # Reuse the dataframe chart renderer for the actual plot creation.
    return _render_chart(
        frame,
        x_column=x_column,
        y_column=y_column,
        chart_type=chart_type,
        title=title,
        output_name=output_name,
        output_dir=output_dir,
    )


def _chart_tool_entrypoint(payload: str | Mapping[str, Any]) -> str:
    # Accept either a raw JSON string or a pre-parsed mapping for flexibility.
    if isinstance(payload, str):
        payload = json.loads(payload)

    # Extract the chart parameters from the structured payload.
    data = payload["data"]
    columns = payload.get("columns")
    x_column = payload["x_column"]
    y_column = payload["y_column"]

    # Render the chart using the shared helper and return the saved file path.
    file_path = save_chart_from_query_result(
        data,
        x_column=x_column,
        y_column=y_column,
        chart_type=payload.get("chart_type", "line"),
        title=payload.get("title"),
        output_name=payload.get("output_name"),
        output_dir=payload.get("output_dir", CHARTS_DIR),
        columns=columns,
    )

    # Surface the generated PNG path as a plain string for the agent.
    return str(file_path)


def get_chart_tool() -> Tool:
    # Expose the chart generator as an agent tool.
    return Tool(
        name="create_chart",
        func=_chart_tool_entrypoint,
        description=(
            "Generate a PNG chart from pandas dataframe rows or query results and save it under data/charts. "
            "Pass a JSON payload with keys data, columns, x_column, y_column, chart_type, title, and output_name. "
            "Supported chart types are line, bar, and scatter."
        ),
    )