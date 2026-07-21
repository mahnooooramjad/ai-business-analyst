# Import typing helpers to make the function signatures clearer.
from typing import Any

# Import pandas so the REPL environment can use the common pd alias.
import pandas as pd

# Import the AST-based Python REPL tool from LangChain experimental tools.
from langchain_experimental.tools.python.tool import PythonAstREPLTool

# Import the in-memory dataframe registry created during tabular ingestion.
from app.ingestion.tabular import LOADED_FRAMES


def _build_python_locals() -> dict[str, Any]:
    # Start with a shallow copy so the tool gets the currently loaded frames
    # without mutating the shared registry object itself.
    python_locals: dict[str, Any] = dict(LOADED_FRAMES)

    # Expose pandas with the familiar pd alias for dataframe operations.
    python_locals["pd"] = pd

    # Return the REPL local-variable mapping.
    return python_locals


def get_python_tool() -> PythonAstREPLTool:
    # Build the local-variable mapping that the REPL tool will see.
    python_locals = _build_python_locals()

    # Create the AST-based Python REPL tool with the loaded dataframes.
    tool = PythonAstREPLTool(locals=python_locals)

    # Replace the generic default description with guidance that helps the
    # agent understand when this tool is the right choice.
    tool.description = (
        "A Python pandas analysis tool. Use this for dataframe calculations, "
        "groupby operations, filtering, pivots, derived metrics, and custom "
        "analysis over already-loaded dataframes. The loaded dataframe names "
        f"are: {', '.join(sorted(LOADED_FRAMES.keys())) or 'none loaded yet'}. "
        "Use print(...) if you want formatted output."
    )

    # Return the configured LangChain tool object.
    return tool