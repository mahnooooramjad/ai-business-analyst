from pathlib import Path

import pandas as pd

from app.tools.chart_tool import get_chart_tool, save_chart_from_dataframe, save_chart_from_query_result


def test_save_chart_from_dataframe_creates_png(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "month": ["Jan", "Feb", "Mar"],
            "sales": [10, 18, 14],
        }
    )

    file_path = save_chart_from_dataframe(
        frame,
        x_column="month",
        y_column="sales",
        chart_type="bar",
        title="Monthly Sales",
        output_dir=tmp_path,
    )

    assert file_path.exists()
    assert file_path.suffix == ".png"
    assert file_path.stat().st_size > 0


def test_save_chart_from_query_result_creates_png(tmp_path: Path):
    query_result = [("Jan", 10), ("Feb", 18), ("Mar", 14)]

    file_path = save_chart_from_query_result(
        query_result,
        columns=["month", "sales"],
        x_column="month",
        y_column="sales",
        chart_type="line",
        title="Monthly Sales",
        output_dir=tmp_path,
    )

    assert file_path.exists()
    assert file_path.suffix == ".png"
    assert file_path.stat().st_size > 0


def test_chart_tool_exposes_agent_tool():
    tool = get_chart_tool()

    assert tool.name == "create_chart"