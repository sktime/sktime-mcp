"""Duplicate timestamps keep the first row of the source, whichever adapter loads it."""

import pandas as pd
import pytest

from sktime_mcp.runtime.executor import Executor

DAYS = pd.date_range("2024-01-01", periods=100, freq="D").strftime("%Y-%m-%d").tolist()
# Two stores listed one after the other, a common layout for exported data.
TWO_STORES = pd.DataFrame({"date": DAYS * 2, "sales": [1] * 100 + [1000] * 100})


def _config(source, tmp_path):
    columns = {"time_column": "date", "target_column": "sales"}
    if source == "file":
        path = tmp_path / "sales.csv"
        TWO_STORES.to_csv(path, index=False)
        return {"type": "file", "path": str(path), **columns}
    if source == "sql":
        sqlalchemy = pytest.importorskip("sqlalchemy")
        url = f"sqlite:///{tmp_path / 'sales.db'}"
        engine = sqlalchemy.create_engine(url)
        TWO_STORES.to_sql("sales", engine, index=False)
        engine.dispose()
        return {"type": "sql", "connection_string": url, "query": "SELECT * FROM sales", **columns}
    return {"type": "pandas", "data": TWO_STORES.to_dict("list"), **columns}


@pytest.mark.parametrize("source", ["file", "pandas", "sql"])
def test_duplicate_timestamps_keep_the_first_row(source, tmp_path):
    executor = Executor()
    result = executor.load_data_source(_config(source, tmp_path))
    assert result["success"], result
    y = executor._data_handles[result["data_handle"]]["y"]
    assert len(y) == 100
    # An unstable sort mixes rows of both stores into one series.
    assert y.squeeze().unique().tolist() == [1]
