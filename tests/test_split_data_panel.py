"""Temporal holdouts for panel and hierarchical forecasts."""

import pandas as pd
import pytest

from sktime_mcp.runtime.executor import Executor
from sktime_mcp.tools.split_data import split_data_tool


@pytest.fixture(params=["panel", "hierarchical"])
def panel(monkeypatch, request):
    """Two series of lengths five and three, with the last index level as time."""
    executor = Executor()
    monkeypatch.setattr("sktime_mcp.tools.split_data.get_executor", lambda: executor)
    keys = {"store": ["a"] * 5 + ["b"] * 3}
    if request.param == "hierarchical":
        keys = {"region": ["north"] * 8, **keys}
    loaded = executor.load_data_source(
        {
            "type": "pandas",
            "data": {
                **keys,
                "day": [1, 2, 3, 4, 5, 1, 2, 3],
                "sales": list(range(8)),
                "promo": list(range(10, 18)),
            },
            "time_column": [*keys, "day"],
            "target_column": "sales",
        }
    )
    assert loaded["success"], loaded
    return executor, loaded["data_handle"]


@pytest.mark.parametrize(
    "args,held_out", [({"test_size": 0.25}, [3, 4, 7]), ({"fh": 2}, [3, 4, 6, 7])]
)
def test_split_each_series(panel, args, held_out):
    """Keep the last observations of each series and their matching features."""
    executor, handle = panel
    source = executor._data_handles[handle]

    result = split_data_tool(handle, **args)

    assert result["success"], result
    assert result["n_test"] == len(held_out)
    assert result["train_size"] == 8 - len(held_out)
    # Store a trains through day 3. Store b ends earlier in both splits.
    assert result["cutoff"] == "3"
    assert isinstance(source["y"], pd.Series)
    train = [i for i in range(8) if i not in held_out]
    for key, rows in [("train_handle", train), ("test_handle", held_out)]:
        part = executor._data_handles[result[key]]
        pd.testing.assert_frame_equal(part["y"], source["y"].iloc[rows].to_frame())
        pd.testing.assert_frame_equal(part["X"], source["X"].iloc[rows])


@pytest.mark.parametrize("args", [{"test_size": 0.7}, {"fh": 3}])
def test_split_rejects_empty_training_series(panel, args):
    """A holdout cannot consume all three observations of the shorter series."""
    executor, handle = panel
    result = split_data_tool(handle, **args)

    assert not result["success"]
    assert "3 observations" in result["error"]
    assert list(executor._data_handles) == [handle]
