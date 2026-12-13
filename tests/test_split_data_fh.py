"""Regression tests for list/int fh parity with sktime (#556, F-52)."""

import pandas as pd
import pytest
from sktime.split import temporal_train_test_split

from sktime_mcp.runtime.executor import Executor
from sktime_mcp.tools.split_data import split_data_tool


def _register_series(
    monkeypatch: pytest.MonkeyPatch, n_rows: int, with_exog: bool
) -> tuple[Executor, pd.Series, pd.DataFrame | None]:
    """Register synthetic monthly data in an isolated executor."""
    executor = Executor()
    y = pd.Series(
        range(n_rows),
        index=pd.period_range("2020-01", periods=n_rows, freq="M"),
        name="sales",
    )
    X = pd.DataFrame({"promo": range(n_rows)}, index=y.index) if with_exog else None
    executor._register_data_handle("source", {"y": y, "X": X})
    monkeypatch.setattr("sktime_mcp.tools.split_data.get_executor", lambda: executor)
    return executor, y, X


@pytest.mark.parametrize("with_exog", [False, True])
@pytest.mark.parametrize("fh", [12, [12], [1, 3, 5], [5, 1, 3], [1, 2, 3]])
def test_fh_split_matches_sktime(
    monkeypatch: pytest.MonkeyPatch, fh: int | list[int], with_exog: bool
) -> None:
    """Match sktime's temporal_train_test_split for int and list-valued fh."""
    executor, y, X = _register_series(monkeypatch, n_rows=30, with_exog=with_exog)
    expected = temporal_train_test_split(y, X, fh=fh)

    result = split_data_tool("source", fh=fh)

    assert result["success"], result
    train = executor._data_handles[result["train_handle"]]
    test = executor._data_handles[result["test_handle"]]
    pd.testing.assert_series_equal(train["y"], expected[0])
    pd.testing.assert_series_equal(test["y"], expected[1])
    assert result["train_size"] == len(expected[0])
    assert result["n_test"] == len(expected[1])
    assert result["cutoff"] == str(expected[0].index[-1])
    assert train["metadata"]["rows"] == len(expected[0])
    assert test["metadata"]["rows"] == len(expected[1])
    if with_exog:
        pd.testing.assert_frame_equal(train["X"], expected[2])
        pd.testing.assert_frame_equal(test["X"], expected[3])
    else:
        assert train["X"] is None
        assert test["X"] is None


@pytest.mark.parametrize(
    ("bad_fh", "expected_error"),
    [
        (True, "integer or list of integers"),
        ([True], "non-empty list of positive integers"),
        ([1, 1, 2], "duplicate horizon steps"),
        ([12], "leaves no training observations"),
    ],
)
def test_fh_split_rejects_invalid_or_exhausting_horizons(
    monkeypatch: pytest.MonkeyPatch, bad_fh: object, expected_error: str
) -> None:
    """Reject booleans, duplicates, and horizons that leave no training rows."""
    executor, _, _ = _register_series(monkeypatch, n_rows=12, with_exog=False)

    result = split_data_tool("source", fh=bad_fh)  # type: ignore[arg-type]

    assert result["success"] is False
    assert expected_error in result["error"]
    assert list(executor._data_handles) == ["source"]
