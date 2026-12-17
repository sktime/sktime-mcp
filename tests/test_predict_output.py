"""predict output-quality fixes (#536).

- NB-18: y forwarded to a forecaster raised a raw TypeError; now dropped with
  a warning.
- NB-21: predict_interval / predict_var dropped the time index (bare arrays);
  now index-keyed like predict.
- NB-22: an unbounded horizon flooded the response; now capped with a marker.
"""

import contextlib

import pandas as pd
import pytest

from sktime_mcp.runtime.executor import get_executor
from sktime_mcp.runtime.handles import get_handle_manager
from sktime_mcp.tools.fit_predict import fit_tool, predict_tool
from sktime_mcp.tools.instantiate import instantiate_tool


@pytest.fixture
def fitted_forecaster():
    res = instantiate_tool(spec="NaiveForecaster(sp=12)")
    handle = res["handle"]
    fit_tool(estimator_handle=handle, y_dataset="airline")
    yield handle
    with contextlib.suppress(KeyError):
        get_handle_manager().release_handle(handle)


@pytest.fixture
def cleanup_handles():
    """Release temporary estimator and data handles created inside a test."""
    est_handles: list[str] = []
    data_handles: list[str] = []
    yield est_handles, data_handles
    hm = get_handle_manager()
    executor = get_executor()
    for h in est_handles:
        with contextlib.suppress(KeyError):
            hm.release_handle(h)
    for h in data_handles:
        executor._data_handles.pop(h, None)


def test_stray_y_is_dropped_with_warning(fitted_forecaster):
    # y_dataset on a forecaster used to raise "unexpected keyword argument 'y'"
    res = predict_tool(estimator_handle=fitted_forecaster, horizon=3, y_dataset="airline")
    assert res["success"], res
    assert len(res["predictions"]) == 3
    assert "warnings" in res
    assert any("y was ignored" in w for w in res["warnings"])


def test_predict_interval_is_index_keyed(fitted_forecaster):
    res = predict_tool(
        estimator_handle=fitted_forecaster, horizon=3, mode="predict_interval", coverage=0.8
    )
    assert res["success"], res
    intervals = res["intervals"]
    # keys are time periods, each mapping to a dict of bound -> value
    assert len(intervals) == 3
    first_key = next(iter(intervals))
    assert "-" in first_key or first_key.isdigit()  # a period/timestamp label
    assert isinstance(intervals[first_key], dict)
    assert any("lower" in col for col in intervals[first_key])
    assert any("upper" in col for col in intervals[first_key])


def test_predict_var_is_index_keyed(fitted_forecaster):
    res = predict_tool(estimator_handle=fitted_forecaster, horizon=2, mode="predict_var")
    assert res["success"], res
    preds = res["predictions"]
    assert len(preds) == 2
    assert all(isinstance(v, dict) for v in preds.values())


def test_large_horizon_is_capped(fitted_forecaster):
    res = predict_tool(estimator_handle=fitted_forecaster, horizon=1000)
    assert res["success"], res
    assert len(res["predictions"]) <= 500
    assert res["predictions_truncated"]["total"] == 1000
    assert res["predictions_truncated"]["shown"] == 500


def test_normal_horizon_not_capped(fitted_forecaster):
    res = predict_tool(estimator_handle=fitted_forecaster, horizon=12)
    assert res["success"]
    assert "predictions_truncated" not in res
    assert len(res["predictions"]) == 12


def test_predict_quantiles_default_alpha_is_resolved(fitted_forecaster, cleanup_handles):
    _, data_handles = cleanup_handles
    res = predict_tool(estimator_handle=fitted_forecaster, horizon=2, mode="predict_quantiles")
    assert res["success"], res
    data_handles.append(res["prediction_handle"])

    assert res["alpha"] == [0.05, 0.95]
    assert all(isinstance(a, float) for a in res["alpha"])
    first_row = next(iter(res["quantiles"].values()))
    assert list(first_row.keys()) == [
        "Number of airline passengers_0.05",
        "Number of airline passengers_0.95",
    ]


@pytest.mark.parametrize(
    ("alpha_in", "expected_alpha"),
    [
        (0.5, [0.5]),
        ([0.1, 0.9], [0.1, 0.9]),
    ],
)
def test_predict_quantiles_explicit_alpha_matches_columns(
    fitted_forecaster, cleanup_handles, alpha_in, expected_alpha
):
    _, data_handles = cleanup_handles
    res = predict_tool(
        estimator_handle=fitted_forecaster,
        horizon=2,
        mode="predict_quantiles",
        alpha=alpha_in,
    )
    assert res["success"], res
    data_handles.append(res["prediction_handle"])

    assert res["alpha"] == expected_alpha
    assert all(isinstance(a, float) for a in res["alpha"])


def test_predict_quantiles_multivariate_deduplicates_default_alpha(cleanup_handles):
    est_handles, data_handles = cleanup_handles
    executor = get_executor()
    idx = pd.period_range("2020-01", periods=24, freq="M")
    df = pd.DataFrame({"a": range(1, 25), "b": range(2, 50, 2)}, index=idx)
    executor._register_data_handle("mv_src", {"y": df, "X": None})
    data_handles.append("mv_src")

    est = instantiate_tool(spec="NaiveForecaster(sp=1)")["handle"]
    est_handles.append(est)
    assert fit_tool(estimator_handle=est, y_handle="mv_src")["success"]

    res = predict_tool(estimator_handle=est, horizon=2, mode="predict_quantiles")
    assert res["success"], res
    data_handles.append(res["prediction_handle"])
    assert res["alpha"] == [0.05, 0.95]


def test_predict_var_normalizes_named_series_column(fitted_forecaster, cleanup_handles):
    _, data_handles = cleanup_handles
    res = predict_tool(estimator_handle=fitted_forecaster, horizon=2, mode="predict_var")
    assert res["success"], res
    data_handles.append(res["prediction_handle"])

    for row in res["predictions"].values():
        assert list(row.keys()) == ["Number of airline passengers"]
        assert all(isinstance(k, str) for k in row)

    stored = get_executor()._data_handles[res["prediction_handle"]]["y"]
    assert list(stored.columns) == ["Number of airline passengers"]


@pytest.mark.parametrize(
    ("kind", "expected_col"),
    [
        ("unnamed_series", "target"),
        ("panel_df", "sales"),
    ],
)
def test_predict_var_normalizes_unnamed_and_panel_columns(cleanup_handles, kind, expected_col):
    est_handles, data_handles = cleanup_handles
    executor = get_executor()
    idx = pd.period_range("2020-01", periods=24, freq="M")
    if kind == "unnamed_series":
        y = pd.Series(range(1, 25), index=idx)
    else:
        p_idx = pd.MultiIndex.from_product([["a", "b"], idx[:12]], names=["inst", "time"])
        y = pd.DataFrame({"sales": range(1, 25)}, index=p_idx)

    src_id = f"var_src_{kind}"
    executor._register_data_handle(src_id, {"y": y, "X": None})
    data_handles.append(src_id)

    est = instantiate_tool(spec="NaiveForecaster(sp=1)")["handle"]
    est_handles.append(est)
    assert fit_tool(estimator_handle=est, y_handle=src_id)["success"]

    res = predict_tool(estimator_handle=est, horizon=2, mode="predict_var")
    assert res["success"], res
    data_handles.append(res["prediction_handle"])

    for row in res["predictions"].values():
        assert list(row.keys()) == [expected_col]
        assert all(isinstance(k, str) for k in row)

    stored = executor._data_handles[res["prediction_handle"]]["y"]
    assert list(stored.columns) == [expected_col]


def test_predict_var_preserves_multiindex_columns(cleanup_handles):
    est_handles, data_handles = cleanup_handles
    executor = get_executor()
    idx = pd.period_range("2020-01", periods=24, freq="M")
    mi_cols = pd.MultiIndex.from_tuples([("a", "x"), ("b", "y")])
    df = pd.DataFrame([[float(i), float(i * 2)] for i in range(1, 25)], index=idx, columns=mi_cols)
    executor._register_data_handle("mi_var_src", {"y": df, "X": None})
    data_handles.append("mi_var_src")

    est = instantiate_tool(spec="NaiveForecaster(sp=1)")["handle"]
    est_handles.append(est)
    assert fit_tool(estimator_handle=est, y_handle="mi_var_src")["success"]

    res = predict_tool(estimator_handle=est, horizon=2, mode="predict_var")
    assert res["success"], res
    data_handles.append(res["prediction_handle"])

    for row in res["predictions"].values():
        assert list(row.keys()) == ["a_0", "b_0"]

    stored = executor._data_handles[res["prediction_handle"]]["y"]
    assert list(stored.columns) == ["a_0", "b_0"]


def test_predict_var_disambiguates_colliding_column_labels(cleanup_handles):
    est_handles, data_handles = cleanup_handles
    executor = get_executor()
    idx = pd.period_range("2020-01", periods=24, freq="M")
    df = pd.DataFrame(
        {
            0: [float(i) for i in range(1, 25)],
            "0": [float(i * 100) for i in range(1, 25)],
        },
        index=idx,
    )
    executor._register_data_handle("dup_var_src", {"y": df, "X": None})
    data_handles.append("dup_var_src")

    est = instantiate_tool(spec="NaiveForecaster(sp=1)")["handle"]
    est_handles.append(est)
    assert fit_tool(estimator_handle=est, y_handle="dup_var_src")["success"]

    res = predict_tool(estimator_handle=est, horizon=2, mode="predict_var")
    assert res["success"], res
    data_handles.append(res["prediction_handle"])

    stored = executor._data_handles[res["prediction_handle"]]["y"]
    assert list(stored.columns) == ["0_2", "0"]
    assert len(set(stored.columns)) == 2
    for row in res["predictions"].values():
        assert list(row.keys()) == ["0_2", "0"]
        assert row["0_2"] != row["0"]
