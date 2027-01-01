"""A session through the tools gives what the same code in Python gives.

Each case runs sktime directly and through the tools, and compares the results.
"""

import numpy as np
import pandas as pd
import pytest
import sktime
from packaging.version import parse as parse_version
from sktime.datasets import load_airline, load_longley, load_unit_test
from sktime.registry import craft
from sktime.utils.deep_equals import deep_equals

from sktime_mcp.core.store import get_store
from sktime_mcp.tools.run_sktime import (
    call_function_tool,
    call_method_tool,
    get_fitted_params_tool,
    instantiate_tool,
)


def _panel():
    X, y = load_unit_test(return_X_y=True, return_type="numpy3d")
    return {"X": X[6:18], "y": y[6:18].astype(float).astype(int), "X_new": X[:4]}


def _regression():
    data = _panel()
    return {**data, "y": np.arange(12.0)}


def _aligner():
    return {"X": [pd.DataFrame({"a": [0.0, 1, 2, 3]}), pd.DataFrame({"a": [0.0, 1, 1, 2, 3]})]}


def _series():
    return {"y": load_airline()}


def _exogenous():
    y, X = load_longley()
    return {"y": y[:-3], "X": X[:-3], "X_new": X[-3:]}


# (spec, data, [(method, args, kwargs), ...])
CASES = {
    "forecaster": (
        "NaiveForecaster(strategy='drift')",
        _series,
        [
            ("fit", ["y"], {"fh": [1, 2, 3]}),
            ("predict", [], {}),
            ("predict_interval", [], {"coverage": [0.5, 0.9]}),
            ("predict_quantiles", [], {"alpha": [0.1]}),
            ("predict_var", [], {}),
            ("predict_residuals", ["y"], {}),
            ("update_predict_single", ["y"], {"fh": [1]}),
        ],
    ),
    "forecaster with X": (
        "YfromX(LinearRegression())",
        _exogenous,
        [("fit", ["y"], {"X": "X"}), ("predict", [], {"fh": [1, 2, 3], "X": "X_new"})],
    ),
    "forecaster, global": (
        "NaiveForecaster()",
        lambda: {"y": _hierarchy()},
        [("fit", ["y"], {"fh": [1, 2]}), ("predict", [], {})],
    ),
    "transformer": (
        "Detrender()",
        _series,
        [
            ("fit", ["y"], {}),
            ("transform", ["y"], {}),
            ("inverse_transform", ["y"], {}),
            ("fit_transform", ["y"], {}),
        ],
    ),
    "classifier": (
        "SummaryClassifier(random_state=0)",
        _panel,
        [
            ("fit", ["X", "y"], {}),
            ("predict", ["X_new"], {}),
            ("predict_proba", ["X_new"], {}),
            ("score", ["X", "y"], {}),
            ("fit_predict", ["X", "y"], {"cv": 2}),
        ],
    ),
    "regressor": (
        "TimeSeriesForestRegressor(n_estimators=5, random_state=0)",
        _regression,
        [("fit", ["X", "y"], {}), ("predict", ["X_new"], {})],
    ),
    "clusterer": (
        "TimeSeriesKMeans(n_clusters=2, random_state=0, metric='euclidean', n_init=1)",
        _panel,
        [("fit", ["X"], {}), ("predict", ["X_new"], {})],
    ),
    "detector": (
        "SubLOF(3, window_size=5, novelty=True)",
        lambda: {"y": pd.DataFrame({"v": [0, 0.5, 100, 0.1, 0, 0, 0, 100, 0, 0, 0.3, -1, 0, 100]})},
        [("fit", ["y"], {}), ("predict", ["y"], {}), ("transform", ["y"], {})],
    ),
    "parameter estimator": (
        "SeasonalityACF()",
        _series,
        [("fit", ["y"], {}), ("get_fitted_params", [], {})],
    ),
    "aligner": (
        "AlignerNaive()",
        _aligner,
        [("fit", ["X"], {}), ("get_alignment", [], {}), ("get_aligned", [], {})],
    ),
    "pairwise transformer": (
        "ScipyDist()",
        lambda: {"a": pd.DataFrame({"v": [1.0, 2.0]}), "b": pd.DataFrame({"v": [3.0, 4.0]})},
        [("transform", ["a", "b"], {})],
    ),
    "panel distance": (
        "FlatDist(ScipyDist())",
        _panel,
        [("transform", ["X"], {})],
    ),
    "splitter": (
        "ExpandingWindowSplitter(fh=[1, 2], initial_window=100, step_length=20)",
        _series,
        [("split", ["y"], {}), ("get_n_splits", ["y"], {}), ("split_series", ["y"], {})],
    ),
    "metric": (
        "MeanAbsolutePercentageError(symmetric=True)",
        lambda: {"a": pd.Series([1.0, 2.0]), "b": pd.Series([2.0, 2.0])},
        [("__call__", ["a", "b"], {}), ("evaluate_by_index", ["a", "b"], {})],
    ),
}


def _hierarchy():
    from sktime.utils._testing.hierarchical import _make_hierarchical

    return _make_hierarchical((2, 2), min_timepoints=12, max_timepoints=12, random_state=0)


def _direct(obj, method, args, kwargs, data):
    def real(v):
        return data[v] if isinstance(v, str) and v in data else v

    member = getattr(obj, method)
    if not callable(member):
        return member
    value = member(*map(real, args), **{k: real(v) for k, v in kwargs.items()})
    is_lazy = type(value).__name__ in ("generator", "zip")
    return list(value) if is_lazy else value


def _stored(response):
    result = response["result"]
    if "items" in result:
        return tuple(get_store().get(i["handle"]) for i in result["items"])
    return get_store().get(response["handle"]) if "handle" in response else result["value"]


def _same(a, b):
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return np.isclose(a, b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return deep_equals(a, b)


@pytest.mark.parametrize("case", CASES)
def test_same_result_as_python(case):
    spec, make_data, steps = CASES[case]
    data = make_data()
    obj = craft(spec)
    for name, value in make_data().items():
        get_store().put(value, name)
    created = instantiate_tool(spec, "obj")
    assert created["success"], created
    for method, args, kwargs in steps:
        response = call_method_tool("obj", method, args, kwargs)
        try:
            expected = _direct(obj, method, args, kwargs, data)
        except Exception as e:
            # A bug in an older sktime. The tool has to report the same one.
            assert parse_version(sktime.__version__) < parse_version("1.3"), (method, e)
            assert str(e) in response["error"]
            continue
        assert response["success"], (method, response)
        if expected is obj:
            assert response["handle"] == "obj"
        else:
            assert _same(expected, _stored(response)), method


def test_same_error_as_python():
    instantiate_tool("NaiveForecaster()", "f")
    with pytest.raises(Exception) as direct:
        craft("NaiveForecaster()").predict(fh=[1])
    response = call_method_tool("f", "predict", kwargs={"fh": [1]})
    assert response["error"] == str(direct.value)
    assert response["error_type"] == type(direct.value).__name__


def test_nothing_is_filled_in():
    """sktime needs a horizon, so leaving it out is sktime's error, not a default of 12."""
    get_store().put(load_airline(), "y")
    instantiate_tool("NaiveForecaster()", "f")
    call_method_tool("f", "fit", ["y"])
    response = call_method_tool("f", "predict")
    assert not response["success"] and "fh" in response["error"]


def test_sktime_warnings_are_passed_on():
    get_store().put(_panel()["X"], "X")
    get_store().put(np.zeros(12, dtype=int), "y")
    instantiate_tool("SummaryClassifier()", "c")
    response = call_method_tool("c", "fit", ["X", "y"])
    assert any("only single label" in w for w in response["warnings"]), response


def test_benchmark_and_nested_handles():
    """Classes outside the registry, and stored objects inside specs and lists."""
    get_store().put(load_airline(), "y")
    for name in ("NaiveForecaster()", "NaiveForecaster(sp=12)"):
        instantiate_tool(name, "n" if name.endswith("()") else "s")
    ens = instantiate_tool("EnsembleForecaster([('a', n), ('b', s)])", "ens")
    assert ens["success"], ens
    call_method_tool("ens", "fit", ["y"], {"fh": [1]})
    assert call_method_tool("ens", "predict")["result"]["values"] == [(432 + 417) / 2]

    assert instantiate_tool("ForecastingBenchmark()", "bench")["success"]
    assert call_method_tool("bench", "add_estimator", ["n"])["success"]
    assert call_method_tool(
        "bench",
        "add_task",
        ["y", {"$spec": "ExpandingWindowSplitter(fh=[1], initial_window=132, step_length=6)"}],
        {"scorers": [{"$spec": "MeanAbsoluteError()"}]},
    )["success"]


def test_tuning_with_stored_parts():
    get_store().put(load_airline(), "y")
    instantiate_tool("NaiveForecaster()", "f")
    instantiate_tool("ExpandingWindowSplitter(fh=[1, 2], initial_window=100, step_length=12)", "cv")
    spec = "ForecastingGridSearchCV(f, cv=cv, param_grid={'sp': [1, 12]})"
    assert instantiate_tool(spec, "g")["success"]
    call_method_tool("g", "fit", ["y"], {"fh": [1]})
    assert call_method_tool("g", "best_params_")["result"]["value"] == {"sp": 12}
    fitted = get_fitted_params_tool("g")
    assert fitted["result"]["value"]["sp"] == 12


def test_function_results_are_handles():
    get_store().put(load_airline(), "y")
    call_function_tool("temporal_train_test_split", ["y"], {"test_size": 12}, ["train", "test"])
    assert len(get_store().get("train")) == 132
    converted = call_function_tool("convert_to", ["train", {"$value": "pd.DataFrame"}])
    assert converted["result"]["shape"] == [132, 1]
    wrong = call_function_tool("temporal_train_test_split", ["y"], assign_to=["a", "b", "c"])
    assert "3 names" in wrong["error"]
