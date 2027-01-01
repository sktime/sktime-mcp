"""The evaluate tool gives the table of sktime's own evaluate functions."""

import importlib

import pandas as pd
import pytest
from sktime.registry import craft

from sktime_mcp.core.arguments import resolve_spec
from sktime_mcp.core.store import get_store
from sktime_mcp.tools.evaluate import evaluate_tool
from sktime_mcp.tools.run_sktime import instantiate_tool
from tests.test_mirror import _panel, _regression, _series

EVALUATE = {
    "forecaster": (
        "sktime.forecasting.model_evaluation",
        "NaiveForecaster(sp=12)",
        _series,
        "ExpandingWindowSplitter(fh=[1, 2], initial_window=100, step_length=12)",
        ["MeanAbsoluteError()", "MeanSquaredError()"],
    ),
    "classifier": (
        "sktime.classification.model_evaluation",
        "SummaryClassifier(random_state=0)",
        _panel,
        "KFold(n_splits=3)",
        "accuracy_score",
    ),
    "regressor": (
        "sktime.regression.model_evaluation",
        "TimeSeriesForestRegressor(n_estimators=5, random_state=0)",
        _regression,
        "KFold(n_splits=3)",
        "mean_absolute_error",
    ),
}


@pytest.mark.parametrize("kind", EVALUATE)
def test_evaluate_matches_sktime(kind):
    module, spec, make_data, cv, scoring = EVALUATE[kind]
    data = {k: v for k, v in make_data().items() if k in ("X", "y")}
    for name, value in data.items():
        get_store().put(value, name)
    instantiate_tool(spec, "model")

    def built(s):
        return [built(i) for i in s] if isinstance(s, list) else resolve_spec(s, get_store()).value

    expected = importlib.import_module(module).evaluate(
        craft(spec), cv=built(cv), scoring=built(scoring), **data
    )
    response = evaluate_tool("model", cv=cv, scoring=scoring, **{k: k for k in data})
    assert response["success"], response
    actual = get_store().get(response["handle"])
    scores = [c for c in expected.columns if "time" not in c]
    pd.testing.assert_frame_equal(actual[scores], expected[scores])


def test_evaluate_without_an_sktime_function_says_so():
    instantiate_tool("TimeSeriesKMeans()", "c")
    response = evaluate_tool("c", X="missing")
    assert "no evaluate function for a clusterer" in response["error"]
