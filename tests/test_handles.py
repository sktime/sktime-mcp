"""One store for every kind of object."""

import threading

import pandas as pd
import pytest

from sktime_mcp.core.store import HandleError, HandleStore, get_store
from sktime_mcp.tools.handles import list_handles_tool, release_handle_tool
from sktime_mcp.tools.run_sktime import call_method_tool, instantiate_tool


@pytest.mark.parametrize("name", ["1x", "a b", "class", "_hidden", "", "a.b"])
def test_unusable_names_are_refused(name):
    with pytest.raises(HandleError):
        HandleStore().put(1, name)


def test_least_recently_used_data_is_dropped_and_explained():
    store = HandleStore(max_data=2)
    store.put(pd.Series([1]), "a")
    store.put(pd.Series([2]), "b")
    store.get("a")
    store.put(pd.Series([3]), "c")
    assert store.names() == ["a", "c"]
    with pytest.raises(HandleError, match="evicted"):
        store.get("b")


def test_data_and_models_have_separate_limits():
    store = HandleStore(max_data=1)
    store.put(object(), "model")
    for i in range(3):
        store.put(pd.Series([i]))
    assert "model" in store


def test_every_kind_of_object_gets_a_handle():
    for spec in (
        "NaiveForecaster()",
        "ExpandingWindowSplitter(fh=[1])",
        "MeanAbsoluteError()",
        "ForecastingHorizon([1, 2])",
        "pd.Series([1.0, 2.0])",
    ):
        assert instantiate_tool(spec)["success"], spec
    listed = list_handles_tool()
    assert listed["count"] == 5
    assert {h["type"].split(".")[0] for h in listed["handles"]} == {"sktime", "pandas"}


def test_release():
    instantiate_tool("NaiveForecaster()", "f")
    assert release_handle_tool("f")["success"]
    result = release_handle_tool("f")
    assert not result["success"]
    assert "not found" in result["error"]


def test_busy_object_refuses_a_second_call():
    """A background fit must not be disturbed by a second call on the same object."""
    instantiate_tool("NaiveForecaster()", "f")
    lock = get_store().lock(get_store().get("f"))
    with lock:
        result = call_method_tool("f", "get_params")
    assert "busy" in result["error"]
    assert call_method_tool("f", "get_params")["success"]


def test_threads_can_share_the_store():
    store, errors = HandleStore(max_data=10), []

    def work():
        try:
            for i in range(200):
                store.put(pd.Series([i]))
                store.names()
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(store.names()) == 10
