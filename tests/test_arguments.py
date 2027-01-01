"""How JSON arguments become Python objects."""

import numpy as np
import pytest

from sktime_mcp.core.arguments import resolve, resolve_call, resolve_spec
from sktime_mcp.core.store import HandleError, get_store


@pytest.fixture
def store():
    store = get_store()
    store.put([1, 2], "train")
    return store


def test_handle_by_name(store):
    assert resolve("train", store).value is store.get("train")
    assert resolve({"$handle": "train"}, store).value is store.get("train")
    assert resolve("trains", store).value == "trains"


def test_words_inside_containers_stay_words(store):
    """Labels are often spelled like the handles they describe."""
    assert resolve(["train", "test"], store).value == ["train", "test"]
    assert resolve({"k": "train"}, store).value == {"k": "train"}
    nested = resolve([{"$handle": "train"}, {"k": [{"$handle": "train"}]}], store)
    assert nested.value == [[1, 2], {"k": [[1, 2]]}]
    assert nested.source.code == "[train, {'k': [train]}]"


def test_generated_handles_are_never_words(store):
    name = store.put(3)
    assert resolve([name], store).value == [3]
    with pytest.raises(HandleError, match="not found"):
        resolve("data_00000000", store)


def test_value_is_passed_on_untouched(store):
    assert resolve({"$value": "train"}, store).value == "train"
    assert resolve({"$value": {"$handle": "x"}}, store).value == {"$handle": "x"}


def test_missing_handle(store):
    with pytest.raises(HandleError, match="nope"):
        resolve({"$handle": "nope"}, store)


def test_spec_with_handles_libraries_and_functions(store):
    spec = "{'a': train, 'b': np.array([1]), 'f': mean_absolute_error}"
    resolved = resolve_spec(spec, store)
    assert resolved.value["a"] is store.get("train")
    assert isinstance(resolved.value["b"], np.ndarray)
    assert callable(resolved.value["f"])
    assert resolved.source.handles == {"train"}


def test_call_source(store):
    args, kwargs, source = resolve_call(["train", 1], {"sp": "x"}, store)
    assert (args, kwargs) == ([[1, 2], 1], {"sp": "x"})
    assert source.code == "train, 1, sp='x'"


@pytest.mark.parametrize("start", ["", "\n"])
def test_spec_can_be_a_block_that_imports_from_other_libraries(store, start):
    spec = start + (
        "from sklearn.linear_model import HuberRegressor\n"
        "return make_reduction(HuberRegressor(), window_length=3)"
    )
    resolved = resolve({"$spec": spec}, store)
    assert type(resolved.value.estimator).__name__ == "HuberRegressor"


def test_keywords_that_are_not_python_names_are_written_as_a_dictionary(store):
    kwargs = {"deep": True, "capability:pred_int": False, "class": 1}
    _, named, source = resolve_call([], kwargs, store)
    assert named == kwargs
    assert source.code == "deep=True, **{'capability:pred_int': False, 'class': 1}"
