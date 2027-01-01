"""Every public sktime name can be found, used and imported."""

import pytest

from sktime_mcp.registry.namespace import (
    UnknownNameError,
    find,
    find_function,
    import_line,
    public_index,
    registered_objects,
)


def _runs(line: str, name: str):
    namespace = {}
    exec(line, namespace)
    return namespace[name]


def test_every_registered_object_has_a_working_import():
    for name, cls in registered_objects().items():
        assert _runs(import_line(name), name) is cls


def test_every_public_name_is_reachable():
    """By its short name, or by dotted path where sktime reuses a name."""
    assert len(public_index()) > 900
    for name, entries in public_index().items():
        for module, obj in entries:
            assert find(name if len(entries) == 1 else f"{module}.{name}")[1] is obj


def test_ambiguous_name_lists_the_paths():
    with pytest.raises(UnknownNameError, match="sktime.forecasting.model_evaluation.evaluate"):
        find("evaluate")


def test_unknown_name_suggests_close_ones():
    with pytest.raises(UnknownNameError, match="temporal_train_test_split"):
        find("temporal_train_tests_split")


@pytest.mark.parametrize("path", ["os.system", "sktime.os.system", "sktime.datasets._data_io.os"])
def test_only_sktime_is_reachable(path):
    with pytest.raises(UnknownNameError):
        find(path)


def test_class_is_not_a_function():
    with pytest.raises(UnknownNameError, match="instantiate"):
        find_function("NaiveForecaster")


def test_sklearn_imports_are_real():
    for name in ("HistGradientBoostingRegressor", "LinearRegression", "RBF"):
        line = import_line(name)
        if line:
            exec(line, {})
    assert import_line("HistGradientBoostingRegressor").startswith("from sklearn.ensemble import")
