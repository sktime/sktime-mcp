"""Version compatibility and restoration of craft's temporary namespace."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
import sktime.registry
import sktime.registry._craft as craft_module

from sktime_mcp.runtime.executor import _craft_with_libraries


def test_modern_craft_does_not_patch_registry():
    original = craft_module.all_estimators
    instance = _craft_with_libraries("CurveFitForecaster(function=np.exp)")
    assert instance.get_params()["function"] is np.exp
    assert craft_module.all_estimators is original


def test_legacy_craft_restores_registry_on_error(monkeypatch):
    original = craft_module.all_estimators

    def legacy_craft(spec):
        namespace = dict(craft_module.all_estimators())
        assert namespace["np"] is np
        raise ValueError("invalid constructor")

    monkeypatch.setattr(sktime.registry, "craft", legacy_craft)
    with pytest.raises(ValueError, match="invalid constructor"):
        _craft_with_libraries("bad")
    assert craft_module.all_estimators is original


def test_legacy_craft_calls_are_serialized_and_restore_cached_list(monkeypatch):
    started, release = Event(), Event()
    registry_list = [("known", object)]

    def original(*args, **kwargs):
        return registry_list

    monkeypatch.setattr(craft_module, "all_estimators", original)

    def legacy_craft(spec):
        if spec == "first":
            started.set()
            assert release.wait(5)
        return dict(craft_module.all_estimators())["np"]

    monkeypatch.setattr(sktime.registry, "craft", legacy_craft)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_craft_with_libraries, "first")
        assert started.wait(5)
        second = pool.submit(_craft_with_libraries, "second")
        release.set()
        assert first.result(timeout=5) is second.result(timeout=5) is np

    assert craft_module.all_estimators is original
    assert registry_list == [("known", object)]
