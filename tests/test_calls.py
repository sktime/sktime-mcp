"""How calls are recorded, and what comes back from them."""

import json
import threading
import time
import warnings

import numpy as np
import pandas as pd
import pytest

from sktime_mcp.core import calls
from sktime_mcp.core.history import get_history
from sktime_mcp.core.jobs import JobManager, JobStatus
from sktime_mcp.core.results import describe_index, show, to_json
from sktime_mcp.core.store import get_store


def test_change_through_another_handle_of_the_object_is_exported():
    calls.call_function("load_airline", assign_to="y")
    calls.instantiate("NaiveForecaster()", "model")
    calls.call_method("model", "fit", ["y"], {"fh": [1]}, assign_to="fitted")
    assert get_store().get("fitted") is get_store().get("model")
    calls.call_method("model", "update", ["y"])
    code, _ = get_history().script_for("fitted")
    assert "model.update(y)" in code


def test_result_may_have_the_name_of_the_function():
    calls.call_function("load_airline", assign_to="y")
    calls.call_function("check_is_scitype", ["y", "Series"], assign_to="check_is_scitype")
    calls.call_function("check_is_scitype", ["y", {"$value": "Series"}], assign_to="again")
    calls.call_method("y", "equals", ["check_is_scitype"], assign_to="same")
    for name in ("again", "same"):
        namespace = {}
        exec(get_history().script_for(name)[0], namespace)
        assert namespace[name] == get_store().get(name)


def test_failed_job_keeps_the_whole_response():
    manager = JobManager()
    response = {"success": False, "error": "no numba", "hint": "pip install numba"}
    job = manager.get_job(manager.start(lambda: response, job_type="call_method"))
    for _ in range(100):
        if job.status is JobStatus.FAILED:
            break
        time.sleep(0.02)
    assert job.error == "no numba"
    assert job.result == response


def test_warnings_of_background_jobs_stay_out_of_other_calls():
    started, warned = threading.Event(), threading.Event()

    def job():
        started.wait(5)
        warnings.warn("from the job", UserWarning, stacklevel=1)
        warned.set()
        return {"success": True}

    def call():
        started.set()
        assert warned.wait(5)
        warnings.warn("from the call", UserWarning, stacklevel=1)
        return {"success": True}

    JobManager().start(job, job_type="call_method")
    assert calls.guarded(call)["warnings"] == ["UserWarning: from the call"]


@pytest.mark.parametrize(
    "value",
    [
        np.longdouble(1),
        np.array([1], dtype="longdouble"),
        np.array(float("nan")),
        np.array(np.datetime64("2020-01-01")),
    ],
)
def test_unusual_numbers_become_json(value):
    json.dumps([show(value), to_json(value)], allow_nan=False)


def test_level_sizes_of_a_subset_count_only_its_own_labels():
    index = pd.MultiIndex.from_product([["a", "b"], range(4), range(6)])
    frame = pd.DataFrame({"y": range(48)}, index=index)
    assert describe_index(frame.index)["level_sizes"] == [2, 4, 6]
    assert describe_index(frame.loc[["a"]].index)["level_sizes"] == [1, 4, 6]
