"""Background jobs."""

import threading
import time

import pytest

from sktime_mcp.core.jobs import JobManager, JobStatus, get_job_manager
from sktime_mcp.tools.job_tools import cancel_job_tool, check_job_status_tool, list_jobs_tool
from sktime_mcp.tools.load_data import load_data_tool
from sktime_mcp.tools.run_sktime import call_method_tool, instantiate_tool


def _wait(job_id, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = check_job_status_tool(job_id)
        if job["status"] not in ("pending", "running"):
            return job
        time.sleep(0.02)
    raise TimeoutError(job)


def test_background_fit_gives_the_same_model():
    load_data_tool(dataset="airline", assign_to="y")
    instantiate_tool("NaiveForecaster(sp=12)", "f")
    started = call_method_tool("f", "fit", ["y"], {"fh": [1]}, run_async=True)
    job = _wait(started["job_id"])
    assert job["status"] == "completed", job
    assert job["result"]["handle"] == "f"
    assert call_method_tool("f", "predict")["result"]["values"] == [417.0]


def test_failed_job_reports_the_error_without_a_traceback():
    instantiate_tool("NaiveForecaster()", "f")
    job = _wait(call_method_tool("f", "predict", run_async=True)["job_id"])
    assert job["status"] == "failed"
    assert "not been fitted" in job["error"]
    assert "Traceback" not in job["error"]


@pytest.fixture
def blocked():
    """A manager with one worker that is held up until released."""
    manager, release = JobManager(max_workers=1), threading.Event()

    def work():
        release.wait(20)
        return {"success": True}

    yield manager, work, release
    release.set()


def test_cancelled_job_drops_its_late_result(blocked):
    manager, work, release = blocked
    job_id = manager.start(work, job_type="t")
    while manager.get_job(job_id).status is not JobStatus.RUNNING:
        time.sleep(0.005)
    assert manager.cancel_job(job_id)
    release.set()
    manager._pool.shutdown(wait=True)
    job = manager.get_job(job_id)
    assert (job.status, job.result) == (JobStatus.CANCELLED, None)
    assert not manager.cancel_job(job_id)


def test_cancelled_waiting_job_never_runs(blocked):
    manager, work, release = blocked
    ran = []
    manager.start(work, job_type="t")
    waiting = manager.start(lambda: ran.append(1) or {"success": True}, job_type="t")
    assert manager.cancel_job(waiting)
    release.set()
    manager._pool.shutdown(wait=True)
    assert not ran


def test_list_is_paged_newest_first_and_has_no_results():
    manager = get_job_manager()
    ids = [manager.start(lambda: {"success": True}, job_type="t") for _ in range(5)]
    for job_id in ids:
        _wait(job_id)
    first, second = list_jobs_tool(limit=2), list_jobs_tool(limit=2, offset=2)
    shown = [j["job_id"] for j in first["jobs"] + second["jobs"]]
    assert shown == ids[::-1][:4]
    assert first["has_more"] and "result" not in first["jobs"][0]
    assert list_jobs_tool(status="COMPLETED")["total"] >= 5
    assert "Invalid status" in list_jobs_tool(status="nope")["error"]


def test_delete_finished_job():
    job_id = get_job_manager().start(lambda: {"success": True}, job_type="t")
    _wait(job_id)
    assert "delete=true" in cancel_job_tool(job_id)["error"]
    assert cancel_job_tool(job_id, delete=True)["success"]
    assert "not found" in check_job_status_tool(job_id)["error"]
