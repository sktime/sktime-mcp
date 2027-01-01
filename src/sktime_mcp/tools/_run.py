"""Run a tool's work now, or in the background."""

from collections.abc import Callable
from typing import Any

from sktime_mcp.core.calls import guarded
from sktime_mcp.core.jobs import get_job_manager


def execute(
    work: Callable[[], dict[str, Any]], *, run_async: bool, job_type: str, description: str
) -> dict[str, Any]:
    """Return the response of ``work``, or the id of the job that runs it."""
    if not run_async:
        return guarded(work)
    # Warnings are collected per process, so a job leaves them in the server log.
    job_id = get_job_manager().start(
        lambda: guarded(work, collect=False), job_type=job_type, description=description
    )
    return {"success": True, "job_id": job_id, "status": "running"}
