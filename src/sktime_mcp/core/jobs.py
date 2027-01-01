"""Background jobs: run a tool call in a thread and ask for its result later."""

import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

from sktime_mcp.redaction import RedactingFilter

logger = logging.getLogger(__name__)
logger.addFilter(RedactingFilter())

MAX_WORKERS = 4
JOB_THREADS = "sktime-mcp-job"


class JobStatus(Enum):
    """Status of a background job."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_ACTIVE = frozenset({JobStatus.PENDING, JobStatus.RUNNING})


@dataclass
class JobInfo:
    """A background job and, once it has finished, its result."""

    job_id: str
    job_type: str
    description: str
    created_at: datetime
    status: JobStatus = JobStatus.PENDING
    start_time: datetime | None = None
    end_time: datetime | None = None
    result: dict[str, Any] | None = None
    error: str | None = None

    @property
    def elapsed_time(self) -> float | None:
        """Seconds since the job started, or that it took."""
        if self.start_time is None:
            return None
        return ((self.end_time or datetime.now()) - self.start_time).total_seconds()

    def to_dict(self, include_result: bool = True) -> dict[str, Any]:
        """The job as JSON."""
        out = {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "description": self.description,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "elapsed_time": self.elapsed_time,
            "error": self.error,
        }
        if include_result:
            out["result"] = self.result
        return out


class JobManager:
    """Runs jobs in threads and keeps their records."""

    def __init__(self, max_workers: int = MAX_WORKERS):
        self.jobs: dict[str, JobInfo] = {}
        self.lock = threading.Lock()
        self._futures: dict[str, Future] = {}
        self._pool = ThreadPoolExecutor(max_workers, thread_name_prefix=JOB_THREADS)

    def start(
        self, work: Callable[[], dict[str, Any]], *, job_type: str, description: str = ""
    ) -> str:
        """Run ``work`` in the background and return the job's id at once."""
        job = JobInfo(str(uuid.uuid4()), job_type, description, datetime.now())
        with self.lock:
            self.jobs[job.job_id] = job
            self._futures[job.job_id] = self._pool.submit(self._run, job, work)
        return job.job_id

    def _run(self, job: JobInfo, work: Callable[[], dict[str, Any]]) -> None:
        with self.lock:
            if job.status is JobStatus.CANCELLED:
                return
            job.status, job.start_time = JobStatus.RUNNING, datetime.now()
        try:
            result = work()
        except Exception as e:
            logger.exception("Background job %s failed", job.job_id)
            result = {"success": False, "error": str(e)}
        with self.lock:
            self._futures.pop(job.job_id, None)
            # A cancelled job stays cancelled, and its late result is dropped.
            if job.status is JobStatus.CANCELLED:
                return
            # A failed result is kept as well, since it can hold a hint.
            job.end_time, job.result = datetime.now(), result
            if result.get("success"):
                job.status = JobStatus.COMPLETED
            else:
                job.status = JobStatus.FAILED
                job.error = str(result.get("error", "Unknown error"))

    def get_job(self, job_id: str) -> JobInfo | None:
        """The job with this id, or None."""
        with self.lock:
            return self.jobs.get(job_id)

    def list_jobs(
        self, status: JobStatus | None = None, limit: int | None = None, offset: int = 0
    ) -> list[JobInfo]:
        """Jobs from newest to oldest."""
        with self.lock:
            jobs = [j for j in self.jobs.values() if status is None or j.status is status]
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[offset:] if limit is None else jobs[offset : offset + limit]

    def count_jobs(self, status: JobStatus | None = None) -> int:
        """How many jobs have this status."""
        with self.lock:
            return sum(1 for j in self.jobs.values() if status is None or j.status is status)

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a job. Returns False if it is unknown or has already finished.

        A job that has not started never runs. Python cannot stop a call that is
        already running, so it finishes in the background and its result is dropped.
        """
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or job.status not in _ACTIVE:
                return False
            job.status, job.end_time = JobStatus.CANCELLED, datetime.now()
            future = self._futures.pop(job_id, None)
        if future is not None:
            future.cancel()
        return True

    def delete_job(self, job_id: str) -> bool:
        """Remove a job's record."""
        with self.lock:
            self._futures.pop(job_id, None)
            return self.jobs.pop(job_id, None) is not None

    def cleanup_old_jobs(self, max_age_hours: int = 24) -> int:
        """Remove jobs that finished more than ``max_age_hours`` ago. Active jobs stay."""
        if max_age_hours < 1:
            raise ValueError(f"max_age_hours must be >= 1, got {max_age_hours!r}")
        cutoff = datetime.now() - timedelta(hours=max_age_hours)
        with self.lock:
            old = [
                job_id
                for job_id, job in self.jobs.items()
                if job.status not in _ACTIVE and (job.end_time or job.created_at) <= cutoff
            ]
            for job_id in old:
                del self.jobs[job_id]
        return len(old)


_job_manager: JobManager | None = None


def get_job_manager() -> JobManager:
    """The job manager of this process."""
    global _job_manager
    if _job_manager is None:
        _job_manager = JobManager()
    return _job_manager
