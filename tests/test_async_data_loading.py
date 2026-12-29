"""
Test async data loading tool (Issue #6).

Verifies that load_data_source_async_tool schedules data loading
as a background job and resolves to a valid data_handle.
"""

import asyncio
import sys
import unittest

import pandas as pd

sys.path.insert(0, "src")

from sktime_mcp.runtime.executor import Executor, get_executor
from sktime_mcp.runtime.jobs import JobStatus, get_job_manager
from sktime_mcp.tools.data_tools import load_data_source_tool


class TestAsyncDataLoadingTool(unittest.TestCase):
    """Test the tool-level function returns a job_id."""

    def test_returns_job_id(self):
        """Async load returns a job_id immediately when called under a running loop."""
        config = {
            "type": "pandas",
            "data": {"date": ["2020-01", "2020-02", "2020-03"], "value": [10, 20, 30]},
            "time_column": "date",
            "target_column": "value",
        }
        job_manager = get_job_manager()

        async def _run():
            result = load_data_source_tool(config, run_async=True)
            # Let the scheduled job finish before the loop closes.
            for _ in range(200):
                job = job_manager.get_job(result["job_id"])
                if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                    break
                await asyncio.sleep(0.05)
            return result, job

        result, job = asyncio.run(_run())
        self.assertTrue(result["success"])
        self.assertIn("job_id", result)
        self.assertEqual(result["status"], "running")
        self.assertEqual(result["source_type"], "pandas")
        self.assertIs(job.status, JobStatus.COMPLETED)


class TestAsyncDataLoadingExecutor(unittest.TestCase):
    """Test the executor-level async method directly."""

    def test_async_load_completes(self):
        """Async load should complete and produce a data_handle."""
        executor = get_executor()

        config = {
            "type": "pandas",
            "data": {"date": ["2020-01", "2020-02", "2020-03"], "value": [10, 20, 30]},
            "time_column": "date",
            "target_column": "value",
        }
        result = asyncio.run(executor.load_data_source_async(config))
        self.assertTrue(result["success"])
        self.assertIn("data_handle", result)

    def test_job_resolves_to_data_handle(self):
        """Job result should contain the data_handle."""
        executor = get_executor()
        job_manager = get_job_manager()

        config = {
            "type": "pandas",
            "data": {"date": ["2020-01", "2020-02", "2020-03"], "value": [10, 20, 30]},
            "time_column": "date",
            "target_column": "value",
        }
        asyncio.run(executor.load_data_source_async(config))

        # find the most recent data_loading job
        jobs = job_manager.list_jobs()
        data_jobs = [j for j in jobs if j.job_type == "data_loading"]
        self.assertTrue(len(data_jobs) > 0)

        latest = data_jobs[0]
        self.assertEqual(latest.status, JobStatus.COMPLETED)
        self.assertIsNotNone(latest.result)
        self.assertIn("data_handle", latest.result)

    def test_data_handle_usable(self):
        """Data handle from async load should work for fit_predict."""
        executor = get_executor()

        config = {
            "type": "pandas",
            "data": {"date": ["2020-01", "2020-02", "2020-03"], "value": [10, 20, 30]},
            "time_column": "date",
            "target_column": "value",
        }
        result = asyncio.run(executor.load_data_source_async(config))
        handle = result["data_handle"]

        # verify the handle exists
        self.assertIn(handle, executor._data_handles)

    def test_reports_the_same_changes_as_a_foreground_load(self):
        """Rows that auto-format removed or filled must be reported in the background too."""
        executor = get_executor()
        config = {
            "type": "pandas",
            "data": {
                "date": ["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-03", "2020-01-05"],
                "value": [10, 20, 21, None, 50],
            },
            "time_column": "date",
            "target_column": "value",
        }
        foreground = executor.load_data_source(config)
        background = asyncio.run(executor.load_data_source_async(config))

        self.assertEqual(background["changes_made"], foreground["changes_made"])
        self.assertEqual(background["changes_made"]["duplicates_removed"], 1)
        self.assertEqual(background["changes_made"]["gaps_filled"], 1)
        self.assertTrue(background["formatted"])

    def test_period_index_without_auto_format(self):
        """With auto-format off, both loads must store the same kind of index."""
        executor = Executor()
        executor._auto_format_enabled = False
        config = {
            "type": "pandas",
            "data": {"date": ["2020-01-01", "2020-02-01", "2020-03-01"], "value": [10, 20, 30]},
            "time_column": "date",
            "target_column": "value",
        }
        foreground = executor.load_data_source(config)
        background = asyncio.run(executor.load_data_source_async(config))

        for result in (foreground, background):
            y = executor._data_handles[result["data_handle"]]["y"]
            self.assertIsInstance(y.index, pd.PeriodIndex)
            self.assertNotIn("changes_made", result)


class TestAsyncDataLoadingErrors(unittest.TestCase):
    """Test error handling for async data loading."""

    def test_invalid_config(self):
        """Bad config should fail the job."""
        executor = get_executor()

        config = {"type": "nonexistent_source"}

        result = asyncio.run(executor.load_data_source_async(config))
        self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
