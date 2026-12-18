"""Tests for the plot_series_tool."""

import base64
import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from sktime_mcp.runtime.executor import get_executor
from sktime_mcp.tools.plotting import (
    _coerce_indices,
    _reconcile_labels,
    plot_series_tool,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clean_handles():
    """Clear data handles before and after each test."""
    executor = get_executor()
    executor._data_handles.clear()
    yield
    executor._data_handles.clear()


def _register_series(handle_id: str, series: pd.Series) -> None:
    """Register a series under the given handle in the executor."""
    executor = get_executor()
    executor._data_handles[handle_id] = {"y": series}


def _make_airline_like(n: int = 24) -> pd.Series:
    """Create a small airline-like monthly series."""
    idx = pd.date_range("2020-01", periods=n, freq="MS")
    return pd.Series(range(100, 100 + n), index=idx, name="Passengers")


# ---------------------------------------------------------------------------
# Unit tests — helper functions
# ---------------------------------------------------------------------------


class TestReconcileLabels:
    def test_none_returns_none(self):
        assert _reconcile_labels(None, 3) is None

    def test_matching_length(self):
        labels = ["a", "b", "c"]
        assert _reconcile_labels(labels, 3) == ["a", "b", "c"]

    def test_too_few_labels_padded(self):
        result = _reconcile_labels(["train"], 3)
        assert len(result) == 3
        assert result[0] == "train"
        assert result[1] == "Series 1"
        assert result[2] == "Series 2"

    def test_too_many_labels_truncated(self):
        result = _reconcile_labels(["a", "b", "c", "d"], 2)
        assert result == ["a", "b"]


class TestCoerceIndices:
    def test_uniform_datetime_no_change(self):
        s1 = _make_airline_like(12)
        s2 = _make_airline_like(12)
        result = _coerce_indices([s1, s2])
        assert all(isinstance(s.index, pd.DatetimeIndex) for s in result)

    def test_mixed_period_datetime_coerced(self):
        dt_series = _make_airline_like(12)
        period_series = dt_series.copy()
        period_series.index = dt_series.index.to_period("M")
        result = _coerce_indices([dt_series, period_series])
        assert all(isinstance(s.index, pd.DatetimeIndex) for s in result)


# ---------------------------------------------------------------------------
# Integration tests — plot_series_tool
# ---------------------------------------------------------------------------


class TestPlotSeriesTool:
    """Integration tests for the full plot_series_tool."""

    def test_handle_not_found(self):
        result = plot_series_tool(data_handles=["nonexistent"])
        assert result["success"] is False
        assert "not found" in result["error"]
        assert "available_handles" in result

    def test_empty_data_handles(self):
        result = plot_series_tool(data_handles=[])
        assert result["success"] is False
        assert "at least one" in result["error"]

    def test_unsupported_format(self):
        _register_series("s1", _make_airline_like())
        result = plot_series_tool(data_handles=["s1"], image_format="bmp")
        assert result["success"] is False
        assert "Unsupported image format" in result["error"]

    def test_single_series_base64(self):
        _register_series("train", _make_airline_like())
        result = plot_series_tool(data_handles=["train"])
        assert result["success"] is True
        assert "image_base64" in result
        # Verify it's valid base64
        raw = base64.b64decode(result["image_base64"])
        assert len(raw) > 0

    def test_single_series_metadata(self):
        _register_series("train", _make_airline_like())
        result = plot_series_tool(
            data_handles=["train"],
            title="Test Plot",
            figsize=[8, 4],
            dpi=100,
        )
        assert result["success"] is True
        assert result["n_series"] == 1
        assert result["figsize"] == [8, 4]
        assert result["dpi"] == 100
        assert result["image_format"] == "png"

    def test_multiple_series(self):
        _register_series("s1", _make_airline_like(12))
        _register_series("s2", _make_airline_like(12))
        result = plot_series_tool(
            data_handles=["s1", "s2"],
            labels=["Train", "Test"],
        )
        assert result["success"] is True
        assert result["n_series"] == 2
        assert result["labels_used"] == ["Train", "Test"]

    def test_save_to_file(self):
        _register_series("s1", _make_airline_like())
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "test_plot.png"
            result = plot_series_tool(
                data_handles=["s1"],
                path=str(out_path),
            )
            assert result["success"] is True
            assert result["path"] == str(out_path)
            assert out_path.exists()
            assert out_path.stat().st_size > 0

    def test_save_svg_format(self):
        _register_series("s1", _make_airline_like())
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "test_plot.svg"
            result = plot_series_tool(
                data_handles=["s1"],
                path=str(out_path),
                image_format="svg",
            )
            assert result["success"] is True
            assert result["image_format"] == "svg"

    def test_label_mismatch_handled(self):
        """Labels that don't match series count should not crash."""
        _register_series("s1", _make_airline_like())
        _register_series("s2", _make_airline_like())
        # Fewer labels than series
        result = plot_series_tool(
            data_handles=["s1", "s2"],
            labels=["Only One"],
        )
        assert result["success"] is True
        assert len(result["labels_used"]) == 2

    def test_custom_axis_labels(self):
        _register_series("s1", _make_airline_like())
        result = plot_series_tool(
            data_handles=["s1"],
            x_label="Date",
            y_label="Passengers (thousands)",
            title="Airline Traffic",
        )
        assert result["success"] is True

    def test_markers_param(self):
        _register_series("s1", _make_airline_like(12))
        result = plot_series_tool(
            data_handles=["s1"],
            markers="o",
        )
        assert result["success"] is True

    def test_mixed_handles_partial_missing(self):
        """When some handles exist and some don't, report all missing."""
        _register_series("real", _make_airline_like())
        result = plot_series_tool(data_handles=["real", "fake1", "fake2"])
        assert result["success"] is False
        assert "fake1" in result["error"]
        assert "fake2" in result["error"]

    @pytest.mark.parametrize(
        "bad_figsize",
        [
            [],
            [5],
            [8, 4, 2],
            [0, 5],
            [-1, 4],
            [4, -2],
            [True, 4],
            [4, False],
            ["8", "4"],
            "84",
            [float("nan"), 4],
            [4, float("inf")],
            [10**400, 4],
        ],
    )
    def test_invalid_figsize_rejected_without_leaking_figures(self, bad_figsize):
        """Invalid figsize returns a structured error before creating any figure."""
        import matplotlib.pyplot as plt

        plt.close("all")
        _register_series("s1", _make_airline_like())
        result = plot_series_tool(data_handles=["s1"], figsize=bad_figsize)
        assert result["success"] is False
        assert "figsize" in result["error"].lower()
        assert plt.get_fignums() == []

    def test_no_leaked_figures_on_success_or_savefig_error(self, tmp_path, monkeypatch):
        """Matplotlib figures are closed on both valid calls and save failures."""
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        plt.close("all")
        _register_series("s1", _make_airline_like())

        ok_result = plot_series_tool(data_handles=["s1"], figsize=[8, 4])
        assert ok_result["success"] is True
        assert plt.get_fignums() == []

        missing_parent_path = tmp_path / "missing_subdir" / "plot.png"
        subdir_result = plot_series_tool(
            data_handles=["s1"],
            figsize=[8, 4],
            path=str(missing_parent_path),
        )
        assert subdir_result["success"] is True, subdir_result
        assert missing_parent_path.exists()
        assert plt.get_fignums() == []

        def _fail_savefig(self, *args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(Figure, "savefig", _fail_savefig)
        err_path = tmp_path / "err_plot.png"
        err_result = plot_series_tool(
            data_handles=["s1"],
            figsize=[8, 4],
            path=str(err_path),
        )
        assert err_result["success"] is False
        assert "disk full" in err_result["error"]
        assert not err_path.exists()
        assert plt.get_fignums() == []

    def test_save_expands_tilde_and_creates_parent_dirs(self, tmp_path, monkeypatch):
        """path with ~ and missing parent directories is expanded and created cleanly."""
        home_dir = tmp_path / "fake_home"
        home_dir.mkdir()
        monkeypatch.setenv("HOME", str(home_dir))
        monkeypatch.setenv("USERPROFILE", str(home_dir))
        monkeypatch.chdir(tmp_path)
        _register_series("s1", _make_airline_like())

        result = plot_series_tool(
            data_handles=["s1"],
            path="~/nested/plots/out.png",
        )
        assert result["success"] is True, result
        expected = (home_dir / "nested" / "plots" / "out.png").resolve()
        assert result["path"] == str(expected)
        assert result["overwritten"] is False
        assert expected.exists()
        assert not (tmp_path / "~").exists()

    def test_save_refuses_overwrite_unless_enabled(self, tmp_path):
        """Existing output file is refused unless overwrite=True."""
        import matplotlib.pyplot as plt

        plt.close("all")
        _register_series("s1", _make_airline_like())
        out_path = tmp_path / "existing.png"
        out_path.write_bytes(b"original-bytes")

        refused = plot_series_tool(data_handles=["s1"], path=str(out_path))
        assert refused["success"] is False
        assert "already exists" in refused["error"]
        assert out_path.read_bytes() == b"original-bytes"
        assert plt.get_fignums() == []

        allowed = plot_series_tool(data_handles=["s1"], path=str(out_path), overwrite=True)
        assert allowed["success"] is True, allowed
        assert allowed["overwritten"] is True
        assert out_path.read_bytes().startswith(b"\x89PNG")

    def test_extra_and_missing_labels_emit_warnings(self):
        """Label mismatches surface explicit warnings instead of silently truncating or padding."""
        _register_series("s1", _make_airline_like())
        _register_series("s2", _make_airline_like())

        res_extra = plot_series_tool(
            data_handles=["s1", "s2"],
            labels=["Train", "Test", "UnusedExtra"],
        )
        assert res_extra["success"] is True, res_extra
        assert res_extra["labels_used"] == ["Train", "Test"]
        assert "warnings" in res_extra
        assert any("truncated" in w and "UnusedExtra" in w for w in res_extra["warnings"])

        res_few = plot_series_tool(
            data_handles=["s1", "s2"],
            labels=["OnlyOne"],
        )
        assert res_few["success"] is True, res_few
        assert res_few["labels_used"] == ["OnlyOne", "Series 1"]
        assert "warnings" in res_few
        assert any("padded" in w for w in res_few["warnings"])

    def test_save_rejects_empty_and_directory_paths(self, tmp_path):
        """Empty strings and existing directories are rejected without leaking figures."""
        import matplotlib.pyplot as plt

        plt.close("all")
        _register_series("s1", _make_airline_like())

        empty_res = plot_series_tool(data_handles=["s1"], path="   ")
        assert empty_res["success"] is False
        assert "non-empty string" in empty_res["error"]

        dir_res = plot_series_tool(data_handles=["s1"], path=str(tmp_path))
        assert dir_res["success"] is False
        assert "directory" in dir_res["error"]
        assert plt.get_fignums() == []

    def test_save_rejects_unknown_user_path(self):
        """Unknown-user paths return a structured error without uncaught RuntimeError."""
        import matplotlib.pyplot as plt

        plt.close("all")
        _register_series("s1", _make_airline_like())

        unknown_user_res = plot_series_tool(
            data_handles=["s1"],
            path="~__nonexistent_user__/plot.png",
        )
        assert unknown_user_res["success"] is False
        assert "Invalid path" in unknown_user_res["error"]
        assert plt.get_fignums() == []

    def test_save_rejects_trailing_separator_path(self, tmp_path):
        """Nonexistent paths ending with a directory separator are rejected cleanly."""
        import matplotlib.pyplot as plt

        plt.close("all")
        _register_series("s1", _make_airline_like())

        trailing_dir = tmp_path / "newdir"
        trailing_res = plot_series_tool(
            data_handles=["s1"],
            path=f"{trailing_dir}/",
        )
        assert trailing_res["success"] is False
        assert "Specify a file path" in trailing_res["error"]
        assert not trailing_dir.exists()
        assert plt.get_fignums() == []

    def test_save_refuses_intervening_file_race_when_overwrite_false(self, tmp_path, monkeypatch):
        """Exclusive create blocks an intervening file even if exists() returned False."""
        import matplotlib.pyplot as plt

        plt.close("all")
        _register_series("s1", _make_airline_like())
        out_path = tmp_path / "raced.png"
        out_path.write_bytes(b"concurrent-bytes")
        target_resolved = out_path.resolve()
        orig_exists = Path.exists

        def _fake_exists(self):
            if self == target_resolved:
                return False
            return orig_exists(self)

        monkeypatch.setattr(Path, "exists", _fake_exists)

        raced = plot_series_tool(data_handles=["s1"], path=str(out_path))
        assert raced["success"] is False
        assert "already exists" in raced["error"]
        assert out_path.read_bytes() == b"concurrent-bytes"
        assert plt.get_fignums() == []
