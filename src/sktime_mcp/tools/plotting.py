"""
Visualization tool for sktime MCP.

Plots one or more time series using sktime's native plotting utilities,
returning the result as a saved file or a base64-encoded image string.
"""

import base64
import contextlib
import io
import logging
import math
import os
from collections.abc import Sequence
from numbers import Real
from pathlib import Path
from typing import Any

import pandas as pd

from sktime_mcp.runtime.executor import get_executor

logger = logging.getLogger(__name__)

# Default plot dimensions
_DEFAULT_FIGSIZE = (12, 6)
_DEFAULT_DPI = 150
_SUPPORTED_FORMATS = {"png", "svg", "webp"}


def _resolve_series(
    handle: str,
    executor: Any,
) -> pd.Series | pd.DataFrame:
    """Resolve a data handle to a pandas Series/DataFrame.

    Raises KeyError if the handle is not found.
    """
    if handle not in executor._data_handles:
        raise KeyError(handle)
    return executor._data_handles[handle]["y"]


def _coerce_indices(series_list: list) -> list:
    """Coerce mixed PeriodIndex / DatetimeIndex / string Index to DatetimeIndex.

    Modifies the series **in-place** and returns the same list.
    """
    has_period = any(isinstance(s.index, pd.PeriodIndex) for s in series_list)
    has_datetime = any(isinstance(s.index, pd.DatetimeIndex) for s in series_list)
    has_string = any(
        type(s.index).__name__ == "Index" and pd.api.types.is_string_dtype(s.index)
        for s in series_list
    )

    mixed = sum([has_period, has_datetime, has_string]) > 1
    if not mixed:
        return series_list

    logger.info("Coercing mixed index types to DatetimeIndex for plotting")
    for i, s in enumerate(series_list):
        try:
            if isinstance(s.index, pd.PeriodIndex):
                series_list[i] = s.copy()
                series_list[i].index = s.index.to_timestamp()
            elif not isinstance(s.index, pd.DatetimeIndex):
                series_list[i] = s.copy()
                series_list[i].index = pd.to_datetime(s.index)
        except Exception as e:
            logger.warning("Failed to coerce index for series %d: %s", i, e)

    return series_list


def _reconcile_labels(
    labels: list[str] | None,
    n_series: int,
) -> list[str] | None:
    """Return a label list that exactly matches *n_series*.

    - If *labels* is ``None``, returns ``None`` (sktime will auto-label).
    - If the lengths match, returns *labels* unchanged.
    - If they differ, pads with ``"Series N"`` or truncates, and logs a warning.
    """
    if labels is None:
        return None
    if len(labels) == n_series:
        return labels

    logger.warning(
        "Label count (%d) does not match series count (%d); adjusting.",
        len(labels),
        n_series,
    )
    if len(labels) < n_series:
        return labels + [f"Series {i}" for i in range(len(labels), n_series)]
    return labels[:n_series]


def _validate_figsize(
    figsize: Any,
) -> tuple[tuple[int | float, int | float], str | None]:
    """Validate and normalize *figsize* to a ``(width, height)`` pair."""
    if figsize is None:
        return _DEFAULT_FIGSIZE, None
    if isinstance(figsize, (str, bytes, bytearray)) or not isinstance(figsize, Sequence):
        return (
            _DEFAULT_FIGSIZE,
            f"figsize must be a [width, height] sequence of two positive numbers, got {figsize!r}.",
        )
    if len(figsize) != 2:
        return (
            _DEFAULT_FIGSIZE,
            f"figsize must contain exactly two values [width, height], got {len(figsize)} ({figsize!r}).",
        )
    width, height = figsize
    for label, value in (("width", width), ("height", height)):
        try:
            is_valid = (
                not isinstance(value, bool)
                and isinstance(value, Real)
                and math.isfinite(value)
                and value > 0
            )
        except OverflowError:
            is_valid = False
        if not is_valid:
            return (
                _DEFAULT_FIGSIZE,
                f"figsize {label} must be a positive finite number, got {value!r}.",
            )
    return (width, height), None


def plot_series_tool(
    data_handles: list[str],
    labels: list[str] | None = None,
    title: str | None = None,
    path: str | None = None,
    figsize: list[float] | None = None,
    dpi: int | None = None,
    markers: str | list[str] | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    image_format: str = "png",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Plot one or more time series natively.

    Parameters
    ----------
    data_handles : list of str
        List of data handle IDs to plot (e.g. train, test, forecasts).
    labels : list of str, optional
        Labels for each series. If the count does not match the number
        of data handles, labels are padded or truncated and a warning is
        included in ``warnings``.
    title : str, optional
        Title of the plot.
    path : str, optional
        Path to save the plot (supports ``~`` expansion and creates missing
        parent directories). If not provided, returns base64 encoded image.
    figsize : list of float, optional
        Figure size as ``[width, height]`` in inches. Default ``[12, 6]``.
    dpi : int, optional
        Resolution in dots per inch. Default ``150``.
    markers : str or list of str, optional
        Marker style(s) for data points (e.g. ``"o"``, ``[".", "x"]``).
        Passed through to ``sktime.utils.plotting.plot_series``.
    x_label : str, optional
        Custom label for the x-axis.
    y_label : str, optional
        Custom label for the y-axis.
    image_format : str, optional
        Image output format: ``"png"`` (default), ``"svg"``, or ``"webp"``.
    overwrite : bool, optional
        If True, overwrite an existing file at ``path``. Default False.

    Returns
    -------
    dict
        Dictionary containing success status, path or base64 string,
        plot metadata (``n_series``, ``labels_used``, ``figsize``,
        ``dpi``), ``overwritten`` (when ``path`` is given), and optional
        ``warnings``.
    """
    # --- validate image format ---------------------------------------------
    fmt = image_format.lower()
    if fmt not in _SUPPORTED_FORMATS:
        return {
            "success": False,
            "error": (
                f"Unsupported image format '{image_format}'. "
                f"Choose from: {sorted(_SUPPORTED_FORMATS)}"
            ),
        }

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sktime.utils.plotting import plot_series
    except ImportError:
        return {
            "success": False,
            "error": "matplotlib and sktime plotting utils are required.",
        }

    if not data_handles:
        return {
            "success": False,
            "error": "data_handles must contain at least one data handle ID.",
        }

    # dpi=0 previously slipped through (falsy -> default 150) while dpi=-100
    # errored — reject all non-positive dpi consistently (N-20).
    if dpi is not None and dpi <= 0:
        return {
            "success": False,
            "error": f"dpi must be a positive integer, got {dpi}.",
        }

    effective_figsize, figsize_error = _validate_figsize(figsize)
    if figsize_error is not None:
        return {
            "success": False,
            "error": figsize_error,
        }

    abs_path: Path | None = None
    existed = False
    if path is not None:
        if not isinstance(path, str) or not path.strip():
            return {
                "success": False,
                "error": "Invalid path: path must be a non-empty string.",
            }
        path_seps = tuple(s for s in (os.sep, os.altsep, "/") if s)
        if path.endswith(path_seps):
            return {
                "success": False,
                "error": f"Path is a directory: '{path}'. Specify a file path.",
                "path": path,
            }
        try:
            abs_path = Path(path).expanduser().resolve()
            is_dir = abs_path.is_dir()
            existed = abs_path.exists()
        except (RuntimeError, OSError, ValueError) as exc:
            return {
                "success": False,
                "error": f"Invalid path '{path}': {exc}",
            }
        if is_dir:
            return {
                "success": False,
                "error": f"Path is a directory: '{abs_path}'. Specify a file path.",
                "path": str(abs_path),
            }
        if existed and not overwrite:
            return {
                "success": False,
                "error": (
                    f"File already exists: '{abs_path}'. "
                    "Pass overwrite=true to replace it, or choose a different path."
                ),
                "path": str(abs_path),
            }

    executor = get_executor()

    # --- resolve data handles -----------------------------------------------
    series_to_plot: list = []
    missing: list[str] = []

    for handle in data_handles:
        try:
            series_to_plot.append(_resolve_series(handle, executor))
        except KeyError:
            missing.append(handle)

    if missing:
        evicted = [h for h in missing if h in executor._evicted_data]
        detail = f"Data handle(s) not found: {missing}"
        if evicted:
            detail += f" (evicted under the handle limit: {evicted}; reload the source)"
        return {
            "success": False,
            "error": detail,
            **executor.summarize_available_handles(),
        }

    # --- prepare plotting args ---------------------------------------------
    fig = None
    before_figs = set(plt.get_fignums())
    try:
        series_to_plot = _coerce_indices(series_to_plot)
        warnings_list: list[str] = []
        n_series = len(series_to_plot)
        if labels is not None:
            if len(labels) > n_series:
                dropped = labels[n_series:]
                warnings_list.append(
                    f"Received {len(labels)} labels for {n_series} series; "
                    f"truncated extra labels: {dropped}."
                )
            elif len(labels) < n_series:
                warnings_list.append(
                    f"Received {len(labels)} labels for {n_series} series; "
                    "padded remaining series with default labels."
                )
        labels = _reconcile_labels(labels, n_series)

        effective_dpi = dpi if dpi else _DEFAULT_DPI

        # Build kwargs for plot_series
        plot_kwargs: dict[str, Any] = {}
        if markers is not None:
            plot_kwargs["markers"] = markers

        fig, ax = plot_series(
            *series_to_plot,
            labels=labels,
            **plot_kwargs,
        )

        # Resize figure after creation (plot_series creates its own figure)
        fig.set_size_inches(effective_figsize)
        fig.set_dpi(effective_dpi)

        if title:
            ax.set_title(title)
        if x_label:
            ax.set_xlabel(x_label)
        if y_label:
            ax.set_ylabel(y_label)

        # --- output ---------------------------------------------------------
        result: dict[str, Any] = {
            "success": True,
            "n_series": len(series_to_plot),
            "labels_used": labels or [f"Series {i}" for i in range(len(series_to_plot))],
            "figsize": list(effective_figsize),
            "dpi": effective_dpi,
            "image_format": fmt,
        }
        if warnings_list:
            result["warnings"] = warnings_list

        if abs_path is not None:
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            if overwrite:
                fig.savefig(abs_path, format=fmt, bbox_inches="tight", dpi=effective_dpi)
            else:
                created = False
                try:
                    with abs_path.open("xb") as fh:
                        created = True
                        fig.savefig(
                            fh,
                            format=fmt,
                            bbox_inches="tight",
                            dpi=effective_dpi,
                        )
                except FileExistsError:
                    if created:
                        with contextlib.suppress(OSError):
                            abs_path.unlink(missing_ok=True)
                        raise
                    return {
                        "success": False,
                        "error": (
                            f"File already exists: '{abs_path}'. "
                            "Pass overwrite=true to replace it, or choose a different path."
                        ),
                        "path": str(abs_path),
                    }
                except Exception:
                    if created:
                        with contextlib.suppress(OSError):
                            abs_path.unlink(missing_ok=True)
                    raise
            result["path"] = str(abs_path)
            result["overwritten"] = False if not overwrite else existed
        else:
            buf = io.BytesIO()
            fig.savefig(buf, format=fmt, bbox_inches="tight", dpi=effective_dpi)
            buf.seek(0)
            result["image_base64"] = base64.b64encode(buf.read()).decode("utf-8")

        return result

    except Exception as e:
        logger.exception("Error plotting series")
        return {
            "success": False,
            "error": str(e),
            "error_type": type(e).__name__,
        }
    finally:
        if fig is not None:
            plt.close(fig)
        for fig_num in set(plt.get_fignums()) - before_figs:
            plt.close(fig_num)
