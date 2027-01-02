"""Describe Python objects as JSON that a client can read.

Small results are shown in full. Large ones show their first and last rows, and
the whole object stays available under its handle.
"""

import base64
import io
import math
from typing import Any

MAX_ROWS = 100
MAX_COLUMNS = 50
MAX_ITEMS = 200
MAX_TEXT = 4000
_EDGE_ROWS = 10


def to_json(value: Any, depth: int = 0) -> Any:
    """Convert a value to JSON types. Containers are kept, other objects become text."""
    import numpy as np
    import pandas as pd

    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return value if len(value) <= MAX_TEXT else value[:MAX_TEXT] + "...[truncated]"
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        if isinstance(value, np.longdouble):  # item() would return the same type again
            return to_json(float(value), depth)
        return to_json(value.item(), depth) if value.dtype.kind in "biufUS" else str(value)
    if value is pd.NaT or value is pd.NA:
        return None
    if depth > 6:
        return _short(value)
    if isinstance(value, (pd.Series, pd.DataFrame, pd.Index, np.ndarray)):
        return preview(value) if depth <= 2 else _short(value)
    if isinstance(value, dict):
        items = list(value.items())
        out = {_label(k): to_json(v, depth + 1) for k, v in items[:MAX_ITEMS]}
        if len(items) > MAX_ITEMS:
            out["..."] = f"{len(items) - MAX_ITEMS} more entries"
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        out = [to_json(v, depth + 1) for v in items[:MAX_ITEMS]]
        if len(items) > MAX_ITEMS:
            out.append(f"... {len(items) - MAX_ITEMS} more items")
        return out
    return _short(value)


def _short(value: Any) -> str:
    """One line for an object that is not shown itself."""
    shape = getattr(value, "shape", None)
    # A class such as pd.DataFrame has the property itself as its shape.
    has_shape = shape is not None and not isinstance(value, type)
    if has_shape and hasattr(value, "dtype" if len(shape) == 1 else "ndim"):
        return f"<{type(value).__name__} of shape {tuple(shape)}>"
    text = str(value)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "...[truncated]"


def _label(key: Any) -> Any:
    """An index or column label as a JSON scalar."""
    if isinstance(key, tuple):
        return ", ".join(str(k) for k in key)
    return key if isinstance(key, (str, int)) and not isinstance(key, bool) else str(key)


def _labels(index: Any) -> list[Any]:
    """Index labels. Each label of a MultiIndex is a list with one entry per level."""
    import pandas as pd

    if isinstance(index, pd.MultiIndex):
        return [[_label(part) for part in key] for key in index]
    return [_label(key) for key in index]


def _cell(value: Any) -> Any:
    """A table cell. Nested series are named, not written out."""
    return _short(value) if hasattr(value, "shape") and value.shape else to_json(value, 3)


def preview(obj: Any) -> dict[str, Any]:
    """Values of a data container, with the middle left out when it is long."""
    import numpy as np
    import pandas as pd

    if isinstance(obj, np.ndarray):
        if obj.size <= MAX_ITEMS:
            return {"values": _cell_list(obj.tolist())}
        flat = obj.reshape(-1)[:_EDGE_ROWS]
        return {"first_values": [to_json(v, 3) for v in flat.tolist()], "total": int(obj.size)}
    if isinstance(obj, pd.Index):
        shown = obj[:MAX_ROWS]
        out: dict[str, Any] = {"values": _labels(shown)}
        return out if len(obj) <= MAX_ROWS else {**out, "total": len(obj)}

    total = len(obj)
    shown = obj if total <= MAX_ROWS else pd.concat([obj.iloc[:_EDGE_ROWS], obj.iloc[-_EDGE_ROWS:]])
    out = {"index": _labels(shown.index)}
    if isinstance(obj, pd.Series):
        out["values"] = [_cell(v) for v in shown.tolist()]
    else:
        frame = shown.iloc[:, :MAX_COLUMNS]
        out["columns"] = _labels(frame.columns)
        columns = [frame.iloc[:, i].tolist() for i in range(frame.shape[1])]
        out["rows"] = [[_cell(v) for v in row] for row in zip(*columns, strict=True)]
        if obj.shape[1] > MAX_COLUMNS:
            out["columns_total"] = obj.shape[1]
    if total > MAX_ROWS:
        out["rows_total"] = total
        out["note"] = f"First and last {_EDGE_ROWS} rows. The handle holds all {total}."
    return out


def _cell_list(value: Any) -> Any:
    return [_cell_list(v) for v in value] if isinstance(value, list) else to_json(value, 3)


def describe_index(index: Any) -> dict[str, Any]:
    """Type, range and frequency of an index."""
    import pandas as pd

    out: dict[str, Any] = {"type": type(index).__name__}
    if isinstance(index, pd.MultiIndex):
        out["levels"] = [None if n is None else str(n) for n in index.names]
        out["level_sizes"] = [len(level) for level in index.levels]
        return out
    if len(index):
        out["start"], out["end"] = _label(index[0]), _label(index[-1])
    if isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex)):
        out["freq"] = index.freqstr
    return out


def describe(obj: Any) -> dict[str, Any]:
    """Type and shape of an object, without its values. Cheap for any size of data."""
    import numpy as np
    import pandas as pd

    from sktime_mcp.core.store import is_sktime_object

    kind = type(obj)
    out: dict[str, Any] = {"type": f"{kind.__module__.split('.')[0]}.{kind.__qualname__}"}
    if kind.__module__ == "builtins":
        out["type"] = kind.__name__
    if isinstance(obj, (pd.Series, pd.DataFrame)):
        out["shape"] = list(obj.shape)
        if isinstance(obj, pd.Series):
            out["name"] = None if obj.name is None else _label(obj.name)
            out["dtype"] = str(obj.dtype)
        else:
            out["dtypes"] = {
                str(_label(c)): str(t) for c, t in list(obj.dtypes.items())[:MAX_COLUMNS]
            }
        out["index_info"] = describe_index(obj.index)
    elif isinstance(obj, np.ndarray):
        out["shape"], out["dtype"] = list(obj.shape), str(obj.dtype)
    elif is_sktime_object(obj):
        out["repr"] = _short(obj)
        fitted = getattr(obj, "is_fitted", None)
        if isinstance(fitted, bool):
            out["is_fitted"] = fitted
    elif hasattr(obj, "__len__"):
        out["length"] = len(obj)
    return out


def show(obj: Any) -> dict[str, Any]:
    """Type, shape and values of an object."""
    from sktime_mcp.core.store import is_data, is_sktime_object

    out = describe(obj)
    if is_data(obj):
        out.update(preview(obj))
    elif not is_sktime_object(obj):
        out["value"] = to_json(obj)
    return out


def find_figure(obj: Any) -> Any:
    """The matplotlib figure in a result, looking inside tuples, lists and axes."""
    import sys

    if "matplotlib" not in sys.modules:
        return None
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    if isinstance(obj, Figure):
        return obj
    if isinstance(obj, Axes):
        return obj.get_figure()
    if isinstance(obj, (list, tuple)) or type(obj).__name__ == "ndarray" and obj.dtype == object:
        for item in list(obj)[:20]:
            figure = find_figure(item)
            if figure is not None:
                return figure
    return None


def render(figure: Any, image_format: str = "png", dpi: int = 100) -> str:
    """A figure as base64 text."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format=image_format, dpi=dpi, bbox_inches="tight")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
