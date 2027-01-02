"""Save a data handle to a file."""

from pathlib import Path
from typing import Any

from sktime_mcp.core.calls import CallError, guarded
from sktime_mcp.core.results import describe_index, to_json
from sktime_mcp.core.store import get_store, is_data

FORMATS = ("parquet", "csv", "json")


def _index_to_columns(df: Any) -> tuple[Any, list[str]]:
    """Move every index level into a column with a name that is not taken.

    An unnamed time level becomes ``"time"`` and other unnamed levels
    ``"level_<i>"``. Returns the frame and the new column names, time last.
    """
    taken = {str(c) for c in df.columns}
    names: list[str] = []
    for i, level in enumerate(df.index.names):
        default = "time" if i == df.index.nlevels - 1 else f"level_{i}"
        base = candidate = default if level is None else str(level)
        n = 1
        while candidate in taken:
            candidate = f"{base}_index" + (f"_{n}" if n > 1 else "")
            n += 1
        names.append(candidate)
        taken.add(candidate)
    return df.reset_index(names=names), names


def save_data_tool(
    handle: str, path: str, format: str = "parquet", overwrite: bool = False
) -> dict[str, Any]:
    """Write a Series, DataFrame, index or array to ``path``.

    ``format`` is ``parquet``, ``csv`` or ``json``. An existing file is only replaced with
    ``overwrite=True``.
    """

    def work() -> dict[str, Any]:
        import pandas as pd

        data = get_store().get(handle)
        if not is_data(data):
            raise CallError(f"'{handle}' is a {type(data).__name__}, not data.")
        if format not in FORMATS:
            raise CallError(f"Unsupported format '{format}'. Choose from: {', '.join(FORMATS)}.")
        target = Path(path).expanduser().resolve()
        existed = target.exists()
        if existed and not overwrite:
            raise CallError(f"File already exists: '{target}'. Pass overwrite=true to replace it.")

        if isinstance(data, (pd.Series, pd.Index)):
            frame = data.to_frame(name="target" if data.name is None else data.name)
            frame = frame.reset_index(drop=True) if isinstance(data, pd.Index) else frame
        elif isinstance(data, pd.DataFrame):
            frame = data
        elif data.ndim <= 2:
            frame = pd.DataFrame(data)
        else:
            raise CallError(
                f"A {data.ndim}-dimensional array has no table form. Convert it first, for "
                "example with call_function('convert_to', [handle, 'pd-multiindex'])."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        response = {
            "success": True,
            "saved_path": str(target),
            "format": format,
            "rows": len(frame),
            "overwritten": existed,
        }
        if format == "parquet":
            frame = frame.copy(deep=False)
            if frame.columns.nlevels == 1:
                # Parquet column names are text.
                frame.columns = [str(c) for c in frame.columns]
            frame.to_parquet(target)
            response["columns"] = [to_json(c) for c in frame.columns]
            # Parquet loses the frequency of a DatetimeIndex, and load_data asks for it.
            response["index_info"] = describe_index(frame.index)
            return response
        frame, index_columns = _index_to_columns(frame)
        if format == "json":
            for column in index_columns:
                frame[column] = frame[column].astype(str)
            # Without a handler, pandas recurses into periods until the process crashes.
            frame.to_json(
                target, orient="records", indent=2, date_format="iso", default_handler=str
            )
        else:
            frame.to_csv(target, index=False)
        response["index_columns"] = index_columns
        return response

    return guarded(work)
