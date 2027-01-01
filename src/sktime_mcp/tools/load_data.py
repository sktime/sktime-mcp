"""Load data without changing it.

Sources are sktime's datasets, sktime's file readers, parquet files, and in
kernel mode a variable of the kernel. Nothing is inferred, filled or reordered.
If information is missing, loading fails and says what to add.
"""

from pathlib import Path
from typing import Any

from sktime_mcp.core import calls
from sktime_mcp.core.arguments import Source, resolve_call
from sktime_mcp.core.datatypes import TIME_SERIES_SCITYPES, reason, sktime_types
from sktime_mcp.core.history import get_history
from sktime_mcp.core.results import show
from sktime_mcp.core.store import get_store
from sktime_mcp.tools._run import execute

# sktime's readers by file suffix. Any other reader can be named with ``reader``.
READERS = {
    ".ts": "load_from_tsfile",
    ".tsf": "load_tsf_to_dataframe",
    ".arff": "load_from_arff_to_dataframe",
    ".tsv": "load_from_ucr_tsv_to_dataframe",
}
IRREGULAR = "irregular"


def _load_dataset(name: str, options: dict[str, Any], assign_to: Any) -> dict[str, Any]:
    """Load a dataset by loader name (``airline``) or dataset class (``Airline``)."""
    from sktime_mcp.registry.namespace import public_functions, registered_objects

    for function in (f"load_{name}", name):
        if function.startswith("load_") and function in public_functions():
            return calls.call_function(function, None, options, assign_to)
    if "dataset" in _object_types(registered_objects().get(name)):
        arguments = resolve_call(None, options, get_store())[2].code
        handle = calls.instantiate(f"{name}({arguments})")["handle"]
        return calls.call_method(handle, "load", assign_to=assign_to)
    raise calls.CallError(
        f"sktime has no dataset '{name}'. query_registry(task='dataset') shows all of them."
    )


def _object_types(cls: Any) -> list[str]:
    tag = cls.get_class_tag("object_type", None) if cls is not None else None
    return tag if isinstance(tag, list) else [tag]


def _load_file(path: Path, reader: str | None, options: dict[str, Any], assign_to: Any) -> Any:
    reader = reader or READERS.get(path.suffix.lower())
    if reader is None:
        known = ", ".join([*READERS, ".parquet"])
        raise calls.CallError(
            f"sktime has no reader for '{path.suffix or path.name}' files. It reads {known}. "
            "For any other format, load the file with pandas, set the time index, save it with "
            "df.to_parquet(path) and load that file here."
        )
    return calls.call_function(reader, [{"$value": str(path)}], options, assign_to)


def _missing_freq(index: Any) -> str:
    return (
        "The time index is a DatetimeIndex without a frequency. Parquet does not keep the "
        "frequency, so it has to be given: pass freq, for example freq='MS' for month starts, "
        "'D' for days or 'h' for hours. If the timestamps have no fixed frequency, pass "
        f"freq='{IRREGULAR}'. The index runs from {index[0]} to {index[-1]}. To keep the "
        "frequency in the file itself, save the data with a PeriodIndex."
    )


def _load_parquet(
    path: Path, columns: str | list[str] | None, freq: str | None, assign_to: str | None
) -> dict[str, Any]:
    import pandas as pd

    if isinstance(assign_to, list):
        raise calls.CallError("A parquet file holds one table, so assign_to takes one name.")
    wanted = [columns] if isinstance(columns, str) else columns
    data = pd.read_parquet(path, columns=wanted)
    code = f"pd.read_parquet({str(path)!r}" + (
        f", columns={wanted!r})" if wanted is not None else ")"
    )
    if isinstance(columns, str):
        data, code = data[columns], f"{code}[{columns!r}]"
    if len(data) == 0:
        raise calls.CallError(f"'{path}' has no rows.")

    index, set_freq = data.index, False
    if isinstance(index, pd.DatetimeIndex):
        if freq is None and index.freq is None:
            raise calls.CallError(_missing_freq(index))
        if freq not in (None, IRREGULAR):
            try:
                index.freq = freq
            except ValueError as e:
                raise calls.CallError(
                    f"freq='{freq}' does not fit the time index: {str(e).rstrip('.')}. Nothing was changed. Give "
                    "the frequency the timestamps follow, or fill the gaps before saving."
                ) from e
            set_freq = True
    elif freq is not None:
        raise calls.CallError(
            f"freq only applies to a DatetimeIndex, but this file has a {type(index).__name__}. "
            "Leave freq out, or set the time column as the index before saving."
        )

    accepted, refused = sktime_types(data)
    is_time_index = isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex, pd.MultiIndex))
    if not accepted or (is_time_index and not accepted.keys() & set(TIME_SERIES_SCITYPES)):
        kind = "Panel" if index.nlevels == 2 else "Hierarchical" if index.nlevels > 2 else "Series"
        raise calls.CallError(f"sktime does not accept this data: {reason(refused[kind])}")

    handle = get_store().put(data, assign_to)
    history = get_history()
    history.add_call(Source(code, names={"pd"}), [handle])
    if set_freq:
        line = f"{handle}.index.freq = {freq!r}"
        history.add_call(Source(line, {handle}), [], changes={handle})
    response = {
        "success": True,
        "handle": handle,
        "result": show(data),
        "sktime_types": accepted,
    }
    notes = _notes(data)
    return {**response, "notes": notes} if notes else response


def _notes(data: Any) -> list[str]:
    """Point out a time column that was left as an ordinary column."""
    import pandas as pd

    if not isinstance(data, pd.DataFrame) or not isinstance(data.index, pd.RangeIndex):
        return []
    times = [str(c) for c, t in data.dtypes.items() if pd.api.types.is_datetime64_any_dtype(t)]
    if not times:
        return []
    return [
        f"Column(s) {', '.join(times)} hold timestamps, but the index is 0, 1, 2, ... sktime "
        "reads time from the index. If one of them is the time axis, set it as the index before "
        "saving."
    ]


def _load_variable(name: str, assign_to: str | list[str] | None) -> dict[str, Any]:
    store = get_store()
    if not store.shared:
        raise calls.CallError(
            "'variable' only works in kernel mode, where the server shares a Python kernel with "
            "your code. In standalone mode, save the data to a parquet file and pass its path."
        )
    data = store.get(name)
    if isinstance(assign_to, list):
        raise calls.CallError("A variable is one object, so assign_to takes one name.")
    if assign_to not in (None, name):
        get_history().add_call(Source(name, {name}), [store.put(data, assign_to)])
        name = assign_to
    accepted, refused = sktime_types(data)
    response = {"success": True, "handle": name, "result": show(data), "sktime_types": accepted}
    if not accepted:
        response["notes"] = [f"sktime does not accept this as data: {reason(refused['Series'])}"]
    return response


def _load(
    dataset: str | None,
    path: str | None,
    variable: str | None,
    columns: str | list[str] | None,
    freq: str | None,
    reader: str | None,
    options: dict[str, Any] | None,
    assign_to: str | list[str] | None,
) -> dict[str, Any]:
    calls.check_targets(assign_to)
    given = [k for k, v in (("dataset", dataset), ("path", path), ("variable", variable)) if v]
    if len(given) != 1:
        raise calls.CallError("Give exactly one of dataset, path or variable.")
    if path and "://" in path:
        raise calls.CallError(f"'{path}' is a URL. Download the file first and pass its path.")
    # Options are words such as split="train", also when a handle is called "train".
    options = {k: {"$value": v} if isinstance(v, str) else v for k, v in (options or {}).items()}
    source = Path(path).expanduser().resolve() if path else None
    is_parquet = source is not None and reader is None and source.suffix.lower() == ".parquet"
    if not is_parquet and (columns is not None or freq is not None):
        raise calls.CallError("columns and freq only apply to parquet files.")
    if dataset:
        return _load_dataset(dataset, options, assign_to)
    if variable:
        return _load_variable(variable, assign_to)
    if not source.is_file():
        raise calls.CallError(f"There is no file at '{source}'.")
    if is_parquet:
        if options:
            raise calls.CallError("Parquet files take columns and freq, not options.")
        return _load_parquet(source, columns, freq, assign_to)
    return _load_file(source, reader, options, assign_to)


def load_data_tool(
    dataset: str | None = None,
    path: str | None = None,
    variable: str | None = None,
    columns: str | list[str] | None = None,
    freq: str | None = None,
    reader: str | None = None,
    options: dict[str, Any] | None = None,
    assign_to: str | list[str] | None = None,
    run_async: bool = False,
) -> dict[str, Any]:
    """Load a dataset, a file or a kernel variable, without changing it.

    Parameters
    ----------
    dataset, path, variable : str
        The source. Exactly one of them.
    columns : str or list of str, optional
        Parquet only. A name gives a Series, a list gives a DataFrame.
    freq : str, optional
        Frequency of a DatetimeIndex in a parquet file, or ``"irregular"``. Required for
        such a file, because parquet does not store it.
    reader : str, optional
        Another sktime reader for the file.
    options : dict, optional
        Arguments of the dataset loader or the reader.
    assign_to : str or list of str, optional
        Name for the data. A list unpacks a tuple such as ``y, X``.
    run_async : bool
        Load in the background and return a ``job_id``.

    Returns
    -------
    dict
        The handle and a description of the data, or ``error`` with what is missing.
    """
    return execute(
        lambda: _load(dataset, path, variable, columns, freq, reader, options, assign_to),
        run_async=run_async,
        job_type="load_data",
        description=str(dataset or path or variable),
    )
