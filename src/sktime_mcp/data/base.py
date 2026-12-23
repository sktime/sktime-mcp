"""
Base adapter for data sources.

Defines the interface that all data source adapters must implement.
"""

import warnings
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd


def _column_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def resolve_index_columns(config: dict[str, Any]) -> tuple[list[str], str | None, list[str]]:
    """Resolve explicit instance and time keys from a data-source config.

    Accepts ``instance_column``/``instance_columns`` plus ``time_column``, and the
    legacy form where ``time_column`` is a list of all index levels with the
    temporal level last. Returns ``(instance_columns, time_column, index_columns)``.
    """
    inst_raw = config.get("instance_columns", config.get("instance_column"))
    time_raw = config.get("time_column")
    inst = _column_list(inst_raw)
    if isinstance(time_raw, list):
        if not time_raw:
            raise ValueError("time_column must not be an empty list")
        time_col = time_raw[-1]
        keys = [*inst, *[c for c in time_raw if c not in inst]]
        instance_cols = [c for c in keys if c != time_col]
        return instance_cols, time_col, keys
    time_col = time_raw if time_raw not in (None, "") else None
    if inst:
        if time_col is None:
            raise ValueError(
                "A panel/indexed load needs an explicit 'time_column' alongside "
                "'instance_column'/'instance_columns'."
            )
        keys = [*inst, time_col]
        return inst, time_col, keys
    if time_col is not None:
        return [], time_col, [time_col]
    return [], None, []


def coerce_time_index(
    df: pd.DataFrame, time_column: str | list[str] | None
) -> tuple[pd.DataFrame, list[str]]:
    """Set ``time_column`` as the index and coerce it to a sktime-usable index.

    Shared by the pandas, file and SQL adapters so they agree on what a time
    column may contain:

    - integer / integer-like values (``year``: 2018..2022) become an integer
      index, reported downstream as ``frequency: "Integer"`` — they are
      **not** fed to ``pd.to_datetime`` (which read them as epoch nanoseconds).
    - datetime dtypes are kept; strings are parsed with ``pd.to_datetime``.
      Timestamps with mixed UTC offsets are normalised to UTC and a warning is
      returned instead of leaving an object index behind.
    - anything else (booleans, ints mixed with strings, unparseable strings)
      raises ``ValueError`` naming the column.

    ``time_column`` may already be the index name (adapters that set the index
    earlier) or a list of columns (MultiIndex, left untouched). With no
    ``time_column`` the frame is returned unchanged, keeping its RangeIndex.

    Returns
    -------
    (df, warnings)
        The re-indexed frame and validation warnings to surface to the caller.
    """
    if time_column is None or time_column == "" or isinstance(time_column, list):
        if isinstance(time_column, list):
            df = df.set_index(time_column)
        return df, []

    if time_column in df.columns:
        df = df.set_index(time_column)
    elif df.index.name != time_column:
        available = ", ".join(repr(c) for c in df.columns)
        raise ValueError(
            f"Time column {time_column!r} not found in data. Available columns: [{available}]"
        )

    index = df.index
    if isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex, pd.MultiIndex)):
        return df, []

    kind = pd.api.types.infer_dtype(index, skipna=True)
    if kind == "integer":
        if index.hasnans:
            raise ValueError(f"Time column {time_column!r} contains missing values.")
        df.index = pd.Index(index.astype("int64"), name=index.name)
        return df, []
    if kind in ("floating", "mixed-integer-float"):
        values = index.to_numpy(dtype="float64")
        if pd.isna(values).any() or (values != values.round()).any():
            raise ValueError(
                f"Time column {time_column!r} has non-integer float values; "
                "use an integer index or date-like values (dates or datetime strings)."
            )
        df.index = pd.Index(values.astype("int64"), name=index.name)
        return df, []
    if kind == "mixed-integer" or (
        kind == "mixed" and any(isinstance(v, (int, float)) for v in index)
    ):
        raise ValueError(
            f"Time column {time_column!r} mixes numbers with non-numeric values; "
            "use all integers (period numbers) or all dates."
        )
    if kind not in ("string", "datetime", "datetime64", "date", "mixed", "empty"):
        raise ValueError(
            f"Could not convert time column {time_column!r} to a time index: "
            f"values are {kind}, expected integers or date-like values."
        )

    notes: list[str] = []
    try:
        with warnings.catch_warnings():
            # pandas < 3 emits a FutureWarning for mixed offsets and returns an
            # object Index; pandas >= 3 raises. Both fall through to utc=True.
            warnings.simplefilter("ignore", FutureWarning)
            converted = pd.to_datetime(index)
        if not isinstance(converted, pd.DatetimeIndex):
            raise ValueError("Mixed timezones detected")
    except (ValueError, TypeError) as e:
        if "mixed" not in str(e).lower() or "timezone" not in str(e).lower():
            raise ValueError(
                f"Could not convert time column {time_column!r} to datetime: {e}"
            ) from e
        try:
            converted = pd.to_datetime(index, utc=True)
        except (ValueError, TypeError) as e2:
            raise ValueError(
                f"Could not convert time column {time_column!r} to datetime: {e2}"
            ) from e2
        notes.append(
            f"Time column {time_column!r} contains timestamps with mixed UTC offsets; "
            "they were normalised to UTC."
        )
    converted.name = index.name
    df.index = converted
    return df, notes


def coerce_panel_index(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    parse_time: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply explicit instance/time keys, coercing the time level to a time index.

    Panel data keeps every instance and the time level in a MultiIndex; the
    coercion works on the last level so integer times stay integer and date-like
    strings become datetimes without disturbing the instance levels.
    """
    instance_cols, time_col, keys = resolve_index_columns(config)
    if not keys:
        return df, []

    missing_inst = [c for c in instance_cols if c not in df.columns and c not in df.index.names]
    if missing_inst:
        raise ValueError(
            f"Instance column(s) {missing_inst!r} not found in data. "
            f"Available columns: {list(df.columns)!r}."
        )
    if time_col is not None and time_col not in df.columns and time_col not in df.index.names:
        available = ", ".join(repr(c) for c in df.columns)
        raise ValueError(
            f"Time column {time_col!r} not found in data. Available columns: [{available}]"
        )

    if list(df.index.names) == keys or (len(keys) == 1 and df.index.name == keys[0]):
        pass
    elif isinstance(df.index, pd.MultiIndex) and all(k in df.index.names for k in keys):
        df = df.reorder_levels(keys)
    else:
        df = df.set_index(keys)

    if isinstance(df.index, pd.MultiIndex):
        instance_frame = df.index.to_frame(index=False).iloc[:, :-1]
        if instance_frame.isna().any().any():
            raise ValueError("Instance keys must not contain missing values.")

    if not parse_time or time_col is None:
        return df, []

    if isinstance(df.index, pd.MultiIndex):
        levels = [df.index.get_level_values(i) for i in range(df.index.nlevels)]
        time_values = levels[-1]
        kind = pd.api.types.infer_dtype(time_values, skipna=True)
        if kind == "period":
            new_time = pd.PeriodIndex(time_values, name=time_col)
            warnings: list[str] = []
        else:
            temp = pd.DataFrame({"__time__": time_values})
            temp, warnings = coerce_time_index(temp, "__time__")
            new_time = temp.index
        new_index = pd.MultiIndex.from_arrays([*levels[:-1], new_time], names=keys)
        df = df.copy()
        df.index = new_index
        return df, warnings

    return coerce_time_index(df, time_col)


def check_frequency_alignment(index: pd.Index, freq: str) -> None:
    """Raise ``ValueError`` when an explicit ``frequency`` does not fit the timestamps.

    ``df.asfreq(freq)`` reindexes onto ``freq``'s own anchor: monthly ``"M"``
    (month end) on mid-month dates keeps none of the original rows and returns
    all-NaN data. Callers check alignment first and only ``asfreq`` when every
    existing timestamp lies on the ``freq`` grid (gaps are still allowed).

    An unparseable ``freq`` string is not judged here — ``asfreq`` reports it.
    Non-datetime indexes are left to the caller too.
    """
    if not isinstance(index, pd.DatetimeIndex) or len(index) == 0:
        return
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            expected = pd.date_range(start=index.min(), end=index.max(), freq=freq)
    except (ValueError, TypeError):
        return
    misaligned = index[~index.isin(expected)]
    if len(misaligned) == 0:
        return
    first = misaligned[0]
    grid = ", ".join(str(t) for t in expected[:3])
    raise ValueError(
        f"Frequency {freq!r} does not align with the data: {len(misaligned)} of "
        f"{len(index)} timestamps are not on the {freq!r} grid (first: {first}; "
        f"grid starts {grid}{', ...' if len(expected) > 3 else ''}). "
        "Reindexing would replace the data with NaN. Use a frequency anchored on "
        "the actual timestamps (e.g. 'MS' for month starts, 'W-MON' for Mondays) "
        "or omit 'frequency' to have it inferred."
    )


class DataSourceAdapter(ABC):
    """
    Abstract base class for all data source adapters.

    All adapters must implement:
    - load(): Fetch data from source
    - validate(): Check data quality
    - to_sktime_format(): Convert to sktime-compatible format
    """

    def __init__(self, config: dict[str, Any]):
        """
        Initialize the adapter.

        Args:
            config: Configuration dictionary specific to the adapter type
        """
        self.config = config
        self._data = None
        self._metadata = {}

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """
        Load data from the source (synchronous).

        Returns:
            DataFrame with time index
        """
        pass

    async def load_async(self, job_id: str | None = None) -> pd.DataFrame:
        """
        Load data from the source (asynchronous).

        Default implementation runs the synchronous load() in a separate thread.
        Adapters should override this for true non-blocking async IO.

        Args:
            job_id: Optional job ID for progress reporting

        Returns:
            DataFrame with time index
        """
        import asyncio

        # Inside a coroutine there is always a running loop; get_running_loop
        # is the supported way to fetch it (get_event_loop is deprecated).
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.load)

    @abstractmethod
    def validate(self, data: pd.DataFrame) -> tuple[bool, dict[str, Any]]:
        """
        Validate data quality.

        Args:
            data: DataFrame to validate

        Returns:
            Tuple of ``(is_valid, validation_report)``, where
            ``validation_report`` contains the keys ``valid`` (bool),
            ``errors`` (list of str), and ``warnings`` (list of str).
        """
        pass

    def _add_metadata_warning(self, message: str) -> None:
        if not hasattr(self, "_metadata") or self._metadata is None:
            self._metadata = {}
        val = self._metadata.setdefault("validation", {"valid": True, "errors": [], "warnings": []})
        if isinstance(val, dict) and "warnings" in val:
            val["warnings"].append(message)

    @staticmethod
    def _infer_supervised_task(labels: pd.Series, configured: str | None) -> str:
        if configured in ("classification", "regression", "forecasting"):
            return configured
        try:
            from sklearn.utils.multiclass import type_of_target

            target_kind = type_of_target(labels.dropna())
            if target_kind == "continuous":
                return "regression"
            if target_kind in ("binary", "multiclass"):
                return "classification"
        except Exception:
            pass
        if pd.api.types.is_numeric_dtype(labels) and labels.nunique() > 10:
            return "regression"
        return "classification"

    def to_sktime_format(self, data: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame | None]:
        """
        Convert to sktime format (y, X).

        Long-format panel data with explicit instance and time keys becomes a
        MultiIndex panel. If a target column is constant per instance (or the
        config declares ``task="classification"``/``"regression"``), it is a
        supervised panel: ``y`` is the per-instance label vector and ``X`` is the
        feature panel. Otherwise the target stays a multi-instance time series.
        """
        target_col = self.config.get("target_column", self.config.get("label_column"))
        exog_cols = self.config.get(
            "exog_columns", self.config.get("feature_columns", self.config.get("exog_col"))
        )
        if exog_cols is None:
            exog_cols = []
        if isinstance(exog_cols, str):
            # A bare string would otherwise be iterated per character (#556 / F-37)
            exog_cols = [exog_cols]

        target_cols = (
            list(target_col)
            if isinstance(target_col, (list, tuple))
            else ([target_col] if target_col is not None else [])
        )
        if target_cols:
            missing_target = [c for c in target_cols if c not in data.columns]
            if missing_target:
                available_columns = ", ".join(repr(col) for col in data.columns)
                shown = target_col if not isinstance(target_col, (list, tuple)) else missing_target
                raise ValueError(
                    f"Target column {shown!r} not found in data. "
                    f"Available columns: [{available_columns}]"
                )
        if exog_cols:
            missing_exog_cols = [col for col in exog_cols if col not in data.columns]
            if missing_exog_cols:
                available_columns = ", ".join(repr(col) for col in data.columns)
                raise ValueError(
                    f"Exogenous column(s) not found in data: {missing_exog_cols!r}. "
                    f"Available columns: [{available_columns}]"
                )
            overlap = [c for c in target_cols if c in exog_cols]
            if overlap:
                raise ValueError(
                    f"Column(s) {overlap!r} are both target and exogenous; "
                    "assign each column one role."
                )

        configured_task = self.config.get("task") or self.config.get("problem_type")
        if configured_task is not None and configured_task not in (
            "forecasting",
            "classification",
            "regression",
            "supervised",
        ):
            raise ValueError(
                f"Unknown task {configured_task!r}; expected 'forecasting', "
                "'classification' or 'regression'."
            )

        panel_index = isinstance(data.index, pd.MultiIndex) and data.index.nlevels >= 2
        if target_cols and panel_index and len(target_cols) == 1:
            target_name = target_cols[0]
            series = data[target_name]
            instance_levels = list(range(data.index.nlevels - 1))
            grouped = series.groupby(
                level=instance_levels, sort=False, observed=True
            )
            counts = grouped.count()
            consistent = (grouped.nunique(dropna=True) <= 1).all()
            has_labels = bool((counts > 0).all())
            supervised = configured_task in ("classification", "regression", "supervised")
            if not supervised and configured_task != "forecasting":
                supervised = bool(consistent and has_labels)
            if supervised:
                if not (consistent and has_labels):
                    raise ValueError(
                        f"Target label column {target_name!r} must have exactly one non-null "
                        "value per instance for supervised panel data."
                    )
                labels = grouped.first()
                labels.name = target_name
                if exog_cols:
                    X = data[exog_cols]
                else:
                    other_cols = [c for c in data.columns if c != target_name]
                    if not other_cols:
                        raise ValueError(
                            f"Supervised panel data needs at least one feature/exogenous "
                            f"column besides target {target_name!r}."
                        )
                    X = data[other_cols]
                task = self._infer_supervised_task(labels, configured_task)
                if hasattr(self, "_metadata") and isinstance(self._metadata, dict):
                    names = list(data.index.names)
                    self._metadata["task"] = task
                    self._metadata["index_columns"] = names
                    self._metadata["instance_columns"] = names[:-1]
                    self._metadata["time_column"] = names[-1]
                    self._metadata["target_column"] = target_name
                    self._metadata["exog_columns"] = list(X.columns)
                return labels, X

        if target_cols:
            y = data[target_cols[0]] if len(target_cols) == 1 else data[target_cols]
            if exog_cols:
                X = data[exog_cols]
            else:
                other_cols = [col for col in data.columns if col not in target_cols]
                X = data[other_cols] if other_cols else None
        else:
            # Default: first column is target, rest are exogenous
            if len(data.columns) == 1:
                y = data.iloc[:, 0]
                X = None
            else:
                y = data.iloc[:, 0]
                X = data.iloc[:, 1:]
                self._add_metadata_warning(
                    f"Target column not specified. Defaulting to first column "
                    f"'{data.columns[0]}'. If this is a time index or feature, "
                    "please specify 'target_column' in config."
                )

        if hasattr(self, "_metadata") and isinstance(self._metadata, dict):
            if panel_index:
                names = list(data.index.names)
                self._metadata["index_columns"] = names
                self._metadata["instance_columns"] = names[:-1]
                self._metadata["time_column"] = names[-1]
                self._metadata.setdefault("task", configured_task or "forecasting")
            elif isinstance(data.index, pd.Index) and len(data.index.names) == 1:
                self._metadata["time_column"] = data.index.name
        return y, X

    def get_metadata(self) -> dict[str, Any]:
        """
        Return metadata about the data source.

        Returns:
            Dictionary with metadata (rows, columns, frequency, etc.)
        """
        return self._metadata
