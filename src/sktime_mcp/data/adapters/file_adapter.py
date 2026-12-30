"""
File adapter for CSV, Excel, and Parquet files.

Supports loading data from local files with automatic format detection.
"""

import contextlib
import importlib
from pathlib import Path
from typing import Any

import pandas as pd

from ..base import DataSourceAdapter, check_frequency_alignment, coerce_time_index


class FileAdapter(DataSourceAdapter):
    """
    Adapter for file-based data sources.

    Config example::

        {
            "type": "file",
            "path": "/path/to/data.csv",
            "format": "csv",  # csv, excel, parquet (auto-detected if not specified)

            # Column mapping
            "time_column": "date",
            "target_column": "value",
            "exog_columns": ["feature1", "feature2"],

            # CSV-specific options
            "csv_options": {
                "sep": ",",
                "header": 0,
                "encoding": "utf-8"
            },

            # Excel-specific options
            "excel_options": {
                "sheet_name": 0,
                "header": 0
            },

            # Common options
            "parse_dates": True,  # False keeps the time column's raw dtype
            "frequency": "D"
        }
    """

    def load(self) -> pd.DataFrame:
        """Load from file."""
        path_str = self.config.get("path")
        if not path_str:
            raise ValueError("Config must contain 'path' key")

        path = Path(path_str)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Detect or get format
        file_format = self.config.get("format")
        if not file_format:
            file_format = self._detect_format(path)

        # Load based on format
        if file_format == "csv":
            df = self._load_csv(path)
        elif file_format == "excel":
            df = self._load_excel(path)
        elif file_format == "parquet":
            df = self._load_parquet(path)
        elif file_format == "json":
            df = self._load_json(path)
        else:
            raise ValueError(
                f"Unsupported format: {file_format}. Supported formats: csv, excel, parquet, json"
            )

        # Set time index
        time_col = self.config.get("time_column")
        if time_col is not None and time_col not in df.columns:
            available = ", ".join(repr(c) for c in df.columns)
            raise ValueError(
                f"Time column {time_col!r} not found in data. Available columns: [{available}]"
            )
        # Keep explicitly unparsed time columns unchanged; otherwise retain
        # shared integer/timezone handling from the other data adapters.
        index_warnings = []
        if self.config.get("parse_dates", True) is not False:
            df, index_warnings = coerce_time_index(df, time_col)
        elif time_col is not None:
            df = df.set_index(time_col)

        # Sort by time
        df = df.sort_index()

        # Set frequency if specified
        freq = self.config.get("frequency")
        if freq:
            # Refuse a freq whose anchor misses the timestamps: asfreq would
            # silently replace every row with NaN (F-15)
            check_frequency_alignment(df.index, freq)
            with contextlib.suppress(Exception):
                df = df.asfreq(freq)

        self._data = df

        # Determine frequency for metadata
        if isinstance(df.index, pd.DatetimeIndex):
            from .pandas_adapter import _safe_infer_freq

            freq_str = str(df.index.freq) if df.index.freq else _safe_infer_freq(df.index)
        else:
            freq_str = "Integer"

        self._metadata = {
            "source": "file",
            "path": str(path.absolute()),
            "format": file_format,
            "file_size_bytes": path.stat().st_size,
            "rows": len(df),
            "columns": list(df.columns),
            "frequency": freq_str,
            "start_date": str(df.index.min()),
            "end_date": str(df.index.max()),
        }
        if index_warnings:
            self._metadata["validation"] = {"valid": True, "errors": [], "warnings": index_warnings}

        return df

    def _options(self, key: str) -> dict[str, Any]:
        """Return a copy of the ``<format>_options`` mapping from the config.

        A copy, so the defaults set below never leak into the caller's dict;
        a non-mapping (e.g. a string) is a structured error rather than a raw
        AttributeError from ``setdefault`` (F-61).
        """
        options = self.config.get(key)
        if options is None:
            return {}
        if not isinstance(options, dict):
            raise ValueError(
                f"'{key}' must be an object mapping option names to values, "
                f"got {type(options).__name__}."
            )
        return dict(options)

    def _detect_format(self, path: Path) -> str:
        """Detect file format from extension."""
        suffix = path.suffix.lower()

        format_map = {
            ".csv": "csv",
            ".txt": "csv",
            ".tsv": "csv",
            ".xlsx": "excel",
            ".xls": "excel",
            ".parquet": "parquet",
            ".pq": "parquet",
            ".json": "json",
        }

        file_format = format_map.get(suffix)
        if not file_format:
            raise ValueError(
                f"Could not detect format from extension '{suffix}'. "
                "Please specify 'format' in config."
            )

        return file_format

    def _load_csv(self, path: Path) -> pd.DataFrame:
        """Load CSV file."""
        csv_options = self._options("csv_options")

        # Set defaults
        csv_options.setdefault("sep", ",")
        csv_options.setdefault("header", 0)

        # Handle TSV files
        if path.suffix.lower() == ".tsv":
            csv_options["sep"] = "\t"

        # Note: the time column is parsed to datetime in load() after we've
        # confirmed it exists — passing parse_dates=[col] here for a missing
        # column leaks a raw pandas "Missing column provided to 'parse_dates'"
        # error (#533 / NB-11). If csv_options asks pandas to parse it anyway, but
        # not in which order, load() still parses it, to warn about ambiguous dates.
        time_col = self.config.get("time_column")
        parse_dates = csv_options.get("parse_dates")
        parse_later = (
            isinstance(parse_dates, list)
            and time_col in parse_dates
            and self.config.get("parse_dates", True) is not False
            and not {"dayfirst", "date_format"} & csv_options.keys()
        )
        if parse_later:
            csv_options["parse_dates"] = [col for col in parse_dates if col != time_col]
        try:
            df = pd.read_csv(path, **csv_options)
            if (
                parse_later
                and time_col in df.columns
                and pd.api.types.is_numeric_dtype(df[time_col])
            ):
                # Dates like 20250101 were read as numbers, which load() would keep.
                # They are not ambiguous, so let pandas parse them as requested.
                df = pd.read_csv(path, **{**csv_options, "parse_dates": parse_dates})
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {e}") from e

        return df

    # pandas engine per Excel extension: legacy .xls needs xlrd, not openpyxl (F-64)
    _EXCEL_ENGINES = {".xls": "xlrd"}
    _DEFAULT_EXCEL_ENGINE = "openpyxl"

    def _load_excel(self, path: Path) -> pd.DataFrame:
        """Load Excel file."""
        excel_options = self._options("excel_options")

        engine = excel_options.get("engine") or self._EXCEL_ENGINES.get(
            path.suffix.lower(), self._DEFAULT_EXCEL_ENGINE
        )
        try:
            importlib.import_module(engine)
        except ImportError as e:
            raise ImportError(
                f"{engine} is required for {path.suffix or 'Excel'} files. "
                f"Install with: pip install {engine}"
            ) from e

        # Set defaults
        excel_options.setdefault("sheet_name", 0)
        excel_options.setdefault("header", 0)
        excel_options.setdefault("engine", engine)

        try:
            df = pd.read_excel(path, **excel_options)
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {e}") from e

        return df

    def _load_parquet(self, path: Path) -> pd.DataFrame:
        """Load Parquet file."""
        try:
            import pyarrow  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "pyarrow is required for Parquet files. Install with: pip install pyarrow"
            ) from e

        try:
            df = pd.read_parquet(path)
        except Exception as e:
            raise ValueError(f"Error reading Parquet file: {e}") from e

        return df

    def _load_json(self, path: Path) -> pd.DataFrame:
        """Load a JSON file written by save_data (records orient)."""
        json_options = self._options("json_options")
        json_options.setdefault("orient", "records")
        try:
            df = pd.read_json(path, **json_options)
        except Exception as e:
            raise ValueError(f"Error reading JSON file: {e}") from e
        return df

    def validate(self, data: pd.DataFrame) -> tuple[bool, dict[str, Any]]:
        """Validate file data using pandas adapter validation."""
        from .pandas_adapter import PandasAdapter

        # Reuse pandas validation logic, forwarding the column config so the
        # target-dtype check applies to file sources too.
        pandas_adapter = PandasAdapter(
            {
                "data": data,
                "target_column": self.config.get("target_column"),
                "exog_columns": self.config.get("exog_columns", []),
            }
        )
        return pandas_adapter.validate(data)
