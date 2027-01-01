"""Show what sktime sees in a data handle."""

from typing import Any

from sktime_mcp.core.calls import CallError, guarded
from sktime_mcp.core.datatypes import reason, sktime_types
from sktime_mcp.core.results import show, to_json
from sktime_mcp.core.store import get_store, is_data


def inspect_data_tool(handle: str) -> dict[str, Any]:
    """Type, shape, values, missing values and statistics of a data handle.

    If sktime does not accept the data, ``refused`` holds sktime's reason for each type.
    """

    def work() -> dict[str, Any]:
        import pandas as pd

        data = get_store().get(handle)
        if not is_data(data):
            raise CallError(f"'{handle}' is a {type(data).__name__}, not data.")
        accepted, refused = sktime_types(data)
        response = {
            "success": True,
            "handle": handle,
            "result": show(data),
            "sktime_types": accepted,
        }
        if not accepted:
            response["refused"] = {k: reason(v) for k, v in refused.items()}
        if isinstance(data, (pd.Series, pd.DataFrame)):
            missing = data.isna().sum()
            response["missing_values"] = to_json(
                missing.to_dict() if isinstance(data, pd.DataFrame) else int(missing)
            )
            if "nested_univ" not in [t["mtype"] for t in accepted.values()]:
                response["statistics"] = to_json(data.describe().to_dict())
        return response

    return guarded(work)
