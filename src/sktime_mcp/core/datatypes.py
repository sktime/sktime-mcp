"""Ask sktime what kind of data an object is."""

from typing import Any

from sktime_mcp.core.results import to_json

SCITYPES = ("Series", "Panel", "Hierarchical", "Table")
TIME_SERIES_SCITYPES = SCITYPES[:3]
_METADATA = (
    "is_univariate",
    "n_features",
    "n_instances",
    "n_panels",
    "is_equally_spaced",
    "is_equal_length",
    "has_nans",
    "is_empty",
)


def sktime_types(obj: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """The scitypes sktime accepts ``obj`` as, and why it refuses the others.

    One object can have several scitypes. A plain ``pd.Series`` is both a
    ``Series`` and a ``Table``.
    """
    from sktime.datatypes import check_is_scitype

    accepted, refused = {}, {}
    for scitype in SCITYPES:
        try:
            valid, message, metadata = check_is_scitype(obj, scitype, return_metadata=True)
        except Exception as e:
            valid, message, metadata = False, str(e), None
        if valid:
            accepted[scitype] = {
                "mtype": metadata["mtype"],
                **{k: to_json(metadata[k]) for k in _METADATA if k in metadata},
            }
        else:
            refused[scitype] = message
    return accepted, refused


def reason(message: Any) -> str:
    """The most useful line of a refusal: checks for other Python types are left out."""
    if not isinstance(message, dict):
        return str(message)
    texts = [str(m) for m in message.values() if "must be of python type" not in str(m)]
    return texts[0] if texts else str(next(iter(message.values()), "unsupported type"))
