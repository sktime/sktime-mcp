"""List and release handles."""

from typing import Any

from sktime_mcp.core.calls import guarded
from sktime_mcp.core.results import describe
from sktime_mcp.core.store import get_store


def list_handles_tool() -> dict[str, Any]:
    """Every stored object, with its type and shape."""
    store = get_store()
    handles = []
    for name in store.names():
        created = store.created(name)
        handles.append(
            {
                "handle": name,
                **describe(store.get(name)),
                "created_at": created.isoformat() if created else None,
            }
        )
    return {"success": True, "handles": handles, "count": len(handles)}


def release_handle_tool(handle: str) -> dict[str, Any]:
    """Forget a handle and free its memory."""

    def work() -> dict[str, Any]:
        get_store().release(handle)
        return {"success": True, "handle": handle, "message": "Handle released"}

    return guarded(work, collect=False)
