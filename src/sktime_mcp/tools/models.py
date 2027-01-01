"""Save and load models, in sktime's own format or with MLflow."""

from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from sktime_mcp.core import calls
from sktime_mcp.core.arguments import Source
from sktime_mcp.core.store import get_store

_MLFLOW_PREFIXES = ("runs:/", "models:/", "mlflow-artifacts:/")


def is_remote(path: str) -> bool:
    """True for MLflow addresses, which only MLflow can open."""
    return path.startswith(_MLFLOW_PREFIXES) or ("://" in path and not path.startswith("file://"))


def local_path(path: str) -> Path:
    """An absolute local path, from a path or a ``file://`` address."""
    if path.startswith("file://"):
        parsed = urlparse(path)
        if parsed.netloc in ("", "localhost"):
            path = url2pathname(parsed.path)  # "/C:/dir" becomes "C:\\dir" on Windows
        else:  # "file://~/model": the first part is not a host
            path = parsed.netloc + unquote(parsed.path)
    return Path(path).expanduser().resolve()


def _without_zip(path: Path) -> Path:
    return path.with_suffix("") if path.suffix == ".zip" else path


def save_model_tool(
    handle: str, path: str, format: str | None = None, options: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Save a stored object in sktime's own format or with MLflow.

    sktime's format is a ``.zip`` file and the default for local paths. MLflow is the
    default for MLflow and storage addresses. ``options`` go to the function that saves.
    """

    def work() -> dict[str, Any]:
        model = get_store().get(handle)
        kind = format or ("mlflow" if is_remote(path) else "sktime")
        if kind == "mlflow":
            from sktime.utils.mlflow_sktime import save_model

            target = path if is_remote(path) else str(local_path(path))
            save_model(sktime_model=model, path=target, **(options or {}))
            return {"success": True, "saved_path": target, "format": kind}
        if is_remote(path):
            raise calls.CallError("sktime's own format needs a local path. Use format='mlflow'.")
        if not hasattr(model, "save"):
            raise calls.CallError(f"A {type(model).__name__} has no save method.")
        # sktime writes "<path>.zip" and builds it in a folder named "<path>".
        base = _without_zip(local_path(path))
        target = base.with_name(base.name + ".zip")
        if target.exists():
            raise calls.CallError(f"'{target}' already exists. Choose another path.")
        base.parent.mkdir(parents=True, exist_ok=True)
        model.save(path=str(base), **(options or {}))
        return {"success": True, "saved_path": str(target), "format": kind}

    return calls.guarded(work)


def load_model_tool(path: str, assign_to: str | None = None) -> dict[str, Any]:
    """Load a model that was saved by sktime or MLflow, and store it under a handle.

    Saved models are pickles, which can run code, so only load files you trust.
    """

    def work() -> dict[str, Any]:
        calls.check_targets(assign_to)
        if not is_remote(path):
            base = _without_zip(local_path(path))
            archive = base.with_name(base.name + ".zip")
            if archive.is_file():
                from sktime.base import load

                return calls.run(
                    load,
                    [str(base)],
                    {},
                    Source(f"load({str(base)!r})"),
                    assign_to=assign_to,
                    imports={"from sktime.base import load"},
                )
            if not local_path(path).exists():
                raise calls.CallError(f"There is no saved model at '{archive}' or '{base}'.")
        from sktime.utils.mlflow_sktime import load_model

        target = path if is_remote(path) else str(local_path(path))
        return calls.run(
            load_model,
            [target],
            {},
            Source(f"load_model({target!r})"),
            assign_to=assign_to,
            imports={"from sktime.utils.mlflow_sktime import load_model"},
        )

    return calls.guarded(work)
