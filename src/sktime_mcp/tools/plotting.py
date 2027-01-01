"""Draw with sktime's own plotting functions."""

from pathlib import Path
from typing import Any

from sktime_mcp.core import calls, results


def plotting_functions() -> list[str]:
    """Names of sktime's plotting functions."""
    from sktime_mcp.registry.namespace import public_functions

    return sorted(name for name in public_functions() if name.startswith("plot_"))


def _plot(
    function: str,
    args: list[Any] | None,
    kwargs: dict[str, Any] | None,
    path: str | None,
    figsize: list[float] | None,
    dpi: int,
    image_format: str,
    assign_to: str | list[str] | None,
) -> dict[str, Any]:
    import matplotlib
    import matplotlib.pyplot as plt

    from sktime_mcp.core.store import get_store

    if function.rpartition(".")[2] not in plotting_functions():
        raise calls.CallError(
            f"'{function}' is not an sktime plotting function. "
            f"Use one of: {', '.join(plotting_functions())}."
        )
    if figsize is not None and (len(figsize) != 2 or min(figsize) <= 0):
        raise calls.CallError("figsize must be two positive numbers: [width, height] in inches.")

    before = set(plt.get_fignums())
    try:
        response = calls.call_function(function, args, kwargs, assign_to)
        drawn = [plt.figure(n) for n in plt.get_fignums() if n not in before]
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
    store = get_store()
    handles = [item["handle"] for item in response["result"].get("items", [])]
    handles += [response["handle"]] if "handle" in response else []
    figure = results.find_figure([store.get(h) for h in handles])
    if figure is None:
        # Some functions draw on the current figure and return nothing.
        if not drawn:
            raise calls.CallError(f"{function} did not draw a figure.")
        figure = drawn[0]
    if figsize is not None:
        figure.set_size_inches(*figsize)

    response.pop("image_base64", None)
    response["image_format"] = image_format
    with matplotlib.rc_context({"savefig.bbox": "tight"}):
        if path is None:
            response["image_base64"] = results.render(figure, image_format, dpi)
        else:
            target = Path(path).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(target, format=image_format, dpi=dpi, bbox_inches="tight")
            response["path"] = str(target)
    return response


def plot_tool(
    function: str = "plot_series",
    args: list[Any] | None = None,
    kwargs: dict[str, Any] | None = None,
    path: str | None = None,
    figsize: list[float] | None = None,
    dpi: int = 100,
    image_format: str = "png",
    assign_to: str | list[str] | None = None,
) -> dict[str, Any]:
    """Draw with one of sktime's plotting functions.

    Parameters
    ----------
    function : str
        Name of the function.
    args, kwargs : list and dict, optional
        Its arguments. Handles are replaced by their objects.
    path : str, optional
        File for the image. Without it the image is returned.
    figsize, dpi, image_format
        Size in inches, resolution and file type of the image.
    assign_to : str or list of str, optional
        Name for what the function returns.

    Returns
    -------
    dict
        The image or its path, or ``error``.
    """
    return calls.guarded(
        lambda: _plot(function, args, kwargs, path, figsize, dpi, image_format, assign_to)
    )
