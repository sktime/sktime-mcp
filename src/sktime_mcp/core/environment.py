"""Where the server is installed, which packages are missing, and how to add them."""

import importlib
import importlib.util
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


def install_command(*packages: str) -> str:
    """The shell command that installs packages for the Python that runs this code.

    In kernel mode, calls run in the kernel, so the command is for the kernel's Python.
    Environments made by uv, such as those of ``uvx``, have no pip, so there the command
    uses uv.
    """
    join = subprocess.list2cmdline if os.name == "nt" else shlex.join
    if importlib.util.find_spec("pip") is None:
        command = ["uv", "pip", "install", "--python", sys.executable, *packages]
    else:
        command = [sys.executable, "-m", "pip", "install", *packages]
    return join(command) + ("" if packages else " <package>")


def install_hint(message: str) -> str:
    """How to install what an error message asks for with ``pip install ...``."""
    named = re.search(r"`pip install ([^`]+)`", message)
    packages = named.group(1).split() if named else []
    return (
        f"Install missing packages into the server's environment with: {install_command(*packages)}"
    )


def missing_packages(component: Any) -> tuple[list[str], list[str]]:
    """Packages that an sktime class or object needs and that are not installed.

    Returns
    -------
    missing : list of str
        One entry per requirement. Alternatives are joined by "or".
    requirements : list of str
        What to install, with the first of each set of alternatives.
    """
    from sktime.utils.dependencies import _check_estimator_deps, _check_soft_dependencies

    if _check_estimator_deps(component, severity="none"):
        return [], []
    if isinstance(component, type):
        needed = component.get_class_tag("python_dependencies", None) or []
    else:
        needed = component.get_tag("python_dependencies", None, raise_error=False) or []
    missing, requirements = [], []
    for requirement in [needed] if isinstance(needed, str) else needed:
        options = [requirement] if isinstance(requirement, str) else list(requirement)
        if not any(_check_soft_dependencies(option, severity="none") for option in options):
            missing.append(" or ".join(options))
            requirements.append(options[0])
    return missing, requirements


def missing_in(obj: Any) -> list[str]:
    """What to install so that an object and the objects inside it can run."""
    parts = [obj]
    if hasattr(obj, "get_params"):
        parts += obj.get_params().values()
    found: dict[str, None] = {}
    for part in parts:
        if hasattr(part, "get_tag") and not isinstance(part, type):
            found |= dict.fromkeys(missing_packages(part)[1])
    return list(found)


def _path_state() -> tuple[int, ...]:
    """Modification times of the import folders. Installing a package changes one."""
    times = []
    for folder in list(sys.path):
        try:
            times.append(Path(folder or ".").stat().st_mtime_ns)
        except OSError:
            times.append(0)
    return tuple(times)


_seen: tuple[int, ...] | None = None


def notice_new_packages() -> None:
    """Make packages usable that were installed since the last call, without a restart.

    sktime reads the list of installed packages once and keeps it, so it would go on
    reporting a package as missing.
    """
    global _seen
    state = _path_state()
    if state == _seen:
        return
    _seen = state
    importlib.invalidate_caches()
    from skbase.utils.dependencies import _dependencies

    for name in ("_get_installed_packages_private", "_get_pkg_version"):
        clear = getattr(getattr(_dependencies, name, None), "cache_clear", None)
        if clear is not None:
            clear()
