"""Describe sktime classes, functions, methods and stored objects."""

import inspect
from typing import Any

from sktime.utils.dependencies import _check_estimator_deps, _check_soft_dependencies

from sktime_mcp.core.calls import CallError, guarded
from sktime_mcp.core.results import describe
from sktime_mcp.core.store import get_store
from sktime_mcp.registry.interface import get_registry
from sktime_mcp.registry.namespace import UnknownNameError, find, import_line
from sktime_mcp.registry.tag_resolver import get_tag_resolver

_SUGGESTION = "Use query_registry to search sktime."


def _dependency_info(cls: type) -> dict[str, Any]:
    """Return availability and installation details for a component's dependencies."""
    available = _check_estimator_deps(cls, severity="none")
    dependencies = cls.get_class_tag("python_dependencies", None)

    if available or dependencies is None:
        return {
            "dependencies_available": available,
            "missing_dependencies": [],
            "install_hint": None,
        }

    if isinstance(dependencies, str):
        dependencies = [dependencies]

    missing = []
    install_requirements = []
    for requirement in dependencies:
        if isinstance(requirement, (list, tuple)):
            requirement_available = any(
                _check_soft_dependencies(option, severity="none") for option in requirement
            )
            if not requirement_available:
                missing.append(" or ".join(requirement))
                install_requirements.append(requirement[0])
        elif not _check_soft_dependencies(requirement, severity="none"):
            missing.append(requirement)
            install_requirements.append(requirement)

    quoted_requirements = [
        f'"{requirement}"' if any(char in requirement for char in "<>=!~; ") else requirement
        for requirement in install_requirements
    ]
    install_hint = f"pip install {' '.join(quoted_requirements)}" if missing else None

    return {
        "dependencies_available": available,
        "missing_dependencies": missing,
        "install_hint": install_hint,
    }


def _signature(function: Any) -> str:
    try:
        return str(inspect.signature(function))
    except (TypeError, ValueError):
        return "(...)"


def _doc(obj: Any) -> str:
    return inspect.getdoc(obj) or "No documentation."


def _member_signature(cls: type, name: str) -> str | None:
    """Signature without ``self``, or None for an attribute or property."""
    member = inspect.getattr_static(cls, name)
    bound = isinstance(member, (classmethod, staticmethod))
    function = getattr(cls, name)
    if not callable(function):
        return None
    signature = _signature(function)
    if bound or not signature.startswith("(self"):
        return signature
    return "(" + signature[len("(self") :].removeprefix(", ")


def _methods(cls: type) -> dict[str, str]:
    """Public methods with their signatures."""
    found = {}
    for name in dir(cls):
        if name.startswith("_") and name != "__call__":
            continue
        signature = _member_signature(cls, name)
        if signature is not None and not isinstance(getattr(cls, name), type):
            found[name] = signature
    return found


def _describe_method(cls: type, method: str) -> dict[str, Any]:
    if (method.startswith("_") and method != "__call__") or not hasattr(cls, method):
        raise CallError(
            f"{cls.__name__} has no public method '{method}'. It has: {', '.join(_methods(cls))}."
        )
    signature = _member_signature(cls, method)
    return {
        "success": True,
        "name": f"{cls.__name__}.{method}",
        "kind": "attribute" if signature is None else "method",
        "signature": signature,
        "docstring": _doc(inspect.getattr_static(cls, method))
        if signature is None
        else _doc(getattr(cls, method)),
    }


def _describe_class(cls: type) -> dict[str, Any]:
    response = {
        "success": True,
        "name": cls.__name__,
        "kind": "class",
        "module": f"{cls.__module__}.{cls.__name__}",
        "signature": _signature(cls),
        "docstring": _doc(cls),
    }
    node = get_registry().get_estimator_by_name(cls.__name__)
    if node is not None and node.class_ref is cls:
        response |= {
            "task": node.task,
            "parameters": node.parameters,
            "tags": node.tags,
            "tag_explanations": get_tag_resolver().explain_tags(node.tags),
            **_dependency_info(cls),
        }
    line = import_line(cls.__name__)
    if line:
        response["import"] = line
    return {**response, "methods": _methods(cls)}


def _find(name: str) -> Any:
    """The class or function for a name, trying the registry first."""
    node = get_registry().get_estimator_by_name(name)
    return node.class_ref if node is not None else find(name)[1]


def describe_component_tool(name: str, method: str | None = None) -> dict[str, Any]:
    """Describe a class, a function, a method or a stored handle."""

    def work() -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip():
            return {
                "success": False,
                "error": "name must be the name of an sktime class or function, or a handle.",
                "suggestion": _SUGGESTION,
            }
        store = get_store()
        if name in store:
            obj = store.get(name)
            if method is not None:
                return _describe_method(type(obj), method)
            about = {"handle": name, "object": describe(obj)}
            return {**_describe_class(type(obj)), **about}
        try:
            obj = _find(name.strip())
        except UnknownNameError as e:
            return {
                "success": False,
                "error": str(e),
                "error_type": "UnknownNameError",
                "did_you_mean": get_registry().suggest_names(name),
                "suggestion": _SUGGESTION,
            }
        if isinstance(obj, type):
            return _describe_class(obj) if method is None else _describe_method(obj, method)
        if method is not None:
            raise CallError(f"'{name}' is a function, so it has no methods.")
        short = name.strip().rpartition(".")[2]
        return {
            "success": True,
            "name": short,
            "kind": "function",
            "module": f"{obj.__module__}.{obj.__name__}",
            "import": import_line(short),
            "signature": _signature(obj),
            "docstring": _doc(obj),
        }

    return guarded(work, collect=False)
