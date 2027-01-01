"""Turn JSON arguments into the Python objects sktime expects.

- an argument that is the name of a handle becomes that object
- ``{"$handle": "name"}`` does the same, and fails if the handle is missing
- ``{"$spec": "ForecastingHorizon([1, 2])"}`` builds an object in place
- ``{"$value": ...}`` passes its content on without looking for handles

The ``$`` forms also work inside lists and dictionaries. A plain string in there
stays text, since ``labels=["train", "test"]`` are words even when handles have
the same names. Only generated handles, such as ``data_1a2b3c4d``, cannot be
words and are always resolved. Everything else reaches sktime exactly as given.

Alongside the objects, the same arguments are written as Python source, which is
what ``export_code`` replays.
"""

import ast
import keyword
import re
from dataclasses import dataclass, field
from typing import Any

from sktime_mcp.core.store import HandleStore

_MARKERS = ("$handle", "$spec", "$value")
_WORD = re.compile(r"\b[A-Za-z_]\w*\b")


@dataclass
class Source:
    """A piece of Python code, with the handles and imports it relies on."""

    code: str
    handles: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)
    # Arguments that could have been meant as handles, but are not. For error hints.
    words: list[str] = field(default_factory=list)


@dataclass
class Resolved:
    """An argument as an object, and as source."""

    value: Any
    source: Source


def _expression_names(spec: str) -> set[str] | None:
    """Names loaded by ``spec``, or None when it is a block and not one expression."""
    try:
        tree = ast.parse(spec.strip(), mode="eval")
    except SyntaxError:
        return None
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def resolve_spec(spec: str, store: HandleStore) -> Resolved:
    """Build the object a spec describes, using sktime's ``craft``.

    On top of what ``craft`` knows, a spec may use ``np``, ``pd``, any public
    sktime name and any stored handle.
    """
    from sktime_mcp.core.craft import craft, shorthands
    from sktime_mcp.registry.namespace import spec_namespace

    names = _expression_names(spec)
    if names is None and not spec.startswith("\n"):
        # craft only accepts a block of code that starts with a line break.
        spec = f"\n{spec}"
    words = set(_WORD.findall(spec))
    handles = {w for w in words if store.can_use(w)}
    namespace = spec_namespace(words - handles)
    namespace.update({name: store.get(name) for name in handles})
    value = craft(spec, namespace)

    if names is None or names & shorthands():
        # Blocks ending in "return", and shorthands, only work through craft.
        extra = ", ".join(f"{n!r}: {n}" for n in sorted(namespace))
        plugin = f", namespace_plugin={{{extra}}}" if extra else ""
        source = Source(f"craft({spec!r}{plugin})", handles, {"craft", *namespace} - handles)
    else:
        source = Source(spec.strip(), names & handles, names - handles)
    return Resolved(value, source)


def resolve(value: Any, store: HandleStore, nested: bool = False) -> Resolved:
    """Resolve one argument. Raises ``HandleError`` for a missing handle."""
    if isinstance(value, str):
        if (value in store and not nested) or store.looks_generated(value):
            return Resolved(store.get(value), Source(value, {value}))
        return Resolved(value, Source(repr(value)))

    if isinstance(value, dict):
        if len(value) == 1:
            ((key, inner),) = value.items()
            if key == "$handle":
                return Resolved(store.get(inner), Source(inner, {inner}))
            if key == "$spec":
                return resolve_spec(inner, store)
            if key == "$value":
                return Resolved(inner, Source(repr(inner)))
        parts = {k: resolve(v, store, nested=True) for k, v in value.items()}
        code = ", ".join(f"{k!r}: {p.source.code}" for k, p in parts.items())
        return Resolved(
            {k: p.value for k, p in parts.items()}, _joined(f"{{{code}}}", parts.values())
        )

    if isinstance(value, list):
        items = [resolve(v, store, nested=True) for v in value]
        code = ", ".join(p.source.code for p in items)
        return Resolved([p.value for p in items], _joined(f"[{code}]", items))

    return Resolved(value, Source(repr(value)))


def resolve_call(
    args: list[Any] | None, kwargs: dict[str, Any] | None, store: HandleStore
) -> tuple[list[Any], dict[str, Any], Source]:
    """Resolve the arguments of a call. The source is what goes between its brackets."""
    positional = [resolve(a, store) for a in args or []]
    named = {k: resolve(v, store) for k, v in (kwargs or {}).items()}
    code = [p.source.code for p in positional]
    words = {k: p for k, p in named.items() if k.isidentifier() and not keyword.iskeyword(k)}
    code += [f"{k}={p.source.code}" for k, p in words.items()]
    # Names such as "capability:pred_int" can only be passed as **{...}.
    others = [f"{k!r}: {p.source.code}" for k, p in named.items() if k not in words]
    code += [f"**{{{', '.join(others)}}}"] if others else []
    source = _joined(", ".join(code), [*positional, *named.values()])
    given = [*(args or []), *(kwargs or {}).values()]
    source.words = [v for v in given if isinstance(v, str) and v.isidentifier() and v not in store]
    return [p.value for p in positional], {k: p.value for k, p in named.items()}, source


def _joined(code: str, parts: Any) -> Source:
    source = Source(code)
    for part in parts:
        source.handles |= part.source.handles
        source.names |= part.source.names
    return source
