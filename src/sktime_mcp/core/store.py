"""Named objects: models, data, splitters, metrics, horizons and results.

Everything a tool creates is stored under a name, called a handle. In standalone
mode the names live in this process. In kernel mode the same interface reads and
writes the variables of a Python kernel (see ``sktime_mcp.kernel``), so a handle
is simply a variable name.
"""

import keyword
import logging
import re
import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import MutableMapping
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)

_GENERATED = re.compile(r"^(est|data|obj)_[0-9a-f]{8}$")
MAX_OBJECTS = 100


class HandleError(LookupError):
    """A handle does not exist, was evicted, or has an unusable name."""


def is_data(obj: Any) -> bool:
    """True for containers that hold data rather than behaviour."""
    import numpy as np
    import pandas as pd

    return isinstance(obj, (pd.Series, pd.DataFrame, pd.Index, np.ndarray))


def is_sktime_object(obj: Any) -> bool:
    """True for instances of sktime, skbase and scikit-learn classes."""
    from skbase.base import BaseObject
    from sklearn.base import BaseEstimator

    if isinstance(obj, type):
        return False
    return isinstance(obj, (BaseObject, BaseEstimator)) or type(obj).__module__.startswith(
        ("sktime.", "sklearn.")
    )


def check_name(name: str) -> str:
    """Return ``name`` if it can be used as a handle, else raise."""
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise HandleError(f"{name!r} is not a valid name. Use a Python variable name.")
    if name.startswith("_"):
        raise HandleError(f"{name!r} starts with an underscore, which is reserved.")
    return name


class HandleStore:
    """Named objects held in this process.

    At most ``max_data`` data containers and ``MAX_OBJECTS`` other objects are
    kept. Past that, the ones used least recently are dropped, and asking for
    them again says so.
    """

    # True when the names are the variables of a kernel that other code uses too.
    shared = False

    def __init__(self, max_data: int | None = None):
        self._max_data = max_data
        self._objects: MutableMapping[str, Any] = OrderedDict()
        self._created: dict[str, datetime] = {}
        self._locks: dict[int, threading.Lock] = {}
        self._evicted: deque[str] = deque(maxlen=1024)
        self._guard = threading.RLock()

    # -- what a kernel-backed store replaces ------------------------------

    def _known(self, name: str) -> bool:
        return name in self._objects

    def _touch(self, name: str) -> None:
        self._objects.move_to_end(name)

    def _make_room(self) -> None:
        for is_kind, limit in ((True, self.max_data), (False, MAX_OBJECTS)):
            names = [n for n, obj in self._objects.items() if is_data(obj) is is_kind]
            for name in names[: max(0, len(names) - limit)]:
                self.release(name)
                self._evicted.append(name)
                logger.info("Evicted handle %s (limit %d reached)", name, limit)

    # -- interface ---------------------------------------------------------

    @property
    def max_data(self) -> int:
        from sktime_mcp.config import settings

        return self._max_data or settings.max_data_handles

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self._known(name)

    def can_use(self, name: object) -> bool:
        """Whether ``name`` can be asked for. In a kernel that includes functions and classes."""
        return isinstance(name, str) and self._known(name)

    def get(self, name: str) -> Any:
        """Return the object called ``name`` or raise ``HandleError``."""
        with self._guard:
            if not self.can_use(name):
                raise HandleError(self.describe_missing(name))
            self._touch(name)
            return self._objects[name]

    def describe_missing(self, name: str) -> str:
        """Say why ``name`` cannot be found, and which handles exist."""
        if name in self._evicted:
            return (
                f"Handle '{name}' was evicted because the limit on stored handles was "
                "reached. Create it again."
            )
        names = self.names()
        known = f" Recent handles: {', '.join(names[-5:])}." if names else " No handles exist yet."
        return f"Handle '{name}' not found.{known}"

    def looks_generated(self, name: str) -> bool:
        """True if ``name`` has the form of a generated handle."""
        return bool(_GENERATED.match(name))

    def put(self, obj: Any, name: str | None = None) -> str:
        """Store ``obj`` and return its handle. An existing name is rebound."""
        with self._guard:
            if name is None:
                prefix = "data" if is_data(obj) else "est" if is_sktime_object(obj) else "obj"
                name = f"{prefix}_{uuid.uuid4().hex[:8]}"
            else:
                check_name(name)
            self._objects[name] = obj
            self._created[name] = datetime.now()
            self._touch(name)
            self._make_room()
            return name

    def release(self, name: str) -> None:
        """Forget ``name``. The object is freed once nothing else uses it."""
        with self._guard:
            if not self.can_use(name):
                raise HandleError(self.describe_missing(name))
            obj = self._objects.pop(name)
            self._created.pop(name, None)
            if not any(other is obj for other in self._objects.values()):
                self._locks.pop(id(obj), None)

    def names(self) -> list[str]:
        """All handles, least recently used first."""
        with self._guard:
            return list(self._objects)

    def names_of(self, obj: Any) -> list[str]:
        """All handles of this one object."""
        with self._guard:
            return [name for name in self.names() if self._objects[name] is obj]

    def created(self, name: str) -> datetime | None:
        """When ``name`` was stored by a tool, or None if it was not."""
        return self._created.get(name)

    def lock(self, obj: Any) -> threading.Lock:
        """The lock that keeps two calls from changing ``obj`` at the same time."""
        with self._guard:
            return self._locks.setdefault(id(obj), threading.Lock())

    def clear(self) -> None:
        """Forget every handle."""
        with self._guard:
            for name in self.names():
                self.release(name)


_store: HandleStore | None = None


def get_store() -> HandleStore:
    """The store all tools use."""
    global _store
    if _store is None:
        _store = HandleStore()
    return _store


def set_store(store: HandleStore | None) -> None:
    """Replace the store, which is how kernel mode takes over."""
    global _store
    _store = store
