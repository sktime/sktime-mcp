"""Remember each step as Python code, so a session can be replayed.

Every call that succeeds is recorded as the line a person would have written.
``script_for`` walks back from a handle, keeps the steps it depends on, and adds
the imports.
"""

import ast
import threading
from dataclasses import dataclass, field

from sktime_mcp.core.arguments import Source

# Methods that only read an object. Any other method might change it, so it is
# kept when the object is exported.
_READ_ONLY = (
    "predict",
    "transform",
    "inverse_transform",
    "get_",
    "score",
    "split",
    "evaluate",
    "clone",
    "save",
    "is_",
    "load",
    "decision_function",
    "__",
)
_MUTATING = ("predict_and_update", "update")


def changes_object(method: str) -> bool:
    """Whether calling ``method`` may change the object it is called on."""
    return method.startswith(_MUTATING) or not method.startswith(_READ_ONLY)


@dataclass
class Step:
    """One recorded step."""

    code: str
    assigns: set[str] = field(default_factory=set)
    changes: set[str] = field(default_factory=set)
    uses: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)
    imports: set[str] = field(default_factory=set)
    # Code the agent or person ran in the shared kernel, kept as written.
    own_code: bool = False
    failed: bool = False

    def touches(self, name: str) -> bool:
        """Whether this step makes ``name``, or might change it."""
        return name in self.assigns | self.changes or (self.own_code and name in self.uses)


class History:
    """The steps of a session, in order."""

    def __init__(self):
        self._steps: list[Step] = []
        self._guard = threading.Lock()

    def add(self, step: Step) -> None:
        """Record a step."""
        with self._guard:
            self._steps.append(step)

    def add_call(
        self,
        source: Source,
        assigns: list[str],
        *,
        changes: set[str] | None = None,
        unpack: bool = False,
        imports: set[str] | None = None,
    ) -> None:
        """Record ``assigns = source``."""
        target = ", ".join(assigns) + ("," if unpack and len(assigns) == 1 else "")
        code = f"{target} = {source.code}" if assigns else source.code
        self.add(
            Step(
                code,
                set(assigns),
                changes or set(),
                set(source.handles),
                set(source.names),
                imports or set(),
            )
        )

    def add_own_code(self, code: str, failed: bool = False) -> None:
        """Record code that was run in the shared kernel outside the tools."""
        try:
            tree = ast.parse(code)
        except SyntaxError:  # IPython magics and shell commands
            self.add(Step(code, own_code=True, failed=failed))
            return
        loads, stores = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                (loads if isinstance(node.ctx, ast.Load) else stores).add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                stores.add(node.name)
            elif isinstance(node, ast.alias):
                stores.add((node.asname or node.name).split(".")[0])
        self.add(Step(code, set(), stores, loads, own_code=True, failed=failed))

    def clear(self) -> None:
        """Forget all steps."""
        with self._guard:
            self._steps.clear()

    def steps_for(self, handle: str) -> list[Step]:
        """The steps that ``handle`` depends on, in the order they ran."""
        with self._guard:
            steps = list(self._steps)
        # Nothing after the last step that mentions the handle can matter to it.
        while steps and not steps[-1].touches(handle):
            steps.pop()
        needed, kept = {handle}, []
        for step in reversed(steps):
            # The agent's own code can have effects that its text does not show,
            # so it is always kept.
            if not step.own_code and not needed & (step.assigns | step.changes):
                continue
            kept.append(step)
            needed -= step.assigns
            needed |= step.uses | step.changes
        return kept[::-1]

    def script_for(self, handle: str) -> tuple[str, list[str]]:
        """A runnable script for ``handle``, and warnings about what it cannot cover."""
        from sktime_mcp.registry.namespace import import_line

        steps = self.steps_for(handle)
        if not any(handle in step.assigns | step.changes for step in steps):
            return "", [f"No recorded step created '{handle}'."]
        warnings = []
        imports: set[str] = set()
        for step in steps:
            imports |= step.imports
            for name in step.names:
                if name == "craft":
                    imports.add("from sktime.registry import craft")
                    continue
                line = import_line(name)
                if line:
                    imports.add(line)
        body = []
        for step in steps:
            if step.own_code:
                reason = "raised an error" if step.failed else None
                try:
                    ast.parse(step.code)
                except SyntaxError:
                    reason = reason or "use IPython syntax"
                if reason:
                    warnings.append(f"Some cells {reason} and were commented out.")
                    body.append("\n".join(f"# {line}" for line in step.code.splitlines()))
                    continue
            body.append(step.code.strip())
        header = "\n".join(sorted(imports, key=lambda line: (line.startswith("from"), line)))
        parts = [part for part in (header, "\n".join(body)) if part]
        return "\n\n".join(parts) + "\n", sorted(set(warnings))


_history: History | None = None


def get_history() -> History:
    """The history of this process."""
    global _history
    if _history is None:
        _history = History()
    return _history
