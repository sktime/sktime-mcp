"""The server's connection to the shared kernel."""

import json
import logging
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from sktime_mcp import __version__
from sktime_mcp.core.environment import install_command

logger = logging.getLogger(__name__)

FILE_PREFIX = "sktime-mcp-"
_START_TIMEOUT = 120
_INSIDE = "__import__('sktime_mcp.kernel.inside', fromlist=['inside'])"


class KernelError(RuntimeError):
    """The shared kernel cannot be used. The message goes to the client as is."""


def require_extra() -> None:
    """Fail with the install command when the kernel extra is missing."""
    try:
        import ipykernel  # noqa: F401
        import jupyter_client  # noqa: F401
    except ImportError as e:
        raise KernelError(
            f"Kernel mode needs extra packages ({e}). Install them with: "
            + install_command("sktime-mcp[kernel]")
        ) from e


def find_connection_file(name: str) -> str:
    """Full path of a Jupyter connection file, from a path, file name or kernel id."""
    from jupyter_client import find_connection_file as find

    path = Path(name).expanduser()
    if path.is_file():
        return str(path.resolve())
    try:
        return find(name)
    except OSError as e:
        raise KernelError(
            f"There is no Jupyter connection file '{name}'. In the notebook, "
            "%connect_info shows the file of its kernel."
        ) from e


def connect(connection_file: str) -> Any:
    """A client with open channels to a kernel."""
    from jupyter_client.blocking import BlockingKernelClient

    client = BlockingKernelClient(connection_file=connection_file)
    client.load_connection_file()
    client.start_channels()
    return client


class Kernel:
    """A kernel the server started, or one it was attached to.

    Requests run one at a time, as cells of a notebook do.
    """

    def __init__(self, connection_file: str | None = None):
        require_extra()
        self.owned = connection_file is None
        if self.owned:
            from jupyter_core.paths import jupyter_runtime_dir

            folder = Path(jupyter_runtime_dir())
            folder.mkdir(parents=True, exist_ok=True)
            self.connection_file = str(folder / f"{FILE_PREFIX}{os.getpid()}.json")
        else:
            self.connection_file = find_connection_file(connection_file)
        self._process: subprocess.Popen | None = None
        self._client: Any = None
        self._lock = threading.Lock()

    @property
    def instructions(self) -> str:
        """What an agent has to know to run its own code in the kernel."""
        command = " ".join(
            shlex.quote(part)
            for part in (
                sys.executable,
                *("-m", "sktime_mcp", "exec", "--connection-file"),
                self.connection_file,
            )
        )
        return (
            "This server runs in kernel mode: its tools work inside a Python kernel that your own "
            "code can share. Handles are variables of that kernel. To run your own Python code "
            f"there, use your shell: {command} -c 'CODE', or give a script file instead of -c, or "
            "- to read from standard input. Variables you create are available to the tools by "
            "name, and the other way round, so nothing has to be saved and loaded. The kernel runs "
            "one thing at a time."
        )

    # -- life cycle --------------------------------------------------------

    def _launch(self) -> None:
        from jupyter_client.connect import write_connection_file

        write_connection_file(self.connection_file)
        self._process = subprocess.Popen(
            [sys.executable, "-m", "ipykernel_launcher", "-f", self.connection_file],
            stdin=subprocess.DEVNULL,
            stdout=2,  # the server's own stdout carries the MCP messages
            stderr=2,
            # The kernel stops by itself when this process is gone.
            env={**os.environ, "JPY_PARENT_PID": str(os.getpid())},
            start_new_session=True,
        )

    def _alive(self) -> bool:
        if self._process is not None:
            return self._process.poll() is None
        return bool(self._client.hb_channel.is_beating())

    def _connect(self) -> None:
        """Open the connection, starting the kernel first if it is ours."""
        if self.owned:
            self._launch()
        self._client = connect(self.connection_file)
        try:
            self._client.hb_channel.unpause()
            versions = self._evaluate(f"{_INSIDE}.attach()", timeout=_START_TIMEOUT)
            self._check_versions(versions)
        except Exception:
            self._disconnect()
            raise

    def _check_versions(self, versions: dict[str, Any]) -> None:
        import sktime

        ours = {"sktime": sktime.__version__, "sktime_mcp": __version__}
        different = [
            f"{name.replace('_', '-')} {versions[name]} in the kernel and {ours[name]} in the server"
            for name in ours
            if versions[name] != ours[name]
        ]
        if different:
            raise KernelError(
                f"The kernel uses other versions than this server: {'; '.join(different)}. "
                f"Install the same versions. The kernel runs {versions['executable']}, the server "
                f"{sys.executable}."
            )

    def _disconnect(self) -> None:
        if self._client is not None:
            self._client.stop_channels()
            self._client = None
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None

    def start(self) -> None:
        """Connect now instead of at the first tool call."""
        with self._lock:
            if self._client is None:
                self._connect()

    def close(self) -> None:
        """Disconnect. A kernel that the server started is stopped."""
        # A long call may hold the lock. Stopping its kernel makes it return.
        process = self._process
        if process is not None:
            process.terminate()
        with self._lock:
            self._disconnect()
        if self.owned:
            Path(self.connection_file).unlink(missing_ok=True)

    # -- requests ----------------------------------------------------------

    def _evaluate(self, expression: str, timeout: float | None = None) -> Any:
        """Value of an expression that gives an ``inside.Response``."""
        request = self._client.execute(
            "", silent=True, user_expressions={"response": expression}, allow_stdin=False
        )
        deadline = None if timeout is None else time.monotonic() + timeout
        missed = 0
        while True:
            with suppress(queue.Empty):
                reply = self._client.get_shell_msg(timeout=1)
                if reply["parent_header"].get("msg_id") == request:
                    break
                continue
            # A busy kernel still answers heartbeats, so only a dead one misses several.
            missed = 0 if self._alive() else missed + 1
            if missed >= (1 if self.owned else 10):
                raise KernelError("dead")
            if deadline is not None and time.monotonic() > deadline:
                raise KernelError(
                    f"The kernel did not answer within {timeout:.0f} seconds. It may be busy with "
                    "other code."
                )
        content = reply["content"]
        if content["status"] != "ok":
            raise KernelError(f"The kernel did not run the request ({content['status']}).")
        result = content["user_expressions"]["response"]
        if result["status"] != "ok":
            if result["ename"] in ("ModuleNotFoundError", "ImportError"):
                raise KernelError(
                    f"sktime-mcp cannot be imported in the kernel: {result['evalue']}. Install it "
                    "there, for example by running this in the notebook: "
                    f"%pip install sktime-mcp=={__version__}"
                )
            raise KernelError(f"{result['ename']}: {result['evalue']}")
        from sktime_mcp.kernel.inside import MIME_TYPE

        return json.loads(result["data"][MIME_TYPE])

    def run_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run a tool inside the kernel."""
        with self._lock:
            try:
                if self._client is None:
                    self._connect()
                request = f"{_INSIDE}.run({name!r}, {json.dumps(arguments)!r})"
                return self._evaluate(request)
            except KernelError as e:
                message = str(e)
                if message == "dead":
                    message = self._died()
                logger.error("Kernel: %s", message)
                return {"success": False, "error": message, "error_type": "KernelError"}

    def _died(self) -> str:
        code = self._process.poll() if self._process is not None else None
        self._disconnect()
        if not self.owned:
            return (
                "The attached kernel does not answer. If it was restarted, its variables are gone, "
                "and the next call connects again."
            )
        return (
            f"The kernel stopped while running this (exit code {code}), for example because it ran "
            "out of memory. All its variables are lost. The next call starts a new kernel."
        )


_kernel: Kernel | None = None


def start_kernel_mode() -> Kernel | None:
    """Set up the shared kernel if the settings ask for it."""
    global _kernel
    from sktime_mcp.config import settings

    if settings.mode == "kernel" and _kernel is None:
        _kernel = Kernel(settings.kernel_connection_file)
    return _kernel


def stop_kernel_mode() -> None:
    """Undo :func:`start_kernel_mode`."""
    global _kernel
    if _kernel is not None:
        _kernel.close()
        _kernel = None


def active_kernel() -> Kernel | None:
    """The shared kernel, or None in standalone mode."""
    return _kernel
