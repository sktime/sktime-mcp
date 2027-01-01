"""``sktime-mcp exec``: run code in the kernel that the server uses."""

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from sktime_mcp.kernel.client import (
    FILE_PREFIX,
    KernelError,
    connect,
    find_connection_file,
    require_extra,
)

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare the options of the subcommand."""
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-c", dest="code", metavar="CODE", help="code to run")
    source.add_argument("file", nargs="?", help="script to run, or - for standard input")
    parser.add_argument(
        "--connection-file",
        metavar="FILE",
        help="kernel to use; only needed when several servers run in kernel mode",
    )


def _running_kernel() -> str:
    """The connection file of the only server in kernel mode."""
    import psutil
    from jupyter_core.paths import jupyter_runtime_dir

    from sktime_mcp.config import settings

    if settings.kernel_connection_file:
        return find_connection_file(settings.kernel_connection_file)
    running = [
        path
        for path in Path(jupyter_runtime_dir()).glob(f"{FILE_PREFIX}*.json")
        if (pid := path.stem.removeprefix(FILE_PREFIX)).isdigit() and psutil.pid_exists(int(pid))
    ]
    if not running:
        raise KernelError(
            "No sktime-mcp server is running in kernel mode. Start it with sktime-mcp --kernel."
        )
    if len(running) > 1:
        files = "\n  ".join(str(path) for path in sorted(running))
        raise KernelError(f"Several servers run. Pass --connection-file with one of:\n  {files}")
    return str(running[0])


def _show(message: dict[str, Any]) -> None:
    content = message["content"]
    kind = message["msg_type"]
    if kind == "stream":
        target = sys.stderr if content["name"] == "stderr" else sys.stdout
        print(content["text"], end="", file=target, flush=True)
    elif kind in ("execute_result", "display_data"):
        print(content["data"].get("text/plain", ""), flush=True)
    elif kind == "error":
        text = "\n".join(content["traceback"])
        print(text if sys.stderr.isatty() else _ANSI.sub("", text), file=sys.stderr, flush=True)


def execute(code: str, connection_file: str) -> int:
    """Run ``code``, show its output as it comes, and return an exit code."""
    client = connect(connection_file)
    try:
        client.wait_for_ready(timeout=None)
        reply = client.execute_interactive(
            code, store_history=True, allow_stdin=False, output_hook=_show
        )
    except KeyboardInterrupt:
        client.control_channel.send(client.session.msg("interrupt_request", {}))
        print("Interrupted.", file=sys.stderr)
        return 130
    finally:
        client.stop_channels()
    return 0 if reply["content"]["status"] == "ok" else 1


def main(arguments: argparse.Namespace) -> int:
    """Entry point of the subcommand."""
    try:
        require_extra()
        if arguments.code is not None:
            code = arguments.code
        elif arguments.file == "-":
            code = sys.stdin.read()
        else:
            code = Path(arguments.file).read_text(encoding="utf-8")
        name = arguments.connection_file
        return execute(code, find_connection_file(name) if name else _running_kernel())
    except (KernelError, OSError, RuntimeError) as e:
        print(f"sktime-mcp exec: {e}", file=sys.stderr)
        return 2
