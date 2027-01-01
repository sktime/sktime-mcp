"""Command line: start the server on stdio, or run code in its kernel."""

import argparse
import asyncio
import os
import sys

from sktime_mcp import __version__
from sktime_mcp.kernel.client import KernelError
from sktime_mcp.kernel.execute import add_arguments as add_exec_arguments
from sktime_mcp.kernel.execute import main as run_exec


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the ``sktime-mcp`` console script.

    Returns
    -------
    argparse.ArgumentParser
        Parser accepting ``--version``/``-V`` and ``--help``. With no
        arguments the server starts on stdio.
    """
    parser = argparse.ArgumentParser(
        prog="sktime-mcp",
        description=(
            "MCP (Model Context Protocol) server exposing the sktime ecosystem "
            "to LLM clients. Runs on stdio when invoked without arguments."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"sktime-mcp {__version__}",
        help="print the installed sktime-mcp version and exit",
    )
    parser.add_argument(
        "--kernel",
        action="store_true",
        help="run the tools in a Python kernel that other code can share (kernel mode)",
    )
    parser.add_argument(
        "--connection-file",
        metavar="FILE",
        help="kernel mode in a running Jupyter kernel, given by its connection file",
    )
    commands = parser.add_subparsers(dest="command")
    add_exec_arguments(
        commands.add_parser("exec", help="run Python code in the kernel of a running server")
    )
    return parser


def main():
    """Main entry point."""
    # Parsed before any stdio redirection so that --version/--help reach the
    # real stdout rather than the MCP JSON-RPC stream.
    arguments = build_arg_parser().parse_args()
    if arguments.command == "exec":
        sys.exit(run_exec(arguments))
    if arguments.kernel:
        os.environ["SKTIME_MCP_MODE"] = "kernel"
    if arguments.connection_file:
        os.environ["SKTIME_MCP_KERNEL_CONNECTION_FILE"] = arguments.connection_file

    # Imported late: the exec command needs neither the server nor sktime.
    from sktime_mcp.server import run_server

    try:
        asyncio.run(run_server())
    except KernelError as e:
        sys.exit(f"sktime-mcp: {e}")
    except KeyboardInterrupt:
        print("\nINFO: sktime-mcp server shut down gracefully.")
        sys.exit(0)


if __name__ == "__main__":
    main()
