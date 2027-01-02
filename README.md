# sktime-mcp

<!-- mcp-name: io.github.sktime/sktime-mcp -->

**[Read the Documentation](https://sktime-mcp.readthedocs.io/en/latest/)** | **[PyPI Package](https://pypi.org/project/sktime-mcp/)**


**MCP (Model Context Protocol) layer for sktime - Registry-Driven for LLMs**

A semantic engine that exposes sktime's native registry and semantics to Large Language Models, enabling them to:

- 🔍 **Discover** valid estimators
- 🧠 **Reason** about estimator capabilities  
- 🔗 **Compose** compatible estimators
- ⚡ **Execute** real sktime workflows on real data

## 🎯 Design Philosophy

This MCP is **not** just documentation or static code analysis. It is a **semantic engine** for programmatic model usage.

### Key Principles

1. **sktime as Source of Truth** - Model metadata comes from `all_estimators`, estimator tags, and sktime's API contracts.

2. **Registry-First** - Instead of `File → Class → Infer Relationships`, we do `Registry → Semantics → Execution`.

3. **A Mirror of sktime** - A tool call does what the same line of sktime code does, for every public class, method and function. Arguments keep sktime's names, nothing is filled in, and errors are sktime's own.

> **Coming from 0.1?** Version 0.2 replaces the old tools. The [changelog](https://sktime-mcp.readthedocs.io/en/latest/changelog.html) shows the new call for each of them.

### How It Works

A tool call is checked, turned into Python objects, and passed to sktime. The result is kept under a name, its handle, and the step is recorded as the line of Python code you would have written.

- **Standalone mode** (default): the server keeps the objects. Your own data comes in, and results go out, through files.
- **Kernel mode**: the tools and your own code share one Python kernel, and handles are its variables. Start it with `sktime-mcp --kernel` (needs the `kernel` extra).

See [Architecture](https://sktime-mcp.readthedocs.io/en/latest/developer/architecture.html) for the design.

## 🛠️ Installation

### Zero-install via uvx (recommended)

If you have [uv](https://github.com/astral-sh/uv) installed, no separate installation step is needed. Just update your MCP client config (see [Connecting from an LLM Client](#connecting-from-an-llm-client) below) and `uvx` will handle the rest automatically.

```bash
# Verify uv is available
uvx sktime-mcp --help
```

### pip

```bash
pip install sktime-mcp

# With optional extras (more forecasting models)
pip install "sktime-mcp[all]"
```

### Development installation

```bash
git clone https://github.com/sktime/sktime-mcp
cd sktime-mcp
python3 -m pip install -e ".[dev]"
```

### 🐳 Docker

Run without installing anything locally (only Docker required):

```bash
# Build the image
docker build -t sktime-mcp .

# Run the MCP server (stdio transport)
docker run -i sktime-mcp
```

Or use Docker Compose:

```bash
docker compose build
docker compose run sktime-mcp
```

**Claude Desktop** — use Docker as the MCP server command:

```json
{
  "mcpServers": {
    "sktime": {
      "command": "docker",
      "args": ["run", "-i", "--rm", "sktime-mcp"]
    }
  }
}
```

Environment variables can be passed at runtime:

```bash
docker run -i -e SKTIME_MCP_LOG_LEVEL=DEBUG sktime-mcp
```

For a more detailed first-time setup flow, including MCP server verification and troubleshooting, see [Beginner Setup](#-beginner-setup-firsttime-users).

## 🧭 Beginner Setup (First‑Time Users)

If you are new to sktime‑mcp or to MCP‑based workflows, this section provides a minimal starting point to help you verify that your setup is working correctly.

### What is MCP?
The Model Context Protocol (MCP) allows Large Language Models (LLMs) to discover, reason about, and execute sktime workflows programmatically. This project exposes sktime’s estimator registry and semantics in a structured way so that LLMs can compose and run real time-series pipelines. Execution uses the server account's privileges; tool schemas do not provide a sandbox.

### Prerequisites
- Python 3.10 or newer
- A working Python virtual environment (recommended)
- `pip` installed

### macOS / Unix-like first-time setup

For macOS or Unix-like shells, create an isolated virtual environment before installing the package:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install sktime-mcp
```

For development (if you want to modify the source):

```bash
python -m pip install -e ".[dev]"
```

**Verify that the MCP server starts:**

```bash
sktime-mcp
```

If the `sktime-mcp` console command is not found (e.g. the script was not placed on your `PATH`), use the module fallback instead — this is also the recommended form when an MCP client needs to target a specific Python environment:

```bash
python -m sktime_mcp.server
```

**Common first-time issues:**

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `command not found: sktime-mcp` | Scripts directory not on `PATH` | Run `python -m sktime_mcp.server` or add `.venv/bin` to your `PATH` |
| `ModuleNotFoundError: sktime_mcp` | Package not installed in the active environment | Confirm `.venv` is active (`which python`) and re-run `pip install sktime-mcp` |
| `pip: command not found` | System `pip` not available | Use `python -m pip` instead of bare `pip` |
| Wrong Python version selected | Multiple Python installations | Invoke `python3 -m venv .venv` explicitly and always use `python` inside the activated environment |

### Minimal Setup Check

After completing the steps above, confirm the server starts with `sktime-mcp`. See the [macOS / Unix-like first-time setup](#macos--unix-like-first-time-setup) section for the fallback command and common error solutions.

> **Note:** On Windows, the `sktime-mcp` command may be installed to a directory
> not on your `PATH` (e.g., `%APPDATA%\Python\Python3xx\Scripts`). Either add
> that directory to your `PATH` or use `python -m sktime_mcp.server` instead.


## 🚀 Quick Start

### Running the MCP Server
#### Standard Stdio Mode (for MCP Clients)
```bash
sktime-mcp
```

#### HTTP/SSE Mode via FastAPI (for Web Browsers or ChatGPT)
To expose the MCP server as a REST API over SSE (Server-Sent Events) for direct consumption:
```bash
export SKTIME_MCP_HTTP_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
PYTHONPATH=src .venv/bin/uvicorn sktime_mcp.app:app --host 127.0.0.1 --port 8001
```
This exposes standard SSE on `/sse` and message passing on `/messages/`. Every request except the `/` health check must send `Authorization: Bearer <token>`. The server refuses to start without `SKTIME_MCP_HTTP_TOKEN` unless you set `SKTIME_MCP_HTTP_INSECURE=true`, which is only meant for local testing.

> **Warning:** the server includes `run_command`, which runs arbitrary shell commands on the host. Anyone holding the token has full control of the machine. Do not expose it publicly without a token, and keep the token secret.

> **Note for ChatGPT Web Users:** ChatGPT runs in the cloud and cannot connect to `http://127.0.0.1` (you will get an "Unsafe URL" error). You must expose your local server to the internet using a secure tunnel like [ngrok](https://ngrok.com/):
> ```bash
> ngrok http 8001
> ```
> Requests through ngrok arrive with the ngrok hostname, so add it to the allowed hosts before starting the server, e.g. `SKTIME_MCP_HTTP_ALLOWED_HOSTS="<your-ngrok-id>.ngrok-free.app"`. Then use the provided `https://<your-ngrok-id>.ngrok-free.app/sse` URL in ChatGPT.

### Configuration (Environment Variables)

You can configure the server's behavior at runtime using environment variables:

- `SKTIME_MCP_MAX_RESPONSE_TOKENS`: Maximum tokens allowed per tool response (e.g., `10000`). If a response exceeds this limit, the largest lists/dicts/strings in the result are capped (keeping the first entries) so the response stays valid JSON, and a `truncated` object describes what was cut. Set to `0` (default) for unlimited.
- `SKTIME_MCP_LOG_LEVEL`: Server logging verbosity level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). Defaults to `WARNING`.
- `SKTIME_MCP_JOB_MAX_AGE_HOURS`: Hours a finished background job is kept before cleanup (minimum `1`; running and pending jobs are never pruned). Defaults to `24`.
- `SKTIME_MCP_MODE`: `standalone` (default) keeps objects in the server, `kernel` shares a Python kernel with your own code.

### Connecting from an LLM Client

The server uses stdio transport by default, compatible with Claude Desktop, Claude Code, and other MCP clients.

**Claude Desktop** — add to your config file:

| Platform | Config path |
|----------|-------------|
| macOS    | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Linux    | `~/.config/claude/claude_desktop_config.json` |
| Windows  | `%APPDATA%\Claude\claude_desktop_config.json` |

**With uvx (recommended — no prior install needed):**
```json
{
  "mcpServers": {
    "sktime": {
      "command": "uvx",
      "args": ["sktime-mcp"]
    }
  }
}
```

**With optional extras:**
```json
{
  "mcpServers": {
    "sktime": {
      "command": "uvx",
      "args": ["--from", "sktime-mcp[forecasting]", "sktime-mcp"]
    }
  }
}
```

**With pip-installed package:**

If installed in a virtual environment, supply the absolute path to that environment's Python binary:
```json
{
  "mcpServers": {
    "sktime": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "sktime_mcp.server"]
    }
  }
}
```
On Windows:
```json
{
  "mcpServers": {
    "sktime": {
      "command": "C:\\path\\to\\.venv\\Scripts\\python.exe",
      "args": ["-m", "sktime_mcp.server"]
    }
  }
}
```

If the console script is on your system `PATH`:
```json
{
  "mcpServers": {
    "sktime": {
      "command": "sktime-mcp"
    }
  }
}
```

## ⚙️ Configuration

The server can be configured via environment variables:

| Environment Variable | Description | Default |
|----------------------|-------------|---------|
| `SKTIME_MCP_LOG_LEVEL` | Logging verbosity (e.g. `INFO`, `DEBUG`, `WARNING`). `INFO` logs redacted tool arguments and a one-line result summary; `DEBUG` adds the redacted result body. Credentials (passwords, tokens, API keys) are masked and long strings / inline data are truncated before logging. | `"WARNING"` |
| `SKTIME_MCP_LOG_PATH` | Optional file path to output logs to in addition to stderr | (None) |
| `SKTIME_MCP_MODE` | `standalone`, or `kernel` to share a Python kernel with your own code (needs the `kernel` extra) | `"standalone"` |
| `SKTIME_MCP_KERNEL_CONNECTION_FILE` | Jupyter connection file of a running kernel to attach to; selects kernel mode | (None) |
| `SKTIME_MCP_JOB_MAX_AGE_HOURS` | Hours a finished job is kept; minimum `1`; running/pending jobs are never removed | `24` |
| `SKTIME_MCP_JOB_CLEANUP_INTERVAL` | Seconds between cleanup checks; minimum `1` | `3600` |
| `SKTIME_MCP_HTTP_TOKEN` | Bearer token required by the HTTP/SSE app | (None, app refuses to start) |
| `SKTIME_MCP_HTTP_INSECURE` | Allow the HTTP/SSE app to start without a token (`true`/`false`) | `"false"` |
| `SKTIME_MCP_HTTP_ALLOWED_HOSTS` | Comma-separated `Host` header values the HTTP/SSE app accepts (DNS-rebinding protection) | `"127.0.0.1,127.0.0.1:*,localhost,localhost:*"` |
| `SKTIME_MCP_HTTP_ALLOWED_ORIGINS` | Comma-separated `Origin` values the HTTP/SSE app accepts, also used as the CORS allow-list | (None) |
| `SKTIME_MCP_MAX_DATA_HANDLES` | Maximum data handles before the least recently used one is dropped (standalone mode); minimum `1` | `50` |
| `SKTIME_MCP_MAX_RESPONSE_TOKENS` | Response token budget; `0` means unlimited | `0` |

Integer settings are validated on every read. Invalid values produce a warning and use the default.

## 📚 Available Tools

The full tool reference is in the project documentation: https://sktime-mcp.readthedocs.io/en/latest/

| Need | Tools | What they do |
| --- | --- | --- |
| Discover what sktime can do | `query_registry`, `describe_component` | Find estimators, functions, tags and datasets, and read their documentation. |
| Bring data into the session | `load_data`, `inspect_data`, `save_data` | Load datasets and files without changing them, look at them, and save results. |
| Build and run models | `instantiate`, `call_method`, `call_function` | Create any sktime object, and call any of its methods or any sktime function. |
| Evaluate and reproduce | `evaluate`, `export_code`, `save_model`, `load_model` | Cross-validate, export the session as a script, and keep fitted models. |
| Visualize | `plot` | Draw with sktime's plotting functions. |
| Manage state | `list_handles`, `release_handle`, `list_jobs`, `check_job_status`, `cancel_job` | See what is in memory, free it, and follow background work. |
| Repair the environment | `run_command` | Install missing packages where the server runs. It runs any shell command, so keep it on ask-every-time. |

Tool calls create objects under names, called handles, and later calls use those names:

```text
load_data(dataset="airline", assign_to="y")
instantiate(spec="Detrender() * NaiveForecaster(sp=12)", assign_to="model")
call_method(handle="model", method="fit", args=["y"], kwargs={"fh": [1, 2, 3]})
call_method(handle="model", method="predict", assign_to="y_pred")
export_code(handle="y_pred")
```

Your own data comes in as a parquet file, exactly as you saved it. In [kernel mode](https://sktime-mcp.readthedocs.io/en/latest/kernel-mode.html) the tools and your own code share one Python kernel, and no file is needed.

## 🔄 Example LLM Flows

See the [User Guide](https://sktime-mcp.readthedocs.io/en/latest/user-guide.html) for end-to-end workflow examples, including:
- Discovering sktime coverage
- Comparing models, forecasting and exporting the code
- Working with messy business data
- Time-series classification

## 📁 Project Structure

```
sktime-mcp/
├── src/sktime_mcp/
│   ├── server.py           # MCP handlers
│   ├── cli.py              # Command line
│   ├── tools/              # One function per tool, and the tool catalogue
│   ├── core/               # Handles, arguments, calls to sktime, history, jobs
│   ├── registry/           # What sktime offers
│   └── kernel/             # Kernel mode
├── docs/                   # Sphinx documentation source
├── tests/                  # Test suite
├── Dockerfile              # Multi-stage container build
├── docker-compose.yml      # Compose service definition
└── .dockerignore           # Docker build context filter
```

## 🧪 Running Tests

```bash
pytest tests/
```

## Local Quality Checks

Run standardized local checks before raising a PR:

```bash
make check
```

Auto-fix formatting and fixable lint issues:

```bash
make format-fix
```

If `make` is unavailable (common on Windows), run the equivalent commands:

```bash
ruff format --check .
ruff check .
pytest
```

### Pre-Commit Hooks (Recommended)
To ensure your code meets quality standards before pushing, install the pre-commit hooks:
```bash
make install-hooks
```
This will automatically run Ruff and Pytest on your code every time you make a commit.