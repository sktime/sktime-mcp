# User Guide: Conversational Time-Series Workflows

`sktime-mcp` connects an AI assistant to `sktime` through the Model Context Protocol (MCP). It lets the assistant discover sktime components, load data, fit models, forecast, evaluate, save artifacts, and export reproducible code through typed tools.

This guide is task-oriented: it walks through installation, connection, and four
complete workflows you can paste into a client. For the exact arguments each tool
accepts, see the {doc}`tool-reference`.

Useful links:

- Repository: https://github.com/sktime/sktime-mcp
- MCP specification and docs: https://modelcontextprotocol.io/


## What This Guide Covers

1. What MCP is, and where `sktime-mcp` fits.
2. How to install `sktime-mcp` and connect it to an MCP client.
3. What tools are available.
4. Four worked workflows:
   - discover sktime capabilities,
   - compare models, forecast and export the code,
   - work with messy business data,
   - classify time-series sensor traces.
5. Limitations.


## 1. MCP + sktime-mcp

MCP is a standard way for an AI client to call external tools. The assistant does not need to guess code from memory. It can ask a local or remote MCP server for structured capabilities, call a named tool, and receive structured results.

`sktime-mcp` is an MCP server for `sktime`. In this workshop, it runs as a local stdio process started by the client.

Key properties of this setup:

- **No account is required** for the local server.
- **No API token is required** for local stdio usage.
- **No vendor lock-in**: the same server can be used from Claude, Codex, Cursor, VS Code, Antigravity, and other MCP clients.
- **Self setup**: the command runs in your environment or your Docker container.
- **Local trust boundary**: file access follows the permissions of the server process.

```text
User request
  -> MCP client
  -> sktime-mcp server command
  -> sktime registry, data, model, or persistence operation
  -> structured result back to the assistant
```


## 2. Install and Connect

Setup has two parts:

1. Choose one install method and get a server command.
2. Add that command to an MCP client.

The examples below use stdio transport. No HTTP or SSE server is needed for this workshop.


### Pick One Install Method

Each option shows the command shape that an MCP client needs.

<details>
<summary>Option A: uv and uvx</summary>

Install `uv`. `uvx` is included with `uv`.

macOS and Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new terminal and check:

```bash
uv --version
uvx --version
```

Run `sktime-mcp` directly:

```bash
uvx sktime-mcp
```

For optional extras:

```bash
uvx --from "sktime-mcp[forecasting,mlflow]" sktime-mcp
```

MCP command shape:

```json
{
  "command": "uvx",
  "args": ["sktime-mcp"]
}
```

With extras:

```json
{
  "command": "uvx",
  "args": ["--from", "sktime-mcp[forecasting,mlflow]", "sktime-mcp"]
}
```

</details>

<details>
<summary>Option B: pip</summary>

Create an environment and install from PyPI:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "sktime-mcp[all]"
```

Windows PowerShell:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "sktime-mcp[all]"
```

Run the server from that environment:

```bash
python -m sktime_mcp.server
```

MCP command shape:

```json
{
  "command": "/absolute/path/to/.venv/bin/python",
  "args": ["-m", "sktime_mcp.server"]
}
```

If the console script is on `PATH`:

```json
{
  "command": "sktime-mcp",
  "args": []
}
```

</details>

<details>
<summary>Option C: source package</summary>

Use this for local development or a fork.

```bash
git clone https://github.com/sktime/sktime-mcp
cd sktime-mcp
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

Run from the source environment:

```bash
python -m sktime_mcp.server
```

MCP command shape:

```json
{
  "command": "/absolute/path/to/sktime-mcp/.venv/bin/python",
  "args": ["-m", "sktime_mcp.server"]
}
```

</details>

<details>
<summary>Option D: Docker</summary>

Use Docker when a local Python environment is not desired, or when you want the
server confined to a container.

> **Note:** automated publishing of `sktime/sktime-mcp` to Docker Hub is currently
> disabled, so the `:latest` tag is not guaranteed to track `main`. Building the
> image from source is the reliable route.

Build from a checkout:

```bash
git clone https://github.com/sktime/sktime-mcp
cd sktime-mcp
docker build -t sktime-mcp:local .
docker run -i --rm sktime-mcp:local
```

MCP command shape for a locally built image:

```json
{
  "command": "docker",
  "args": ["run", "-i", "--rm", "sktime-mcp:local"]
}
```

If you prefer the published image and can accept that it may lag behind `main`:

```bash
docker pull sktime/sktime-mcp:latest
docker run -i --rm sktime/sktime-mcp:latest
```

MCP command shape:

```json
{
  "command": "docker",
  "args": ["run", "-i", "--rm", "sktime/sktime-mcp:latest"]
}
```

Mount a local directory when the server needs file access:

```json
{
  "command": "docker",
  "args": [
    "run",
    "-i",
    "--rm",
    "-v",
    "/absolute/path/to/data:/data",
    "sktime/sktime-mcp:latest"
  ]
}
```

Inside the container, use the mounted path, for example `/data/sales.parquet`.

</details>


### Add It to an MCP Client

The snippets use the `uvx` command. For pip, source, or Docker, replace `command` and `args` with the matching install option above.

<details>
<summary>Claude Desktop</summary>

Open Claude Desktop settings, go to the Developer section, and edit the MCP config file.

Common config paths:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Linux: `~/.config/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\\Claude\\claude_desktop_config.json`

Add:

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

Restart Claude Desktop after saving the file.

</details>

<details>
<summary>Claude Code</summary>

Add the server from a terminal:

```bash
claude mcp add --transport stdio sktime -- uvx sktime-mcp
```

For a pip or source environment:

```bash
claude mcp add --transport stdio sktime -- /absolute/path/to/.venv/bin/python -m sktime_mcp.server
```

Check available servers:

```text
/mcp
```

</details>

<details>
<summary>Codex</summary>

Use the CLI:

```bash
codex mcp add sktime -- uvx sktime-mcp
```

Or edit `~/.codex/config.toml`:

```toml
[mcp_servers.sktime]
command = "uvx"
args = ["sktime-mcp"]
```

For pip or source:

```toml
[mcp_servers.sktime]
command = "/absolute/path/to/.venv/bin/python"
args = ["-m", "sktime_mcp.server"]
```

Use `/mcp` in the Codex TUI to confirm that the server is active.

</details>

<details>
<summary>Cursor</summary>

Open Cursor settings for MCP servers, or edit the MCP config file directly.

Common locations:

- Project: `.cursor/mcp.json`
- User/global: `~/.cursor/mcp.json`

Add:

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

Restart Cursor or reload MCP servers from the settings UI.

</details>

<details>
<summary>VS Code</summary>

Open the Command Palette and run `MCP: Open User Configuration` or `MCP: Open Workspace Folder Configuration`.

Workspace config example at `.vscode/mcp.json`:

```json
{
  "servers": {
    "sktime": {
      "command": "uvx",
      "args": ["sktime-mcp"]
    }
  }
}
```

Command-line alternative:

```bash
code --add-mcp "{\"name\":\"sktime\",\"command\":\"uvx\",\"args\":[\"sktime-mcp\"]}"
```

Official VS Code MCP docs: https://code.visualstudio.com/docs/copilot/customization/mcp-servers

</details>

<details>
<summary>Antigravity</summary>

Open Antigravity's MCP or tools settings and add a local stdio server.

Use this command shape:

```json
{
  "name": "sktime",
  "command": "uvx",
  "args": ["sktime-mcp"]
}
```

If the configuration format follows Claude or Cursor, place the server under `mcpServers`. If it follows VS Code, place it under `servers`.

</details>


### First Check

After the client is configured, ask:

> What demo datasets are available through sktime-mcp?

Expected tool behavior:

- Call `query_registry` with `task="dataset"`.
- Return the names of sktime's datasets, such as `airline` and `arrow_head`, and the
  options each one takes.



## 3. Tool Options

The server offers **19 tools**. The table groups them by need, and the
{doc}`tool-reference` documents every argument.

| Need | Tools | What they do |
| --- | --- | --- |
| Discover what sktime can do | `query_registry`, `describe_component` | Find estimators, functions, tags and datasets, and read their documentation. |
| Bring data into the session | `load_data`, `inspect_data`, `save_data` | Load datasets and files without changing them, look at them, and save results. |
| Build and run models | `instantiate`, `call_method`, `call_function` | Create any sktime object, and call any of its methods or any sktime function. |
| Evaluate and reproduce | `evaluate`, `export_code`, `save_model`, `load_model` | Cross-validate, export the session as a script, and keep fitted models. |
| Visualize | `plot` | Draw with sktime's plotting functions. |
| Manage state | `list_handles`, `release_handle`, `list_jobs`, `check_job_status`, `cancel_job` | See what is in memory, free it, and follow background work. |
| Repair the environment | `run_command` | Install missing packages where the server runs. See the warning below. |

Tool calls create objects under names, called handles, and later calls use those names.

### Preparing your own data

`load_data` reads parquet files, sktime's own file formats and sktime's datasets. It does
not read CSV, Excel, SQL or URLs, and it does not clean anything. Ask your assistant to
prepare the data in Python first, with the time in the index, and to save it with
`to_parquet`. It then loads that file and passes the frequency, such as `freq="MS"`,
because parquet does not store it. See [`load_data`](tool-reference.md) for the rules.

If you go back and forth between your own code and sktime, or if the data is large, use
{doc}`kernel-mode`, where no file is needed.

### Running work in the background

`call_method`, `call_function`, `evaluate`, and `load_data` accept **`run_async`**. The
call then returns a `job_id` at once, which the assistant follows with
`check_job_status`. Ask for it in plain language: *"train that in the background"*.

Nothing notifies you when a job completes. Ask if you want to know.

### A note on `run_command`

```{warning}
`run_command` executes an arbitrary shell command with the privileges of the
account running the server, and it is not sandboxed. It exists so the assistant
can install an optional dependency an estimator turned out to need, without
searching for the environment: the server names the missing packages and the exact
command, and the package works without a restart.

Most MCP clients let you allow or deny tools individually. Keep this one on
ask-every-time, or disable it, unless you want the assistant installing packages
and inspecting your filesystem. Running the server in Docker (Option D above)
limits it to the container.
```


## 4. Worked Examples

Each example has a prompt for your client, and the tool calls that answer it. The numbers
come from a real run with sktime 1.3. They can differ with other versions.


### Example 1: Discover sktime

> Which sktime forecasters give prediction intervals and handle missing values? Explain
> how `ThetaForecaster` is used.

```text
query_registry(task="forecaster",
               tags={"capability:pred_int": true, "capability:missing_values": true})
describe_component(name="ThetaForecaster")
describe_component(name="ThetaForecaster", method="predict_interval")
query_registry(task="function", query="split")
```

The answer comes from the installed sktime, not from the assistant's memory.


### Example 2: Compare and Forecast

> Compare a seasonal naive forecast with the theta method on the airline data, then
> forecast the next 12 months with 90% intervals. Plot it, save the forecast and give me
> the code.

```text
load_data(dataset="airline", assign_to="y")
instantiate(spec="NaiveForecaster(sp=12)", assign_to="naive")
instantiate(spec="ThetaForecaster(sp=12)", assign_to="theta")
instantiate(spec="ExpandingWindowSplitter(fh=range(1, 13), initial_window=108, step_length=12)",
            assign_to="cv")
evaluate(estimator="naive", y="y", cv="cv", scoring="MeanAbsolutePercentageError()")
evaluate(estimator="theta", y="y", cv="cv", scoring="MeanAbsolutePercentageError()")
```

The mean error over the three folds is 8.1% for the naive forecast and 6.4% for theta.

```text
call_method(handle="theta", method="fit", args=["y"],
            kwargs={"fh": {"$spec": "ForecastingHorizon(range(1, 13))"}})
call_method(handle="theta", method="predict", assign_to="forecast")
call_method(handle="theta", method="predict_interval", kwargs={"coverage": 0.9},
            assign_to="interval")
plot(args=["y", "forecast"],
     kwargs={"labels": ["sales", "forecast"], "pred_interval": "interval"})
save_data(handle="forecast", path="outputs/airline_forecast.csv", format="csv")
export_code(handle="forecast")
```

The exported script contains only the steps the forecast needs:

```python
from sktime.datasets import load_airline
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.theta import ThetaForecaster

y = load_airline()
theta = ThetaForecaster(sp=12)
theta.fit(y, fh=ForecastingHorizon(range(1, 13)))
forecast = theta.predict()
```


### Example 3: Messy Business Data

> `sales.csv` has monthly revenue with a duplicate month, a missing month and a missing
> value. Clean it, hold out the last 2 months and forecast them.

Cleaning is a decision about your data, so it happens in Python, where you can see it:

```python
import pandas as pd

sales = pd.read_csv("sales.csv", parse_dates=["date"]).set_index("date").sort_index()
sales = sales[~sales.index.duplicated()].asfreq("MS")  # the missing month becomes NaN
sales.to_parquet("sales.parquet")
```

```text
load_data(path="/data/sales.parquet", columns="revenue", freq="MS", assign_to="revenue")
call_function(function="temporal_train_test_split", args=["revenue"],
              kwargs={"test_size": 2}, assign_to=["train", "test"])
instantiate(spec="Imputer('linear') * NaiveForecaster(strategy='drift')", assign_to="model")
call_method(handle="model", method="fit", args=["train"], kwargs={"fh": [1, 2]})
call_method(handle="model", method="predict", assign_to="forecast")
```

Had the duplicate or the gap still been there, `load_data` would have failed with:

```text
freq='MS' does not fit the time index: Inferred frequency None from passed values does not
conform to passed frequency MS. Nothing was changed. Give the frequency the timestamps
follow, or fill the gaps before saving.
```

Filling the missing values is part of the model here, so it is also part of the exported
code.


### Example 4: Classify Sensor Traces

> Train a time series forest on the gunpoint data and tell me how well it does on the
> test set.

```text
load_data(dataset="gunpoint", assign_to=["X_train", "y_train"],
          options={"split": "train", "return_type": "numpy3d"})
load_data(dataset="gunpoint", assign_to=["X_test", "y_test"],
          options={"split": "test", "return_type": "numpy3d"})
instantiate(spec="TimeSeriesForestClassifier(n_estimators=10, random_state=0)",
            assign_to="classifier")
call_method(handle="classifier", method="fit", args=["X_train", "y_train"])
call_method(handle="classifier", method="predict_proba", args=["X_test"])
call_method(handle="classifier", method="score", args=["X_test", "y_test"])
```

The accuracy on the 150 test traces is 0.92. Regressors, clusterers, detectors, aligners
and transformers work the same way: create the object, then call its methods.


## 5. Limitations

- The server does what sktime does. Where sktime has a gap or a bug, the tools have it too.
- Local stdio has no authentication. Access follows the client, the environment and file
  permissions.
- Handles live in memory. Save data and models, or export the code, before you stop the
  server.
- Paths are those of the machine the server runs on. With Docker, mount your files.
- Some estimators need more packages. `describe_component` lists what is missing.


## 6. Wrap-Up

A good workflow is:

1. Ask the assistant to inspect what is available.
2. Ask for a model choice with reasons.
3. Fit, evaluate and forecast through tool calls.
4. Save the forecast.
5. Export the code, so that the result can be reproduced without the server.
