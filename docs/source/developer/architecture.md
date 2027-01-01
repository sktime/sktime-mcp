# Architecture

`sktime-mcp` lets an assistant do in tools what a person does with sktime in Python. One
rule shapes the design: **sktime does the work**. The server finds names, builds
arguments, calls sktime and describes what came back. It has no branches per estimator
type, no defaults of its own and no copy of anything sktime does, so a new estimator,
splitter or function in sktime works without a change here.

This is the architecture since version 0.2. {doc}`../changelog` lists what it changed for
users.

## Layers

| Layer | Modules | Responsibility |
| :--- | :--- | :--- |
| Protocol | `server.py`, `app.py`, `resources.py`, `cli.py` | MCP over stdio and HTTP, schema validation, redaction, response size. |
| Tools | `tools/` | One function per tool. `tools/catalog.py` holds names, schemas and descriptions. |
| Core | `core/` | Handles, arguments, calls, results, history and jobs. |
| Registry | `registry/` | What sktime offers, and where to import it from. |
| Kernel | `kernel/` | Kernel mode. Optional. |

## How a call runs

1. `server.call_tool` validates the arguments against the schema and runs the tool in a
   worker thread, so that other requests are still answered.
2. `core/arguments.py` turns JSON into objects: handles, specs and plain values. It also
   keeps the same arguments as source code.
3. `core/calls.py` calls the sktime method or function. All tools that reach sktime use
   its `run` function.
4. The result is stored in `core/store.py` under a handle, and described by
   `core/results.py`.
5. `core/history.py` records the step as the line of Python a person would have written.
   `export_code` walks back through these steps.

Errors and warnings are sktime's. The server adds a hint where it knows more, such as the
command that installs a missing package.

## Names

`registry/namespace.py` walks sktime's public modules once and maps every class and
function to its shortest import path. `instantiate`, `call_function`,
`describe_component` and `export_code` all use this map. Objects from the registry come
from `sktime.registry.all_estimators`.

`core/craft.py` passes extra names to sktime's `craft`. sktime 1.3 has a parameter for
this. For older versions the module contains a small replacement.

## Modes

```{image} ../_static/architecture.svg
:alt: In standalone mode the server holds the handles and runs sktime. In kernel mode the tools run in a Python kernel, where handles are variables that your own code shares.
:width: 100%
```

In standalone mode the store is a dictionary in the server process. In kernel mode
`kernel/inside.py` replaces it, inside the kernel, with one that is backed by the
kernel's variables, and the same tool functions run there. `kernel/client.py` is the
server's side: it starts or attaches to the kernel, sends each call and reports a kernel
that died. Tools that use no handles (`query_registry` and `run_command`) always run in
the server.

See {doc}`../kernel-mode` for how to use it.

## Concurrency

- Calls that collect warnings or draw run one at a time, because Python's warning filters
  and matplotlib's current figure belong to the whole process.
- `run_async` runs the same call in a thread pool and returns a job id.
- Each object has a lock. A second call on an object that is in use is refused at once
  instead of waiting.

## Security

The boundary is **the user account that runs the server**, not a sandbox.

- **Transport:** stdio relies on the permissions of the process. HTTP/SSE requires
  `SKTIME_MCP_HTTP_TOKEN`, except for the `/` health check, unless
  `SKTIME_MCP_HTTP_INSECURE=true` is set for local tests. Host and origin allow-lists
  apply as well.
- **Code:** `instantiate` and `$spec` evaluate Python expressions through sktime's
  `craft`. `run_command` runs shell commands. `load_model` unpickles files. Only connect
  clients you trust with this.
- **Names:** `describe_component` and `call_function` only import public sktime modules,
  never a module a client names.
- **Kernel mode:** the kernel listens on local ports. Requests are signed with a key from
  the connection file, which only your account can read.
- **Logs and errors:** credentials are masked before anything is logged or returned.

The execution trust boundary is tracked in
[issue #540](https://github.com/sktime/sktime-mcp/issues/540).
