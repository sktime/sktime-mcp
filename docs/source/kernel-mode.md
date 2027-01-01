# Standalone and Kernel Mode

The server can keep its objects to itself, or share them with code that you or your
assistant run. Both modes have the same tools.

| | Standalone (default) | Kernel |
| :--- | :--- | :--- |
| Objects live in | the server | a Python kernel that other code can use |
| Your data gets in | through a parquet file | as a variable, by name |
| Results get out | through a file (`save_data`, `save_model`) | they already are variables |
| Good for | sktime workflows on prepared data | going back and forth between your own code and sktime, and large data |

## Standalone mode

Nothing to set up. Names and file paths cross between you and the server, never objects.

## Kernel mode

Install the extra and start the server with `--kernel`:

```bash
pip install "sktime-mcp[kernel]"
sktime-mcp --kernel
```

In a client configuration, add `"--kernel"` to `args`, or set the environment variable
`SKTIME_MCP_MODE=kernel`.

The server starts a Python kernel and runs its tools there. A handle is now a variable of
that kernel. Other code joins in with `sktime-mcp exec`:

```bash
sktime-mcp exec -c "sales = raw.groupby('month')['revenue'].sum()"
sktime-mcp exec prepare.py
```

Then `load_data(variable="sales")` checks the variable and `call_method` can use it by
name, without a file and without a copy. The other way round, a forecast stored with
`assign_to="y_pred"` is the variable `y_pred` in the next `exec`.

Assistants that can use a shell, such as Claude Code, get the exact command from the
server when they connect. `exec` only needs `--connection-file` when several servers run
in kernel mode.

### Attach to a running kernel

To work on the variables of an open notebook, run `%connect_info` in it to see the name
of its connection file, and start the server with it:

```bash
sktime-mcp --connection-file kernel-1234.json
```

`sktime-mcp` has to be installed in the notebook's environment, and the versions of
sktime and sktime-mcp have to be the same on both sides. The server checks this and says
what differs. It never stops a kernel that it did not start.

### What to know

- The kernel runs one thing at a time. A tool call waits while your code runs, and the
  other way round. Background jobs (`run_async=true`) run next to it.
- If the kernel stops, for example because it ran out of memory, its variables are gone.
  The next call says so and starts a new kernel. Save what you need to keep.
- Nothing is evicted in kernel mode. `release_handle` deletes the variable.
- A variable that holds a function or class is used by name in specs, as in
  `FunctionTransformer(my_function)`. As a plain argument its name stays text. Use
  `{"$handle": "my_function"}` to pass the function.
- `export_code` includes the code you ran with `exec` or in the notebook. Cells that
  failed or use IPython commands are commented out, with a warning.
- Code run with `exec` has the rights of your account, like any Python you start.
