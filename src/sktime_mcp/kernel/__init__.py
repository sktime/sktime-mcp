"""Kernel mode: share one Python kernel with the agent's own code.

In standalone mode the server keeps objects to itself, so data crosses over in
files. In kernel mode the tools run inside a Jupyter kernel and a handle is a
variable of that kernel. Code run with ``sktime-mcp exec``, or in a notebook on
the same kernel, sees the same variables without saving and loading.

``inside`` runs in the kernel, ``client`` in the server, ``execute`` is the
command line helper. Needs the ``kernel`` extra.
"""
