API Reference
=============

This page documents the Python API of the ``sktime-mcp`` package, for
contributors and for anyone embedding the server in another application.

If you are looking for the **MCP tools** exposed to an AI client — their names,
arguments, and return values — see :doc:`tool-reference` instead.

.. automodule:: sktime_mcp
   :no-members:

Server
------

.. automodule:: sktime_mcp.server
   :members:
   :undoc-members:
   :show-inheritance:

Tools
-----

.. automodule:: sktime_mcp.tools.catalog
   :members:
   :undoc-members:
   :show-inheritance:

Registry
--------

Each class below is documented at its canonical location. ``sktime_mcp.registry``
re-exports them for convenience.

.. automodule:: sktime_mcp.registry.interface
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: sktime_mcp.registry.namespace
   :members:

.. automodule:: sktime_mcp.registry.tag_resolver
   :members:
   :undoc-members:
   :show-inheritance:

Core
----

.. automodule:: sktime_mcp.core.store
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: sktime_mcp.core.arguments
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: sktime_mcp.core.calls
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: sktime_mcp.core.history
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: sktime_mcp.core.jobs
   :members:
   :undoc-members:
   :show-inheritance:

Kernel mode
-----------

.. automodule:: sktime_mcp.kernel.client
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: sktime_mcp.kernel.inside
   :members:
   :undoc-members:
   :show-inheritance:

Configuration
-------------

.. automodule:: sktime_mcp.config
   :members:
   :undoc-members:
   :show-inheritance:
