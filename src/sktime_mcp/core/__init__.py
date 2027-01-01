"""The core of sktime-mcp: named objects, and calls into sktime on them.

- ``store``: where named objects live
- ``arguments``: turns JSON arguments into Python objects
- ``results``: turns Python objects into JSON a client can read
- ``history``: remembers each step as a line of sktime code
- ``calls``: runs methods, functions and specs using the modules above
"""
