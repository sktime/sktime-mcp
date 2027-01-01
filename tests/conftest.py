"""Shared fixtures."""

import pytest

from sktime_mcp.core.history import get_history
from sktime_mcp.core.store import get_store


@pytest.fixture(autouse=True)
def clean_session():
    """Every test starts without handles and without recorded steps."""
    get_store().clear()
    get_history().clear()
