"""Smoke tests for the packaging shell.

These intentionally avoid framework internals: they assert that the package is
importable, typed and versioned, so CI is meaningful before the core exists.
"""

import importlib.metadata
import re
import sys
from pathlib import Path

import pytest

import xmas

SEMVER = re.compile(r"^\d+\.\d+\.\d+([-+].+)?$")


def test_package_is_importable() -> None:
    assert xmas.__name__ == "xmas"


def test_version_is_semver() -> None:
    assert SEMVER.match(xmas.__version__), f"not a semver string: {xmas.__version__!r}"


def test_installed_metadata_matches_dunder_version() -> None:
    """The build single-sources the version from ``xmas.__version__``."""
    assert importlib.metadata.version("xmas") == xmas.__version__


def test_package_ships_a_py_typed_marker() -> None:
    """Without this marker, type checkers ignore xmas in downstream projects."""
    marker = Path(xmas.__file__).parent / "py.typed"
    assert marker.is_file()


def test_cancel_flag_is_importable_from_xmas() -> None:
    from xmas import CancelFlag
    from xmas.harnesses.budget import CancelFlag as Defined

    assert CancelFlag is Defined
    assert "CancelFlag" in xmas.__all__


def test_mcp_tools_resolves_lazily_from_xmas() -> None:
    pytest.importorskip("mcp")
    from xmas.harnesses.tools.mcp import MCPTools

    assert xmas.MCPTools is MCPTools
    assert "MCPTools" in xmas.__all__


def test_mcp_tools_without_the_extra_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "xmas.harnesses.tools.mcp", None)
    with pytest.raises(ImportError, match=r"xmas\[mcp\]"):
        xmas.MCPTools  # noqa: B018
