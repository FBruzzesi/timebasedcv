from __future__ import annotations

import re
from pathlib import Path

import timebasedcv


def test_version_matches_pyproject() -> None:
    """The installed version is the one in `pyproject.toml`."""
    content = Path("pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "(.*)"', content, flags=re.MULTILINE)

    assert match is not None
    assert timebasedcv.__version__ == match.group(1)
