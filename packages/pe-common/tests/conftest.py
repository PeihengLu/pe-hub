"""Keep plugin tests off the repository's shipped plugin tree."""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_vendor_plugins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "vendor-plugins"
    root.mkdir(exist_ok=True)
    monkeypatch.setenv("VENDOR_PLUGINS_ROOT", str(root))
