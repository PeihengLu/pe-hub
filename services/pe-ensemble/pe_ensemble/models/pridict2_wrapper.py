"""Compatibility shim — implementation lives in ``vendor/plugins/pridict2/wrapper.py``."""
from __future__ import annotations

import sys

from pe_common.plugins import load_module_from_file, vendor_plugins_root

_MODULE_NAME = "pe_ensemble_plugin_pridict2_wrapper"
_mod = sys.modules.get(_MODULE_NAME) or load_module_from_file(
    _MODULE_NAME,
    vendor_plugins_root() / "pridict2" / "wrapper.py",
)

for _name in dir(_mod):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_mod, _name)
