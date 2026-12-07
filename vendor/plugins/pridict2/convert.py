"""PE-DB format converter for the PRIDICT2 vendor plugin."""
from __future__ import annotations

from pe_db.formats.pridict import standardized_to_pridict_dataframe as convert

__all__ = ["convert"]
