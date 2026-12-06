"""Standardized PE-DB rows to crispAIPE columns.

crispAIPE expects length-99 sequences and inclusive ``[start, end]`` location
strings. PE-DB stores half-open interval endpoints (``*_location_l`` /
``*_location_r``). When the outcome trio is missing, unedited is
``1 - editing_efficiency`` and indel is 0.
"""
from __future__ import annotations

import pandas as pd

SEQ_LEN = 99
_ALPHABET = set("ACGTN")


def _sequence(value: object) -> str:
    text = str(value).upper().replace("U", "T")
    cleaned = "".join(char if char in _ALPHABET else "N" for char in text)
    if len(cleaned) > SEQ_LEN:
        return cleaned[:SEQ_LEN]
    return cleaned + ("N" * (SEQ_LEN - len(cleaned)))


def _fraction(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
    numeric = numeric.where(numeric <= 1.0, numeric / 100.0)
    return numeric.clip(lower=0.0, upper=1.0)


def _interval(frame: pd.DataFrame, left_col: str, right_col: str) -> pd.Series:
    """Half-open PE-DB endpoints to crispAIPE inclusive ``[start, end]`` strings."""
    left = pd.to_numeric(frame[left_col], errors="coerce").fillna(0).astype(int)
    right = pd.to_numeric(frame[right_col], errors="coerce").fillna(0).astype(int) - 1
    left = left.clip(lower=0, upper=SEQ_LEN - 1)
    right = right.clip(lower=0, upper=SEQ_LEN - 1)
    right = right.where(right >= left, left)
    return "[" + left.astype(str) + ", " + right.astype(str) + "]"


def convert(std_df: pd.DataFrame) -> pd.DataFrame:
    edited = _fraction(std_df["editing_efficiency"])
    if "averageunedited" in std_df.columns:
        unedited = _fraction(std_df["averageunedited"])
    else:
        unedited = (1.0 - edited).clip(lower=0.0, upper=1.0)
    if "averageindel" in std_df.columns:
        indel = _fraction(std_df["averageindel"])
    else:
        indel = pd.Series(0.0, index=std_df.index)

    if "total_read_count" in std_df.columns:
        reads = pd.to_numeric(std_df["total_read_count"], errors="coerce").fillna(1.0)
    else:
        reads = pd.Series(1.0, index=std_df.index)

    out = pd.DataFrame(index=std_df.index)
    out["initial_sequence"] = std_df["wt_sequence"].map(_sequence)
    out["mutated_sequence"] = std_df["mut_sequence"].map(_sequence)
    out["total_read_count"] = reads.astype(float)
    out["edited_percentage"] = edited
    out["unedited_percentage"] = unedited
    out["indel_percentage"] = indel
    out["protospacer_location"] = _interval(
        std_df, "protospacer_location_l", "protospacer_location_r"
    )
    out["pbs_location"] = _interval(std_df, "pbs_location_l", "pbs_location_r")
    out["rt_initial_location"] = _interval(std_df, "rtt_location_l", "rtt_location_r")
    out["rt_mutated_location"] = out["rt_initial_location"]
    return out
