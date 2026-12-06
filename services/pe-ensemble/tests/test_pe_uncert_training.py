"""Mini-batch training for the crispAIPE plugin wrapper."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_PLUGIN = Path(__file__).resolve().parents[3] / "vendor" / "plugins" / "pe_uncert"
if str(_PLUGIN) not in sys.path:
    sys.path.insert(0, str(_PLUGIN))

from wrapper import PeUncertWrapper  # noqa: E402


def _frame(n: int, split: str) -> pd.DataFrame:
    bases = "ACGT"
    sequences = [bases[i % 4] * 12 for i in range(n)]
    mutated = [bases[(i + 1) % 4] * 12 for i in range(n)]
    return pd.DataFrame(
        {
            "initial_sequence": sequences,
            "mutated_sequence": mutated,
            "total_read_count": [100.0] * n,
            "edited_percentage": [0.2 + 0.15 * (i % 4) for i in range(n)],
            "unedited_percentage": [0.8 - 0.15 * (i % 4) for i in range(n)],
            "indel_percentage": [0.0] * n,
            "protospacer_location": ["[1, 4]"] * n,
            "pbs_location": ["[4, 7]"] * n,
            "rt_initial_location": ["[7, 10]"] * n,
            "rt_mutated_location": ["[7, 10]"] * n,
            "split": [split] * n,
        }
    )


def test_train_uses_val_split_and_returns_spearman():
    frame = pd.concat([_frame(4, "train"), _frame(4, "val")], ignore_index=True)
    wrapper = PeUncertWrapper(device="cpu")
    result = wrapper.train(
        frame,
        hyperparameters={"epochs": 1, "batch_size": 2, "lr": 1e-3, "early_stopping_patience": 2},
    )
    assert result["epochs"] == 1
    assert result["val_spearman"] == result["val_spearman"]
    predictions = wrapper.predict(frame.iloc[:3], batch_size=2)
    assert len(predictions) == 3


def test_train_without_split_column_still_returns_a_loss():
    frame = _frame(2, "train").drop(columns=["split"])
    wrapper = PeUncertWrapper(device="cpu")
    result = wrapper.train(frame, hyperparameters={"epochs": 1, "batch_size": 32})
    assert result["epochs"] == 1
    assert result["loss"] == result["loss"]
    assert "val_spearman" not in result
