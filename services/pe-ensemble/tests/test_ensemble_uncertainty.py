"""Deep-ensemble disagreement and request validation."""
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from pe_ensemble.design.schemas import DesignRequest
from pe_ensemble.ensemble.schemas import EnsembleRequest
from pe_ensemble.ensemble.uncertainty import member_mean_and_std, uncertainty_summary


def test_member_mean_and_std_uses_sample_deviation():
    matrix = np.array([[1.0, 3.0, 5.0], [2.0, 2.0, 2.0]])
    mean, std = member_mean_and_std(matrix)
    assert mean.tolist() == pytest.approx([3.0, 2.0])
    assert std[0] == pytest.approx(float(np.std([1.0, 3.0, 5.0], ddof=1)))
    assert std[1] == pytest.approx(0.0)


def test_uncertainty_summary_coverage_and_rank_correlation():
    # Row 0: tight members, large error. Row 1: wide members, small error.
    # Spearman of |error| vs std should be negative.
    mean = np.array([0.0, 1.0])
    std = np.array([0.1, 1.0])
    y_true = np.array([1.0, 1.2])
    summary = uncertainty_summary(y_true, mean, std)
    assert summary["statistic"] == "member_std"
    assert summary["mean_std"] == pytest.approx(0.55)
    assert summary["abs_error_spearman"] == pytest.approx(-1.0)
    # |1-0|=1 <= 0.1? no. |1.2-1|=0.2 <= 1.0? yes.
    assert summary["coverage_1std"] == pytest.approx(0.5)
    assert summary["coverage_2std"] == pytest.approx(0.5)


def test_deep_ensemble_request_requires_one_model_and_distinct_weights():
    with pytest.raises(ValidationError, match="one model"):
        EnsembleRequest(
            ensemble_name="demo",
            kind="deep",
            members=[
                {"model_name": "deepprime", "weights": "a"},
                {"model_name": "oped", "weights": "b"},
            ],
        )

    with pytest.raises(ValidationError, match="distinct weight"):
        EnsembleRequest(
            ensemble_name="demo",
            kind="deep",
            members=[
                {"model_name": "deepprime", "weights": "a"},
                {"model_name": "deepprime", "weights": "a"},
            ],
        )

    with pytest.raises(ValidationError, match="mean"):
        EnsembleRequest(
            ensemble_name="demo",
            kind="deep",
            combine="median",
            members=[
                {"model_name": "deepprime", "weights": "a"},
                {"model_name": "deepprime", "weights": "b"},
            ],
        )

    request = EnsembleRequest(
        ensemble_name="demo",
        kind="deep",
        members=[
            {"model_name": "DeepPrime", "weights": "seed-1"},
            {"model_name": "deepprime", "weights": "seed-2"},
        ],
    )
    assert request.kind == "deep"
    assert request.combine == "mean"


def test_join_ensemble_still_accepts_mixed_models():
    request = EnsembleRequest(
        ensemble_name="demo",
        members=[
            {"model_name": "deepprime", "weights": "a"},
            {"model_name": "oped", "weights": "b"},
        ],
    )
    assert request.kind == "join"


def test_design_deep_ensemble_rejects_mixed_models():
    with pytest.raises(ValidationError, match="one model"):
        DesignRequest(
            sequence="AAAA(A/G)TTTT",
            mode="ensemble",
            ensemble_kind="deep",
            members=[
                {"model_name": "deepprime", "weights": "a"},
                {"model_name": "pridict2", "weights": "b"},
            ],
        )
