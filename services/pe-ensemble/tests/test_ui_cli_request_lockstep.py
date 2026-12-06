"""The pe-ensemble CLI and the web form must submit the same request bodies.

The example lives in ``packages/pe-common/tests/fixtures/ui_cli_request.json``.
The Vitest twin builds the same input through the TypeScript request helpers.
Schema defaults that the web client leaves unset (``hyperparameter_mode=merge``,
``allow_data_leak=false``) are dropped here so the comparison is the JSON body.
"""
from __future__ import annotations

import argparse
import json
from typing import Any

from pe_common.constants import PROJECT_ROOT
from pe_common.filter_params import FILTER_LIST_FIELDS, FILTER_RANGE_FIELDS
from pe_ensemble.cli import (
    build_ensemble_request,
    build_evaluation_request,
    build_training_request,
)

FIXTURE_PATH = (
    PROJECT_ROOT / "packages" / "pe-common" / "tests" / "fixtures" / "ui_cli_request.json"
)

# The web client omits these. The API fills them with the same defaults.
_UI_OMITTED_DEFAULTS = {
    "hyperparameter_mode": "merge",
    "allow_data_leak": False,
}


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _filter_namespace(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lists: dict[str, Any] = {name: [] for name in FILTER_LIST_FIELDS}
    for row in rows:
        values = list(row["values"])
        if row["attribute"] == "edit_length":
            lists["edit_length"] = [int(value) for value in values]
        else:
            lists[row["attribute"]] = values
    ranges = {name: None for name in FILTER_RANGE_FIELDS}
    return {**lists, **ranges}


def _optional_float(raw: str) -> float | None:
    text = str(raw).strip()
    if not text:
        return None
    return float(text)


def _split_namespace(split: dict[str, Any]) -> dict[str, Any]:
    cv_folds = str(split["cv_folds"]).strip()
    return {
        "split_strategy": split["strategy"],
        "train_pct": _optional_float(split["train_pct"]),
        "val_pct": _optional_float(split["val_pct"]),
        "test_pct": _optional_float(split["test_pct"]),
        "cv_folds": int(cv_folds) if cv_folds else None,
        "use_original_fold": bool(split["use_original_fold"]),
        "original_fold_test_value": float(split["original_fold_test_value"]),
        "split_random_state": int(split["random_state"]),
        "merge": not bool(split["batch"]),
    }


def _namespace(**fields: Any) -> argparse.Namespace:
    return argparse.Namespace(**fields)


def _cli_wire(request: Any) -> dict[str, Any]:
    payload = request.model_dump(mode="json", exclude_none=True)
    for key, default in _UI_OMITTED_DEFAULTS.items():
        if payload.get(key) == default:
            del payload[key]
    return payload


def _selected_filters(payload: dict[str, Any]) -> dict[str, Any]:
    keys = list(FILTER_LIST_FIELDS) + list(FILTER_RANGE_FIELDS)
    return {key: payload[key] for key in keys if key in payload}


def test_cli_builders_match_shared_payloads():
    fixture = _load_fixture()
    example = fixture["input"]
    payloads = fixture["payloads"]
    filters = _filter_namespace(example["filter_rows"])
    split = _split_namespace(example["split"])
    label = payloads["training"]["dataset_name"]

    training = build_training_request(
        _namespace(
            model=example["model_name"],
            dataset_source="pe-db",
            dataset_name=label,
            hyperparameters_json=json.dumps(example["hyperparameters"]),
            hyperparameter_mode="merge",
            pretrained_weights=None,
            model_kwargs_json=None,
            notes=None,
            device=example["device"],
            **filters,
            **split,
        )
    )
    evaluation = build_evaluation_request(
        _namespace(
            model=example["model_name"],
            weights=example["weights"],
            benchmark_name=payloads["evaluation"]["benchmark_name"],
            custom_benchmark=True,
            allow_data_leak=False,
            device=example["device"],
            **filters,
            **split,
        )
    )
    members = [
        f"{member['model_name']}:{member['weights']}:{member['member_weight']}"
        for member in example["members"]
    ]
    ensemble = build_ensemble_request(
        _namespace(
            ensemble_name=payloads["ensemble"]["ensemble_name"],
            kind=example["kind"],
            combine=example["combine"],
            combine_options_json=json.dumps(example["combine_options"]),
            member=members,
            allow_data_leak=False,
            device=example["device"],
            **filters,
            **split,
        )
    )

    assert _cli_wire(training) == payloads["training"]
    assert _cli_wire(evaluation) == payloads["evaluation"]
    assert _cli_wire(ensemble) == payloads["ensemble"]


def test_shared_payloads_use_one_split_and_filter_set():
    payloads = list(_load_fixture()["payloads"].values())
    first = payloads[0]
    for payload in payloads[1:]:
        assert payload["split"] == first["split"]
        assert _selected_filters(payload) == _selected_filters(first)
