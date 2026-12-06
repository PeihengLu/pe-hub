"""Tests for uniform tunable parameter interfaces on models and optimizers."""
from __future__ import annotations

import pytest

from pe_ensemble.models.registry import model_registry
from pe_ensemble.training.optimizers import (
    AdamOptimizerSpec,
    AdamWOptimizerSpec,
    RMSpropOptimizerSpec,
    SGDOptimizerSpec,
    build_torch_optimizer,
    list_optimizers,
    optimizer_registry,
)
from pe_ensemble.training.search_spaces import (
    describe_tunable_parameters,
    get_search_space,
    resolve_search_space,
    search_space_fingerprint,
    search_space_fingerprint_for_spec,
)
from pe_common.tunable import TunableProvider, tunable_float


def test_models_and_optimizers_implement_uniform_tunable_provider():
    for name in ("deepprime", "oped", "pridict2", "optiprime"):
        wrapper_cls = model_registry.get(name).wrapper_class
        assert isinstance(wrapper_cls, TunableProvider)
        params = wrapper_cls.tunable_parameters()
        assert isinstance(params, list)
        if name != "optiprime":
            assert len(params) > 0
            assert all(p.name != "lr" and p.name != "weight_decay" for p in params)

    for opt_cls in (
        AdamOptimizerSpec,
        AdamWOptimizerSpec,
        SGDOptimizerSpec,
        RMSpropOptimizerSpec,
    ):
        assert isinstance(opt_cls, TunableProvider)
        params = opt_cls.tunable_parameters()
        assert len(params) >= 2
        assert any(p.name == "lr" for p in params)


def test_describe_tunable_parameters_only_includes_optimizer_when_specified():
    model_only = describe_tunable_parameters(model_name="deepprime")
    assert model_only["model"] == "deepprime"
    assert model_only["optimizer"] is None
    assert [p["name"] for p in model_only["model_parameters"]] == [
        "batch_size",
        "hidden_size",
        "num_layers",
    ]
    assert model_only["optimizer_parameters"] == []

    with_sgd = describe_tunable_parameters(model_name="deepprime", optimizer_name="sgd")
    assert with_sgd["optimizer"] == "sgd"
    assert [p["name"] for p in with_sgd["optimizer_parameters"]] == [
        "lr",
        "momentum",
        "weight_decay",
    ]
    assert all(p["source"] == "model" for p in with_sgd["model_parameters"])
    assert all(p["source"] == "optimizer" for p in with_sgd["optimizer_parameters"])


def test_resolve_search_space_preserves_default_fingerprint_and_applies_overrides():
    default_space = get_search_space("deepprime")
    resolved_default = resolve_search_space("deepprime", optimizer_name="adam")
    assert search_space_fingerprint_for_spec(resolved_default) == search_space_fingerprint(
        "deepprime"
    )
    assert resolved_default == default_space

    custom = resolve_search_space(
        "deepprime",
        optimizer_name="sgd",
        param_overrides={
            "lr": {"enabled": True, "low": 1e-3, "high": 5e-2, "log": True},
            "momentum": {"enabled": True, "low": 0.5, "high": 0.9},
            "num_layers": {"enabled": False},
            "hidden_size": {"enabled": True, "choices": [64, 256]},
        },
    )
    assert custom.fixed["optimizer"] == "sgd"
    assert "num_layers" not in custom.params
    assert "momentum" in custom.params
    assert custom.params["lr"].low == pytest.approx(1e-3)
    assert custom.params["lr"].high == pytest.approx(5e-2)
    assert custom.params["hidden_size"].choices == (64, 256)


def test_tunable_override_enforces_reasonable_limits():
    with pytest.raises(ValueError, match="must stay within"):
        resolve_search_space(
            "deepprime",
            optimizer_name="adam",
            param_overrides={"lr": {"enabled": True, "low": 1e-12, "high": 1e-3}},
        )

    with pytest.raises(ValueError, match="low .* must be <= high"):
        resolve_search_space(
            "deepprime",
            optimizer_name="adam",
            param_overrides={"lr": {"enabled": True, "low": 1e-2, "high": 1e-4}},
        )

    with pytest.raises(ValueError, match="outside allowed choices"):
        resolve_search_space(
            "deepprime",
            optimizer_name="adam",
            param_overrides={"batch_size": {"enabled": True, "choices": [99999]}},
        )

    with pytest.raises(ValueError, match="Unknown tunable parameter override"):
        resolve_search_space(
            "deepprime",
            optimizer_name="adam",
            param_overrides={"momentum": {"enabled": True, "low": 0.1, "high": 0.9}},
        )


def test_build_torch_optimizer_supports_all_registered_optimizers():
    import torch

    param = torch.nn.Parameter(torch.zeros(2, 2))
    assert isinstance(build_torch_optimizer([param], {"optimizer": "adam"}), torch.optim.Adam)
    assert isinstance(build_torch_optimizer([param], {"optimizer": "adamw"}), torch.optim.AdamW)
    sgd = build_torch_optimizer([param], {"optimizer": "sgd", "lr": 0.05, "momentum": 0.85})
    assert isinstance(sgd, torch.optim.SGD)
    assert sgd.param_groups[0]["momentum"] == pytest.approx(0.85)
    rms = build_torch_optimizer([param], {"optimizer": "rmsprop", "alpha": 0.95})
    assert isinstance(rms, torch.optim.RMSprop)
    assert rms.param_groups[0]["alpha"] == pytest.approx(0.95)
    assert len(list_optimizers()) == len(optimizer_registry.names())


def test_tunable_float_rejects_invalid_spec():
    with pytest.raises(ValueError, match="must have min_limit > 0"):
        tunable_float(
            "bad_lr",
            "Bad LR",
            default_low=1e-4,
            default_high=1e-2,
            min_limit=0.0,
            max_limit=1.0,
            log=True,
        )
