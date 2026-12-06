"""Optimizer registry exposing a uniform ``tunable_parameters()`` interface.

Optimizers implement the same ``TunableProvider`` contract as ``BasePEModel``
so the pipeline tuning UI, API, and Optuna search-space builder can discover
and configure model and optimizer tunable parameters uniformly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Mapping, Optional, Type

from pe_common.tunable import TunableParamSpec, tunable_float

DEFAULT_OPTIMIZER_NAME = "adam"


class BaseOptimizerSpec(ABC):
    """Base specification for a training optimizer."""

    name: str
    display_name: str
    description: str

    @classmethod
    @abstractmethod
    def tunable_parameters(cls) -> List[TunableParamSpec]:
        """Return optimizer-specific tunable parameters and reasonable limits."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def build(
        cls,
        parameters: Iterable[Any],
        hyperparameters: Mapping[str, Any],
        *,
        default_lr: float = 1e-4,
        default_weight_decay: float = 0.0,
    ) -> Any:
        """Instantiate the PyTorch optimizer from a hyperparameters mapping."""
        raise NotImplementedError

    @classmethod
    def to_catalog_entry(cls) -> Dict[str, Any]:
        return {
            "name": cls.name,
            "display_name": cls.display_name,
            "description": cls.description,
            "tunable_parameters": [
                spec.to_dict(source="optimizer") for spec in cls.tunable_parameters()
            ],
        }


class AdamOptimizerSpec(BaseOptimizerSpec):
    name = "adam"
    display_name = "Adam"
    description = "Adaptive Moment Estimation (default)"

    @classmethod
    def tunable_parameters(cls) -> List[TunableParamSpec]:
        return [
            tunable_float(
                "lr",
                "Learning rate",
                default_low=1e-5,
                default_high=1e-3,
                min_limit=1e-7,
                max_limit=1e-1,
                log=True,
                description="Step size for gradient updates",
            ),
            tunable_float(
                "weight_decay",
                "Weight decay",
                default_low=1e-6,
                default_high=1e-2,
                min_limit=1e-8,
                max_limit=1e-1,
                log=True,
                description="L2 regularization strength",
            ),
        ]

    @classmethod
    def build(
        cls,
        parameters: Iterable[Any],
        hyperparameters: Mapping[str, Any],
        *,
        default_lr: float = 1e-4,
        default_weight_decay: float = 0.0,
    ) -> Any:
        import torch

        return torch.optim.Adam(
            parameters,
            lr=float(hyperparameters.get("lr", default_lr)),
            weight_decay=float(hyperparameters.get("weight_decay", default_weight_decay)),
        )


class AdamWOptimizerSpec(BaseOptimizerSpec):
    name = "adamw"
    display_name = "AdamW"
    description = "Adam with decoupled weight decay"

    @classmethod
    def tunable_parameters(cls) -> List[TunableParamSpec]:
        return [
            tunable_float(
                "lr",
                "Learning rate",
                default_low=1e-5,
                default_high=1e-3,
                min_limit=1e-7,
                max_limit=1e-1,
                log=True,
                description="Step size for gradient updates",
            ),
            tunable_float(
                "weight_decay",
                "Weight decay",
                default_low=1e-5,
                default_high=1e-1,
                min_limit=1e-7,
                max_limit=5e-1,
                log=True,
                description="Decoupled weight decay coefficient",
            ),
        ]

    @classmethod
    def build(
        cls,
        parameters: Iterable[Any],
        hyperparameters: Mapping[str, Any],
        *,
        default_lr: float = 1e-4,
        default_weight_decay: float = 1e-2,
    ) -> Any:
        import torch

        return torch.optim.AdamW(
            parameters,
            lr=float(hyperparameters.get("lr", default_lr)),
            weight_decay=float(hyperparameters.get("weight_decay", default_weight_decay)),
        )


class SGDOptimizerSpec(BaseOptimizerSpec):
    name = "sgd"
    display_name = "SGD"
    description = "Stochastic Gradient Descent with momentum"

    @classmethod
    def tunable_parameters(cls) -> List[TunableParamSpec]:
        return [
            tunable_float(
                "lr",
                "Learning rate",
                default_low=1e-4,
                default_high=1e-1,
                min_limit=1e-6,
                max_limit=1.0,
                log=True,
                description="Step size for SGD updates",
            ),
            tunable_float(
                "momentum",
                "Momentum",
                default_low=0.0,
                default_high=0.95,
                min_limit=0.0,
                max_limit=0.999,
                step=0.01,
                description="Momentum factor",
            ),
            tunable_float(
                "weight_decay",
                "Weight decay",
                default_low=1e-6,
                default_high=1e-2,
                min_limit=1e-8,
                max_limit=1e-1,
                log=True,
                description="L2 regularization strength",
            ),
        ]

    @classmethod
    def build(
        cls,
        parameters: Iterable[Any],
        hyperparameters: Mapping[str, Any],
        *,
        default_lr: float = 1e-3,
        default_weight_decay: float = 0.0,
    ) -> Any:
        import torch

        return torch.optim.SGD(
            parameters,
            lr=float(hyperparameters.get("lr", default_lr)),
            momentum=float(hyperparameters.get("momentum", 0.9)),
            weight_decay=float(hyperparameters.get("weight_decay", default_weight_decay)),
        )


class RMSpropOptimizerSpec(BaseOptimizerSpec):
    name = "rmsprop"
    display_name = "RMSprop"
    description = "Root Mean Square Propagation"

    @classmethod
    def tunable_parameters(cls) -> List[TunableParamSpec]:
        return [
            tunable_float(
                "lr",
                "Learning rate",
                default_low=1e-5,
                default_high=1e-2,
                min_limit=1e-7,
                max_limit=1e-1,
                log=True,
                description="Step size for RMSprop updates",
            ),
            tunable_float(
                "alpha",
                "Smoothing alpha",
                default_low=0.9,
                default_high=0.99,
                min_limit=0.5,
                max_limit=0.999,
                step=0.01,
                description="Smoothing constant for squared gradients",
            ),
            tunable_float(
                "momentum",
                "Momentum",
                default_low=0.0,
                default_high=0.9,
                min_limit=0.0,
                max_limit=0.999,
                step=0.01,
                description="Momentum factor",
            ),
            tunable_float(
                "weight_decay",
                "Weight decay",
                default_low=1e-6,
                default_high=1e-2,
                min_limit=1e-8,
                max_limit=1e-1,
                log=True,
                description="L2 regularization strength",
            ),
        ]

    @classmethod
    def build(
        cls,
        parameters: Iterable[Any],
        hyperparameters: Mapping[str, Any],
        *,
        default_lr: float = 1e-4,
        default_weight_decay: float = 0.0,
    ) -> Any:
        import torch

        return torch.optim.RMSprop(
            parameters,
            lr=float(hyperparameters.get("lr", default_lr)),
            alpha=float(hyperparameters.get("alpha", 0.99)),
            momentum=float(hyperparameters.get("momentum", 0.0)),
            weight_decay=float(hyperparameters.get("weight_decay", default_weight_decay)),
        )


class OptimizerRegistry:
    """Registry of supported optimizers exposing uniform tunable parameter metadata."""

    def __init__(self) -> None:
        self._specs: Dict[str, Type[BaseOptimizerSpec]] = {}

    def register(self, spec_cls: Type[BaseOptimizerSpec]) -> None:
        key = spec_cls.name.strip().lower()
        if not key:
            raise ValueError("Optimizer name must not be empty")
        self._specs[key] = spec_cls

    def get(self, name: str) -> Type[BaseOptimizerSpec]:
        key = name.strip().lower()
        if key not in self._specs:
            supported = ", ".join(sorted(self._specs))
            raise ValueError(f"Unknown optimizer '{name}'. Supported: {supported}")
        return self._specs[key]

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def list_catalog_entries(self) -> List[Dict[str, Any]]:
        return [spec.to_catalog_entry() for spec in self._specs.values()]


optimizer_registry = OptimizerRegistry()
optimizer_registry.register(AdamOptimizerSpec)
optimizer_registry.register(AdamWOptimizerSpec)
optimizer_registry.register(SGDOptimizerSpec)
optimizer_registry.register(RMSpropOptimizerSpec)


def get_optimizer_spec(name: Optional[str]) -> Type[BaseOptimizerSpec]:
    return optimizer_registry.get(name or DEFAULT_OPTIMIZER_NAME)


def list_optimizers() -> List[Dict[str, Any]]:
    return optimizer_registry.list_catalog_entries()


def build_torch_optimizer(
    parameters: Iterable[Any],
    hyperparameters: Mapping[str, Any],
    *,
    default_optimizer: str = DEFAULT_OPTIMIZER_NAME,
    default_lr: float = 1e-4,
    default_weight_decay: float = 0.0,
) -> Any:
    """Create a PyTorch optimizer using the ``optimizer`` key in ``hyperparameters``."""
    raw_name = hyperparameters.get("optimizer")
    name = str(raw_name).strip().lower() if raw_name else default_optimizer
    spec = optimizer_registry.get(name)
    return spec.build(
        parameters,
        hyperparameters,
        default_lr=default_lr,
        default_weight_decay=default_weight_decay,
    )
