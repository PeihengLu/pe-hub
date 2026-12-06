"""Uniform tunable hyperparameter contract shared by models and optimizers.

Both ``BasePEModel`` subclasses and ``BaseOptimizerSpec`` subclasses expose
``tunable_parameters() -> list[TunableParamSpec]`` so tuning UIs, search-space
builders, and validation logic can inspect and configure them uniformly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Protocol, Sequence, runtime_checkable

TunableParamKind = Literal["float", "int", "categorical"]
TunableParamSource = Literal["model", "optimizer"]


@dataclass(frozen=True)
class TunableParamSpec:
    """Metadata and reasonable bounds for a single tunable hyperparameter."""

    name: str
    label: str
    kind: TunableParamKind
    default_low: Optional[float] = None
    default_high: Optional[float] = None
    min_limit: Optional[float] = None
    max_limit: Optional[float] = None
    log: bool = False
    step: Optional[float] = None
    default_choices: tuple[Any, ...] = ()
    allowed_choices: tuple[Any, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("TunableParamSpec.name must not be empty")
        if self.kind in ("float", "int"):
            if (
                self.default_low is None
                or self.default_high is None
                or self.min_limit is None
                or self.max_limit is None
            ):
                raise ValueError(
                    f"Numeric tunable param '{self.name}' requires default_low, "
                    "default_high, min_limit, and max_limit"
                )
            if self.min_limit > self.max_limit:
                raise ValueError(
                    f"Tunable param '{self.name}': min_limit ({self.min_limit}) "
                    f"> max_limit ({self.max_limit})"
                )
            if self.default_low < self.min_limit or self.default_high > self.max_limit:
                raise ValueError(
                    f"Tunable param '{self.name}': default range "
                    f"[{self.default_low}, {self.default_high}] exceeds limits "
                    f"[{self.min_limit}, {self.max_limit}]"
                )
            if self.default_low > self.default_high:
                raise ValueError(
                    f"Tunable param '{self.name}': default_low ({self.default_low}) "
                    f"> default_high ({self.default_high})"
                )
            if self.log and self.min_limit <= 0:
                raise ValueError(
                    f"Log-scaled tunable param '{self.name}' must have min_limit > 0"
                )
        elif self.kind == "categorical":
            if not self.default_choices:
                raise ValueError(
                    f"Categorical tunable param '{self.name}' must define default_choices"
                )
            allowed = self.allowed_choices or self.default_choices
            for choice in self.default_choices:
                if choice not in allowed:
                    raise ValueError(
                        f"Tunable param '{self.name}': default choice {choice!r} "
                        f"not in allowed_choices {allowed!r}"
                    )
        else:
            raise ValueError(f"Unsupported tunable param kind: {self.kind!r}")

    @property
    def effective_allowed_choices(self) -> tuple[Any, ...]:
        return self.allowed_choices if self.allowed_choices else self.default_choices

    def validate_override(self, override: Mapping[str, Any]) -> Dict[str, Any]:
        """Validate a user range/choice override against this param's reasonable limits."""
        enabled = bool(override.get("enabled", True))
        if not enabled:
            return {"enabled": False}

        if self.kind == "float":
            low = float(override.get("low", self.default_low))
            high = float(override.get("high", self.default_high))
            if not (math.isfinite(low) and math.isfinite(high)):
                raise ValueError(f"Tunable param '{self.name}' bounds must be finite numbers")
            if low < float(self.min_limit) or high > float(self.max_limit):
                raise ValueError(
                    f"Tunable param '{self.name}' range [{low}, {high}] must stay within "
                    f"[{self.min_limit}, {self.max_limit}]"
                )
            if low > high:
                raise ValueError(
                    f"Tunable param '{self.name}' low ({low}) must be <= high ({high})"
                )
            log = bool(override.get("log", self.log))
            if log and low <= 0:
                raise ValueError(
                    f"Log-scaled tunable param '{self.name}' requires low > 0 (got {low})"
                )
            return {"enabled": True, "low": low, "high": high, "log": log}

        if self.kind == "int":
            low_raw = override.get("low", self.default_low)
            high_raw = override.get("high", self.default_high)
            low = int(low_raw)
            high = int(high_raw)
            if low < int(self.min_limit) or high > int(self.max_limit):
                raise ValueError(
                    f"Tunable param '{self.name}' range [{low}, {high}] must stay within "
                    f"[{int(self.min_limit)}, {int(self.max_limit)}]"
                )
            if low > high:
                raise ValueError(
                    f"Tunable param '{self.name}' low ({low}) must be <= high ({high})"
                )
            return {"enabled": True, "low": low, "high": high}

        # categorical
        raw_choices = override.get("choices", self.default_choices)
        if not isinstance(raw_choices, (list, tuple)) or len(raw_choices) == 0:
            raise ValueError(
                f"Tunable param '{self.name}' must select at least one choice"
            )
        allowed = self.effective_allowed_choices
        deduped: List[Any] = []
        for choice in raw_choices:
            if choice not in allowed:
                raise ValueError(
                    f"Tunable param '{self.name}' choice {choice!r} is outside allowed "
                    f"choices {list(allowed)!r}"
                )
            if choice not in deduped:
                deduped.append(choice)
        return {"enabled": True, "choices": deduped}

    def to_dict(self, *, source: TunableParamSource) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "name": self.name,
            "label": self.label,
            "kind": self.kind,
            "source": source,
            "description": self.description,
        }
        if self.kind in ("float", "int"):
            payload["default_low"] = (
                int(self.default_low) if self.kind == "int" else float(self.default_low)
            )
            payload["default_high"] = (
                int(self.default_high) if self.kind == "int" else float(self.default_high)
            )
            payload["min_limit"] = (
                int(self.min_limit) if self.kind == "int" else float(self.min_limit)
            )
            payload["max_limit"] = (
                int(self.max_limit) if self.kind == "int" else float(self.max_limit)
            )
            if self.kind == "float":
                payload["log"] = bool(self.log)
            if self.step is not None:
                payload["step"] = int(self.step) if self.kind == "int" else float(self.step)
        else:
            payload["default_choices"] = list(self.default_choices)
            payload["allowed_choices"] = list(self.effective_allowed_choices)
        return payload


def tunable_float(
    name: str,
    label: str,
    *,
    default_low: float,
    default_high: float,
    min_limit: float,
    max_limit: float,
    log: bool = False,
    step: Optional[float] = None,
    description: str = "",
) -> TunableParamSpec:
    return TunableParamSpec(
        name=name,
        label=label,
        kind="float",
        default_low=float(default_low),
        default_high=float(default_high),
        min_limit=float(min_limit),
        max_limit=float(max_limit),
        log=log,
        step=step,
        description=description,
    )


def tunable_int(
    name: str,
    label: str,
    *,
    default_low: int,
    default_high: int,
    min_limit: int,
    max_limit: int,
    step: int = 1,
    description: str = "",
) -> TunableParamSpec:
    return TunableParamSpec(
        name=name,
        label=label,
        kind="int",
        default_low=int(default_low),
        default_high=int(default_high),
        min_limit=int(min_limit),
        max_limit=int(max_limit),
        step=int(step),
        description=description,
    )


def tunable_categorical(
    name: str,
    label: str,
    *,
    default_choices: Sequence[Any],
    allowed_choices: Optional[Sequence[Any]] = None,
    description: str = "",
) -> TunableParamSpec:
    defaults = tuple(default_choices)
    allowed = tuple(allowed_choices) if allowed_choices is not None else defaults
    return TunableParamSpec(
        name=name,
        label=label,
        kind="categorical",
        default_choices=defaults,
        allowed_choices=allowed,
        description=description,
    )


@runtime_checkable
class TunableProvider(Protocol):
    """Uniform interface implemented by both models and optimizers."""

    @classmethod
    def tunable_parameters(cls) -> List[TunableParamSpec]:
        ...
