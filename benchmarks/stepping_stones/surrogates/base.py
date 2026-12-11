"""The surrogate interface and the registry of surrogate classes by name."""

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..dataset import ResponseDataset


@dataclass
class FitResult:
    """Outcome of one surrogate fit.

    Attributes:
        best_step: Training length with the lowest validation loss; with no
            validation rows, the length trained. 0 for models without one.
        best_loss: Validation loss at ``best_step`` (NaN without validation).
        curve: Validation loss per step.
        train_loss: Loss on the fitted rows at the end of training.
        failed: True when training diverged.
    """

    best_step: int
    best_loss: float
    curve: list[float] = field(default_factory=list)
    train_loss: float = float("nan")
    failed: bool = False


@runtime_checkable
class Surrogate(Protocol):
    """A model of the static response ``z`` of a substrate to its stimuli.

    One instance is one fit. The constructor takes the seed that fixes the
    initial parameters, so instances built with the same seed start equal.
    """

    name: str
    kind: str

    def __init__(self, seed: int = 0) -> None: ...

    @classmethod
    def grid(cls) -> list[dict]:
        """Configurations to choose from by cross-validation."""
        ...

    @classmethod
    def with_length(cls, config: dict, length: int) -> dict:
        """The configuration that trains for exactly ``length`` steps."""
        ...

    def fit(
        self,
        dataset: ResponseDataset,
        rows: np.ndarray,
        config: dict,
        validate_rows: np.ndarray | None = None,
    ) -> FitResult:
        """Fit on ``rows``; with ``validate_rows``, track the validation loss per step."""
        ...

    def response(self, dataset: ResponseDataset, rows: np.ndarray) -> np.ndarray:
        """Static response for the stimuli in ``rows``, shape ``(len(rows), C)``."""
        ...


REGISTRY: dict[str, type] = {}


def register(cls: type) -> type:
    """Class decorator that adds a surrogate class to the registry under its name."""
    REGISTRY[cls.name] = cls
    return cls


def get(name: str) -> type:
    """Return the registered surrogate class ``name``."""
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown surrogate {name!r}; known: {sorted(REGISTRY)}"
        ) from None
