"""Block-grouped K-fold splits of the training rows, and the selection rule.

Folds are made of contiguous, whole recording blocks, in block order and
without shuffling, so no stimulus or window of a validation block is ever in
the fold's training data. The split depends only on the block indices, so it
is the same for every model and configuration.
"""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class BlockKFold:
    """K folds of contiguous training blocks.

    Args:
        block: Block index of every row of the dataset.
        train_indices: Indices of the rows available for fitting; test
            rows are never used.
        k: Number of folds.
    """

    def __init__(
        self, block: np.ndarray, train_indices: np.ndarray, k: int = 3
    ) -> None:
        self.block = np.asarray(block)
        self.train_indices = np.asarray(train_indices)
        blocks = np.unique(self.block[self.train_indices])
        if k < 2 or k > len(blocks):
            raise ValueError(
                f"k={k} folds need 2 <= k <= {len(blocks)} training blocks"
            )
        self.k = int(k)
        self.fold_blocks = list(np.array_split(blocks, self.k))

    def __len__(self) -> int:
        return self.k

    def split(self, fold: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(fit_rows, val_rows)`` of fold ``fold``."""
        held = np.isin(self.block[self.train_indices], self.fold_blocks[fold])
        fit_rows, val_rows = self.train_indices[~held], self.train_indices[held]
        assert not set(self.block[fit_rows]) & set(self.block[val_rows])
        return fit_rows, val_rows

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for fold in range(self.k):
            yield self.split(fold)


def config_key(config: dict) -> str:
    """A stable string key for a configuration dictionary."""
    return ",".join(f"{k}={config[k]!r}" for k in sorted(config))


@dataclass
class FoldResult:
    """The outcome of fitting one configuration on one fold.

    Attributes:
        fold: Fold index.
        config: Configuration that was fitted.
        best_step: Training length with the lowest validation loss (0 when
            the model has no training length).
        best_loss: Validation loss at ``best_step``.
        curve: Validation loss per step.
        val_rows: Held-out rows of the fold.
        z_val: Out-of-fold responses on ``val_rows``.
        failed: True when the fit diverged or raised.
    """

    fold: int
    config: dict
    best_step: int
    best_loss: float
    curve: list[float] = field(default_factory=list)
    val_rows: np.ndarray | None = None
    z_val: np.ndarray | None = None
    failed: bool = False


@dataclass
class Selection:
    """The configuration and training length chosen from fold results."""

    config: dict
    length: int
    mean_loss: float
    fold_losses: list[float]
    fold_steps: list[int]
    loss_spread: float
    candidates: dict[str, float]


def select(results: Sequence[FoldResult], length_rule: str = "mean") -> Selection:
    """Choose the configuration with the lowest mean validation loss over folds.

    A configuration with a failed or missing fold is not eligible. The training
    length is the mean (rounded) or the median of the chosen configuration's
    best steps.

    Args:
        results: Fold results of every configuration of one model group.
        length_rule: ``"mean"`` or ``"median"``.
    """
    if length_rule not in ("mean", "median"):
        raise ValueError(f"unknown length rule {length_rule!r}")
    by_config: dict[str, list[FoldResult]] = defaultdict(list)
    configs: dict[str, dict[str, Any]] = {}
    for r in results:
        key = config_key(r.config)
        by_config[key].append(r)
        configs[key] = r.config
    n_folds = max(len({r.fold for r in rs}) for rs in by_config.values())
    candidates = {
        key: float(np.mean([r.best_loss for r in rs]))
        for key, rs in by_config.items()
        if len({r.fold for r in rs}) == n_folds
        and not any(r.failed or not np.isfinite(r.best_loss) for r in rs)
    }
    if not candidates:
        raise ValueError("no configuration has a complete set of successful folds")
    best = min(candidates, key=lambda key: (candidates[key], key))
    rs = sorted(by_config[best], key=lambda r: r.fold)
    steps = [int(r.best_step) for r in rs]
    losses = [float(r.best_loss) for r in rs]
    center = np.mean(steps) if length_rule == "mean" else np.median(steps)
    length = round(float(center))
    return Selection(
        config=configs[best],
        length=length,
        mean_loss=candidates[best],
        fold_losses=losses,
        fold_steps=steps,
        loss_spread=float(np.max(losses) - np.min(losses)),
        candidates=candidates,
    )
