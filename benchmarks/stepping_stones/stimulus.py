"""The shared stimulus set of one dataset, with its blocks and split."""

from dataclasses import dataclass, field

import numpy as np

from . import seeds


@dataclass(frozen=True)
class StimulusSet:
    """Stimuli uniform on ``[-1, 1]^n``, grouped into contiguous recording blocks.

    The first ``n_train / block_size`` blocks are the training blocks and the
    rest are the test blocks. All target families draw their parameters from
    streams under the same ``seed`` (see :mod:`stepping_stones.seeds`).

    Args:
        seed: Base seed of the dataset.
        n: Number of stimulus inputs.
        n_train: Number of training stimuli.
        n_test: Number of test stimuli.
        block_size: Stimuli per recording block.
    """

    seed: int
    n: int = 2
    n_train: int = 600
    n_test: int = 300
    block_size: int = 50
    X: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"n must be positive, not {self.n}")
        for name in ("n_train", "n_test"):
            value = getattr(self, name)
            if value <= 0 or value % self.block_size:
                raise ValueError(
                    f"{name}={value} must be a positive multiple of "
                    f"block_size={self.block_size}"
                )
        rng = seeds.stream(self.seed, seeds.STIMULI)
        X = rng.uniform(-1.0, 1.0, (self.n_stimuli, self.n))
        X.setflags(write=False)
        object.__setattr__(self, "X", X)

    @property
    def n_stimuli(self) -> int:
        return self.n_train + self.n_test

    @property
    def n_blocks(self) -> int:
        return self.n_stimuli // self.block_size

    @property
    def n_train_blocks(self) -> int:
        return self.n_train // self.block_size

    @property
    def block(self) -> np.ndarray:
        """Block index of every stimulus."""
        return np.repeat(np.arange(self.n_blocks), self.block_size)

    @property
    def train_mask(self) -> np.ndarray:
        return self.block < self.n_train_blocks

    @property
    def train_rows(self) -> np.ndarray:
        return np.flatnonzero(self.train_mask)

    @property
    def test_rows(self) -> np.ndarray:
        return np.flatnonzero(~self.train_mask)

    def block_rows(self, block: int) -> np.ndarray:
        """Row indices of the stimuli of ``block``."""
        start = int(block) * self.block_size
        return np.arange(start, start + self.block_size)

    def describe(self) -> dict:
        return {
            "seed": self.seed,
            "n": self.n,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "block_size": self.block_size,
        }
