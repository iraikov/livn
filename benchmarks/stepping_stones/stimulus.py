"""The shared stimulus set of one dataset, with its blocks and split."""

from dataclasses import dataclass, field

import numpy as np

from . import seeds


@dataclass(frozen=True)
class StimulusSet:
    """Stimuli uniform on ``[-1, 1]^n``, grouped into contiguous recording blocks.

    The training stimuli fill the first blocks and the test stimuli the rest.
    All target families draw their parameters from streams under the same
    ``seed`` (see :mod:`stepping_stones.seeds`).

    With ``repeats`` above 1, every distinct stimulus is presented that many
    times, to measure the trial-to-trial variation of the responses. The
    presentations come in passes: each pass presents every distinct stimulus
    of a split once, in its own random order (the first pass in the original
    order), training passes first. Repeats of a stimulus therefore fall in
    different blocks and follow different stimuli, and a repeat never
    crosses the split.

    Args:
        seed: Base seed of the dataset.
        n: Number of stimulus inputs.
        n_train: Number of distinct training stimuli.
        n_test: Number of distinct test stimuli.
        block_size: Presentations per recording block.
        repeats: Presentations of each distinct stimulus.
    """

    seed: int
    n: int = 2
    n_train: int = 600
    n_test: int = 300
    block_size: int = 50
    repeats: int = 1
    X: np.ndarray = field(init=False, repr=False, compare=False)
    stimulus_id: np.ndarray = field(init=False, repr=False, compare=False)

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
        if self.repeats < 1:
            raise ValueError(f"repeats must be positive, not {self.repeats}")
        rng = seeds.stream(self.seed, seeds.STIMULI)
        distinct = rng.uniform(-1.0, 1.0, (self.n_distinct, self.n))
        ids = []
        for split, ids_of_split in enumerate(
            (np.arange(self.n_train), np.arange(self.n_train, self.n_distinct))
        ):
            for r in range(self.repeats):
                if r == 0:
                    ids.append(ids_of_split)
                else:
                    order = seeds.stream(self.seed, seeds.STIMULI, split + 1, r)
                    ids.append(order.permutation(ids_of_split))
        stimulus_id = np.concatenate(ids)
        X = distinct[stimulus_id]
        for name, value in (("X", X), ("stimulus_id", stimulus_id)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @property
    def n_distinct(self) -> int:
        """Number of distinct stimuli."""
        return self.n_train + self.n_test

    @property
    def n_stimuli(self) -> int:
        """Number of presentations (rows), repeats included."""
        return self.n_distinct * self.repeats

    @property
    def n_blocks(self) -> int:
        return self.n_stimuli // self.block_size

    @property
    def n_train_blocks(self) -> int:
        return self.n_train * self.repeats // self.block_size

    @property
    def repeat(self) -> np.ndarray:
        """Pass index of every presentation (0 for the first)."""
        n_split = np.repeat([self.n_train, self.n_test], self.repeats)
        return np.concatenate(
            [np.full(k, r % self.repeats) for r, k in enumerate(n_split)]
        )

    @property
    def block(self) -> np.ndarray:
        """Block index of every stimulus."""
        return np.repeat(np.arange(self.n_blocks), self.block_size)

    @property
    def train_mask(self) -> np.ndarray:
        return self.block < self.n_train_blocks

    @property
    def train_indices(self) -> np.ndarray:
        """Row indices of the training stimuli, in increasing order."""
        return np.flatnonzero(self.train_mask)

    @property
    def test_indices(self) -> np.ndarray:
        """Row indices of the test stimuli, in increasing order."""
        return np.flatnonzero(~self.train_mask)

    def block_rows(self, block: int) -> np.ndarray:
        """Row indices of the stimuli of ``block``."""
        start = int(block) * self.block_size
        return np.arange(start, start + self.block_size)

    def describe(self) -> dict:
        """
        Constructor arguments; ``repeats`` only when above 1, so a set
        without repeats is described as before repeats existed.
        """
        out = {
            "seed": self.seed,
            "n": self.n,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "block_size": self.block_size,
        }
        if self.repeats > 1:
            out["repeats"] = self.repeats
        return out
