"""Ground-truth substrates: systems that turn stimuli into responses."""

import itertools
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from . import seeds


@dataclass(frozen=True)
class BlockRecording:
    """Responses of a substrate to one recording block of stimuli.

    Attributes:
        block: Index of the block.
        z: Static response per stimulus, shape ``(n_stimuli, n_channels)``.
        counts: Binned spike counts, if the substrate records them.
        actions: Stimulation actions per bin, if recorded.
        onsets: Bin index of each stimulus onset, if recorded.
    """

    block: int
    z: np.ndarray
    counts: np.ndarray | None = None
    actions: np.ndarray | None = None
    onsets: np.ndarray | None = None


@runtime_checkable
class Substrate(Protocol):
    """A ground truth that responds to a block of stimuli."""

    n_inputs: int
    n_channels: int

    def simulate(self, stimuli: np.ndarray, block: int) -> BlockRecording:
        """Return the responses to ``stimuli`` (one row each) in block ``block``."""
        ...

    def describe(self) -> dict:
        """Return a JSON-serializable description, stored in dataset headers."""
        ...

    def label(self) -> str:
        """
        Short name of the system, used in dataset ids.
        """
        ...


class RandomMLPSubstrate:
    """A frozen random multilayer perceptron used as a known ground truth.

    It maps an ``n_inputs``-dimensional stimulus through layers with ``tanh``
    activations to ``n_channels`` responses. With no hidden layers it is an
    affine map. It exists for tests and for development without simulations;
    it is not a model of a neural culture.

    Args:
        n_inputs: Stimulus dimension.
        hidden_sizes: Widths of the hidden layers; empty for an affine map.
        n_channels: Response dimension.
        seed: Seed of the weights and of the observation noise.
        noise_sd: Standard deviation of Gaussian noise added to each response.
    """

    def __init__(
        self,
        n_inputs: int = 2,
        hidden_sizes: tuple[int, ...] = (64, 32),
        n_channels: int = 16,
        seed: int = 0,
        noise_sd: float = 0.0,
    ) -> None:
        self.n_inputs = int(n_inputs)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.n_channels = int(n_channels)
        self.seed = int(seed)
        self.noise_sd = float(noise_sd)
        rng = np.random.default_rng(self.seed)
        dims = [self.n_inputs, *self.hidden_sizes, self.n_channels]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for d_in, d_out in itertools.pairwise(dims):
            self.weights.append(rng.normal(0.0, np.sqrt(2.0 / d_in), (d_in, d_out)))
            self.biases.append(rng.normal(0.0, 0.1, (d_out,)))

    def respond(self, stimuli: np.ndarray) -> np.ndarray:
        """Return the noise-free responses to ``stimuli``."""
        h = np.asarray(stimuli, dtype=float)
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            h = h @ w + b
            if i < last:
                h = np.tanh(h)
        return h

    def simulate(self, stimuli: np.ndarray, block: int) -> BlockRecording:
        """Return the responses to one block; noise depends only on the block."""
        z = self.respond(stimuli)
        if self.noise_sd > 0.0:
            rng = seeds.stream(self.seed, seeds.NOISE, block)
            z = z + rng.normal(0.0, self.noise_sd, z.shape)
        return BlockRecording(block=int(block), z=z)

    def label(self) -> str:
        """
        ``RandomMLP-s<seed>``.
        """
        return f"RandomMLP-s{self.seed}"

    def describe(self) -> dict:
        """
        Constructor arguments and kind, enough to rebuild the substrate.
        """
        return {
            "kind": "RandomMLPSubstrate",
            "n_inputs": self.n_inputs,
            "hidden_sizes": list(self.hidden_sizes),
            "n_channels": self.n_channels,
            "seed": self.seed,
            "noise_sd": self.noise_sd,
        }


def substrate_from_description(description: dict) -> Substrate:
    """
    Rebuild a substrate from the output of its ``describe()``.

    This lets a worker process build the same substrate from a small,
    JSON-serializable dictionary.

    Args:
        description: Output of ``describe()`` of a known substrate kind.
    """
    kind = description.get("kind")
    if kind == "RandomMLPSubstrate":
        return RandomMLPSubstrate(
            n_inputs=description["n_inputs"],
            hidden_sizes=tuple(description["hidden_sizes"]),
            n_channels=description["n_channels"],
            seed=description["seed"],
            noise_sd=description["noise_sd"],
        )
    if kind == "LivnCulture":
        from .livn_culture import LivnCulture

        return LivnCulture.from_description(description)
    raise ValueError(f"unknown substrate kind {kind!r}")
