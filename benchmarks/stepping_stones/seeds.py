"""
Independent random streams indexed by integers.

Every random quantity in the package is drawn from its own stream,
``SeedSequence(seed, spawn_key=key)``, so a value depends only on the seed and
its key and never on what else was drawn before it.
"""

import zlib

import numpy as np

# First element of every key, one per kind of random quantity.
STIMULI = 0
TARGETS = 1
RESIDUAL = 2
SURROGATE = 3
NOISE = 4
CONTROL = 5


def seed_sequence(seed: int, *key: int) -> np.random.SeedSequence:
    """Return the seed sequence for ``key`` under the base ``seed``."""
    return np.random.SeedSequence(int(seed), spawn_key=tuple(int(k) for k in key))


def stream(seed: int, *key: int) -> np.random.Generator:
    """Return a random generator for ``key`` under the base ``seed``.

    Args:
        seed: Base seed of the run or dataset.
        key: Integers naming the quantity; equal keys give equal streams.
    """
    return np.random.default_rng(seed_sequence(seed, *key))


def int_seed(seed: int, *key: int) -> int:
    """Return a 31-bit integer seed for libraries that take an ``int``."""
    return int(seed_sequence(seed, *key).generate_state(1, dtype=np.uint32)[0] >> 1)


def name_code(name: str) -> int:
    """Return a stable integer code for a string, for use inside a key."""
    return zlib.crc32(name.encode("ascii"))
