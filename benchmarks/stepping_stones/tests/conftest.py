import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from stepping_stones import (
    RandomMLPSubstrate,
    ResponseDataset,
    StimulusSet,
)


@pytest.fixture(scope="session")
def substrate():
    return RandomMLPSubstrate(seed=0)


@pytest.fixture(scope="session")
def stimuli():
    return StimulusSet(seed=0)


@pytest.fixture(scope="session")
def dataset(substrate, stimuli):
    return ResponseDataset.from_substrate(substrate, stimuli)


@pytest.fixture(scope="session")
def small_dataset():
    stimuli = StimulusSet(seed=3, n_train=120, n_test=60, block_size=20)
    return ResponseDataset.from_substrate(
        RandomMLPSubstrate(seed=1, n_channels=8, noise_sd=0.05), stimuli
    )


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
