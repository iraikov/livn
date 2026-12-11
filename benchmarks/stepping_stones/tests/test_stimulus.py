import numpy as np
import pytest

from stepping_stones import StimulusSet


def test_shape_range_and_split():
    s = StimulusSet(seed=1)
    assert s.X.shape == (900, 2)
    assert s.X.min() >= -1 and s.X.max() <= 1
    assert s.n_blocks == 18 and s.n_train_blocks == 12
    assert len(s.train_rows) == 600 and len(s.test_rows) == 300
    assert set(s.block[s.train_rows]) == set(range(12))
    assert set(s.block[s.test_rows]) == set(range(12, 18))
    assert np.array_equal(s.block_rows(2), np.arange(100, 150))


def test_reproducible_and_read_only():
    a, b = StimulusSet(seed=5), StimulusSet(seed=5)
    assert np.array_equal(a.X, b.X)
    assert not np.array_equal(a.X, StimulusSet(seed=6).X)
    with pytest.raises(ValueError):
        a.X[0, 0] = 0.0


def test_input_dimension():
    s = StimulusSet(seed=0, n=3, n_train=60, n_test=30, block_size=10)
    assert s.X.shape == (90, 3)


def test_rejects_ragged_blocks():
    with pytest.raises(ValueError):
        StimulusSet(seed=0, n_train=610)
