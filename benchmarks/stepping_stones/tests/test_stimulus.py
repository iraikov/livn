import numpy as np
import pytest

from stepping_stones import StimulusSet


def test_shape_range_and_split():
    s = StimulusSet(seed=1)
    assert s.X.shape == (900, 2)
    assert s.X.min() >= -1 and s.X.max() <= 1
    assert s.n_blocks == 18 and s.n_train_blocks == 12
    assert len(s.train_indices) == 600 and len(s.test_indices) == 300
    assert set(s.block[s.train_indices]) == set(range(12))
    assert set(s.block[s.test_indices]) == set(range(12, 18))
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


def test_repeats_present_each_stimulus_in_passes():
    plain = StimulusSet(seed=3, n_train=6, n_test=4, block_size=2)
    rep = StimulusSet(seed=3, n_train=6, n_test=4, block_size=2, repeats=3)
    assert rep.n_distinct == 10 and rep.n_stimuli == 30
    assert rep.n_blocks == 15 and rep.n_train_blocks == 9
    # The first pass is the set without repeats, in the same order.
    first = rep.repeat == 0
    assert np.array_equal(rep.X[first], plain.X)
    # Every stimulus appears once per pass, and never across the split.
    for r in range(3):
        assert sorted(rep.stimulus_id[rep.repeat == r].tolist()) == list(range(10))
    assert set(rep.stimulus_id[rep.train_mask]) == set(range(6))
    assert np.array_equal(rep.X, plain.X[rep.stimulus_id])
    # Later passes use their own orders.
    assert not np.array_equal(rep.stimulus_id[6:12], np.arange(6))


def test_repeats_are_described_only_when_used():
    assert (
        "repeats"
        not in StimulusSet(seed=0, n_train=4, n_test=2, block_size=2).describe()
    )
    d = StimulusSet(seed=0, n_train=4, n_test=2, block_size=2, repeats=2).describe()
    assert d["repeats"] == 2
    assert StimulusSet(**d).n_stimuli == 12
