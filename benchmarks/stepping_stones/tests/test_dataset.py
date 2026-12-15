import numpy as np
import pytest

from stepping_stones import RandomMLPSubstrate, ResponseDataset, StimulusSet


def test_from_substrate(dataset, substrate, stimuli):
    assert dataset.z_gt.shape == (900, 16)
    assert np.allclose(dataset.z_gt, substrate.respond(stimuli.X))
    assert np.array_equal(dataset.train_indices, stimuli.train_indices)
    assert dataset.header["substrate"]["kind"] == "RandomMLPSubstrate"


def test_save_load_round_trip(dataset, tmp_path):
    path = tmp_path / "d.h5"
    dataset.save(path)
    loaded = ResponseDataset.load(path)
    assert loaded.equals(dataset)
    assert loaded.counts is None and loaded.actions is None and loaded.onsets is None
    assert not list(tmp_path.glob("*.tmp-*"))


def test_round_trip_with_optional_arrays(tmp_path, rng):
    ds = ResponseDataset(
        X=rng.uniform(-1, 1, (6, 2)),
        block=np.array([0, 0, 1, 1, 2, 2]),
        train_mask=np.array([True] * 4 + [False] * 2),
        z_gt=rng.normal(size=(6, 3)),
        counts=rng.integers(0, 5, (6, 4, 3)).astype(np.int32),
        onsets=np.arange(6),
        header={"dataset_id": "x", "nested": {"a": [1, 2]}},
    )
    ds.save(tmp_path / "o.h5")
    loaded = ResponseDataset.load(tmp_path / "o.h5")
    assert loaded.equals(ds)
    assert loaded.counts.dtype == np.int32 and loaded.actions is None


def test_arrays_are_read_only(dataset):
    with pytest.raises(ValueError):
        dataset.z_gt[0, 0] = 1.0


def test_rejects_block_in_both_splits(rng):
    with pytest.raises(ValueError):
        ResponseDataset(
            X=np.zeros((4, 2)),
            block=np.array([0, 0, 1, 1]),
            train_mask=np.array([True, False, False, False]),
            z_gt=np.zeros((4, 1)),
        )


def test_input_dimension_mismatch():
    with pytest.raises(ValueError):
        ResponseDataset.from_substrate(
            RandomMLPSubstrate(n_inputs=3), StimulusSet(seed=0)
        )


def _repeated_dataset(repeats=3):
    """
    A dataset of repeated stimuli whose response is the stimulus id plus the
    pass index, so views can be checked exactly.
    """
    from stepping_stones.substrate import BlockRecording

    stimuli = StimulusSet(seed=1, n_train=4, n_test=2, block_size=2, repeats=repeats)
    z = (stimuli.stimulus_id + stimuli.repeat)[:, None] * np.ones((1, 3))
    blocks = [
        BlockRecording(block=b, z=z[stimuli.block_rows(b)])
        for b in range(stimuli.n_blocks)
    ]
    return ResponseDataset.from_blocks({"kind": "test"}, stimuli, blocks, "test-d1")


def test_repeat_views():
    from stepping_stones.dataset import repeat_view

    ds = _repeated_dataset(3)
    plain = StimulusSet(seed=1, n_train=4, n_test=2, block_size=2)
    single = repeat_view(ds, "single")
    assert np.array_equal(single.X, plain.X)
    assert np.array_equal(single.block, plain.block)
    assert single.z_gt[:, 0].tolist() == list(range(6))
    assert single.header["stimuli"] == plain.describe()
    assert single.header["derived"] == {"repeats": 3, "view": "single"}
    mean = repeat_view(ds, "mean")
    # Passes 0, 1 and 2 add 0, 1 and 2 to the stimulus id: mean adds 1.
    assert mean.z_gt[:, 0].tolist() == [i + 1.0 for i in range(6)]
    with pytest.raises(ValueError, match="repeated"):
        repeat_view(single, "mean")


def test_training_subset_keeps_whole_blocks_and_the_test_set(dataset):
    from stepping_stones.dataset import training_subset

    block_size = int(np.count_nonzero(dataset.block == 0))
    sub = training_subset(dataset, 2 * block_size)
    assert len(sub.train_indices) == 2 * block_size
    assert np.array_equal(
        sub.z_gt[sub.test_indices], dataset.z_gt[dataset.test_indices]
    )
    assert sub.header["stimuli"] == dataset.header["stimuli"]
    assert sub.header["derived"] == {"n_train": 2 * block_size}
    with pytest.raises(ValueError, match="multiple"):
        training_subset(dataset, block_size + 1)
