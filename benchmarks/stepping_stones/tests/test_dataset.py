import numpy as np
import pytest

from stepping_stones import RandomMLPSubstrate, ResponseDataset, StimulusSet


def test_from_substrate(dataset, substrate, stimuli):
    assert dataset.z_gt.shape == (900, 16)
    assert np.allclose(dataset.z_gt, substrate.respond(stimuli.X))
    assert np.array_equal(dataset.train_rows, stimuli.train_rows)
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
