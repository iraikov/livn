"""
Tests of the example input and response figures.
"""

import numpy as np

from stepping_stones import ResponseDataset, StimulusSet
from stepping_stones.example_plots import (
    example_rows,
    kernel_mean,
    plot_examples,
    shown_electrodes,
)
from stepping_stones.responses import cross_fit
from stepping_stones.substrate import BlockRecording
from stepping_stones.surrogates import MLPStatic, RidgeStatic

PNG = b"\x89PNG\r\n\x1a\n"


def _is_png(path) -> bool:
    with open(path, "rb") as f:
        return f.read(8) == PNG


def test_examples_of_the_proxy(small_dataset, tmp_path):
    responses = {
        cls.name: cross_fit(cls, small_dataset, seed=0).z_crossfit
        for cls in (RidgeStatic, MLPStatic)
    }
    paths = plot_examples(small_dataset, responses, str(tmp_path))
    names = sorted(p.rsplit("_examples_", 1)[1] for p in paths)
    assert names == ["agreement.png", "maps.png", "stimuli.png"]
    assert all(_is_png(p) for p in paths)


def test_examples_without_surrogates(small_dataset, tmp_path):
    paths = plot_examples(small_dataset, {}, str(tmp_path))
    assert len(paths) == 2


def test_activity_figure_with_binned_counts(tmp_path):
    stimuli = StimulusSet(seed=0, n_train=40, n_test=20, block_size=20)
    rng = np.random.default_rng(0)
    n_bins, onset, channels = 12, 5, 6
    blocks = []
    for b in range(stimuli.n_blocks):
        counts = rng.poisson(1.0, (20, n_bins, channels)).astype(np.int32)
        actions = np.zeros((20, n_bins, 2))
        actions[:, onset, :] = -stimuli.X[stimuli.block_rows(b)]
        blocks.append(
            BlockRecording(
                block=b,
                z=counts[:, onset:, :].sum(axis=1).astype(float),
                counts=counts,
                actions=actions,
                onsets=np.full(20, onset),
            )
        )
    description = {
        "kind": "LivnCulture",
        "system": "test",
        "electrodes": [1, 2],
        "electrode_ids": list(range(channels)),
        "amplitude_range": [5.0, 30.0],
        "polarity": -1,
        "bin_ms": 10.0,
        "response_ms": 70.0,
    }
    ds = ResponseDataset.from_blocks(description, stimuli, blocks, "test-d0")
    paths = plot_examples(ds, {}, str(tmp_path))
    assert any(p.endswith("_activity.png") for p in paths)
    assert all(_is_png(p) for p in paths)


def test_example_choices(small_dataset):
    rows = example_rows(small_dataset)
    assert len(set(rows.tolist())) == 4
    assert set(rows.tolist()) <= set(small_dataset.test_indices.tolist())
    channels = shown_electrodes(small_dataset)
    assert len(channels) == 4 and np.all(np.diff(channels) > 0)


def test_kernel_mean_keeps_constants_and_smooths_noise():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (400, 2))
    flat = np.full((400, 3), 2.5)
    assert np.allclose(kernel_mean(X, flat, 0.2), flat)
    signal = X[:, :1] + X[:, 1:]
    noisy = signal + rng.normal(0.0, 1.0, signal.shape)
    smooth = kernel_mean(X, noisy, 0.2)
    assert np.mean((smooth - signal) ** 2) < 0.2 * np.mean((noisy - signal) ** 2)
