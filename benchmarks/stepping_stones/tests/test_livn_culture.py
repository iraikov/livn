"""
Tests of the simulated livn culture as a substrate.

The tests that simulate need livn's source checkout on ``PYTHONPATH`` and its
native library; they skip otherwise. They use a very short protocol, so they
take some tens of seconds.
"""

import os

import numpy as np
import pytest

from stepping_stones import derive_dataset as derive_cli
from stepping_stones.dataset import ResponseDataset, dataset_id
from stepping_stones.livn_culture import (
    LivnCulture,
    derive_dataset,
    response_edges,
    windowed_response,
)
from stepping_stones.run_directory import RunDirectory
from stepping_stones.stimulus import StimulusSet
from stepping_stones.substrate import BlockRecording, substrate_from_description


def _native_livn() -> bool:
    os.environ.setdefault("LIVN_BACKEND", "native")
    try:
        from livn.backend.native import _lib
        from livn.system import predefined_document

        predefined_document("E-470")
        return _lib.available()
    except Exception:
        return False


needs_livn = pytest.mark.skipif(
    not _native_livn(),
    reason="needs livn's source checkout and its compiled native library",
)


def _culture(**kw) -> LivnCulture:
    settings = {
        "history_ms": 60.0,
        "response_ms": 60.0,
        "warmup_ms": 100.0,
        "threads": 2,
    }
    return LivnCulture(**{**settings, **kw})


def test_amplitudes_follow_the_encoding():
    c = LivnCulture(amplitude_range=(5.0, 30.0), polarity=-1)
    a = c.amplitudes(np.array([[-1.0, 1.0], [0.0, 0.5]]))
    assert a == pytest.approx(np.array([[-5.0, -30.0], [-17.5, -23.75]]))
    assert c.n_inputs == 2
    assert c.label() == "E-470-s0"


def test_settings_are_checked():
    with pytest.raises(ValueError, match="polarity"):
        LivnCulture(polarity=0)
    with pytest.raises(ValueError, match="bin_ms"):
        LivnCulture(history_ms=105.0, bin_ms=10.0)
    with pytest.raises(ValueError, match="increase"):
        LivnCulture(response_edges_ms=(0.0, 50.0, 20.0))
    with pytest.raises(ValueError, match="lie in"):
        LivnCulture(response_edges_ms=(0.0, 400.0))
    with pytest.raises(ValueError, match="multiples"):
        LivnCulture(response_edges_ms=(0.0, 25.0))


def test_default_windows_are_cut_at_the_response_time():
    assert response_edges(None, 300.0, 10.0) == (0.0, 20.0, 50.0, 100.0, 300.0)
    assert response_edges(None, 60.0, 10.0) == (0.0, 20.0, 50.0, 60.0)
    assert response_edges((0, 300), 300.0, 10.0) == (0.0, 300.0)


def test_windowed_response_groups_electrodes_by_window():
    counts = np.zeros((2, 8, 3), dtype=np.int32)
    counts[0, 3, 1] = 1  # first bin after the pulse at bin 3
    counts[0, 6, 2] = 2  # fourth bin after the pulse
    counts[1, 1, 0] = 5  # before the pulse: not part of the response
    z = windowed_response(counts, np.array([3, 3]), (0.0, 20.0, 50.0), 10.0)
    assert z.shape == (2, 6)
    assert z[0].tolist() == [0, 1, 0, 0, 0, 2]
    assert z[1].tolist() == [0] * 6


def _culture_dataset() -> ResponseDataset:
    """
    A small dataset in the form a culture produces, made without livn.
    """
    stimuli = StimulusSet(seed=0, n_train=8, n_test=4, block_size=4)
    rng = np.random.default_rng(0)
    n_bins, onset, channels = 12, 4, 3
    blocks = []
    for b in range(stimuli.n_blocks):
        counts = rng.poisson(1.0, (4, n_bins, channels)).astype(np.int32)
        blocks.append(
            BlockRecording(
                block=b,
                z=counts[:, onset:, :].sum(axis=1).astype(float),
                counts=counts,
                actions=np.zeros((4, n_bins, 2)),
                onsets=np.full(4, onset),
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
        "history_ms": 40.0,
        "response_ms": 80.0,
    }
    return ResponseDataset.from_blocks(description, stimuli, blocks, "test-d0")


def test_derived_dataset_recomputes_the_response_from_counts():
    ds = _culture_dataset()
    derived = derive_dataset(ds, (0.0, 20.0, 80.0))
    assert derived.z_gt.shape == (12, 6)
    total = derived.z_gt[:, :3] + derived.z_gt[:, 3:]
    assert np.array_equal(total, ds.z_gt)
    assert derived.header["substrate"]["response_edges_ms"] == [0.0, 20.0, 80.0]
    assert np.array_equal(derived.counts, ds.counts)
    assert derived.dataset_id == ds.dataset_id


def test_derive_command_writes_into_a_new_run(tmp_path):
    source = RunDirectory(str(tmp_path / "old"))
    source.finish_dataset(_culture_dataset())
    target = str(tmp_path / "new")
    args = ["--from-run", source.root, "--to-run", target, "--log-level", "WARNING"]
    assert derive_cli.main([*args, "--response-edges", "0", "20", "80"]) == 0
    derived = RunDirectory(target).load_dataset("test-d0")
    assert derived.z_gt.shape == (12, 6)
    with pytest.raises(FileExistsError):
        derive_cli.main([*args, "--response-edges", "0", "80"])


@needs_livn
def test_description_round_trips_and_names_the_electrodes():
    c = _culture()
    d = c.describe()
    assert d["kind"] == "LivnCulture"
    assert d["electrode_ids"][:4] == [2, 3, 6, 7]
    assert len(d["electrode_ids"]) == 24
    rebuilt = substrate_from_description(d)
    assert rebuilt.describe() == d
    old = {k: v for k, v in d.items() if k != "response_edges_ms"}
    assert substrate_from_description(old).response_edges_ms == (0.0, 60.0)
    assert "threads" not in d
    with pytest.raises(RuntimeError, match="build"):
        LivnCulture.from_description({**d, "build": "0.0.0-other"})


@needs_livn
def test_blocks_are_reproducible_and_independent_of_order():
    c = _culture()
    stimuli = StimulusSet(seed=0, n_train=4, n_test=2, block_size=2)
    first = c.simulate(stimuli.X[stimuli.block_rows(0)], 0)
    other = c.simulate(stimuli.X[stimuli.block_rows(1)], 1)
    again = c.simulate(stimuli.X[stimuli.block_rows(0)], 0)
    assert np.array_equal(first.counts, again.counts)
    assert first.counts.shape == (2, c.n_bins, 24)
    assert c.response_edges_ms == (0.0, 20.0, 50.0, 60.0)
    assert first.z.shape == (2, 3 * 24)
    total = first.z.reshape(2, 3, 24).sum(axis=1)
    assert total == pytest.approx(first.counts[:, c.n_history_bins :, :].sum(axis=1))
    assert np.all(first.actions[:, c.n_history_bins, :] < 0)
    assert np.count_nonzero(first.actions) == 4
    assert np.all(first.onsets == c.n_history_bins)
    fresh = _culture().simulate(stimuli.X[stimuli.block_rows(1)], 1)
    assert np.array_equal(other.counts, fresh.counts)


@needs_livn
def test_dataset_keeps_the_binned_counts():
    c = _culture()
    stimuli = StimulusSet(seed=1, n_train=4, n_test=2, block_size=2)
    blocks = [c.simulate(stimuli.X[stimuli.block_rows(b)], b) for b in (2, 0, 1)]
    ds = ResponseDataset.from_blocks(c.describe(), stimuli, blocks, dataset_id(c, 1))
    assert ds.dataset_id == "E-470-s0-d1"
    assert ds.counts.shape == (6, c.n_bins, 24)
    assert ds.actions.shape == (6, c.n_bins, 2)
    by_block = {r.block: r for r in blocks}
    for b in range(3):
        rows = stimuli.block_rows(b)
        assert np.array_equal(ds.counts[rows], by_block[b].counts)


@needs_livn
def test_field_limit_is_enforced():
    c = _culture(amplitude_range=(5.0, 400.0))
    with pytest.raises(ValueError, match="1000 mV"):
        c.simulate(np.array([[1.0, 1.0]]), 0)


def test_calibration_layouts_parse():
    from stepping_stones.calibrate import parse_layout

    assert parse_layout("4x36") == (4, 36)
    assert parse_layout("1X144") == (1, 144)
    with pytest.raises(ValueError):
        parse_layout("0x8")


@needs_livn
def test_calibration_runs_pinned_and_unpinned_layouts():
    from stepping_stones.calibrate import parse_args, run_layout
    from stepping_stones.placement import available_cores

    cores = available_cores()
    if len(cores) < 2:
        pytest.skip("needs 2 cores")
    args = parse_args(
        [
            "--stimuli",
            "1",
            "--history-ms",
            "20",
            "--response-ms",
            "20",
            "--warmup-ms",
            "20",
        ]
    )
    pinned = run_layout(args, 2, 1, cores)
    unpinned = run_layout(args, 2, 1, cores, pinned=False)
    assert pinned["layout"] == "2x1" and unpinned["layout"] == "2x1-unpinned"
    for r in (pinned, unpinned):
        assert r["wall_per_simulated_s"] > 0
        assert r["throughput"] == pytest.approx(2 / r["wall_per_simulated_s"])
    assert pinned["blocks_spanning_numa_nodes"] == 0
    assert unpinned["blocks_spanning_numa_nodes"] is None
