"""
Tests of the figures and the summary table drawn from RPL records.
"""

import csv
import dataclasses
import math

import numpy as np
import pytest

from stepping_stones import RPLEvaluator, level_specs, plots


@pytest.fixture(scope="module")
def records(small_dataset):
    ev = RPLEvaluator(n_episodes=3, iterations_per_episode=10)
    specs = (
        level_specs("2", 0)
        + level_specs("4", 0)[:2]
        + level_specs("5", 0)
        + level_specs("CS", 0, cs_degree=2)
    )
    rng = np.random.default_rng(7)
    noisy = small_dataset.z_gt + rng.normal(0.0, 1.0, small_dataset.z_gt.shape)
    return [
        ev.run(spec, small_dataset, z, surrogate=name, variant="cross-fitted")
        for name, z in (("oracle", small_dataset.z_gt), ("MLPStatic", noisy))
        for spec in specs
    ]


def test_plot_records_writes_every_figure(records, tmp_path):
    paths = plots.plot_records(records, str(tmp_path))
    names = {p.rsplit("_L", 1)[-1] if "_L" in p else p for p in paths}
    expected = {
        "2_readout.png",
        "2_offloading.png",
        "2_lambda.png",
        "4_readout.png",
        "4_offloading.png",
        "4_lambda.png",
        "5_readout.png",
        "5_offloading.png",
        "5_lambda.png",
        "CS_capacity.png",
    }
    assert expected <= names
    assert any(p.endswith("_summary.png") for p in paths)
    for p in paths:
        with open(p, "rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n"


def test_table_has_one_row_per_output(records, tmp_path):
    path = plots.write_table(records, str(tmp_path / "records.csv"))
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == sum(len(r.outputs) for r in records)
    assert tuple(rows[0]) == plots.TABLE_COLUMNS


def test_colors_follow_the_surrogate():
    both = plots.surrogate_colors(["RidgeStatic", "MLPStatic"])
    alone = plots.surrogate_colors(["MLPStatic"])
    assert both["MLPStatic"] == alone["MLPStatic"]
    mixed = plots.surrogate_colors(["RidgeStatic", "oracle", "noisy"])
    assert len(set(mixed.values())) == 3
    assert plots.surrogate_order(["oracle", "MLPStatic", "RidgeStatic"]) == [
        "RidgeStatic",
        "MLPStatic",
        "oracle",
    ]


def test_capacity_counts_each_target_once_and_caps_per_target(records):
    template = next(r for r in records if r.level == "CS")

    def rec(surrogate, target, gt, sur):
        return dataclasses.replace(
            template, surrogate=surrogate, target=target, r2_gt=[gt], r2_sur=[sur]
        )

    cs = [
        rec("a", "cs_1_0", 0.5, 0.7),
        rec("a", "cs_0_1", 0.4, -0.2),
        rec("b", "cs_1_0", 0.5, 0.3),
        rec("b", "cs_0_1", 0.4, 0.1),
        rec("a", "cs_1_1", -0.1, 0.2),
        rec("b", "cs_1_1", -0.1, 0.0),
    ]
    degrees, gt, sur = plots.capacity_by_degree(cs)
    assert degrees == [1, 2]
    assert gt == pytest.approx([0.9, 0.0])
    assert sur["a"]["raw"] == pytest.approx([0.7, 0.2])
    assert sur["a"]["capped"] == pytest.approx([0.5, 0.0])
    assert sur["b"]["capped"] == pytest.approx([0.4, 0.0])


def test_level_means_use_feasible_outputs_only(records):
    means = plots.level_means(records)
    for level, by_surrogate in means.items():
        for name, cell in by_surrogate.items():
            values = [
                v
                for r in records
                if r.level == level and r.surrogate == name
                for v, ok in zip(r.retention, r.feasible_outputs, strict=True)
                if ok and np.isfinite(v)
            ]
            expected = float(np.mean(values)) if values else math.nan
            assert cell["retention"] == pytest.approx(expected, nan_ok=True)
    assert means["2"]["oracle"]["retention_capped"] == pytest.approx(1.0)


def test_cs_degree():
    assert plots.cs_degree("cs_3_2") == 5
    assert plots.cs_degree("cs_0_1") == 1
