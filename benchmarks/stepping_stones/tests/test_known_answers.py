"""
Known-answer checks of the readout and RPL classes on the random-MLP
substrate.

The compared surrogates are the substrate itself, two copies of it with added
noise, and the cross-fitted static baselines. ``MLPStatic`` reads some
nonlinear targets out better than the substrate does, so it also checks that
the capped metrics give no credit beyond the ground truth.
"""

import math

import numpy as np
import pytest

from stepping_stones import (
    RandomMLPSubstrate,
    ResponseDataset,
    RPLEvaluator,
    StimulusSet,
    level_specs,
    targets,
)
from stepping_stones.responses import cross_fit
from stepping_stones.surrogates import MLPStatic, RidgeStatic

TOL = 1e-9
RANK_TOL = 0.02


@pytest.fixture(scope="module")
def evaluator():
    return RPLEvaluator()


@pytest.fixture(scope="module")
def specs():
    return level_specs("2", 0) + level_specs("4", 0) + level_specs("5", 0)


@pytest.fixture(scope="module")
def responses(dataset):
    rng = np.random.default_rng(99)
    sd = dataset.z_gt[dataset.train_indices].std(axis=0)
    out = {
        "oracle": dataset.z_gt,
        "RidgeStatic": cross_fit(RidgeStatic, dataset, seed=0).z_crossfit,
        "MLPStatic": cross_fit(MLPStatic, dataset, seed=0).z_crossfit,
    }
    for level in (0.3, 1.0):
        out[f"noisy_{level}"] = (
            dataset.z_gt + rng.normal(0.0, level, dataset.z_gt.shape) * sd
        )
    return out


@pytest.fixture(scope="module")
def records(dataset, evaluator, specs, responses):
    return {
        (name, spec.name): evaluator.run(spec, dataset, z, surrogate=name, seed=0)
        for name, z in responses.items()
        for spec in specs
    }


def test_identical_surrogate_has_retention_one(records, specs):
    for spec in specs:
        rec = records[("oracle", spec.name)]
        assert rec.r2_sur == rec.r2_gt
        assert all(r == 1.0 for r in rec.retention if not np.isnan(r))
        assert all(r == 1.0 for r in rec.retention_capped if not np.isnan(r))


def test_retention_is_capped_at_one(records):
    above = 0
    for rec in records.values():
        for raw, capped in zip(rec.retention, rec.retention_capped, strict=True):
            if math.isnan(raw):
                assert math.isnan(capped)
            else:
                assert capped == min(raw, 1.0)
                above += raw > 1.0
    assert above > 0
    assert records[("MLPStatic", "quadratic")].retention[0] > 1.0


def test_identical_surrogate_has_the_highest_integral(records, specs, responses):
    for spec in specs:
        oracle = records[("oracle", spec.name)]
        if not oracle.feasible:
            continue
        best = oracle.integral_norm_capped
        for name in responses:
            rec = records[(name, spec.name)]
            assert rec.integral_norm_capped <= best + RANK_TOL, (name, spec.name)
        assert oracle.control_zero_integral_norm_capped <= best
        assert oracle.control_shuffled_integral_norm_capped <= best


def test_more_noise_lowers_the_integral(records, specs):
    for spec in specs:
        if not records[("oracle", spec.name)].feasible:
            continue
        for field in ("integral_norm", "integral_norm_capped"):
            values = [
                getattr(records[(n, spec.name)], field)
                for n in ("oracle", "noisy_0.3", "noisy_1.0")
            ]
            assert values[0] + RANK_TOL >= values[1], (spec.name, field)
            assert values[1] + RANK_TOL >= values[2], (spec.name, field)


def test_linear_substrate_reads_linear_targets(evaluator):
    ds = ResponseDataset.from_substrate(
        RandomMLPSubstrate(hidden_sizes=(), seed=5), StimulusSet(seed=1)
    )
    for spec in level_specs("2", 1):
        res = evaluator.readout_for(spec).fit_pair(
            ds.z_gt,
            ds.z_gt,
            spec.values(ds.X),
            ds.block,
            ds.train_indices,
            ds.test_indices,
        )
        assert res.r2_gt[0] > 0.999


def test_zero_base_control_is_lowest(records):
    for rec in records.values():
        if not rec.feasible:
            continue
        for suffix in ("", "_capped"):
            zero = getattr(rec, f"control_zero_integral_norm{suffix}")
            shuffled = getattr(rec, f"control_shuffled_integral_norm{suffix}")
            main = getattr(rec, f"integral_norm{suffix}")
            assert zero <= main + TOL, (rec.surrogate, rec.target, suffix)
            assert zero <= shuffled + TOL, (rec.surrogate, rec.target, suffix)


def test_uninformative_base_does_not_reach_the_ceiling(records):
    rec = records[("RidgeStatic", "quadratic")]
    assert abs(rec.r2_sur[0]) < 0.05
    assert rec.r2_final[0] < 0.5 * rec.r2_gt[0]
    for r in records.values():
        if r.surrogate == "RidgeStatic" and r.feasible and max(r.r2_sur) < 0.05:
            for final, ceiling in zip(r.r2_final, r.r2_gt, strict=True):
                assert final < ceiling - 0.1, r.target


def test_integrals_are_bounded(records):
    for rec in records.values():
        values = [
            rec.integral_norm,
            rec.control_zero_integral_norm,
            rec.control_shuffled_integral_norm,
        ]
        if rec.feasible:
            values += [
                rec.integral_norm_capped,
                rec.control_zero_integral_norm_capped,
                rec.control_shuffled_integral_norm_capped,
            ]
        for v in values:
            assert 0.0 <= v <= 1.0


class _Scaled:
    """
    The named functions times a large factor and shifted, under another
    family name.
    """

    name = "scaled"
    level = "4"
    code = 4

    def specs(self, seed, n=2):
        return [
            targets.TargetSpec.make(self.name, s.name) for s in level_specs("4", seed)
        ]

    def values(self, spec, X):
        return 100.0 * targets.NAMED_FUNCTIONS[spec.name](X) - 7.0

    def n_outputs(self, spec):
        return 1

    def output_names(self, spec):
        return (spec.name,)


def test_integrals_do_not_depend_on_target_scale(monkeypatch, dataset):
    monkeypatch.setitem(targets.FAMILIES, "scaled", _Scaled())
    ev = RPLEvaluator(n_episodes=10)
    for name in ("quadratic", "rosenbrock"):
        plain = ev.run(targets.TargetSpec.make("named", name), dataset, dataset.z_gt)
        scaled = ev.run(targets.TargetSpec.make("scaled", name), dataset, dataset.z_gt)
        assert scaled.integral_norm == pytest.approx(plain.integral_norm, abs=1e-6)
        assert scaled.integral_norm_capped == pytest.approx(
            plain.integral_norm_capped, abs=1e-6
        )
        assert scaled.r2_gt == pytest.approx(plain.r2_gt, abs=1e-9)
    rosenbrock = ev.run(
        targets.TargetSpec.make("named", "rosenbrock"), dataset, dataset.z_gt
    )
    assert rosenbrock.integral_norm > 0.0


def test_high_frequency_is_infeasible(records):
    for name in ("oracle", "RidgeStatic"):
        assert not records[(name, "high_frequency")].feasible
    assert records[("oracle", "quadratic")].feasible


def test_full_rank_shared_readout_equals_independent(dataset):
    spec = level_specs("5", 0)[0]
    Y = spec.values(dataset.X)
    from stepping_stones import Readout, ReducedRankReadout

    shared = ReducedRankReadout(rank=5, alphas=(1.0,)).fit(
        dataset.z_gt, Y, dataset.block, dataset.train_indices
    )
    for k in range(5):
        single = Readout(alphas=(1.0,)).fit(
            dataset.z_gt, Y[:, k], dataset.block, dataset.train_indices
        )
        assert np.allclose(shared.coef[:, k], single.coef[:, 0], atol=1e-8)
