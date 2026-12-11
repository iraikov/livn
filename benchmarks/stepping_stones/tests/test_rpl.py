"""
Unit tests of the multiplier tracker, the residual policy, the needed
correction scale and the RPL record.
"""

import math
import pickle

import numpy as np
import pytest

from stepping_stones import (
    LambdaTracker,
    ResidualPolicy,
    RPLEvaluator,
    RPLRecord,
    level_specs,
)
from stepping_stones.readout import r2
from stepping_stones.rpl import needed_correction_scale, perfect_integral


def test_tracker_update_rule():
    t = LambdaTracker(threshold=0.5, kl_ema_beta=0.5, lambda_alpha=0.1, kl_floor=0.01)
    assert t.step(0, 0.7, 0.04) == pytest.approx(0.1 * 0.2 / 0.04)
    lam1 = 0.9 * 0.5 + 0.1 * 0.2 / 0.02  # kl_ema = 0.5 * 0.04 + 0.5 * 0.0
    assert t.step(1, 0.7, 0.0) == pytest.approx(lam1)
    assert t.step(2, 0.3, 0.0) == pytest.approx(0.9 * lam1)
    s = t.summary()
    assert s["episodes_to_positive_lambda"] == 0 and s["lambda_max"] == pytest.approx(
        lam1
    )


def test_floor_bounds_lambda():
    t = LambdaTracker(kl_floor=0.01)
    for e in range(5):
        t.step(e, 1.0, 0.0)
    assert np.all(np.isfinite(t.lambdas)) and t.lambdas[-1] <= 100.0


def test_perfect_integral_bounds_any_run(rng):
    perfect = perfect_integral(20, 1.0, 0.01, 0.1, 0.05)
    for _ in range(20):
        t = LambdaTracker(0.0, 0.05, 0.1, 0.01)
        for e in range(20):
            t.step(e, rng.uniform(-1, 1), rng.uniform(0, 0.2))
        assert 0.0 <= t.summary()["integral"] <= perfect


def test_residual_policy_learns_a_recalibration(rng):
    base = rng.normal(size=(300, 1))
    target = np.tanh(2 * base[:, 0])
    p = ResidualPolicy(iterations_per_episode=200, seed=0)
    assert np.all(p.predict(base) == 0)
    for _ in range(3):
        p.fit_episode(base, target - base[:, 0])
    pred = base[:, 0] + p.predict(base)[:, 0]
    assert np.mean((pred - target) ** 2) < 0.1 * np.var(target - base[:, 0])
    assert p.kl_cost(base) > 0


def test_needed_correction_scale_known_cases(rng):
    y = rng.normal(size=(200, 1))
    base = 0.5 * y + 0.3 * rng.normal(size=(200, 1))
    e = y - base
    r2_base = float(r2(y, base)[0])
    # base already at the ceiling: no correction is needed
    assert needed_correction_scale(y, base, e, [r2_base])[0] == 0.0
    # a correction that makes the fit worse is never needed
    assert needed_correction_scale(y, base, -e, [1.0])[0] == 0.0
    # half the residual reaches its own R^2 only at full size
    assert needed_correction_scale(y, base, 0.5 * e, [1.0])[0] == pytest.approx(1.0)
    # the exact residual reaches a ceiling c at s = 1 - sqrt((1 - c) SS_tot / e.e)
    c = 0.5 * (r2_base + 1.0)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    expected = 1.0 - math.sqrt((1.0 - c) * ss_tot / float((e**2).sum()))
    assert needed_correction_scale(y, base, e, [c])[0] == pytest.approx(expected)
    s = needed_correction_scale(y, base, e, [c])[0]
    assert float(r2(y, base + s * e)[0]) == pytest.approx(c)


def test_needed_correction_scale_per_output(rng):
    y = rng.normal(size=(100, 2))
    base = 0.5 * y
    e = y - base
    scales = needed_correction_scale(y, base, e, [1.0, float(r2(y, base)[1])])
    assert scales[0] == pytest.approx(1.0) and scales[1] == 0.0


def _eval(**kw):
    return RPLEvaluator(n_episodes=8, iterations_per_episode=30, **kw)


def test_run_record_fields_and_determinism(dataset):
    spec = level_specs("4", 0)[0]
    ev = _eval()
    a = ev.run(
        spec, dataset, dataset.z_gt, surrogate="oracle", variant="cross-fitted", seed=1
    )
    b = ev.run(
        spec, dataset, dataset.z_gt, surrogate="oracle", variant="cross-fitted", seed=1
    )
    assert a.to_dict() == b.to_dict()
    assert a.key == (dataset.dataset_id, "oracle", "cross-fitted", "named", "quadratic")
    assert a.level == "4" and a.outputs == ["quadratic"] and len(a.lambda_history) == 8
    assert len(a.lambda_history_capped) == 8
    assert a.r2_base == a.r2_sur
    assert RPLRecord.from_dict(pickle.loads(pickle.dumps(a.to_dict()))) == a
    for v in (
        a.integral_norm,
        a.control_zero_integral_norm,
        a.control_shuffled_integral_norm,
        a.integral_norm_capped,
        a.control_zero_integral_norm_capped,
        a.control_shuffled_integral_norm_capped,
    ):
        assert 0.0 <= v <= 1.0
    assert a.retention_capped == [1.0]


def test_record_without_capped_fields_loads(dataset):
    rec = _eval().run(level_specs("4", 0)[0], dataset, dataset.z_gt)
    old = {
        k: v
        for k, v in rec.to_dict().items()
        if "capped" not in k and k != "retention_capped"
    }
    loaded = RPLRecord.from_dict(old)
    assert loaded.integral_norm == rec.integral_norm
    assert loaded.retention_capped == [] and math.isnan(loaded.integral_norm_capped)


def test_multi_target_record(dataset):
    rec = _eval().run(level_specs("5", 0)[0], dataset, dataset.z_gt)
    assert (
        len(rec.outputs)
        == 5
        == len(rec.r2_gt)
        == len(rec.r2_final)
        == len(rec.threshold)
    )
    assert rec.level == "5" and not math.isnan(rec.integral_norm)
    assert len(rec.retention_capped) == 5 and not math.isnan(rec.integral_norm_capped)
