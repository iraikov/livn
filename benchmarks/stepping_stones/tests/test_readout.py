import numpy as np
import pytest
from sklearn.linear_model import Ridge

from stepping_stones import Readout, ReducedRankReadout, level_specs
from stepping_stones.readout import r2


def test_fit_matches_sklearn_on_standardized_data(dataset):
    y = dataset.X[:, 0] ** 2
    tr = dataset.train_indices
    fit = Readout(alphas=(2.0,)).fit(dataset.z_gt, y, dataset.block, tr)
    z = dataset.z_gt
    zs = (z - z[tr].mean(0)) / z[tr].std(0)
    ys = (y - y[tr].mean()) / y[tr].std()
    ref = Ridge(alpha=2.0).fit(zs[tr], ys[tr]).predict(zs) * y[tr].std() + y[tr].mean()
    assert np.allclose(fit.predict(z).ravel(), ref)


def test_alpha_chosen_per_representation_and_scale_free(dataset, rng):
    y = level_specs("4", 0)[0].values(dataset.X)
    ro = Readout()
    a = ro.fit_pair(
        dataset.z_gt,
        dataset.z_gt * 1000.0,
        y,
        dataset.block,
        dataset.train_indices,
        dataset.test_indices,
    )
    assert a.r2_gt == pytest.approx(a.r2_sur)
    assert a.retention[0] == pytest.approx(1.0)
    noisy = dataset.z_gt + rng.normal(0, 0.5, dataset.z_gt.shape)
    b = ro.fit_pair(
        dataset.z_gt,
        noisy,
        y,
        dataset.block,
        dataset.train_indices,
        dataset.test_indices,
    )
    assert b.alpha_sur >= b.alpha_gt
    assert b.r2_sur[0] < b.r2_gt[0]


def test_feasibility_flag(dataset):
    specs = {s.name: s for s in level_specs("4", 0)}
    ro = Readout(feasibility_cutoff=0.1)
    for name, feasible in [("high_frequency", False), ("quadratic", True)]:
        res = ro.fit_pair(
            dataset.z_gt,
            dataset.z_gt,
            specs[name].values(dataset.X),
            dataset.block,
            dataset.train_indices,
            dataset.test_indices,
        )
        assert bool(res.feasible[0]) is feasible


def test_reduced_rank_full_rank_equals_independent(dataset):
    spec = level_specs("5", 0)[0]
    Y = spec.values(dataset.X)
    args = (dataset.block, dataset.train_indices)
    full = ReducedRankReadout(rank=5, alphas=(3.0,)).fit(dataset.z_gt, Y, *args)
    for k in range(5):
        single = Readout(alphas=(3.0,)).fit(dataset.z_gt, Y[:, k], *args)
        assert np.allclose(
            full.predict(dataset.z_gt)[:, k],
            single.predict(dataset.z_gt)[:, 0],
            atol=1e-8,
        )


def test_reduced_rank_has_the_requested_rank(dataset):
    Y = level_specs("5", 0)[0].values(dataset.X)
    fit = ReducedRankReadout(rank=3).fit(
        dataset.z_gt, Y, dataset.block, dataset.train_indices
    )
    assert np.linalg.matrix_rank(fit.coef, tol=1e-8) == 3
    tr, te = dataset.train_indices, dataset.test_indices
    full = ReducedRankReadout(rank=5, alphas=(fit.alpha,)).fit(
        dataset.z_gt, Y, dataset.block, tr
    )
    assert r2(Y[te], fit.predict(dataset.z_gt[te])).mean() <= (
        r2(Y[te], full.predict(dataset.z_gt[te])).mean() + 0.02
    )


def test_r2():
    y = np.array([1.0, 2.0, 3.0])
    assert r2(y, y)[0] == 1.0
    assert r2(y, np.full(3, 2.0))[0] == pytest.approx(0.0)
