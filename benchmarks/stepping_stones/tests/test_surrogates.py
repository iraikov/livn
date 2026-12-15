import numpy as np
import pytest

from stepping_stones import surrogates
from stepping_stones.responses import cross_fit, surrogate_seed
from stepping_stones.surrogates import MLPStatic, RidgeStatic, Surrogate


def test_registry():
    assert surrogates.get("RidgeStatic") is RidgeStatic
    assert surrogates.get("MLPStatic") is MLPStatic
    with pytest.raises(KeyError):
        surrogates.get("nope")
    for cls in (RidgeStatic, MLPStatic):
        assert isinstance(cls(seed=0), Surrogate) and cls.kind == "static"


def test_ridge_static(small_dataset):
    ds = small_dataset
    m = RidgeStatic(seed=0)
    res = m.fit(ds, ds.train_indices, {"alpha": 1.0}, validate_rows=ds.test_indices)
    assert np.isfinite(res.best_loss) and res.best_step == 0
    assert m.response(ds, ds.test_indices).shape == (
        len(ds.test_indices),
        ds.z_gt.shape[1],
    )
    with pytest.raises(RuntimeError):
        RidgeStatic().response(ds, ds.test_indices)


def test_mlp_static_validation_and_fixed_length(small_dataset):
    ds = small_dataset
    tr, va = ds.train_indices[:80], ds.train_indices[80:]
    config = {"alpha": 1e-4, "max_epochs": 40}
    a = MLPStatic(seed=3).fit(ds, tr, config, validate_rows=va)
    assert len(a.curve) == 40 and 1 <= a.best_step <= 40
    assert a.best_loss == pytest.approx(min(a.curve))
    m = MLPStatic(seed=3)
    m.fit(ds, tr, config, validate_rows=va)
    kept = np.mean((m.response(ds, va) - ds.z_gt[va]) ** 2)
    assert kept == pytest.approx(a.best_loss)
    b = MLPStatic(seed=3).fit(ds, tr, MLPStatic.with_length(config, 7))
    assert b.best_step == 7 and not b.curve


def test_same_seed_same_start(small_dataset):
    ds = small_dataset
    config = MLPStatic.with_length({"alpha": 1e-4}, 1)
    m1, m2 = MLPStatic(seed=11), MLPStatic(seed=11)
    m1.fit(ds, ds.train_indices, config)
    m2.fit(ds, ds.train_indices, config)
    assert np.array_equal(
        m1.response(ds, ds.test_indices), m2.response(ds, ds.test_indices)
    )


def test_cross_fit(small_dataset):
    ds = small_dataset
    fit = cross_fit(RidgeStatic, ds, seed=0)
    assert len(fit.folds) == 3 * len(RidgeStatic.grid())
    assert fit.z_insample.shape == ds.z_gt.shape == fit.z_crossfit.shape
    te, tr = ds.test_indices, ds.train_indices
    assert np.array_equal(fit.z_insample[te], fit.z_crossfit[te])
    assert not np.allclose(fit.z_insample[tr], fit.z_crossfit[tr])
    chosen = [r for r in fit.folds if r.config == fit.selection.config]
    for r in chosen:
        assert np.array_equal(fit.z_crossfit[r.val_rows], r.z_val)
    assert fit.responses("cross-fitted") is fit.z_crossfit
    with pytest.raises(ValueError):
        fit.responses("other")


def test_cross_fit_mlp_selects_length(small_dataset):
    grid = [{"alpha": 1e-4, "max_epochs": 30}]
    fit = cross_fit(MLPStatic, small_dataset, seed=0, grid=grid)
    steps = fit.selection.fold_steps
    assert fit.selection.length == round(np.mean(steps))
    assert surrogate_seed(0, "MLPStatic", grid[0]) == surrogate_seed(
        0, "MLPStatic", grid[0]
    )
