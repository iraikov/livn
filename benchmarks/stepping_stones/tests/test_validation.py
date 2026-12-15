import numpy as np
import pytest

from stepping_stones import BlockKFold, FoldResult, select


def test_folds_are_contiguous_disjoint_and_cover(stimuli):
    folds = BlockKFold(stimuli.block, stimuli.train_indices, k=3)
    seen = []
    for k, (fit_rows, val_rows) in enumerate(folds):
        val_blocks = set(stimuli.block[val_rows])
        assert val_blocks == set(range(4 * k, 4 * k + 4))
        assert not val_blocks & set(stimuli.block[fit_rows])
        assert set(fit_rows) | set(val_rows) == set(stimuli.train_indices)
        assert not set(val_rows) & set(stimuli.test_indices)
        seen.extend(val_rows)
    assert sorted(seen) == list(stimuli.train_indices)


def test_split_is_fixed(stimuli):
    a = [v for _, v in BlockKFold(stimuli.block, stimuli.train_indices, 3)]
    b = [v for _, v in BlockKFold(stimuli.block, stimuli.train_indices, 3)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_rejects_bad_k(stimuli):
    with pytest.raises(ValueError):
        BlockKFold(stimuli.block, stimuli.train_indices, k=13)


def _r(fold, config, step, loss, failed=False):
    return FoldResult(
        fold=fold, config=config, best_step=step, best_loss=loss, failed=failed
    )


def test_select_lowest_mean_loss_and_mean_length():
    results = [_r(k, {"lr": 1}, 10 * (k + 1), 1.0) for k in range(3)]
    results += [_r(k, {"lr": 2}, s, 0.5) for k, s in enumerate((10, 20, 60))]
    sel = select(results)
    assert sel.config == {"lr": 2}
    assert sel.length == 30 and sel.fold_steps == [10, 20, 60]
    assert sel.mean_loss == pytest.approx(0.5) and sel.loss_spread == 0.0
    assert select(results, length_rule="median").length == 20


def test_select_skips_failed_and_incomplete():
    results = [_r(k, {"a": 1}, 5, 2.0) for k in range(3)]
    results += [
        _r(0, {"a": 2}, 5, 0.1),
        _r(1, {"a": 2}, 5, 0.1, failed=True),
        _r(2, {"a": 2}, 5, 0.1),
    ]
    results += [_r(0, {"a": 3}, 5, 0.01)]
    assert select(results).config == {"a": 1}
    with pytest.raises(ValueError):
        select([_r(0, {"a": 1}, 1, np.nan)])
