"""Surrogate responses for the readouts: fold fits, selection, refit, cross-fitting."""

from dataclasses import dataclass, field

import numpy as np

from . import seeds
from .dataset import ResponseDataset
from .validation import BlockKFold, FoldResult, Selection, config_key, select

VARIANTS = ("cross-fitted", "in-sample")


@dataclass
class CrossFit:
    """Responses of one surrogate on one dataset, in both variants.

    Attributes:
        surrogate: Name of the surrogate class.
        selection: The chosen configuration and training length.
        z_insample: Responses of the model refitted on all training rows, for
            every row.
        z_crossfit: On training rows, the responses of the fold model that did
            not see that row; on test rows, the refitted model's responses.
        folds: Fold results of every configuration.
        refit_train_loss: Training loss of the refit.
    """

    surrogate: str
    selection: Selection
    z_insample: np.ndarray
    z_crossfit: np.ndarray
    folds: list[FoldResult] = field(default_factory=list)
    refit_train_loss: float = float("nan")

    def responses(self, variant: str) -> np.ndarray:
        if variant == "cross-fitted":
            return self.z_crossfit
        if variant == "in-sample":
            return self.z_insample
        raise ValueError(f"unknown response variant {variant!r}; use one of {VARIANTS}")


def surrogate_seed(seed: int, name: str, config: dict) -> int:
    """Seed of the initial parameters, fixed per (dataset seed, surrogate, configuration)."""
    return seeds.int_seed(
        seed,
        seeds.SURROGATE,
        seeds.name_code(name),
        seeds.name_code(config_key(config)),
    )


def fit_fold(
    surrogate_cls: type,
    dataset: ResponseDataset,
    seed: int,
    config: dict,
    fold: int,
    n_folds: int = 3,
) -> FoldResult:
    """
    Fit one configuration on one block fold and keep its out-of-fold
    responses.

    Args:
        surrogate_cls: A registered surrogate class.
        dataset: The dataset; only its training rows are used.
        seed: Dataset seed under which the initial parameters are drawn.
        config: Configuration to fit.
        fold: Index of the held-out fold.
        n_folds: Number of block folds.
    """
    fit_rows, val_rows = BlockKFold(
        dataset.block, dataset.train_indices, n_folds
    ).split(fold)
    model = surrogate_cls(seed=surrogate_seed(seed, surrogate_cls.name, config))
    fit = model.fit(dataset, fit_rows, config, validate_rows=val_rows)
    z_val = None if fit.failed else model.response(dataset, val_rows)
    return FoldResult(
        fold=int(fold),
        config=config,
        best_step=fit.best_step,
        best_loss=fit.best_loss,
        curve=fit.curve,
        val_rows=val_rows,
        z_val=z_val,
        failed=fit.failed,
    )


def refit(
    surrogate_cls: type,
    dataset: ResponseDataset,
    seed: int,
    config: dict,
    length: int,
) -> tuple[object, np.ndarray, float]:
    """
    Refit the selected configuration on all training rows for the selected
    training length, from the same initial parameters as its folds.

    Args:
        surrogate_cls: A registered surrogate class.
        dataset: The dataset; only its training rows are used for fitting.
        seed: Dataset seed under which the initial parameters are drawn.
        config: Selected configuration.
        length: Selected training length.

    Returns:
        The fitted model, its responses on every row of the dataset, and its
        training loss.
    """
    model = surrogate_cls(seed=surrogate_seed(seed, surrogate_cls.name, config))
    result = model.fit(
        dataset, dataset.train_indices, surrogate_cls.with_length(config, length)
    )
    if result.failed:
        raise RuntimeError(f"{surrogate_cls.name} refit diverged")
    z_insample = model.response(dataset, np.arange(len(dataset.X)))
    return model, z_insample, result.train_loss


def sort_folds(results: list[FoldResult], grid: list[dict]) -> list[FoldResult]:
    """
    Fold results in grid order and then fold order, whatever order they
    were computed in, so that sums over them do not depend on that order.
    """
    rank = {config_key(c): i for i, c in enumerate(grid)}
    return sorted(results, key=lambda r: (rank[config_key(r.config)], r.fold))


def assemble(
    surrogate: str,
    selection: Selection,
    results: list[FoldResult],
    z_insample: np.ndarray,
    refit_train_loss: float,
) -> CrossFit:
    """
    Build both response variants from the refit and the fold results.

    The cross-fitted variant replaces, on each training row, the refit's
    response by that of the selected configuration's fold model that held
    the row out.

    Args:
        surrogate: Name of the surrogate class.
        selection: The chosen configuration and training length.
        results: Fold results of every configuration.
        z_insample: Responses of the refitted model on every row.
        refit_train_loss: Training loss of the refit.
    """
    z_crossfit = np.array(z_insample, copy=True)
    chosen = config_key(selection.config)
    for r in results:
        if config_key(r.config) == chosen:
            z_crossfit[r.val_rows] = r.z_val
    return CrossFit(
        surrogate=surrogate,
        selection=selection,
        z_insample=z_insample,
        z_crossfit=z_crossfit,
        folds=list(results),
        refit_train_loss=refit_train_loss,
    )


def cross_fit(
    surrogate_cls: type,
    dataset: ResponseDataset,
    seed: int,
    n_folds: int = 3,
    grid: list[dict] | None = None,
    length_rule: str = "mean",
) -> CrossFit:
    """
    Select a configuration on block folds, refit it, and build both response
    variants.

    Every fold and the refit of one configuration start from the same seed.
    The parallel jobs run the same steps as separate tasks: :func:`fit_fold`
    for each configuration and fold, :func:`select`, :func:`refit` and
    :func:`assemble`.

    Args:
        surrogate_cls: A registered surrogate class.
        dataset: The dataset; only its training rows are used for fitting.
        seed: Dataset seed under which the initial parameters are drawn.
        n_folds: Number of block folds.
        grid: Configurations to choose from; defaults to the class's grid.
        length_rule: Rule for the training length (see :func:`select`).
    """
    grid = list(grid if grid is not None else surrogate_cls.grid())
    results = [
        fit_fold(surrogate_cls, dataset, seed, config, k, n_folds)
        for config in grid
        for k in range(n_folds)
    ]
    selection = select(results, length_rule=length_rule)
    _, z_insample, train_loss = refit(
        surrogate_cls, dataset, seed, selection.config, selection.length
    )
    return assemble(surrogate_cls.name, selection, results, z_insample, train_loss)
