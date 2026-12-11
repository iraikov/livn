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


def cross_fit(
    surrogate_cls: type,
    dataset: ResponseDataset,
    seed: int,
    n_folds: int = 3,
    grid: list[dict] | None = None,
    length_rule: str = "mean",
) -> CrossFit:
    """Select a configuration on block folds, refit it, and build both response variants.

    Every fold and the refit of one configuration start from the same seed.

    Args:
        surrogate_cls: A registered surrogate class.
        dataset: The dataset; only its training rows are used for fitting.
        seed: Dataset seed under which the initial parameters are drawn.
        n_folds: Number of block folds.
        grid: Configurations to choose from; defaults to the class's grid.
        length_rule: Rule for the training length (see :func:`select`).
    """
    folds = BlockKFold(dataset.block, dataset.train_rows, n_folds)
    results: list[FoldResult] = []
    for config in grid if grid is not None else surrogate_cls.grid():
        init = surrogate_seed(seed, surrogate_cls.name, config)
        for k, (fit_rows, val_rows) in enumerate(folds):
            model = surrogate_cls(seed=init)
            fit = model.fit(dataset, fit_rows, config, validate_rows=val_rows)
            z_val = None if fit.failed else model.response(dataset, val_rows)
            results.append(
                FoldResult(
                    fold=k,
                    config=config,
                    best_step=fit.best_step,
                    best_loss=fit.best_loss,
                    curve=fit.curve,
                    val_rows=val_rows,
                    z_val=z_val,
                    failed=fit.failed,
                )
            )
    selection = select(results, length_rule=length_rule)
    init = surrogate_seed(seed, surrogate_cls.name, selection.config)
    model = surrogate_cls(seed=init)
    refit = model.fit(
        dataset,
        dataset.train_rows,
        surrogate_cls.with_length(selection.config, selection.length),
    )
    if refit.failed:
        raise RuntimeError(f"{surrogate_cls.name} refit diverged")
    all_rows = np.arange(len(dataset.X))
    z_insample = model.response(dataset, all_rows)
    z_crossfit = z_insample.copy()
    chosen = config_key(selection.config)
    for r in results:
        if config_key(r.config) == chosen:
            z_crossfit[r.val_rows] = r.z_val
    return CrossFit(
        surrogate=surrogate_cls.name,
        selection=selection,
        z_insample=z_insample,
        z_crossfit=z_crossfit,
        folds=results,
        refit_train_loss=refit.train_loss,
    )
