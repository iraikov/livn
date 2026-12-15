"""
Task functions that distwq workers run for ``fit_job`` and ``rpl_job``.

Each task takes small, picklable arguments (names, paths, seeds, a target
spec) and returns a small result to the controller. Data that many tasks
share, such as datasets and surrogate responses, is read from the run
directory once per worker process and kept in module-level caches. The
caches are filled on first use rather than in :func:`worker_init`, because
with a single MPI rank distwq runs tasks on the controller without calling
it.

The functions call the same code as the serial driver, so a parallel run
gives the same numbers as a serial one.
"""

import json
import os

import numpy as np
from threadpoolctl import threadpool_limits

from . import surrogates
from .dataset import ResponseDataset
from .responses import fit_fold as _fit_fold
from .responses import refit as _refit
from .rpl import RPLEvaluator
from .run_directory import RunDirectory, write_pickle_atomic
from .substrate import BlockRecording, Substrate, substrate_from_description
from .targets import TargetSpec
from .validation import FoldResult

_substrates: dict[str, Substrate] = {}
_datasets: dict[str, ResponseDataset] = {}
_responses: dict[tuple[str, str, str], np.ndarray] = {}
_thread_limits = []


def pin_threads(threads: int) -> None:
    """
    Limit the BLAS and OpenMP thread pools of this process to ``threads``.

    Many single-threaded processes share a node, and serial and parallel
    runs must use the same number of threads to give identical numbers.
    """
    # Keep the limiter alive: the limit lasts as long as the object.
    _thread_limits.append(threadpool_limits(limits=int(threads)))


def worker_init(server, threads: int = 1) -> None:
    """
    distwq worker initialization: limit the thread pools.
    """
    pin_threads(threads)


def _substrate(description: dict) -> Substrate:
    key = json.dumps(description, sort_keys=True)
    if key not in _substrates:
        _substrates[key] = substrate_from_description(description)
    return _substrates[key]


def _dataset(path: str) -> ResponseDataset:
    if path not in _datasets:
        _datasets[path] = ResponseDataset.load(path)
    return _datasets[path]


def simulate_block(
    substrate_description: dict, stimuli: np.ndarray, block: int
) -> BlockRecording:
    """
    Responses of the substrate to the stimuli of one recording block.

    Args:
        substrate_description: ``describe()`` of the substrate.
        stimuli: Stimuli of the block, one row each.
        block: Block index.
    """
    return _substrate(substrate_description).simulate(stimuli, block)


def fit_fold(
    dataset_path: str,
    surrogate: str,
    seed: int,
    config: dict,
    fold: int,
    n_folds: int,
) -> FoldResult:
    """
    Fit one surrogate configuration on one block fold of a dataset.

    Args:
        dataset_path: HDF5 file of the dataset.
        surrogate: Registered surrogate name.
        seed: Dataset seed under which the initial parameters are drawn.
        config: Configuration to fit.
        fold: Held-out fold.
        n_folds: Number of block folds.
    """
    return _fit_fold(
        surrogates.get(surrogate), _dataset(dataset_path), seed, config, fold, n_folds
    )


def refit(
    dataset_path: str,
    surrogate: str,
    seed: int,
    config: dict,
    length: int,
    model_path: str,
) -> dict:
    """
    Refit the selected configuration on all training rows and save the model.

    Args:
        dataset_path: HDF5 file of the dataset.
        surrogate: Registered surrogate name.
        seed: Dataset seed under which the initial parameters are drawn.
        config: Selected configuration.
        length: Selected training length.
        model_path: File the fitted model is pickled to.

    Returns:
        ``{"z_insample": responses on every row, "train_loss": float}``.
    """
    model, z_insample, train_loss = _refit(
        surrogates.get(surrogate), _dataset(dataset_path), seed, config, length
    )
    write_pickle_atomic(model_path, model)
    return {"z_insample": z_insample, "train_loss": float(train_loss)}


def rpl_eval(
    run_dir: str,
    dataset_id: str,
    group: str,
    surrogate: str,
    variant: str,
    spec: TargetSpec,
    evaluator_settings: dict,
    seed: int,
) -> dict:
    """
    Run the readouts and the RPL loop of one surrogate on one target.

    Args:
        run_dir: The run directory.
        dataset_id: Dataset to evaluate on.
        group: Fitting group whose responses are used.
        surrogate: Surrogate name stored in the record.
        variant: Response variant (``"cross-fitted"`` or ``"in-sample"``).
        spec: Target.
        evaluator_settings: Keyword arguments of :class:`RPLEvaluator`.
        seed: Dataset seed, from which the RPL seeds derive.

    Returns:
        The record as a dictionary.
    """
    run = RunDirectory(run_dir)
    dataset = _dataset(run.dataset_path(dataset_id))
    key = (os.path.abspath(run_dir), group, variant)
    if key not in _responses:
        _responses[key] = run.load_responses(group, variant)
    record = RPLEvaluator(**evaluator_settings).run(
        spec, dataset, _responses[key], surrogate=surrogate, variant=variant, seed=seed
    )
    return record.to_dict()
