"""
The files of one benchmark run, and how each is written and read.

``fit_job`` (fitting) and ``rpl_job`` (RPL evaluation), and every restart of
either, share their work only through files in one run directory. A restart
decides what is left to do from what is already there. This module is the
one place that knows where each file lives and how it is written: every file
is written under a temporary name and then renamed, so a job killed at any
moment never leaves a partly written file under its final name.

Layout::

    run.json                      settings of each job, by section
    data/<dataset>.h5             finished datasets
    data/<dataset>.blocks/        blocks of an unfinished dataset
    fit_manifest.json             fitting status of every dataset and group
    models/<group>.folds.npz      fold results recorded so far
    models/<group>.cv.json        fold curves and the selection
    models/<group>.responses.npz  both surrogate response variants
    models/<group>.model.pkl      the refitted model
    rpl/records.jsonl             RPL records
    rpl/failures.jsonl            failed RPL tasks, retried on restart
    rpl/records.csv, figures/     summary table and figures

A group is one surrogate fitted on one dataset, named
``<surrogate>-<dataset>``.
"""

import json
import os
import pickle
import re
import shutil
from typing import Any

import numpy as np

from .dataset import ResponseDataset
from .records import RecordLog
from .responses import CrossFit
from .substrate import BlockRecording
from .validation import FoldResult

_BLOCK_FILE = re.compile(r"block-(\d+)\.npz$")
_RECORDING_ARRAYS = ("z", "counts", "actions", "onsets")


class SettingsMismatch(RuntimeError):
    """
    A job was started on a run directory made with other settings.
    """


def _tmp(path: str) -> str:
    return f"{path}.tmp-{os.getpid()}"


def write_json_atomic(path: str, data: Any) -> None:
    """
    Write ``data`` as JSON to ``path`` through a temporary file.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "w", encoding="ascii") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_npz_atomic(path: str, **arrays: np.ndarray) -> None:
    """
    Write ``arrays`` as an uncompressed ``.npz`` file to ``path`` through a
    temporary file.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_pickle_atomic(path: str, obj: Any) -> None:
    """
    Pickle ``obj`` to ``path`` through a temporary file.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = _tmp(path)
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_json(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    with open(path, encoding="ascii") as f:
        return json.load(f)


def _plain(data: Any) -> Any:
    """
    ``data`` as it reads back from JSON, so settings compare equal before
    and after a round trip (tuples become lists, and so on).
    """
    return json.loads(json.dumps(data, sort_keys=True))


def group_name(surrogate: str, dataset_id: str) -> str:
    """
    Name of the group of ``surrogate`` fitted on dataset ``dataset_id``.
    """
    return f"{surrogate}-{dataset_id}"


class RunDirectory:
    """
    The files of one run directory.

    Args:
        path: The run directory; created on the first write.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        self.root = os.fspath(path)
        self.settings_path = os.path.join(self.root, "run.json")
        self.data_dir = os.path.join(self.root, "data")
        self.models_dir = os.path.join(self.root, "models")
        self.manifest_path = os.path.join(self.root, "fit_manifest.json")
        self.rpl_dir = os.path.join(self.root, "rpl")
        self.figures_dir = os.path.join(self.root, "figures")
        self.table_path = os.path.join(self.rpl_dir, "records.csv")
        self.failures_path = os.path.join(self.rpl_dir, "failures.jsonl")

    # Settings.

    def read_settings(self) -> dict:
        """
        Every section of ``run.json``; empty before the first job.
        """
        return _read_json(self.settings_path, {})

    def check_settings(self, section: str, settings: dict) -> None:
        """
        Raise :class:`SettingsMismatch` when ``section`` of ``run.json``
        exists and differs from ``settings``. Reads only.
        """
        found = self.read_settings().get(section)
        if found is not None and found != _plain(settings):
            changed = sorted(
                k
                for k in set(found) | set(_plain(settings))
                if found.get(k) != _plain(settings).get(k)
            )
            raise SettingsMismatch(
                f"{self.settings_path} holds other '{section}' settings "
                f"(differing: {', '.join(changed)}); use a new run directory"
            )

    def write_settings(self, section: str, settings: dict) -> None:
        """
        Store ``settings`` as ``section`` of ``run.json``, keeping the other
        sections.
        """
        data = self.read_settings()
        data[section] = _plain(settings)
        write_json_atomic(self.settings_path, data)

    # Datasets.

    def dataset_path(self, dataset_id: str) -> str:
        return os.path.join(self.data_dir, f"{dataset_id}.h5")

    def has_dataset(self, dataset_id: str) -> bool:
        return os.path.exists(self.dataset_path(dataset_id))

    def load_dataset(self, dataset_id: str) -> ResponseDataset:
        return ResponseDataset.load(self.dataset_path(dataset_id))

    def check_dataset(self, dataset_id: str, substrate: dict, stimuli: dict) -> None:
        """
        Raise :class:`SettingsMismatch` unless the stored dataset was made
        from this substrate description and stimulus set, for example when
        a dataset derived with other response windows is put in the run.
        """
        header = ResponseDataset.load_header(self.dataset_path(dataset_id))
        for name, expected in (("substrate", substrate), ("stimuli", stimuli)):
            stored = header.get(name)
            if stored != json.loads(json.dumps(expected)):
                raise SettingsMismatch(
                    f"{self.dataset_path(dataset_id)}: its {name} {stored} "
                    f"differs from this job's {expected}"
                )

    def blocks_dir(self, dataset_id: str) -> str:
        return os.path.join(self.data_dir, f"{dataset_id}.blocks")

    def start_blocks(self, dataset_id: str, header: dict) -> None:
        """
        Prepare the blocks directory of an unfinished dataset.

        ``header`` describes how the blocks are made (substrate and
        stimuli). When the directory already holds blocks from a stopped
        job, its header must match, so blocks made with other settings are
        never mixed.
        """
        path = os.path.join(self.blocks_dir(dataset_id), "header.json")
        found = _read_json(path, None)
        if found is None:
            write_json_atomic(path, _plain(header))
        elif found != _plain(header):
            raise SettingsMismatch(
                f"{path} was made with other settings; remove the directory "
                "or use a new run directory"
            )

    def save_block(self, dataset_id: str, recording: BlockRecording) -> None:
        """
        Store the recording of one block of an unfinished dataset.
        """
        arrays = {
            name: getattr(recording, name)
            for name in _RECORDING_ARRAYS
            if getattr(recording, name) is not None
        }
        path = os.path.join(
            self.blocks_dir(dataset_id), f"block-{int(recording.block):04d}.npz"
        )
        write_npz_atomic(path, **arrays)

    def load_blocks(self, dataset_id: str) -> dict[int, BlockRecording]:
        """
        Recordings of the blocks stored so far, by block index.
        """
        out: dict[int, BlockRecording] = {}
        directory = self.blocks_dir(dataset_id)
        if not os.path.isdir(directory):
            return out
        for name in sorted(os.listdir(directory)):
            match = _BLOCK_FILE.fullmatch(name)
            if not match:
                continue
            block = int(match.group(1))
            with np.load(os.path.join(directory, name)) as f:
                arrays = {k: f[k] for k in f.files}
            out[block] = BlockRecording(block=block, **arrays)
        return out

    def finish_dataset(self, dataset: ResponseDataset) -> None:
        """
        Write a finished dataset and remove its blocks directory.
        """
        os.makedirs(self.data_dir, exist_ok=True)
        dataset.save(self.dataset_path(dataset.dataset_id))
        shutil.rmtree(self.blocks_dir(dataset.dataset_id), ignore_errors=True)

    # Fitting.

    def read_manifest(self) -> dict:
        """
        Fitting status: ``{"groups": {group: {...}}, "failures": [...]}``.
        """
        manifest = _read_json(self.manifest_path, {})
        manifest.setdefault("groups", {})
        manifest.setdefault("failures", [])
        return manifest

    def write_manifest(self, manifest: dict) -> None:
        write_json_atomic(self.manifest_path, manifest)

    def done_groups(self) -> dict[str, dict]:
        """
        Groups whose responses are written, with their manifest entries.
        """
        return {
            g: entry
            for g, entry in self.read_manifest()["groups"].items()
            if entry.get("status") == "done"
        }

    def _model_file(self, group: str, suffix: str) -> str:
        return os.path.join(self.models_dir, f"{group}{suffix}")

    def model_path(self, group: str) -> str:
        return self._model_file(group, ".model.pkl")

    def save_folds(self, group: str, results: list[FoldResult]) -> None:
        """
        Store every fold result of ``group`` recorded so far, in one file.

        The numbers of each result go into a JSON string inside the file,
        and its rows and out-of-fold responses into arrays beside it.
        """
        meta, arrays = [], {}
        for i, r in enumerate(results):
            meta.append(
                {
                    "fold": r.fold,
                    "config": r.config,
                    "best_step": r.best_step,
                    "best_loss": r.best_loss,
                    "curve": list(r.curve),
                    "failed": r.failed,
                }
            )
            arrays[f"val_rows_{i}"] = np.asarray(r.val_rows)
            if r.z_val is not None:
                arrays[f"z_val_{i}"] = np.asarray(r.z_val)
        write_npz_atomic(
            self._model_file(group, ".folds.npz"),
            meta=np.array(json.dumps(meta)),
            **arrays,
        )

    def load_folds(self, group: str) -> list[FoldResult]:
        """
        Fold results of ``group`` stored by :meth:`save_folds`.
        """
        path = self._model_file(group, ".folds.npz")
        if not os.path.exists(path):
            return []
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
            return [
                FoldResult(
                    fold=m["fold"],
                    config=m["config"],
                    best_step=m["best_step"],
                    best_loss=m["best_loss"],
                    curve=m["curve"],
                    val_rows=f[f"val_rows_{i}"],
                    z_val=f[f"z_val_{i}"] if f"z_val_{i}" in f.files else None,
                    failed=m["failed"],
                )
                for i, m in enumerate(meta)
            ]

    def save_group_result(self, group: str, fit: CrossFit) -> None:
        """
        Store both response variants of ``group`` and its fold summary.
        """
        write_npz_atomic(
            self._model_file(group, ".responses.npz"),
            z_insample=fit.z_insample,
            z_crossfit=fit.z_crossfit,
        )
        sel = fit.selection
        write_json_atomic(
            self._model_file(group, ".cv.json"),
            {
                "surrogate": fit.surrogate,
                "selection": {
                    "config": sel.config,
                    "length": sel.length,
                    "mean_loss": sel.mean_loss,
                    "fold_losses": sel.fold_losses,
                    "fold_steps": sel.fold_steps,
                    "loss_spread": sel.loss_spread,
                    "candidates": sel.candidates,
                },
                "refit_train_loss": fit.refit_train_loss,
                "folds": [
                    {
                        "fold": r.fold,
                        "config": r.config,
                        "best_step": r.best_step,
                        "best_loss": r.best_loss,
                        "curve": list(r.curve),
                        "failed": r.failed,
                    }
                    for r in fit.folds
                ],
            },
        )

    def load_responses(self, group: str, variant: str) -> np.ndarray:
        """
        Surrogate responses of ``group`` on every row, in response variant
        ``variant`` (``"cross-fitted"`` or ``"in-sample"``).
        """
        key = {"cross-fitted": "z_crossfit", "in-sample": "z_insample"}[variant]
        with np.load(self._model_file(group, ".responses.npz")) as f:
            return f[key]

    # RPL output.

    def record_log(self) -> RecordLog:
        return RecordLog(os.path.join(self.rpl_dir, "records.jsonl"))

    def log_failure(self, entry: dict) -> None:
        """
        Append one failed RPL task to ``failures.jsonl``.
        """
        os.makedirs(self.rpl_dir, exist_ok=True)
        with open(self.failures_path, "a", encoding="ascii") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
