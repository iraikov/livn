"""
Tests of ``fit_job`` and ``rpl_job`` in one process, where distwq runs every task on the
controller: agreement with the serial driver, resume after a stop, and
handling of changed settings and failing tasks.
"""

import json
import os

import distwq
import numpy as np
import pytest

from stepping_stones import surrogates
from stepping_stones.run_directory import RunDirectory, SettingsMismatch
from stepping_stones.surrogates.base import FitResult

from .job_helpers import dataset, records, run_driver, run_fit, run_rpl

pytestmark = pytest.mark.skipif(
    distwq.size > 1, reason="one-process tests; see test_mpi_jobs.py under MPI"
)


@pytest.fixture(scope="module")
def serial(tmp_path_factory):
    path = tmp_path_factory.mktemp("serial")
    run_driver(path)
    return path


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    path = tmp_path_factory.mktemp("jobs")
    run_fit(path)
    run_rpl(path)
    return path


def test_jobs_reproduce_the_serial_driver(serial, finished):
    expected = records(serial)
    assert len(expected) == 18
    assert records(finished) == expected
    assert dataset(finished).equals(dataset(serial))


def test_stopped_jobs_resume_to_the_same_records(serial, tmp_path):
    first = run_fit(tmp_path, "--max-tasks", "3")
    assert first["stopped"] and not first["complete"]
    run = RunDirectory(tmp_path)
    assert sorted(run.load_blocks("RandomMLP-s0-d0")) == [0, 1, 2]
    assert not run.has_dataset("RandomMLP-s0-d0")
    for _ in range(30):
        summary = run_fit(tmp_path, "--max-tasks", "3")
        if summary["complete"]:
            break
    assert summary["complete"]
    assert not os.path.exists(run.blocks_dir("RandomMLP-s0-d0"))
    for _ in range(10):
        if not run_rpl(tmp_path, "--max-tasks", "5")["stopped"]:
            break
    assert records(tmp_path) == records(serial)
    assert dataset(tmp_path).equals(dataset(serial))


def test_finished_jobs_submit_nothing(finished):
    assert run_fit(finished)["submitted"] == 0
    assert run_rpl(finished)["submitted"] == 0


def test_changed_settings_are_refused(finished):
    with pytest.raises(SettingsMismatch, match="folds"):
        run_fit(finished, "--folds", "2")
    with pytest.raises(SettingsMismatch, match="evaluator"):
        run_rpl(finished, "--n-episodes", "4")


def test_blocks_made_with_other_settings_are_refused(tmp_path):
    run_fit(tmp_path, "--max-tasks", "2")
    os.remove(RunDirectory(tmp_path).settings_path)
    with pytest.raises(SettingsMismatch, match="header"):
        run_fit(tmp_path, "--noise-sd", "0.1")


def test_finished_datasets_made_with_other_settings_are_refused(tmp_path):
    run_fit(tmp_path, "--phases", "data")
    os.remove(RunDirectory(tmp_path).settings_path)
    with pytest.raises(SettingsMismatch, match="substrate"):
        run_fit(tmp_path, "--noise-sd", "0.1")


class _Broken:
    """
    A surrogate whose fit always raises.
    """

    name = "BrokenStatic"
    kind = "static"

    def __init__(self, seed: int = 0) -> None:
        pass

    @classmethod
    def grid(cls):
        return [{}]

    @classmethod
    def with_length(cls, config, length):
        return dict(config)

    def fit(self, dataset, rows, config, validate_rows=None) -> FitResult:
        raise RuntimeError("broken on purpose")

    def response(self, dataset, rows):
        return np.zeros((len(rows), dataset.z_gt.shape[1]))


def test_failing_task_is_recorded_and_others_finish(monkeypatch, tmp_path):
    monkeypatch.setitem(surrogates.REGISTRY, "BrokenStatic", _Broken)
    summary = run_fit(tmp_path, "--surrogates", "RidgeStatic", "BrokenStatic")
    assert not summary["complete"]
    with open(RunDirectory(tmp_path).manifest_path) as f:
        manifest = json.load(f)
    groups = manifest["groups"]
    assert groups["RidgeStatic-RandomMLP-s0-d0"]["status"] == "done"
    assert groups["BrokenStatic-RandomMLP-s0-d0"]["status"] == "fitting"
    assert len(manifest["failures"]) == 3
    assert all("broken on purpose" in f["error"] for f in manifest["failures"])
    run_rpl(tmp_path)
    assert {key[1] for key in records(tmp_path)} == {"RidgeStatic"}


def test_fitting_repeated_stimuli_is_refused(tmp_path):
    run_fit(tmp_path, "--repeats", "2", "--phases", "data")
    with pytest.raises(ValueError, match="view"):
        run_fit(tmp_path, "--repeats", "2", "--phases", "fit")


def test_views_and_subsets_are_fitted_with_the_plain_options(tmp_path):
    from stepping_stones import derive_dataset

    def derive(source: str, target: str, *options: str) -> None:
        derive_dataset.main(
            [
                "--from-run",
                str(tmp_path / source),
                "--to-run",
                str(tmp_path / target),
                *options,
                "--log-level",
                "WARNING",
            ]
        )

    run_fit(tmp_path / "rep", "--repeats", "2", "--phases", "data")
    for view in ("single", "mean"):
        derive("rep", view, "--view", view)
        assert run_fit(tmp_path / view)["submitted"] > 0
    derive("single", "sub", "--train-subset", "60")
    assert run_fit(tmp_path / "sub")["submitted"] > 0
    assert dataset(tmp_path / "sub").train_mask.sum() == 60
