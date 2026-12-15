"""
A job killed in the middle, with every one of its MPI processes, continues
to the serial driver's records when submitted again.

The test starts each job with ``mpirun.openmpi`` at 3 ranks, waits until the
job has written part of its output, kills the whole process group with
SIGKILL, and then submits the job again until it finishes. It runs only when
``SS_MPI_LAUNCH=1`` is set, in a single process, not under a launcher::

    SS_MPI_LAUNCH=1 PYTHONPATH=benchmarks /home/igr/venv/bin/python -m pytest \\
        benchmarks/stepping_stones/tests/test_kill_resume.py -v
"""

import json
import os
import signal
import subprocess
import sys
import time

import distwq
import pytest

from stepping_stones.run_directory import RunDirectory

from .job_helpers import records, run_driver

MPIRUN = "/usr/bin/mpirun.openmpi"
RANKS = 3
TIMEOUT = 600

pytestmark = pytest.mark.skipif(
    os.environ.get("SS_MPI_LAUNCH") != "1"
    or distwq.size > 1
    or not os.path.exists(MPIRUN),
    reason="set SS_MPI_LAUNCH=1 and run without a launcher",
)

SIZES = ["--n-train", "600", "--n-test", "300", "--block-size", "50"]
FIT = [*SIZES, "--surrogates", "MLPStatic", "RidgeStatic"]
RPL = [
    "--levels",
    "2",
    "4",
    "5",
    "CS",
    "--cs-degree",
    "8",
    "--no-plots",
]


def _launch(module: str, run_dir: str, args: list[str]) -> subprocess.Popen:
    """
    Start ``module`` under mpirun in a new process group.
    """
    command = [
        MPIRUN,
        "-x",
        "PYTHONPATH",
        "-n",
        str(RANKS),
        sys.executable,
        "-m",
        module,
        "--run-dir",
        run_dir,
        *args,
        "--log-level",
        "WARNING",
    ]
    return subprocess.Popen(
        command,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _kill_when(process: subprocess.Popen, ready) -> bool:
    """
    Kill the process group of ``process`` once ``ready()`` is true. Returns
    False when the job ended first.
    """
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        if ready():
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return True
        time.sleep(0.05)
    os.killpg(process.pid, signal.SIGKILL)
    raise TimeoutError("the job neither progressed nor ended")


def _finish(module: str, run_dir: str, args: list[str]) -> None:
    process = _launch(module, run_dir, args)
    assert process.wait(timeout=TIMEOUT) == 0, f"{module} failed after the kill"


def _fit_partly_done(run: RunDirectory):
    def ready() -> bool:
        try:
            with open(run.manifest_path) as f:
                groups = json.load(f)["groups"]
        except (OSError, ValueError, KeyError):
            return False
        recorded = any(g.get("folds_recorded", 0) > 0 for g in groups.values())
        return recorded and any(g["status"] != "done" for g in groups.values())

    return ready


def _rpl_partly_done(run: RunDirectory, n: int):
    def ready() -> bool:
        return len(run.record_log().read()) >= n

    return ready


def test_killed_jobs_resume_to_the_serial_records(tmp_path):
    run_dir = str(tmp_path / "run")
    run = RunDirectory(run_dir)

    process = _launch("stepping_stones.fit_job", run_dir, FIT)
    assert _kill_when(process, _fit_partly_done(run)), "fit_job ended before the kill"
    groups = run.read_manifest()["groups"]
    assert not all(g["status"] == "done" for g in groups.values())
    _finish("stepping_stones.fit_job", run_dir, FIT)
    assert all(g["status"] == "done" for g in run.read_manifest()["groups"].values())

    process = _launch("stepping_stones.rpl_job", run_dir, RPL)
    assert _kill_when(process, _rpl_partly_done(run, 10)), "rpl_job ended first"
    killed_at = len(run.record_log().read())
    _finish("stepping_stones.rpl_job", run_dir, RPL)

    serial = tmp_path / "serial"
    run_driver(serial, sizes=SIZES, rpl=RPL)
    expected = records(serial)
    assert killed_at < len(expected) == 116
    assert records(run_dir) == expected
