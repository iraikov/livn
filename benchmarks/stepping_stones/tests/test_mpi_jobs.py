"""
``fit_job`` and ``rpl_job`` across MPI ranks give the serial driver's records exactly,
also when stopped and resubmitted.

Every rank runs these tests together. Run under the Open MPI launcher, for
example at 3 and 5 ranks::

    PYTHONPATH=benchmarks /usr/bin/mpirun.openmpi -x PYTHONPATH -n 3 \\
        /home/igr/venv/bin/python -m pytest \\
        benchmarks/stepping_stones/tests/test_mpi_jobs.py -v
"""

import shutil
import tempfile

import distwq
import pytest

from .job_helpers import dataset, records, run_driver, run_fit, run_rpl

pytestmark = pytest.mark.skipif(
    distwq.size < 2, reason="needs an MPI launcher with at least 2 ranks"
)

CONTROLLER = 0


@pytest.fixture
def run_dir():
    """
    A directory shared by all ranks, made on the controller rank.
    """
    comm = distwq.world_comm
    path = tempfile.mkdtemp(prefix="ss-mpi-") if comm.rank == CONTROLLER else None
    path = comm.bcast(path, root=CONTROLLER)
    yield path
    comm.Barrier()
    if comm.rank == CONTROLLER:
        shutil.rmtree(path, ignore_errors=True)


def _check_against_serial(path: str) -> None:
    serial = tempfile.mkdtemp(prefix="ss-serial-")
    try:
        run_driver(serial)
        assert records(path) == records(serial)
        assert dataset(path).equals(dataset(serial))
    finally:
        shutil.rmtree(serial, ignore_errors=True)


def test_parallel_jobs_reproduce_the_serial_driver(run_dir):
    run_fit(run_dir)
    run_rpl(run_dir)
    if distwq.world_comm.rank == CONTROLLER:
        assert len(records(run_dir)) == 18
        _check_against_serial(run_dir)


def test_parallel_jobs_resume_after_stops(run_dir):
    comm = distwq.world_comm
    # The controller decides whether to go on; every rank must make the same
    # number of submissions, so its summary is broadcast.
    for _ in range(30):
        summary = comm.bcast(run_fit(run_dir, "--max-tasks", "4"), root=CONTROLLER)
        if summary["complete"]:
            break
    assert summary["complete"]
    for _ in range(10):
        summary = comm.bcast(run_rpl(run_dir, "--max-tasks", "5"), root=CONTROLLER)
        if not summary["stopped"]:
            break
    assert not summary["stopped"]
    if comm.rank == CONTROLLER:
        _check_against_serial(run_dir)


def test_workers_pinned_to_disjoint_blocks():
    import os

    from stepping_stones.placement import pin_worker_cores

    comm = distwq.world_comm
    before = os.sched_getaffinity(0)
    try:
        block = pin_worker_cores(1, comm=comm, controller=CONTROLLER)
        if block is not None:
            assert os.sched_getaffinity(0) == set(block)
        blocks = comm.allgather(block)
    finally:
        os.sched_setaffinity(0, before)
    assert blocks[CONTROLLER] is None
    workers = [b for r, b in enumerate(blocks) if r != CONTROLLER]
    assert all(b is not None and len(b) == 1 for b in workers)
    assert len({b[0] for b in workers}) == len(workers)
