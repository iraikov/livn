"""
Tests of the placement of simulation processes on cores.
"""

import os

import pytest

from stepping_stones.placement import (
    _parse_cpu_list,
    available_cores,
    core_blocks,
    describe_cores,
    numa_nodes,
    pin_worker_cores,
    thread_index,
)


def test_core_blocks_are_consecutive_and_disjoint():
    cores = [0, 1, 2, 3, 8, 9, 10, 11]
    assert core_blocks(cores, 2, 4) == [[0, 1, 2, 3], [8, 9, 10, 11]]
    assert core_blocks(cores, 3, 2) == [[0, 1], [2, 3], [8, 9]]
    with pytest.raises(ValueError, match="need 9 cores"):
        core_blocks(cores, 3, 3)


def test_describe_cores_gives_ranges():
    assert describe_cores([0, 1, 2, 3, 72, 73, 75]) == "0-3,72-73,75"
    assert describe_cores([5]) == "5"
    assert describe_cores([]) == ""


def test_numa_nodes_of_available_cores():
    nodes = numa_nodes(available_cores())
    assert all(isinstance(n, int) and n >= 0 for n in nodes)


def test_controller_stays_unpinned():
    from mpi4py import MPI

    if MPI.COMM_WORLD.Get_size() > 1:
        pytest.skip("checks a single rank")
    before = os.sched_getaffinity(0)
    assert pin_worker_cores(1) is None
    assert os.sched_getaffinity(0) == before


def test_parse_cpu_list():
    assert _parse_cpu_list("0-3,8\n") == [0, 1, 2, 3, 8]
    assert _parse_cpu_list("5") == [5]


def test_available_cores_take_first_threads_first():
    cores = available_cores()
    assert sorted(cores) == sorted(os.sched_getaffinity(0))
    order = [thread_index(c) for c in cores]
    assert order == sorted(order)
