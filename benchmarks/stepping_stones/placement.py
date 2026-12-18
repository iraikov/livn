"""
Placement of simulation processes on the cores of a node.

A livn simulation runs fastest on a block of cores that lies within one
NUMA node; its threads slow down sharply when they are spread over the
sockets of a node. These helpers split the cores of a node into blocks
and pin a process to one of them.
"""

import glob
import logging
import os

logger = logging.getLogger("stepping_stones.placement")


def _parse_cpu_list(text: str) -> list[int]:
    """
    A sysfs CPU list such as ``"0-3,8"`` as ``[0, 1, 2, 3, 8]``.
    """
    cpus = []
    for part in text.strip().split(","):
        if part:
            lo, _, hi = part.partition("-")
            cpus.extend(range(int(lo), int(hi or lo) + 1))
    return cpus


def thread_index(cpu: int) -> int:
    """
    Position of ``cpu`` among the hardware threads of its physical core: 0
    for the first thread, 1 for the second, and 0 where sysfs does not say.
    """
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        with open(path) as f:
            siblings = sorted(_parse_cpu_list(f.read()))
    except OSError:
        return 0
    return siblings.index(cpu) if cpu in siblings else 0


def available_cores() -> list[int]:
    """
    The cores this process may run on: the first hardware thread of every
    physical core in increasing order, then the second threads, and so on.

    Blocks of consecutive entries then hold distinct physical cores as long
    as there are enough of them.
    """
    return sorted(os.sched_getaffinity(0), key=lambda c: (thread_index(c), c))


def core_blocks(cores: list[int], count: int, size: int) -> list[list[int]]:
    """
    ``count`` blocks of ``size`` consecutive cores from ``cores``.

    Raises ``ValueError`` if ``cores`` has fewer than ``count * size`` cores.
    """
    if count * size > len(cores):
        raise ValueError(
            f"{count} blocks of {size} cores need {count * size} cores; "
            f"{len(cores)} are available"
        )
    return [cores[k * size : (k + 1) * size] for k in range(count)]


def numa_nodes(cores: list[int]) -> set[int]:
    """
    The NUMA nodes that ``cores`` belong to, read from sysfs; empty where
    sysfs does not say.
    """
    nodes = set()
    for c in cores:
        for path in glob.glob(f"/sys/devices/system/cpu/cpu{c}/node[0-9]*"):
            nodes.add(int(os.path.basename(path)[4:]))
    return nodes


def describe_cores(cores: list[int]) -> str:
    """
    ``cores`` as a compact list of ranges, for example ``"0-8,72-80"``.
    """
    parts = []
    start = prev = None
    for c in sorted(cores):
        if prev is not None and c == prev + 1:
            prev = c
            continue
        if start is not None:
            parts.append(f"{start}-{prev}" if prev > start else f"{start}")
        start = prev = c
    if start is not None:
        parts.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(parts)


def pin_worker_cores(threads: int, comm=None, controller: int = 0) -> list[int] | None:
    """
    Pin each worker rank of an MPI job to its own block of ``threads``
    cores of its node, and leave the controller rank unpinned.

    Collective: every rank of ``comm`` must call it. The workers of a node
    take consecutive blocks in the order of their ranks. A worker whose
    block does not fit in the cores it may use, for example because the
    launcher already bound it to fewer cores, stays unpinned with a
    warning. Pinning must happen before the simulator starts its threads,
    which inherit the process's cores.

    Args:
        threads: Cores per worker, normally its simulator thread count.
        comm: The job's communicator; ``MPI.COMM_WORLD`` by default.
        controller: Rank of the controller, which does not simulate.

    Returns:
        The cores this rank is pinned to, or ``None`` if it stays unpinned.
    """
    from mpi4py import MPI

    comm = MPI.COMM_WORLD if comm is None else comm
    rank = comm.Get_rank()
    node = comm.Split_type(MPI.COMM_TYPE_SHARED, key=rank)
    try:
        ranks = node.allgather(rank)
    finally:
        node.Free()
    if rank == controller:
        return None
    index = sorted(r for r in ranks if r != controller).index(rank)
    cores = available_cores()
    try:
        block = core_blocks(cores, index + 1, int(threads))[index]
    except ValueError:
        logger.warning(
            "rank %d stays unpinned: worker %d of its node needs cores "
            "%d to %d of the %d it may use",
            rank,
            index,
            index * threads,
            (index + 1) * threads - 1,
            len(cores),
        )
        return None
    os.sched_setaffinity(0, block)
    spanned = numa_nodes(block)
    if len(spanned) > 1:
        logger.warning(
            "rank %d pinned to cores %s, which span NUMA nodes %s",
            rank,
            describe_cores(block),
            sorted(spanned),
        )
    else:
        logger.info("rank %d pinned to cores %s", rank, describe_cores(block))
    return block
