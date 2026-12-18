"""
Measure how fast a livn culture simulates under different layouts of
processes and threads on one node.

Usage::

    python -m stepping_stones.calibrate --layouts 1x72 2x36 4x18 --out calib.json

A layout ``PxT`` runs ``P`` simulations at the same time, each a separate
process with ``T`` simulator threads pinned to its own ``T`` cores. Separate
simulations can slow each other down through shared caches and memory
bandwidth, so the layout with the most throughput (simulated seconds per
second of wall time, summed over the processes) is not obvious in advance.
Layouts given with ``--unpinned`` run the same way without pinning, to show
what pinning gains.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time

import numpy as np

from .fit_job import configure_logging
from .placement import available_cores, core_blocks, describe_cores, numa_nodes

logger = logging.getLogger("stepping_stones.calibrate")


def parse_layout(text: str) -> tuple[int, int]:
    """
    ``"PxT"`` as ``(P, T)``.
    """
    p, t = (int(v) for v in text.lower().split("x"))
    if p < 1 or t < 1:
        raise ValueError(f"layout {text!r} needs positive numbers")
    return p, t


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--layouts", nargs="+", default=["1x8"])
    p.add_argument(
        "--unpinned",
        nargs="*",
        default=[],
        help="layouts to run without pinning, after the pinned ones",
    )
    p.add_argument("--system", default="E-470")
    p.add_argument("--stimuli", type=int, default=4, help="timed stimuli per process")
    p.add_argument("--history-ms", type=float, default=500.0)
    p.add_argument("--response-ms", type=float, default=300.0)
    p.add_argument("--warmup-ms", type=float, default=500.0)
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed of the stimuli, drawn uniformly from [-1, 1]; every "
        "process simulates the same ones",
    )
    p.add_argument("--out", default=None, help="JSON file for the results")
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--threads", type=int, default=1, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def child(args: argparse.Namespace) -> None:
    """
    One timed simulation; prints wall seconds per simulated second as JSON.
    The warm-up is not timed.
    """
    from .livn_culture import LivnCulture

    culture = LivnCulture(
        system=args.system,
        history_ms=args.history_ms,
        response_ms=args.response_ms,
        warmup_ms=args.warmup_ms,
        threads=args.threads,
    )
    _ = culture._warm_state
    rng = np.random.default_rng(args.seed)
    stimuli = rng.uniform(-1.0, 1.0, (args.stimuli, culture.n_inputs))
    start = time.perf_counter()
    culture.simulate(stimuli, 0)
    wall = time.perf_counter() - start
    simulated = args.stimuli * (args.history_ms + args.response_ms) / 1000.0
    print(json.dumps({"wall_per_simulated_s": wall / simulated}), flush=True)


def run_layout(
    args: argparse.Namespace,
    processes: int,
    threads: int,
    cores: list[int],
    pinned: bool = True,
) -> dict:
    """
    Run ``processes`` timed simulations at once, each with ``threads``
    simulator threads, and summarize their speed.

    Args:
        args: Options of the timed simulations.
        processes: Simulations run at the same time.
        threads: Simulator threads of each.
        cores: Cores of the node, in increasing order.
        pinned: Pin each simulation to its own block of ``threads`` cores;
            otherwise every simulation may use all of ``cores``.

    Returns:
        The layout, per-process wall seconds per simulated second, the
        throughput, and how many blocks span more than one NUMA node.
    """
    blocks = core_blocks(cores, processes, threads)
    command = [
        sys.executable,
        "-m",
        "stepping_stones.calibrate",
        "--child",
        "--threads",
        str(threads),
        "--system",
        args.system,
        "--stimuli",
        str(args.stimuli),
        "--history-ms",
        str(args.history_ms),
        "--response-ms",
        str(args.response_ms),
        "--warmup-ms",
        str(args.warmup_ms),
        "--seed",
        str(args.seed),
    ]
    env = {**os.environ, "LIVN_NATIVE_THREADS": str(threads)}
    children = []
    for own in blocks:
        affinity = set(own) if pinned else set(cores)
        children.append(
            subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                env=env,
                text=True,
                preexec_fn=lambda affinity=affinity: os.sched_setaffinity(0, affinity),
            )
        )
    rates = []
    for c in children:
        out, _ = c.communicate()
        if c.returncode:
            raise RuntimeError(f"a calibration process failed ({c.returncode})")
        rates.append(json.loads(out.strip().splitlines()[-1])["wall_per_simulated_s"])
    per_process = float(np.mean(rates))
    spanning = sum(len(numa_nodes(b)) > 1 for b in blocks) if pinned else None
    return {
        "layout": f"{processes}x{threads}" + ("" if pinned else "-unpinned"),
        "processes": processes,
        "threads": threads,
        "pinned": pinned,
        "wall_per_simulated_s": per_process,
        "wall_per_simulated_s_range": [float(min(rates)), float(max(rates))],
        "throughput": processes / per_process,
        "blocks_spanning_numa_nodes": spanning,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.child:
        child(args)
        return 0
    configure_logging(args.log_level)
    cores = available_cores()
    nodes = {n: [c for c in cores if numa_nodes([c]) == {n}] for n in numa_nodes(cores)}
    for n, members in sorted(nodes.items()):
        logger.info("NUMA node %d: cores %s", n, describe_cores(members))
    plan = [(t, True) for t in args.layouts] + [(t, False) for t in args.unpinned]
    results = []
    for text, pinned in plan:
        processes, threads = parse_layout(text)
        result = run_layout(args, processes, threads, cores, pinned)
        results.append(result)
        lo, hi = result["wall_per_simulated_s_range"]
        logger.info(
            "%-15s %7.1f s per simulated s per process (%.1f to %.1f); "
            "throughput %.4f simulated s per s%s",
            result["layout"],
            result["wall_per_simulated_s"],
            lo,
            hi,
            result["throughput"],
            f"; {result['blocks_spanning_numa_nodes']} blocks span NUMA nodes"
            if result["blocks_spanning_numa_nodes"]
            else "",
        )
    best = max(results, key=lambda r: r["throughput"])
    logger.info("most throughput: %s", best["layout"])
    if args.out:
        settings = {
            k: getattr(args, k)
            for k in ("stimuli", "history_ms", "response_ms", "warmup_ms", "seed")
        }
        with open(args.out, "w") as f:
            json.dump(
                {"system": args.system, "settings": settings, "results": results},
                f,
                indent=1,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
