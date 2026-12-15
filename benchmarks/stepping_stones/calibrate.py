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
    p.add_argument("--system", default="E-470")
    p.add_argument("--stimuli", type=int, default=2, help="timed stimuli per process")
    p.add_argument("--history-ms", type=float, default=100.0)
    p.add_argument("--response-ms", type=float, default=100.0)
    p.add_argument("--warmup-ms", type=float, default=100.0)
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
    stimuli = np.zeros((args.stimuli, culture.n_inputs))
    start = time.perf_counter()
    culture.simulate(stimuli, 0)
    wall = time.perf_counter() - start
    simulated = args.stimuli * (args.history_ms + args.response_ms) / 1000.0
    print(json.dumps({"wall_per_simulated_s": wall / simulated}), flush=True)


def run_layout(
    args: argparse.Namespace, processes: int, threads: int, cores: list[int]
) -> dict:
    """
    Run ``processes`` timed simulations at once, each pinned to its own
    ``threads`` cores, and summarize their speed.
    """
    if processes * threads > len(cores):
        raise ValueError(
            f"layout {processes}x{threads} needs {processes * threads} cores; "
            f"{len(cores)} are available"
        )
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
    ]
    children = []
    for k in range(processes):
        own = set(cores[k * threads : (k + 1) * threads])
        env = {**os.environ, "LIVN_NATIVE_THREADS": str(threads)}
        children.append(
            subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                env=env,
                text=True,
                preexec_fn=lambda own=own: os.sched_setaffinity(0, own),
            )
        )
    rates = []
    for c in children:
        out, _ = c.communicate()
        if c.returncode:
            raise RuntimeError(f"a calibration process failed ({c.returncode})")
        rates.append(json.loads(out.strip().splitlines()[-1])["wall_per_simulated_s"])
    per_process = float(np.mean(rates))
    return {
        "layout": f"{processes}x{threads}",
        "processes": processes,
        "threads": threads,
        "wall_per_simulated_s": per_process,
        "throughput": processes / per_process,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.child:
        child(args)
        return 0
    configure_logging(args.log_level)
    cores = sorted(os.sched_getaffinity(0))
    results = []
    for text in args.layouts:
        processes, threads = parse_layout(text)
        result = run_layout(args, processes, threads, cores)
        results.append(result)
        logger.info(
            "%-7s %7.1f s per simulated s per process; throughput %.4f "
            "simulated s per s",
            result["layout"],
            result["wall_per_simulated_s"],
            result["throughput"],
        )
    best = max(results, key=lambda r: r["throughput"])
    logger.info("most throughput: %s", best["layout"])
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"system": args.system, "results": results}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
