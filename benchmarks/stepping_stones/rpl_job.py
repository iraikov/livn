"""
Run the readouts and the RPL loop on every fitted surrogate, in parallel.

Usage::

    mpirun -n N python -m stepping_stones.rpl_job --run-dir RUN --levels 2 3 4 5 CS

It reads what ``fit_job`` wrote in the same run directory. Each task evaluates one
(dataset, surrogate, response variant, target); the controller appends each
record to ``rpl/records.jsonl`` as it arrives and skips every task already
there, so a stopped or killed job continues where it left off. At the end
the controller writes the summary table and the figures.
"""

import argparse
import functools
import logging
import sys

from distwq.future import DistributedEnvironment

from . import example_plots, plots, tasks
from .dataset import dataset_id
from .fit_job import configure_logging
from .responses import VARIANTS
from .rpl import RPLRecord
from .run_directory import RunDirectory, group_name
from .substrate import substrate_from_description
from .targets import LEVELS, TargetSpec, level_specs
from .task_queue import TaskBudget, TaskQueue, add_queue_options, window_size

logger = logging.getLogger("stepping_stones.rpl_job")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    p.add_argument("--cs-degree", type=int, default=8)
    p.add_argument(
        "--variants", nargs="+", default=["cross-fitted"], choices=list(VARIANTS)
    )
    p.add_argument(
        "--surrogates",
        nargs="+",
        default=None,
        help="surrogates to evaluate (default: every one fit_job fitted)",
    )
    p.add_argument("--n-episodes", type=int, default=30)
    p.add_argument("--iterations-per-episode", type=int, default=50)
    p.add_argument("--threshold-fraction", type=float, default=0.85)
    p.add_argument("--feasibility-cutoff", type=float, default=0.1)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--threads", type=int, default=1, help="BLAS threads per rank")
    p.add_argument("--log-level", default="INFO")
    add_queue_options(p)
    return p.parse_args(argv)


def evaluator_settings(args: argparse.Namespace, fit: dict) -> dict:
    """
    Keyword arguments of the RPL evaluator. The readout uses the same
    number of block folds as the surrogate fits.
    """
    return {
        "n_episodes": args.n_episodes,
        "iterations_per_episode": args.iterations_per_episode,
        "threshold_fraction": args.threshold_fraction,
        "feasibility_cutoff": args.feasibility_cutoff,
        "n_folds": fit["folds"],
    }


def settings_from_args(args: argparse.Namespace, fit: dict) -> dict:
    """
    The settings that determine ``rpl_job``'s records, stored in ``run.json``.
    """
    return {
        "levels": list(args.levels),
        "cs_degree": args.cs_degree,
        "variants": list(args.variants),
        "evaluator": evaluator_settings(args, fit),
        "threads": args.threads,
    }


def dataset_ids(fit: dict) -> list[str]:
    """
    Ids of every dataset ``fit_job`` was set up to make, in run order.
    """
    return [
        dataset_id(substrate_from_description(description), seed)
        for description in fit["substrates"]
        for seed in fit["data_seeds"]
    ]


def tasks_to_run(
    run: RunDirectory,
    args: argparse.Namespace,
    fit: dict,
    done: set,
) -> list[tuple[str, str, str, str, TargetSpec, int]]:
    """
    Every (dataset, group, surrogate, variant, spec, seed) whose record is
    not yet logged, in run order. Groups that ``fit_job`` has not finished are
    left out with a warning.
    """
    finished = run.done_groups()
    names = args.surrogates or fit["surrogates"]
    out = []
    for description in fit["substrates"]:
        substrate = substrate_from_description(description)
        for seed in fit["data_seeds"]:
            did = dataset_id(substrate, seed)
            specs = [
                s
                for level in args.levels
                for s in level_specs(level, seed, substrate.n_inputs, args.cs_degree)
            ]
            for name in names:
                group = group_name(name, did)
                if group not in finished:
                    logger.warning("%s: not fitted by fit_job; skipped", group)
                    continue
                for variant in args.variants:
                    out.extend(
                        (did, group, name, variant, spec, seed)
                        for spec in specs
                        if (did, name, variant, spec.family, spec.name) not in done
                    )
    return out


def run(args: argparse.Namespace) -> dict:
    """
    Run ``rpl_job`` and return, on the controller, the number of tasks submitted
    and whether the job stopped early. Other ranks return an empty
    dictionary.
    """
    tasks.pin_threads(args.threads)
    run_dir = RunDirectory(args.run_dir)
    fit = run_dir.read_settings().get("fit")
    if fit is None:
        raise RuntimeError(f"{run_dir.root} has no fit_job settings; run fit_job first")
    settings = settings_from_args(args, fit)
    run_dir.check_settings("rpl", settings)
    budget = TaskBudget(args.max_tasks)
    summary: dict = {}
    with DistributedEnvironment(
        worker_init=tasks.worker_init, init_args=(args.threads,)
    ) as env:
        if env.role == "controller":
            run_dir.write_settings("rpl", settings)
        window = window_size(args.window, env.worker_count)
        for ctl in env.controller_session():
            log = run_dir.record_log()
            todo = tasks_to_run(run_dir, args, fit, log.keys())
            logger.info("%d RPL tasks to run", len(todo))
            queue = TaskQueue(ctl, window, budget)
            for did, group, name, variant, spec, seed in todo:
                queue.push(
                    tasks.rpl_eval,
                    (
                        run_dir.root,
                        did,
                        group,
                        name,
                        variant,
                        spec,
                        settings["evaluator"],
                        seed,
                    ),
                    lambda record, log=log: log.append(RPLRecord.from_dict(record)),
                    functools.partial(_failed, run_dir, did, name, variant, spec),
                    label=f"rpl_eval {group} {variant} {spec.name}",
                )
            queue.run()
            summary = {"submitted": budget.submitted, "stopped": queue.stopped}
            if not args.no_plots:
                records = log.read()
                plots.write_table(records, run_dir.table_path)
                plots.plot_records(
                    records, run_dir.figures_dir, args.feasibility_cutoff
                )
                example_plots.plot_run_examples(
                    run_dir,
                    dataset_ids(fit),
                    args.surrogates or fit["surrogates"],
                    run_dir.figures_dir,
                )
    if summary:
        logger.info(
            "submitted %d tasks%s",
            summary["submitted"],
            "; stopped early" if summary["stopped"] else "",
        )
    return summary


def _failed(
    run_dir: RunDirectory,
    did: str,
    name: str,
    variant: str,
    spec: TargetSpec,
    exc: BaseException,
) -> None:
    logger.error("rpl_eval %s %s %s failed: %r", name, did, spec.name, exc)
    run_dir.log_failure(
        {
            "dataset": did,
            "surrogate": name,
            "variant": variant,
            "family": spec.family,
            "target": spec.name,
            "error": repr(exc),
        }
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
