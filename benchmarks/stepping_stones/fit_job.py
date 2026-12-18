"""
Generate the ground-truth datasets and fit the surrogates, in parallel.

Usage::

    mpirun -n N python -m stepping_stones.fit_job --run-dir RUN --data-seeds 0 1

The job runs one distwq environment with two sessions:

- **data**: one task per recording block of every dataset not yet on disk.
  The controller stores each block as it arrives, and writes the dataset
  once all its blocks are in.
- **fit**: one task per (dataset, surrogate, configuration, fold). As soon
  as every fold of a (surrogate, dataset) group is in, the controller
  selects the configuration and training length and queues the refit. The
  refit's responses, in both variants, are what ``rpl_job`` reads.

Everything finished is on disk as soon as it finishes, so a job that is
stopped or killed continues where it left off when submitted again, and a
finished job submitted again does nothing.
"""

import argparse
import functools
import logging
import os
import sys

import distwq
import numpy as np
from distwq.future import DistributedEnvironment

from . import surrogates, tasks
from .dataset import ResponseDataset, dataset_id
from .placement import pin_worker_cores
from .responses import assemble, sort_folds
from .run_directory import RunDirectory, group_name
from .stimulus import StimulusSet
from .substrate import BlockRecording, RandomMLPSubstrate, Substrate
from .task_queue import TaskBudget, TaskQueue, add_queue_options, window_size
from .validation import FoldResult, Selection, config_key, select

logger = logging.getLogger("stepping_stones.fit_job")

PHASES = ("data", "fit")
LENGTH_RULE = "mean"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument(
        "--substrate",
        default="random-mlp",
        choices=("random-mlp", "livn"),
        help="the random-MLP proxy, or a simulated livn culture",
    )
    p.add_argument(
        "--substrate-seeds",
        type=int,
        nargs="+",
        default=[0],
        help="one substrate per seed (proxy weights, or culture noise)",
    )
    proxy = p.add_argument_group("random-MLP proxy")
    proxy.add_argument("--hidden-sizes", type=int, nargs="*", default=[64, 32])
    proxy.add_argument("--n-channels", type=int, default=16)
    proxy.add_argument("--noise-sd", type=float, default=0.0)
    culture = p.add_argument_group("livn culture")
    culture.add_argument("--system", default="E-470")
    culture.add_argument("--electrodes", type=int, nargs="+", default=[77, 121])
    culture.add_argument(
        "--amplitude-range", type=float, nargs=2, default=[5.0, 30.0], help="uA"
    )
    culture.add_argument("--polarity", type=int, default=-1, choices=(-1, 1))
    culture.add_argument("--pulse-width", type=float, default=0.2, help="ms")
    culture.add_argument("--history-ms", type=float, default=500.0)
    culture.add_argument("--response-ms", type=float, default=300.0)
    culture.add_argument(
        "--response-edges",
        type=float,
        nargs="+",
        default=None,
        help="edges of the response windows in ms after the pulse "
        "(default 0 20 50 100 300; '0 300' for one count per electrode)",
    )
    culture.add_argument("--bin-ms", type=float, default=10.0)
    culture.add_argument("--warmup-ms", type=float, default=1000.0)
    culture.add_argument(
        "--livn-threads",
        type=int,
        default=None,
        help="native simulator threads (default: LIVN_NATIVE_THREADS)",
    )
    culture.add_argument(
        "--pin-cores",
        action="store_true",
        help="pin each worker rank to its own block of --livn-threads cores "
        "of its node",
    )
    p.add_argument("--data-seeds", type=int, nargs="+", default=[0])
    p.add_argument("--n-train", type=int, default=600)
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--block-size", type=int, default=50)
    p.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="presentations of each stimulus; with more than 1, run only the "
        "data phase and fit views made with derive_dataset --view",
    )
    p.add_argument(
        "--surrogates",
        nargs="+",
        default=["RidgeStatic", "MLPStatic"],
        choices=sorted(surrogates.REGISTRY),
    )
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--phases", nargs="+", default=list(PHASES), choices=PHASES)
    p.add_argument("--threads", type=int, default=1, help="BLAS threads per rank")
    p.add_argument("--log-level", default="INFO")
    add_queue_options(p)
    return p.parse_args(argv)


def substrates_from_args(args: argparse.Namespace) -> list[Substrate]:
    """
    One substrate per seed, of the kind ``--substrate`` names.
    """
    if args.substrate == "livn":
        from .livn_culture import LivnCulture

        return [
            LivnCulture(
                system=args.system,
                seed=seed,
                electrodes=tuple(args.electrodes),
                amplitude_range=tuple(args.amplitude_range),
                polarity=args.polarity,
                pulse_width=args.pulse_width,
                history_ms=args.history_ms,
                response_ms=args.response_ms,
                response_edges_ms=(
                    None if args.response_edges is None else tuple(args.response_edges)
                ),
                bin_ms=args.bin_ms,
                warmup_ms=args.warmup_ms,
                threads=args.livn_threads,
            )
            for seed in args.substrate_seeds
        ]
    return [
        RandomMLPSubstrate(
            n_inputs=2,
            hidden_sizes=tuple(args.hidden_sizes),
            n_channels=args.n_channels,
            seed=seed,
            noise_sd=args.noise_sd,
        )
        for seed in args.substrate_seeds
    ]


def datasets_from_args(
    args: argparse.Namespace,
) -> list[tuple[str, Substrate, StimulusSet]]:
    """
    Every (dataset id, substrate, stimulus set) of the run, in run order.
    """
    out = []
    for substrate in substrates_from_args(args):
        for seed in args.data_seeds:
            stimuli = StimulusSet(
                seed=seed,
                n=substrate.n_inputs,
                n_train=args.n_train,
                n_test=args.n_test,
                block_size=args.block_size,
                repeats=args.repeats,
            )
            out.append((dataset_id(substrate, seed), substrate, stimuli))
    return out


def settings_from_args(args: argparse.Namespace) -> dict:
    """
    The settings that determine ``fit_job``'s output, stored in ``run.json``.
    """
    return {
        "substrates": [s.describe() for s in substrates_from_args(args)],
        "data_seeds": list(args.data_seeds),
        "stimuli": {
            "n_train": args.n_train,
            "n_test": args.n_test,
            "block_size": args.block_size,
            # Only when used, so settings without repeats read as before.
            **({"repeats": args.repeats} if args.repeats > 1 else {}),
        },
        "surrogates": list(args.surrogates),
        "grids": {name: surrogates.get(name).grid() for name in args.surrogates},
        "folds": args.folds,
        "length_rule": LENGTH_RULE,
        "threads": args.threads,
    }


class DataPhase:
    """
    Controller side of the data session: queue the missing blocks, store
    them as they arrive, and write each dataset once complete.
    """

    def __init__(self, run: RunDirectory, queue: TaskQueue) -> None:
        self.run = run
        self.queue = queue

    def submit(self, datasets: list[tuple[str, Substrate, StimulusSet]]) -> None:
        for did, substrate, stimuli in datasets:
            description = substrate.describe()
            if self.run.has_dataset(did):
                self.run.check_dataset(did, description, stimuli.describe())
                continue
            self.run.start_blocks(
                did, {"substrate": description, "stimuli": stimuli.describe()}
            )
            have = self.run.load_blocks(did)
            missing = [b for b in range(stimuli.n_blocks) if b not in have]
            logger.info(
                "%s: %d of %d blocks to simulate", did, len(missing), stimuli.n_blocks
            )
            if not missing:
                self._finish(did, description, stimuli)
            for b in missing:
                self.queue.push(
                    tasks.simulate_block,
                    (description, np.array(stimuli.X[stimuli.block_rows(b)]), b),
                    functools.partial(self._block_done, did, description, stimuli),
                    label=f"simulate_block {did} {b}",
                )

    def _block_done(
        self,
        did: str,
        description: dict,
        stimuli: StimulusSet,
        recording: BlockRecording,
    ) -> None:
        self.run.save_block(did, recording)
        if len(self.run.load_blocks(did)) == stimuli.n_blocks:
            self._finish(did, description, stimuli)

    def _finish(self, did: str, description: dict, stimuli: StimulusSet) -> None:
        blocks = self.run.load_blocks(did)
        dataset = ResponseDataset.from_blocks(
            description, stimuli, list(blocks.values()), did
        )
        self.run.finish_dataset(dataset)
        logger.info("wrote dataset %s", self.run.dataset_path(did))


class FitPhase:
    """
    Controller side of the fit session: queue the missing folds of every
    group, record each fold as it arrives, select and refit once a group's
    folds are complete, and store the group's responses.
    """

    def __init__(self, run: RunDirectory, queue: TaskQueue, n_folds: int) -> None:
        self.run = run
        self.queue = queue
        self.n_folds = int(n_folds)
        self.manifest = run.read_manifest()
        self.folds: dict[str, list[FoldResult]] = {}

    def submit(
        self,
        datasets: list[tuple[str, Substrate, StimulusSet]],
        names: list[str],
    ) -> None:
        for did, _, stimuli in datasets:
            if not self.run.has_dataset(did):
                logger.warning("%s: dataset not written yet; fitting skipped", did)
                continue
            header = ResponseDataset.load_header(self.run.dataset_path(did))
            if header["stimuli"].get("repeats", 1) > 1:
                # Repeats of one stimulus in different blocks would put the
                # same stimulus in both the fit and validation folds.
                raise ValueError(
                    f"{did} presents each stimulus several times; fit a view of "
                    "it instead (python -m stepping_stones.derive_dataset --view)"
                )
            for name in names:
                group = group_name(name, did)
                entry = self.manifest["groups"].setdefault(
                    group, {"surrogate": name, "dataset": did, "status": "fitting"}
                )
                if entry["status"] in ("done", "failed"):
                    continue
                cls = surrogates.get(name)
                grid = cls.grid()
                self.folds[group] = self.run.load_folds(group)
                recorded = {(config_key(r.config), r.fold) for r in self.folds[group]}
                todo = [
                    (config, k)
                    for config in grid
                    for k in range(self.n_folds)
                    if (config_key(config), k) not in recorded
                ]
                logger.info("%s: %d fold fits to run", group, len(todo))
                args = (self.run.dataset_path(did), name, stimuli.seed)
                if not todo:
                    self._select_and_refit(group, cls, grid, args)
                for config, k in todo:
                    self.queue.push(
                        tasks.fit_fold,
                        (*args, config, k, self.n_folds),
                        functools.partial(self._fold_done, group, cls, grid, args),
                        functools.partial(self._failed, group, f"fold {k}"),
                        label=f"fit_fold {group} {config_key(config)} {k}",
                    )
        self.run.write_manifest(self.manifest)

    def _fold_done(
        self, group: str, cls: type, grid: list[dict], args: tuple, result: FoldResult
    ) -> None:
        self.folds[group].append(result)
        results = sort_folds(self.folds[group], grid)
        self.run.save_folds(group, results)
        self.manifest["groups"][group]["folds_recorded"] = len(results)
        self.run.write_manifest(self.manifest)
        if len(results) == len(grid) * self.n_folds:
            self._select_and_refit(group, cls, grid, args)

    def _select_and_refit(
        self, group: str, cls: type, grid: list[dict], args: tuple
    ) -> None:
        results = sort_folds(self.folds[group], grid)
        entry = self.manifest["groups"][group]
        try:
            selection = select(results, length_rule=LENGTH_RULE)
        except ValueError as exc:
            entry.update(status="failed", error=str(exc))
            self.run.write_manifest(self.manifest)
            logger.error("%s: %s", group, exc)
            return
        entry["selection"] = {"config": selection.config, "length": selection.length}
        self.run.write_manifest(self.manifest)
        self.queue.push(
            tasks.refit,
            (*args, selection.config, selection.length, self.run.model_path(group)),
            functools.partial(self._refit_done, group, cls, selection, results),
            functools.partial(self._failed, group, "refit"),
            label=f"refit {group}",
            front=True,
        )

    def _refit_done(
        self,
        group: str,
        cls: type,
        selection: Selection,
        results: list[FoldResult],
        result: dict,
    ) -> None:
        fit = assemble(
            cls.name, selection, results, result["z_insample"], result["train_loss"]
        )
        self.run.save_group_result(group, fit)
        self.manifest["groups"][group]["status"] = "done"
        self.run.write_manifest(self.manifest)
        logger.info(
            "%s: done (config %s, length %d)",
            group,
            config_key(selection.config),
            selection.length,
        )

    def _failed(self, group: str, what: str, exc: BaseException) -> None:
        logger.error("%s: %s failed: %r", group, what, exc)
        self.manifest["failures"].append(
            {"group": group, "task": what, "error": repr(exc)}
        )
        self.run.write_manifest(self.manifest)

    def complete(self, groups: list[str]) -> bool:
        return all(
            self.manifest["groups"].get(g, {}).get("status") in ("done", "failed")
            for g in groups
        )


def run(args: argparse.Namespace) -> dict:
    """
    Run ``fit_job`` and return, on the controller, a summary with the number of
    tasks submitted and whether the job stopped early or is complete. Other
    ranks return an empty dictionary.
    """
    tasks.pin_threads(args.threads)
    if getattr(args, "livn_threads", None) is not None:
        # Workers rebuild cultures from their descriptions, which leave the
        # thread count to livn; set it for every rank before livn loads.
        os.environ["LIVN_NATIVE_THREADS"] = str(args.livn_threads)
    if getattr(args, "pin_cores", False):
        if args.livn_threads is None:
            raise ValueError("--pin-cores needs --livn-threads")
        pin_worker_cores(args.livn_threads, controller=distwq.controller_rank)
    run_dir = RunDirectory(args.run_dir)
    settings = settings_from_args(args)
    # Every rank checks, so a mismatch stops all ranks before distwq starts.
    run_dir.check_settings("fit", settings)
    datasets = datasets_from_args(args)
    groups = [group_name(n, d) for d, _, _ in datasets for n in args.surrogates]
    budget = TaskBudget(args.max_tasks)
    summary: dict = {}
    with DistributedEnvironment(
        worker_init=tasks.worker_init, init_args=(args.threads,)
    ) as env:
        if env.role == "controller":
            run_dir.write_settings("fit", settings)
        window = window_size(args.window, env.worker_count)
        stopped = False
        if "data" in args.phases:
            for ctl in env.controller_session():
                queue = TaskQueue(ctl, window, budget)
                DataPhase(run_dir, queue).submit(datasets)
                queue.run()
                stopped |= queue.stopped
        if "fit" in args.phases:
            for ctl in env.controller_session():
                queue = TaskQueue(ctl, window, budget)
                phase = FitPhase(run_dir, queue, args.folds)
                phase.submit(datasets, args.surrogates)
                queue.run()
                stopped |= queue.stopped
                summary = {
                    "submitted": budget.submitted,
                    "stopped": stopped,
                    "complete": phase.complete(groups),
                }
        if env.role == "controller" and not summary:
            summary = {"submitted": budget.submitted, "stopped": stopped}
    if summary:
        logger.info(
            "submitted %d tasks%s",
            summary["submitted"],
            "; stopped early" if summary["stopped"] else "",
        )
    return summary


def configure_logging(level: str) -> None:
    """
    Log to stderr at ``level``; distwq's own messages only from warnings up.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("distwq").setLevel(max(logging.WARNING, logging.root.level))


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
