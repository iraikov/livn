"""Serial driver: one dataset, the static surrogates, and every RPL task, in one process.

Usage::

    PYTHONPATH=benchmarks python -m stepping_stones.driver --run-dir RUN --levels 2 4 5 CS

The dataset is written under ``RUN/data/`` and reused when present; records
are appended to ``RUN/rpl/records.jsonl``, and tasks already logged there are
skipped, so an interrupted run continues where it stopped.
"""

import argparse
import logging
import os
import time

from . import example_plots, plots, surrogates
from .dataset import ResponseDataset, dataset_id
from .records import RecordLog
from .responses import VARIANTS, cross_fit
from .rpl import RPLEvaluator
from .stimulus import StimulusSet
from .substrate import RandomMLPSubstrate
from .targets import LEVELS, level_specs

logger = logging.getLogger("stepping_stones.driver")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=0, help="dataset seed")
    p.add_argument("--substrate-seed", type=int, default=0)
    p.add_argument("--hidden-sizes", type=int, nargs="*", default=[64, 32])
    p.add_argument("--n-channels", type=int, default=16)
    p.add_argument("--noise-sd", type=float, default=0.0)
    p.add_argument("--n-train", type=int, default=600)
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--block-size", type=int, default=50)
    p.add_argument("--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    p.add_argument("--cs-degree", type=int, default=8)
    p.add_argument(
        "--surrogates",
        nargs="+",
        default=["RidgeStatic", "MLPStatic"],
        choices=sorted(surrogates.REGISTRY),
    )
    p.add_argument("--responses", default="cross-fitted", choices=VARIANTS)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--n-episodes", type=int, default=30)
    p.add_argument("--iterations-per-episode", type=int, default=50)
    p.add_argument("--threshold-fraction", type=float, default=0.85)
    p.add_argument("--feasibility-cutoff", type=float, default=0.1)
    p.add_argument(
        "--no-plots",
        action="store_true",
        help="skip RUN/rpl/records.csv and the figures in RUN/figures",
    )
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def load_or_build_dataset(args: argparse.Namespace) -> ResponseDataset:
    """Read the run's dataset, or simulate and save it when absent."""
    substrate = RandomMLPSubstrate(
        n_inputs=2,
        hidden_sizes=tuple(args.hidden_sizes),
        n_channels=args.n_channels,
        seed=args.substrate_seed,
        noise_sd=args.noise_sd,
    )
    stimuli = StimulusSet(
        seed=args.seed,
        n=2,
        n_train=args.n_train,
        n_test=args.n_test,
        block_size=args.block_size,
    )
    name = dataset_id(substrate, args.seed)
    path = os.path.join(args.run_dir, "data", f"{name}.h5")
    if os.path.exists(path):
        dataset = ResponseDataset.load(path)
        expected = {"substrate": substrate.describe(), "stimuli": stimuli.describe()}
        found = {k: dataset.header.get(k) for k in expected}
        if found != expected:
            raise RuntimeError(f"{path} was made with other settings: {found}")
        logger.info("loaded dataset %s", path)
        return dataset
    dataset = ResponseDataset.from_substrate(substrate, stimuli, dataset_id=name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dataset.save(path)
    logger.info("wrote dataset %s", path)
    return dataset


def run(args: argparse.Namespace) -> int:
    """
    Run every missing task and return the number of records written.

    Unless ``--no-plots`` is given, the table and figures are then redrawn
    from every record in the log.
    """
    dataset = load_or_build_dataset(args)
    log = RecordLog(os.path.join(args.run_dir, "rpl", "records.jsonl"))
    done = log.keys()
    specs = [
        s
        for level in args.levels
        for s in level_specs(level, args.seed, 2, args.cs_degree)
    ]
    evaluator = RPLEvaluator(
        n_episodes=args.n_episodes,
        iterations_per_episode=args.iterations_per_episode,
        threshold_fraction=args.threshold_fraction,
        feasibility_cutoff=args.feasibility_cutoff,
        n_folds=args.folds,
    )
    written = 0
    responses = {}
    for name in args.surrogates:
        todo = [
            s
            for s in specs
            if (dataset.dataset_id, name, args.responses, s.family, s.name) not in done
        ]
        if not todo:
            logger.info("%s: all %d tasks already logged", name, len(specs))
            continue
        t0 = time.perf_counter()
        fit = cross_fit(surrogates.get(name), dataset, args.seed, n_folds=args.folds)
        logger.info(
            "%s: selected %s, length %d, fold losses %s (%.1f s)",
            name,
            fit.selection.config,
            fit.selection.length,
            [f"{v:.4g}" for v in fit.selection.fold_losses],
            time.perf_counter() - t0,
        )
        z_sur = fit.responses(args.responses)
        responses[name] = fit.responses("cross-fitted")
        for spec in todo:
            record = evaluator.run(
                spec,
                dataset,
                z_sur,
                surrogate=name,
                variant=args.responses,
                seed=args.seed,
            )
            log.append(record)
            written += 1
            logger.info(
                "%s | %s/%s: r2_gt=%s r2_sur=%s integral_norm_capped=%.3f "
                "(zero %.3f, shuffled %.3f) integral_norm=%.3f%s",
                name,
                spec.family,
                spec.name,
                ",".join(f"{v:.3f}" for v in record.r2_gt),
                ",".join(f"{v:.3f}" for v in record.r2_sur),
                record.integral_norm_capped,
                record.control_zero_integral_norm_capped,
                record.control_shuffled_integral_norm_capped,
                record.integral_norm,
                "" if record.feasible else " [infeasible]",
            )
    logger.info("wrote %d records to %s", written, log.path)
    if not args.no_plots:
        records = log.read()
        plots.write_table(records, os.path.join(args.run_dir, "rpl", "records.csv"))
        plots.plot_records(
            records, os.path.join(args.run_dir, "figures"), args.feasibility_cutoff
        )
        # Responses exist only for surrogates fitted in this invocation.
        example_plots.plot_examples(
            dataset, responses, os.path.join(args.run_dir, "figures")
        )
    return written


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
