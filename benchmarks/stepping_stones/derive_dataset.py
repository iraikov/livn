"""
Derive new datasets from those of a run, without simulating again.

Usage::

    python -m stepping_stones.derive_dataset --from-run OLD --to-run NEW \
        [--response-edges 0 20 50 100 300] [--view single|mean] [--train-subset N]

Each dataset of ``OLD`` (or those named with ``--datasets``) is written to
``NEW`` after these steps, in this order:

- ``--response-edges``: the response of a culture dataset recomputed in other
  time windows from its binned counts;
- ``--view``: for a dataset whose stimuli are presented several times, one row
  per distinct stimulus, either its first presentation (``single``) or the
  average over its presentations (``mean``);
- ``--train-subset``: only the first ``N`` training stimuli, for learning
  curves.

``fit_job`` started on ``NEW`` then finds the datasets and only fits the
surrogates. It needs the options that describe the derived dataset: the new
``--response-edges``, no ``--repeats`` after ``--view``, and the full
stimulus set after ``--train-subset``.
"""

import argparse
import logging
import os
import sys

from .dataset import VIEWS, repeat_view, training_subset
from .fit_job import configure_logging
from .livn_culture import derive_dataset
from .run_directory import RunDirectory

logger = logging.getLogger("stepping_stones.derive_dataset")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--from-run", required=True)
    p.add_argument("--to-run", required=True)
    p.add_argument("--response-edges", type=float, nargs="+", default=None)
    p.add_argument("--view", choices=VIEWS, default=None)
    p.add_argument("--train-subset", type=int, default=None)
    p.add_argument("--datasets", nargs="+", default=None, help="default: all")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    if args.response_edges is None and args.view is None and args.train_subset is None:
        p.error("give at least one of --response-edges, --view, --train-subset")
    return args


def run(args: argparse.Namespace) -> list[str]:
    """
    Write the derived datasets and return their ids. Refuses to overwrite a
    dataset already in the target run.
    """
    source, target = RunDirectory(args.from_run), RunDirectory(args.to_run)
    ids = args.datasets or sorted(
        name[: -len(".h5")]
        for name in os.listdir(source.data_dir)
        if name.endswith(".h5")
    )
    for did in ids:
        if target.has_dataset(did):
            raise FileExistsError(f"{target.dataset_path(did)} exists already")
        dataset = source.load_dataset(did)
        if args.response_edges is not None:
            dataset = derive_dataset(dataset, tuple(args.response_edges))
        if args.view is not None:
            dataset = repeat_view(dataset, args.view)
        if args.train_subset is not None:
            dataset = training_subset(dataset, args.train_subset)
        target.finish_dataset(dataset)
        logger.info(
            "%s: %d stimuli x %d response features written to %s",
            did,
            dataset.z_gt.shape[0],
            dataset.z_gt.shape[1],
            target.dataset_path(did),
        )
    return ids


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
