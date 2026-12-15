"""
Derive new datasets from those of a run, without simulating again.

Usage::

    python -m stepping_stones.derive_dataset --from-run OLD --to-run NEW \
        --response-edges 0 20 50 100 300

Each dataset of ``OLD`` (or those named with ``--datasets``) is written to
``NEW`` with the response of the culture recomputed in other time windows
from its binned counts. Job A started on ``NEW`` with the same culture
options and the new ``--response-edges`` then finds the datasets and only
fits the surrogates.
"""

import argparse
import logging
import os
import sys

from .fit_job import configure_logging
from .livn_culture import derive_dataset
from .run_directory import RunDirectory

logger = logging.getLogger("stepping_stones.derive_dataset")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--from-run", required=True)
    p.add_argument("--to-run", required=True)
    p.add_argument("--response-edges", type=float, nargs="+", required=True)
    p.add_argument("--datasets", nargs="+", default=None, help="default: all")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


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
        dataset = derive_dataset(source.load_dataset(did), tuple(args.response_edges))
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
