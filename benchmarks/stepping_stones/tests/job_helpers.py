"""
Shared settings and helpers of the tests of the parallel jobs.
"""

import os

from threadpoolctl import threadpool_limits

from stepping_stones import RecordLog, ResponseDataset, driver, fit_job, rpl_job

SIZES = ["--n-train", "120", "--n-test", "60", "--block-size", "20"]
FIT = [*SIZES, "--log-level", "WARNING"]
RPL = [
    "--levels",
    "2",
    "5",
    "CS",
    "--cs-degree",
    "2",
    "--n-episodes",
    "3",
    "--iterations-per-episode",
    "10",
    "--no-plots",
    "--log-level",
    "WARNING",
]


def run_fit(run_dir, *extra: str, base=FIT) -> dict:
    return fit_job.run(fit_job.parse_args(["--run-dir", str(run_dir), *base, *extra]))


def run_rpl(run_dir, *extra: str, base=RPL) -> dict:
    return rpl_job.run(rpl_job.parse_args(["--run-dir", str(run_dir), *base, *extra]))


def run_driver(run_dir, sizes=SIZES, rpl=RPL) -> None:
    """
    Run the serial driver with the jobs' settings, single-threaded like
    the jobs.
    """
    argv = ["--run-dir", str(run_dir), *sizes, *rpl]
    with threadpool_limits(limits=1):
        driver.run(driver.parse_args(argv))


def records(run_dir) -> dict:
    """
    Records of a run directory by key, as dictionaries.
    """
    log = RecordLog(os.path.join(str(run_dir), "rpl", "records.jsonl"))
    return {r.key: r.to_dict() for r in log.read()}


def dataset(run_dir, name: str = "RandomMLP-s0-d0") -> ResponseDataset:
    return ResponseDataset.load(os.path.join(str(run_dir), "data", f"{name}.h5"))
