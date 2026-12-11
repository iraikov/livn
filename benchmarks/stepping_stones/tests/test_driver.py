import json

from stepping_stones import RecordLog, ResponseDataset, driver

ARGS = [
    "--levels",
    "2",
    "5",
    "--n-train",
    "120",
    "--n-test",
    "60",
    "--block-size",
    "20",
    "--n-episodes",
    "3",
    "--iterations-per-episode",
    "10",
    "--surrogates",
    "RidgeStatic",
    "--log-level",
    "WARNING",
]


def test_end_to_end_and_resume(tmp_path):
    argv = ["--run-dir", str(tmp_path), *ARGS]
    assert driver.run(driver.parse_args(argv)) == 4
    log = RecordLog(tmp_path / "rpl" / "records.jsonl")
    records = log.read()
    assert {r.target for r in records} == {
        "proj_a",
        "proj_b",
        "proj_c",
        "standard_suite",
    }
    assert all(
        r.variant == "cross-fitted" and r.surrogate == "RidgeStatic" for r in records
    )
    datasets = list((tmp_path / "data").glob("*.h5"))
    assert len(datasets) == 1
    assert ResponseDataset.load(datasets[0]).dataset_id == records[0].dataset
    assert (tmp_path / "rpl" / "records.csv").exists()
    figures = {f.name.split("_L")[-1] for f in (tmp_path / "figures").glob("*.png")}
    assert {"2_readout.png", "5_readout.png", "5_lambda.png"} <= figures
    assert driver.run(driver.parse_args(argv)) == 0
    assert len(log.read()) == 4
    with open(log.path) as f:
        json.loads(f.readline())


def test_records_do_not_depend_on_level_order(tmp_path):
    a = ["--run-dir", str(tmp_path / "a"), *ARGS]
    b = ["--run-dir", str(tmp_path / "b"), *ARGS]
    i = b.index("--levels")
    b[i + 1 : i + 3] = ["5", "2"]
    driver.run(driver.parse_args([*a, "--no-plots"]))
    driver.run(driver.parse_args([*b, "--no-plots"]))
    assert not (tmp_path / "a" / "figures").exists()
    ra = {
        r.key: r.to_dict() for r in RecordLog(tmp_path / "a/rpl/records.jsonl").read()
    }
    rb = {
        r.key: r.to_dict() for r in RecordLog(tmp_path / "b/rpl/records.jsonl").read()
    }
    assert ra == rb
