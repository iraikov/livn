from stepping_stones import RecordLog, RPLEvaluator, level_specs


def test_append_read_keys(tmp_path, small_dataset):
    ev = RPLEvaluator(n_episodes=3, iterations_per_episode=10)
    specs = level_specs("2", 0)
    log = RecordLog(tmp_path / "rpl" / "records.jsonl")
    assert log.read() == [] and log.keys() == set()
    recs = [
        ev.run(s, small_dataset, small_dataset.z_gt, surrogate="o", variant="v")
        for s in specs
    ]
    log.extend(recs)
    assert log.read() == recs
    assert log.keys() == {r.key for r in recs}


def test_partial_last_line_is_ignored(tmp_path, small_dataset):
    ev = RPLEvaluator(n_episodes=3, iterations_per_episode=10)
    log = RecordLog(tmp_path / "r.jsonl")
    rec = ev.run(level_specs("2", 0)[0], small_dataset, small_dataset.z_gt)
    log.append(rec)
    with open(log.path, "a", encoding="ascii") as f:
        f.write('{"dataset": "trunc')
    assert log.read() == [rec]
