from pathlib import Path

from stationwatch.tracking import RunLog


def test_run_log_records_runs_and_finds_the_best(tmp_path):
    log = RunLog(tmp_path / "runs" / "runs.jsonl")
    log.reset()
    for name, ap in [("a", 0.60), ("b", 0.70), ("c", 0.65)]:
        log.log(
            name=name,
            kind="model",
            settings={"seed": 1},
            data_fingerprint="abc",
            metrics={"average_precision": ap},
        )
    log.log(
        name="base",
        kind="baseline",
        settings={},
        data_fingerprint="abc",
        metrics={"average_precision": 0.99},
    )
    runs = log.read()
    assert [r["run_id"] for r in runs] == [1, 2, 3, 4]
    assert all(r["code_version"] and r["data_fingerprint"] for r in runs)
    assert log.best("average_precision")["name"] == "b"


def test_experiment_wrote_log_and_table(tiny_experiment):
    cfg, _ = tiny_experiment
    runs = RunLog(f"{cfg.runs_dir}/runs.jsonl").read()
    kinds = [r["kind"] for r in runs]
    assert kinds.count("baseline") == 1
    assert kinds.count("model") == 3
    assert kinds.count("repeat") >= 3
    table = (Path(cfg.reports_dir) / "results.csv").read_text().splitlines()
    assert len(table) == len(runs) + 1
