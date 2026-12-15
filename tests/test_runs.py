import json
import subprocess

import pytest

from minivla.runs import dataset_fingerprint, record_run, render_table


def make_dataset(root, text="a"):
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"total_episodes": 12}))
    (root / "data.bin").write_text(text)
    return root


def test_record_run_writes_fingerprint_and_commit(tmp_path):
    data = make_dataset(tmp_path / "data")
    path = record_run("r1", "eval", {"n": 100}, data, {"successes": 60, "n": 100}, runs_dir=tmp_path / "runs")
    saved = json.loads(path.read_text())
    assert path == tmp_path / "runs" / "r1" / "run.json"
    assert saved["config"] == {"n": 100} and saved["result"]["successes"] == 60 and saved["kind"] == "eval"
    assert saved["dataset_fingerprint"] == dataset_fingerprint(data) and len(saved["dataset_fingerprint"]) == 16
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert saved["git_commit"] == head
    assert saved["dataset_episodes"] == 12 and "created_at" in saved


def test_fingerprint_changes_when_data_changes(tmp_path):
    assert dataset_fingerprint(make_dataset(tmp_path / "a", "x")) != dataset_fingerprint(make_dataset(tmp_path / "b", "y"))


def test_record_run_refuses_duplicate_id(tmp_path):
    data = make_dataset(tmp_path / "data")
    record_run("r1", "eval", {}, data, {}, runs_dir=tmp_path / "runs")
    with pytest.raises(FileExistsError):
        record_run("r1", "eval", {}, data, {}, runs_dir=tmp_path / "runs")


def test_table_lists_recorded_runs(tmp_path):
    data = make_dataset(tmp_path / "raw_v1")
    result = {"successes": 60, "n": 100, "rate": 0.6, "ci_low": 0.502, "ci_high": 0.691}
    record_run("act_raw", "eval", {}, data, result, runs_dir=tmp_path / "runs")
    table = render_table(tmp_path / "runs")
    assert "| act_raw | raw_v1 | 12 | 60/100 | 60.0% | 50.2% – 69.1% |" in table


def test_table_with_no_runs_says_so(tmp_path):
    assert "no runs" in render_table(tmp_path / "runs")
