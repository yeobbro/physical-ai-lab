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


def _timed_run(tmp_path, run_id, purpose, num_steps, ms):
    record_run(
        run_id, "eval",
        {"policy_type": "smolvla", "purpose": purpose, "seed": 0,
         "inference": {"n_action_steps": 50, "num_steps": num_steps, "chunk_size": 50}},
        make_dataset(tmp_path / f"d_{run_id}"),
        {"successes": 40, "n": 100, "rate": 0.4, "ci_low": 0.31, "ci_high": 0.5,
         "timing": {"chunks": 400, "chunk_ms_median": ms, "chunk_ms_p90": ms, "ms_per_control_step": ms / 50}},
        runs_dir=tmp_path / "runs",
    )


def test_speed_table_shows_settings_time_and_success(tmp_path):
    from minivla.runs import render_speed_table

    _timed_run(tmp_path, "light", "final", 2, 200.0)
    row = [l for l in render_speed_table(tmp_path / "runs").splitlines() if l.startswith("| light")][0]
    assert "smolvla" in row and "확정" in row and "| 2 |" in row and "200" in row and "4.0" in row and "40/100" in row


def test_speed_table_puts_final_rows_first_and_labels_selection_rows(tmp_path):
    from minivla.runs import render_speed_table

    _timed_run(tmp_path, "a_sel", "select", 5, 250.0)
    _timed_run(tmp_path, "b_final", "final", 10, 350.0)
    lines = render_speed_table(tmp_path / "runs").splitlines()
    assert lines[2].startswith("| b_final") and "선택용" in lines[3]


def test_speed_table_skips_records_without_timing(tmp_path):
    from minivla.runs import render_speed_table

    record_run("old", "eval", {}, make_dataset(tmp_path / "d"),
               {"successes": 1, "n": 2, "rate": 0.5, "ci_low": 0.1, "ci_high": 0.9}, runs_dir=tmp_path / "runs")
    assert render_speed_table(tmp_path / "runs") == "(no timed runs recorded yet)"


def test_table_leaves_out_runs_made_only_to_choose_settings(tmp_path):
    _timed_run(tmp_path, "sel_x", "select", 5, 250.0)
    _timed_run(tmp_path, "reported", "final", 10, 350.0)
    table = render_table(tmp_path / "runs")
    assert "reported" in table and "sel_x" not in table
