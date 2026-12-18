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


def _eval_run(tmp_path, run_id, successes, seed=100000, num_steps=1, data_text="a", checkpoint="outputs/m/pretrained_model", steps=30000, purpose="final"):
    from minivla.evaluate import wilson_interval

    low, high = wilson_interval(successes, 100)
    record_run(
        run_id, "eval",
        {"n": 100, "seed": seed, "cube_range": 1.0, "policy_type": "smolvla", "n_action_steps": 10,
         "checkpoint": checkpoint, "purpose": purpose,
         "training": {"steps": steps, "batch_size": 8, "seed": 1000, "checkpoint_step": None},
         "inference": {"n_action_steps": 10, "num_steps": num_steps, "chunk_size": 50}},
        make_dataset(tmp_path / f"d_{run_id}", data_text),
        {"successes": successes, "n": 100, "rate": successes / 100, "ci_low": low, "ci_high": high},
        runs_dir=tmp_path / "runs",
    )


def test_compare_runs_same_count_is_same(tmp_path):
    from minivla.runs import compare_runs

    _eval_run(tmp_path, "ref", 67)
    _eval_run(tmp_path, "new", 67)
    outcome = compare_runs("ref", "new", tmp_path / "runs")
    assert outcome["verdict"] == "same" and outcome["same_data"] is True
    assert outcome["reference"] == "67/100" and outcome["new"] == "67/100" and outcome["reasons"] == []


def test_compare_runs_inside_the_reference_interval_is_within(tmp_path):
    from minivla.runs import compare_runs

    _eval_run(tmp_path, "ref", 67)
    _eval_run(tmp_path, "new", 60)
    assert compare_runs("ref", "new", tmp_path / "runs")["verdict"] == "within"


def test_compare_runs_of_another_model_or_other_data_is_not_comparable(tmp_path):
    from minivla.runs import compare_runs

    _eval_run(tmp_path, "ref", 67)
    _eval_run(tmp_path, "other_checkpoint", 67, checkpoint="outputs/other/pretrained_model")
    _eval_run(tmp_path, "other_training", 67, steps=50000)
    _eval_run(tmp_path, "other_data", 67, data_text="other bytes")
    for run_id, reason in [("other_checkpoint", "checkpoint"), ("other_training", "training"), ("other_data", "dataset_fingerprint")]:
        outcome = compare_runs("ref", run_id, tmp_path / "runs")
        assert outcome["verdict"] == "not_comparable" and reason in outcome["reasons"]
    assert compare_runs("ref", "other_data", tmp_path / "runs")["same_data"] is False


def test_compare_runs_does_not_mind_which_save_step_the_copy_could_read(tmp_path):
    """A copied checkpoint without its training_state folder records checkpoint_step None."""
    import json as _json

    from minivla.runs import compare_runs

    _eval_run(tmp_path, "ref", 67)
    _eval_run(tmp_path, "new", 67)
    path = tmp_path / "runs" / "ref" / "run.json"
    record = _json.loads(path.read_text())
    record["config"]["training"]["checkpoint_step"] = 30000
    path.write_text(_json.dumps(record))
    assert compare_runs("ref", "new", tmp_path / "runs")["verdict"] == "same"


def test_compare_runs_outside_the_reference_interval_is_different(tmp_path):
    from minivla.runs import compare_runs

    _eval_run(tmp_path, "ref", 67)
    _eval_run(tmp_path, "new", 50)
    assert compare_runs("ref", "new", tmp_path / "runs")["verdict"] == "different"


def test_compare_runs_with_other_settings_is_not_comparable(tmp_path):
    from minivla.runs import compare_runs

    _eval_run(tmp_path, "ref", 67)
    _eval_run(tmp_path, "other_denoise", 67, num_steps=10)
    _eval_run(tmp_path, "other_seed", 67, seed=200000)
    outcome = compare_runs("ref", "other_denoise", tmp_path / "runs")
    assert outcome["verdict"] == "not_comparable" and "inference" in outcome["reasons"]
    outcome = compare_runs("ref", "other_seed", tmp_path / "runs")
    assert outcome["verdict"] == "not_comparable" and "seed" in outcome["reasons"]


def test_check_cli_exit_codes(tmp_path, monkeypatch, capsys):
    from minivla.runs import main

    _eval_run(tmp_path, "ref", 67)
    _eval_run(tmp_path, "again", 67)
    _eval_run(tmp_path, "far", 50)
    monkeypatch.chdir(tmp_path)
    main(["check", "ref", "again"])
    printed = capsys.readouterr().out
    assert "same" in printed and "67/100" in printed
    with pytest.raises(SystemExit) as stop:
        main(["check", "ref", "far"])
    assert stop.value.code == 1
    with pytest.raises(SystemExit) as stop:
        main(["check", "ref", "missing"])
    assert stop.value.code == 2


def _two_results(tmp_path):
    _eval_run(tmp_path, "replan", 67)
    _eval_run(tmp_path, "default", 51)
    return tmp_path / "runs"


def test_unrecorded_claims_accepts_counts_and_intervals_that_match_a_record(tmp_path):
    from minivla.runs import unrecorded_claims

    text = "| 1 | 10 | 67/100 | 57.3% – 75.4% |\n67/100까지 오릅니다 (51/100과는 차이 없음)\n51/100 (41.3~60.6%)"
    assert unrecorded_claims(text, _two_results(tmp_path)) == []


def test_unrecorded_claims_reports_a_count_no_record_has(tmp_path):
    from minivla.runs import unrecorded_claims

    claims = unrecorded_claims("첫 줄\n성공은 76/100이다", _two_results(tmp_path))
    assert len(claims) == 1 and claims[0].startswith("2:") and "76/100" in claims[0]


def test_unrecorded_claims_reports_an_interval_that_belongs_to_another_count(tmp_path):
    from minivla.runs import unrecorded_claims

    claims = unrecorded_claims("| 67/100 | 41.3% – 60.6% |", _two_results(tmp_path))
    assert len(claims) == 1 and "67/100" in claims[0]


def test_unrecorded_claims_ignores_fractions_that_are_not_out_of_100(tmp_path):
    from minivla.runs import unrecorded_claims

    assert unrecorded_claims("불량 30/30 검출, 오검출 0/70", _two_results(tmp_path)) == []


def test_unrecorded_claims_does_not_accept_counts_from_runs_made_only_to_choose_settings(tmp_path):
    from minivla.runs import unrecorded_claims

    _eval_run(tmp_path, "sel", 79, seed=200000, purpose="select")
    assert len(unrecorded_claims("최종 79/100", _two_results(tmp_path))) == 1
