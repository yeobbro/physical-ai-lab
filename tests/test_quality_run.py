import json

import pytest

from minivla.dataset_io import read_episodes, write_dataset
from minivla.quality.checks import QualityReport
from minivla.quality.run import apply_overrides, run_checks, score_checker, write_cleaned
from tests.conftest import make_episode
from tests.test_checks import TH


def report(index, passed):
    return QualityReport(episode_index=index, passed=passed, reasons=[] if passed else ["pause"], metrics={})


def write_labels(path, defects):
    path.write_text("".join(json.dumps({"episode_index": i, "success": d != "fail", "defect": d}) + "\n" for i, d in enumerate(defects)))
    return path


def test_score_counts_recall_and_false_positives(tmp_path):
    labels = write_labels(tmp_path / "labels.jsonl", ["pause", "jitter", None, None, None, None])
    reports = [report(0, False), report(1, True), report(2, True), report(3, False), report(4, True), report(5, True)]
    score = score_checker(reports, labels)
    assert score["recall"] == 0.5
    assert score["false_positive_rate"] == 0.25
    assert score["per_defect_recall"] == {"pause": 1.0, "jitter": 0.0}


def test_score_no_defects_gives_none_recall(tmp_path):
    labels = write_labels(tmp_path / "labels.jsonl", [None, None])
    score = score_checker([report(0, True), report(1, False)], labels)
    assert score["recall"] is None and score["false_positive_rate"] == 0.5 and score["per_defect_recall"] == {}


def test_score_all_defects_gives_none_fpr(tmp_path):
    labels = write_labels(tmp_path / "labels.jsonl", ["pause", "fail"])
    score = score_checker([report(0, False), report(1, False)], labels)
    assert score["false_positive_rate"] is None and score["recall"] == 1.0


def test_override_flips_decision(tmp_path):
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps({"0": False, "1": True}))
    final = apply_overrides([report(0, True), report(1, False), report(2, True)], overrides)
    assert final == {0: False, 1: True, 2: True}


def test_missing_overrides_file_changes_nothing(tmp_path):
    assert apply_overrides([report(0, True), report(1, False)], tmp_path / "overrides.json") == {0: True, 1: False}


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("q") / "raw"
    episodes = [make_episode(seed=0), make_episode(lifted=False, seed=1), make_episode(seed=2)]
    write_dataset(episodes, root, fps=30, task="t")
    return root


def test_run_checks_writes_one_line_per_episode(small_dataset):
    reports = run_checks(small_dataset, TH)
    lines = [json.loads(line) for line in (small_dataset / "quality.jsonl").read_text().splitlines()]
    assert [r.passed for r in reports] == [True, False, True]
    assert [line["episode_index"] for line in lines] == [0, 1, 2]
    assert lines[1]["reasons"] == ["task_failed"]


def test_write_cleaned_keeps_only_passing_episodes(small_dataset, tmp_path):
    kept = write_cleaned(small_dataset, tmp_path / "cleaned", {0: True, 1: False, 2: True})
    assert kept == 2
    assert len(list(read_episodes(tmp_path / "cleaned"))) == 2


def test_cli_refuses_a_config_path_that_does_not_exist(tmp_path):
    from minivla.quality.run import main

    with pytest.raises(SystemExit) as error:
        main(["--data", str(tmp_path), "--config", str(tmp_path / "typo.yaml")])
    assert "typo.yaml" in str(error.value)
