import numpy as np
import pytest

from minivla.env import HOME, MAX_STEPS
from minivla.evaluate import EvalResult, evaluate, wilson_interval
from minivla.expert import ScriptedExpert


class ExpertPolicy:
    """The scripted expert behind the policy interface evaluate() expects."""

    def reset(self, env):
        self.expert = ScriptedExpert(env)
        self.expert.reset()

    def __call__(self, obs):
        return self.expert.act(obs)


def test_wilson_50_of_100():
    lo, hi = wilson_interval(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3


def test_wilson_zero_successes():
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and abs(hi - 0.1611) < 1e-3


def test_wilson_all_successes():
    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0 and abs(lo - 0.8389) < 1e-3


def test_wilson_n_zero_raises():
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


def test_wilson_more_successes_than_trials_raises():
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_evaluate_with_expert_policy_succeeds_and_is_deterministic():
    first = evaluate(ExpertPolicy(), n_episodes=3, seed=100000, max_steps=MAX_STEPS)
    second = evaluate(ExpertPolicy(), n_episodes=3, seed=100000, max_steps=MAX_STEPS)
    assert isinstance(first, EvalResult)
    assert first.successes == second.successes == 3
    assert first.n == 3 and first.rate == 1.0
    assert (first.ci_low, first.ci_high) == wilson_interval(3, 3)


def test_policy_that_never_moves_scores_zero():
    result = evaluate(lambda obs: HOME.astype(np.float32), n_episodes=2, seed=100000, max_steps=40)
    assert result.successes == 0 and result.rate == 0.0 and result.ci_low == 0.0


def test_evaluate_saves_one_video_per_episode(tmp_path):
    evaluate(lambda obs: HOME.astype(np.float32), n_episodes=2, seed=100000, max_steps=10, video_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["episode_000_fail.mp4", "episode_001_fail.mp4"]


def _fake_checkpoint(tmp_path, trained_on):
    import json

    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    config = {"dataset": {"root": str(trained_on)}, "steps": 50000, "batch_size": 8, "seed": 1000}
    (checkpoint / "train_config.json").write_text(json.dumps(config))
    return checkpoint


def _fake_dataset(tmp_path, name):
    root = tmp_path / name
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text('{"total_episodes": 3}')
    return root


def test_preflight_returns_the_training_settings(tmp_path):
    from minivla.evaluate import preflight

    data = _fake_dataset(tmp_path, "d")
    training = preflight(_fake_checkpoint(tmp_path, data), data, "r1", runs_dir=tmp_path / "runs")
    assert training == {"steps": 50000, "batch_size": 8, "seed": 1000, "checkpoint_step": None}


def test_preflight_refuses_a_run_id_that_is_already_recorded(tmp_path):
    from minivla.evaluate import preflight

    data = _fake_dataset(tmp_path, "d")
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    (tmp_path / "runs" / "r1" / "run.json").write_text("{}")
    with pytest.raises(FileExistsError):
        preflight(_fake_checkpoint(tmp_path, data), data, "r1", runs_dir=tmp_path / "runs")


def test_preflight_refuses_a_dataset_that_is_not_there(tmp_path):
    from minivla.evaluate import preflight

    missing = tmp_path / "nope"
    with pytest.raises(FileNotFoundError):
        preflight(_fake_checkpoint(tmp_path, missing), missing, "r1", runs_dir=tmp_path / "runs")


def test_preflight_refuses_a_dataset_the_checkpoint_was_not_trained_on(tmp_path):
    from minivla.evaluate import preflight

    trained_on = _fake_dataset(tmp_path, "a")
    other = _fake_dataset(tmp_path, "b")
    with pytest.raises(ValueError, match="trained on"):
        preflight(_fake_checkpoint(tmp_path, trained_on), other, "r1", runs_dir=tmp_path / "runs")


def test_policy_type_reads_the_checkpoint_config(tmp_path):
    from minivla.evaluate import policy_type

    (tmp_path / "config.json").write_text('{"type": "smolvla"}')
    assert policy_type(tmp_path) == "smolvla"


def test_load_policy_refuses_an_unknown_policy_type(tmp_path):
    from minivla.evaluate import load_policy

    (tmp_path / "config.json").write_text('{"type": "diffusion"}')
    with pytest.raises(ValueError, match="diffusion"):
        load_policy(tmp_path)


def test_load_policy_refuses_a_folder_that_is_not_a_checkpoint(tmp_path):
    from minivla.evaluate import load_policy

    with pytest.raises(FileNotFoundError, match="config.json"):
        load_policy(tmp_path)


def test_preflight_accepts_a_checkpoint_trained_elsewhere_on_a_dataset_of_the_same_name(tmp_path):
    from minivla.evaluate import preflight

    data = _fake_dataset(tmp_path, "a")
    checkpoint = _fake_checkpoint(tmp_path, "/content/data/a")
    assert preflight(checkpoint, data, "r1", runs_dir=tmp_path / "runs")["steps"] == 50000


def test_preflight_refuses_a_checkpoint_trained_elsewhere_on_another_dataset(tmp_path):
    from minivla.evaluate import preflight

    data = _fake_dataset(tmp_path, "b")
    with pytest.raises(ValueError, match="trained on"):
        preflight(_fake_checkpoint(tmp_path, "/content/data/a"), data, "r1", runs_dir=tmp_path / "runs")


def test_preflight_records_the_step_of_the_checkpoint_being_evaluated(tmp_path):
    from minivla.evaluate import preflight

    data = _fake_dataset(tmp_path, "d")
    checkpoint = tmp_path / "010000" / "pretrained_model"
    checkpoint.mkdir(parents=True)
    (checkpoint / "train_config.json").write_text('{"dataset": {"root": "%s"}, "steps": 30000, "batch_size": 8, "seed": 1000}' % data)
    (tmp_path / "010000" / "training_state").mkdir()
    (tmp_path / "010000" / "training_state" / "training_step.json").write_text('{"step": 10000}')
    training = preflight(checkpoint, data, "r1", runs_dir=tmp_path / "runs")
    assert training["steps"] == 30000
    assert training["checkpoint_step"] == 10000


def test_evaluate_seeds_the_policy_with_each_episodes_seed():
    class Still:
        def __init__(self):
            self.seeds = []

        def seed(self, value):
            self.seeds.append(value)

        def __call__(self, obs):
            return HOME.astype(np.float32)

    policy = Still()
    evaluate(policy, n_episodes=3, seed=200000, max_steps=2)
    assert policy.seeds == [200000, 200001, 200002]


def test_trained_policy_seed_makes_its_random_draws_repeatable():
    import torch

    from minivla.evaluate import TrainedPolicy

    policy = object.__new__(TrainedPolicy)
    policy._torch = torch
    policy.seed(7)
    first = torch.rand(3)
    policy.seed(7)
    assert torch.equal(first, torch.rand(3))


def test_inference_settings_refuse_denoise_steps_for_act():
    from minivla.evaluate import check_inference_settings

    with pytest.raises(ValueError, match="num-steps"):
        check_inference_settings("act", 100, None, 5)


@pytest.mark.parametrize("n_action_steps,num_steps", [(0, None), (51, None), (None, 0), (None, -1)])
def test_inference_settings_refuse_out_of_range_values(n_action_steps, num_steps):
    from minivla.evaluate import check_inference_settings

    with pytest.raises(ValueError):
        check_inference_settings("smolvla", 50, n_action_steps, num_steps)


def test_inference_settings_accept_valid_values():
    from minivla.evaluate import check_inference_settings

    check_inference_settings("smolvla", 50, 10, 3)
    check_inference_settings("act", 100, None, None)


class _Slow:
    def __init__(self):
        self.calls = 0
        self.seeded = []
        self.resets = 0

    def seed(self, value):
        self.seeded.append(value)

    def reset(self, env):
        self.resets += 1

    def __call__(self, obs):
        self.calls += 1
        return obs


def test_timed_records_only_the_calls_that_start_a_new_chunk():
    from minivla.evaluate import Timed

    timed = Timed(_Slow(), n_action_steps=3)
    timed.reset(None)
    for _ in range(7):
        timed({})
    assert len(timed.chunk_seconds) == 3  # calls 0, 3, 6
    timed.reset(None)
    timed({})
    assert len(timed.chunk_seconds) == 4  # a new episode starts a new chunk


def test_timed_passes_seed_and_reset_through_and_clear_empties_the_list():
    from minivla.evaluate import Timed

    inner = _Slow()
    timed = Timed(inner, n_action_steps=2)
    timed.seed(7)
    timed.reset(None)
    timed({})
    timed.clear()
    assert inner.seeded == [7] and inner.resets == 1 and timed.chunk_seconds == []


def test_timing_summary_reports_median_p90_and_cost_per_control_step():
    from minivla.evaluate import timing_summary

    s = timing_summary([0.1, 0.2, 0.3, 0.4, 1.0], n_action_steps=50)
    assert s["chunks"] == 5 and s["chunk_ms_median"] == pytest.approx(300.0)
    assert s["ms_per_control_step"] == pytest.approx(6.0) and s["chunk_ms_p90"] >= 400.0


def test_timing_summary_of_nothing_has_no_numbers():
    from minivla.evaluate import timing_summary

    assert timing_summary([], 50) == {"chunks": 0, "chunk_ms_median": None, "chunk_ms_p90": None, "ms_per_control_step": None}


class _FakeLoaded:
    kind = "smolvla"
    inference = {"n_action_steps": 10, "num_steps": 1, "chunk_size": 50}

    def __call__(self, obs):
        return HOME.astype(np.float32)


@pytest.mark.parametrize("seed,purpose", [(100000, "final"), (200000, "select")])
def test_cli_records_settings_purpose_and_timing_of_the_counted_episodes_only(tmp_path, monkeypatch, seed, purpose):
    import json

    import minivla.evaluate as ev

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ev, "MAX_STEPS", 20)
    monkeypatch.setattr(ev, "load_policy", lambda checkpoint, n_action_steps, num_steps: _FakeLoaded())
    data = _fake_dataset(tmp_path, "d")
    (tmp_path / "ckpt").mkdir()
    ev.main(["--checkpoint", str(tmp_path / "ckpt"), "--data", str(data), "--n", "2", "--seed", str(seed), "--run-id", "r", "--videos", "1"])
    record = json.loads((tmp_path / "runs" / "r" / "run.json").read_text())
    assert record["config"]["purpose"] == purpose
    assert record["config"]["inference"] == _FakeLoaded.inference
    assert record["result"]["n"] == 2
    assert record["result"]["timing"]["chunks"] == 4  # 2 episodes x 2 chunks; the video episode is not counted


def _copy_of(data, to):
    import shutil

    shutil.copytree(data, to)
    return to


def test_preflight_accepts_an_identical_copy_of_the_training_data(tmp_path):
    from minivla.evaluate import preflight

    original = _fake_dataset(tmp_path / "d", "clean_v1")
    copy = _copy_of(original, tmp_path / "e" / "clean_v1")
    training = preflight(_fake_checkpoint(tmp_path, original), copy, "r", runs_dir=tmp_path / "runs")
    assert training["steps"] == 50000


def test_preflight_still_rejects_same_named_data_with_other_contents(tmp_path):
    from minivla.evaluate import preflight

    original = _fake_dataset(tmp_path / "d", "clean_v1")
    copy = _copy_of(original, tmp_path / "e" / "clean_v1")
    (copy / "meta" / "info.json").write_text('{"total_episodes": 4}')
    with pytest.raises(ValueError, match="trained on"):
        preflight(_fake_checkpoint(tmp_path, original), copy, "r", runs_dir=tmp_path / "runs")


def test_preflight_rejects_data_that_differs_from_what_earlier_runs_of_the_checkpoint_recorded(tmp_path):
    """Real checkpoints remember a relative data path, so the path alone proves nothing in another clone."""
    from minivla.evaluate import preflight
    from minivla.runs import record_run

    data = _fake_dataset(tmp_path, "clean_v1")
    checkpoint = _fake_checkpoint(tmp_path, data)
    record_run("earlier", "eval", {"checkpoint": str(checkpoint)}, data, {}, runs_dir=tmp_path / "runs")
    assert preflight(checkpoint, data, "again", runs_dir=tmp_path / "runs")["steps"] == 50000
    (data / "meta" / "info.json").write_text('{"total_episodes": 4}')
    with pytest.raises(ValueError, match="earlier runs"):
        preflight(checkpoint, data, "changed", runs_dir=tmp_path / "runs")
