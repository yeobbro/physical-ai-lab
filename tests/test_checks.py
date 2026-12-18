import inspect

import numpy as np

from minivla.defects import apply_defect
from minivla.quality import checks
from minivla.quality.checks import QualityReport, Thresholds, check_episode
from tests.conftest import make_episode

TH = Thresholds(
    length_low=100,
    length_high=140,
    max_still_steps=15,
    action_roughness=0.01,
    bad_frame_ratio=0.02,
    final_success_score=0.2,
)


def rng():
    return np.random.default_rng(0)


def test_clean_episode_passes(clean_episode):
    report = check_episode(4, clean_episode, TH)
    assert isinstance(report, QualityReport)
    assert report.episode_index == 4 and report.passed is True and report.reasons == []
    assert set(report.metrics) == {"length", "max_still_steps", "action_roughness", "bad_frame_ratio", "final_success_score"}


def test_pause_detected(clean_episode):
    report = check_episode(0, apply_defect(clean_episode, "pause", rng()), TH)
    assert "pause" in report.reasons and report.passed is False


def test_standing_still_at_the_very_end_is_not_a_pause(clean_episode):
    ep = clean_episode
    for name in ("images", "states", "actions"):
        array = getattr(ep, name)
        setattr(ep, name, np.concatenate([array[:-20], np.repeat(array[-21:-20], 20, axis=0)]))
    assert "pause" not in check_episode(0, ep, TH).reasons


def test_jitter_detected(clean_episode):
    report = check_episode(0, apply_defect(clean_episode, "jitter", rng()), TH)
    assert report.reasons == ["jitter"]


def test_corrupt_frame_detected(clean_episode):
    report = check_episode(0, apply_defect(clean_episode, "corrupt_frame", rng()), TH)
    assert report.reasons == ["corrupt_frame"]


def test_object_not_lifted_is_task_failed():
    report = check_episode(0, make_episode(lifted=False), TH)
    assert report.reasons == ["task_failed"]


def test_long_episode_is_length_outlier():
    assert "length_outlier" in check_episode(0, make_episode(length=200), TH).reasons


def test_length_one_episode_fails_too_short():
    report = check_episode(0, make_episode(length=1), TH)
    assert report.passed is False and report.reasons == ["too_short"]


def test_length_zero_episode_fails_too_short():
    report = check_episode(0, make_episode(length=0), TH)
    assert report.passed is False and report.reasons == ["too_short"]


def test_checks_module_never_reads_labels():
    assert "labels" not in inspect.getsource(checks)


def test_dimly_lit_object_is_still_seen_as_lifted(clean_episode):
    bright = (clean_episode.images == (220, 20, 20)).all(axis=-1)
    clean_episode.images[bright] = (90, 12, 14)  # the colour the simulator actually renders
    report = check_episode(0, clean_episode, TH)
    assert report.metrics["final_success_score"] > 0.4 and report.reasons == []
