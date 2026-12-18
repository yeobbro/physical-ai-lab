import numpy as np
import pytest

from minivla.defects import DEFECT_KINDS, apply_defect


def rng():
    return np.random.default_rng(0)


def test_defect_kinds_are_the_four_from_the_design():
    assert DEFECT_KINDS == ("fail", "pause", "corrupt_frame", "jitter")


def test_pause_lengthens_episode_by_30_to_80(clean_episode):
    out = apply_defect(clean_episode, "pause", rng())
    added = len(out.actions) - len(clean_episode.actions)
    assert 30 <= added <= 80
    assert len(out.images) == len(out.states) == len(out.actions)


def test_pause_repeats_one_frame(clean_episode):
    out = apply_defect(clean_episode, "pause", rng())
    still = (np.abs(np.diff(out.states, axis=0)).max(axis=1) == 0).sum()
    assert still >= 30


def test_corrupt_frame_changes_5_to_15_percent_of_frames(clean_episode):
    out = apply_defect(clean_episode, "corrupt_frame", rng())
    changed = (out.images != clean_episode.images).reshape(len(out.images), -1).any(axis=1).mean()
    assert 0.05 <= changed <= 0.15
    assert np.array_equal(out.actions, clean_episode.actions)


def test_jitter_keeps_length_and_changes_actions(clean_episode):
    out = apply_defect(clean_episode, "jitter", rng())
    assert out.actions.shape == clean_episode.actions.shape
    assert not np.allclose(out.actions, clean_episode.actions)
    assert out.actions.dtype == np.float32
    assert np.array_equal(out.images, clean_episode.images)


def test_defects_do_not_modify_the_input(clean_episode):
    before = clean_episode.actions.copy()
    apply_defect(clean_episode, "jitter", rng())
    assert np.array_equal(clean_episode.actions, before)


def test_fail_kind_raises_value_error(clean_episode):
    with pytest.raises(ValueError):
        apply_defect(clean_episode, "fail", rng())


def test_unknown_kind_raises_value_error(clean_episode):
    with pytest.raises(ValueError):
        apply_defect(clean_episode, "melted", rng())
