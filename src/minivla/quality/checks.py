"""Judge one recorded demonstration from its recording alone: the video frames,
the joint angles and the commands. Nothing here knows what the simulator knew.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from minivla.episode import Episode

MIN_LENGTH = 2
STILL_EPS = 1e-3  # rad; joints moving less than this in a step count as not moving
FLAT_FRAME_STD = 4.0  # a frame this uniform is blank
FRAME_JUMP = 25.0  # mean absolute pixel change that no real 1/30 s of motion produces
_EDGE_FRAMES = 5


@dataclass
class Thresholds:
    length_low: int = 150
    length_high: int = 220
    max_still_steps: int = 25
    action_roughness: float = 0.01
    bad_frame_ratio: float = 0.02
    final_success_score: float = 0.05

    @classmethod
    def from_yaml(cls, path: Path) -> "Thresholds":
        return cls(**yaml.safe_load(Path(path).read_text()))

    def to_yaml(self, path: Path) -> None:
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))


@dataclass
class QualityReport:
    episode_index: int
    passed: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def check_episode(index: int, ep: Episode, th: Thresholds) -> QualityReport:
    length = len(ep.actions)
    if length < MIN_LENGTH:
        metrics = {"length": float(length), "max_still_steps": 0.0, "action_roughness": 0.0, "bad_frame_ratio": 0.0, "final_success_score": 0.0}
        return QualityReport(index, False, ["too_short"], metrics)
    bad_frames = find_bad_frames(ep.images)
    metrics = {
        "length": float(length),
        "max_still_steps": float(longest_pause(ep.states)),
        "action_roughness": action_roughness(ep.actions),
        "bad_frame_ratio": float(bad_frames.mean()),
        "final_success_score": lift_score(ep.images, bad_frames),
    }
    reasons = []
    if not th.length_low <= length <= th.length_high:
        reasons.append("length_outlier")
    if metrics["max_still_steps"] > th.max_still_steps:
        reasons.append("pause")
    if metrics["action_roughness"] > th.action_roughness:
        reasons.append("jitter")
    if metrics["bad_frame_ratio"] > th.bad_frame_ratio:
        reasons.append("corrupt_frame")
    if metrics["final_success_score"] < th.final_success_score:
        reasons.append("task_failed")
    return QualityReport(index, not reasons, reasons, metrics)


def longest_pause(states: np.ndarray) -> int:
    """Longest run of steps in which no joint moves, not counting standing still at the very end."""
    still = np.abs(np.diff(states, axis=0)).max(axis=1) < STILL_EPS
    longest = run = 0
    for i, is_still in enumerate(still):
        run = run + 1 if is_still else 0
        if run and i < len(still) - 1 and not still[i + 1]:
            longest = max(longest, run)
    return longest


def action_roughness(actions: np.ndarray) -> float:
    """How jerky the commands are: mean size of the change-of-change, relative to each joint's range."""
    if len(actions) < 3:
        return 0.0
    spread = np.ptp(actions, axis=0)
    spread = np.where(spread > 1e-6, spread, 1.0)
    return float(np.abs(np.diff(actions, n=2, axis=0) / spread).mean())


def find_bad_frames(images: np.ndarray) -> np.ndarray:
    """True for frames that are blank, or unlike both the frame before and the frame after."""
    count = len(images)
    flat = images.reshape(count, -1).std(axis=1) < FLAT_FRAME_STD
    if count < 3:
        return flat
    small = images[:, ::2, ::2].astype(np.int16)
    jump = np.abs(np.diff(small, axis=0)).reshape(count - 1, -1).mean(axis=1) > FRAME_JUMP
    isolated = np.zeros(count, dtype=bool)
    isolated[1:-1] = jump[:-1] & jump[1:]
    isolated[0] = jump[0] and not jump[1]
    isolated[-1] = jump[-1] and not jump[-2]
    return flat | isolated


def lift_score(images: np.ndarray, bad_frames: np.ndarray) -> float:
    """How far the red object rose in the picture between the start and the end,
    as a fraction of image height. Near zero means it was not lifted."""
    good = np.flatnonzero(~bad_frames)
    if len(good) == 0:
        return 0.0
    start = _median_red_row(images[good[:_EDGE_FRAMES]])
    end = _median_red_row(images[good[-_EDGE_FRAMES:]])
    if start is None or end is None:
        return 0.0
    return float((start - end) / images.shape[1])


def _median_red_row(frames: np.ndarray) -> float | None:
    rows = []
    for frame in frames:
        red, green, blue = (frame[..., c].astype(np.int16) for c in range(3))
        # clearly redder than it is green or blue; brightness varies with lighting
        mask = (red - green > 40) & (red - blue > 40)
        if mask.sum() >= 8:
            rows.append(np.nonzero(mask)[0].mean())
    return float(np.median(rows)) if rows else None
