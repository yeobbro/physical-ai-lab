"""Read and write demonstrations in the LeRobot dataset format (v3)."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from minivla.episode import Episode

IMAGE_KEY = "observation.images.front"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
ROBOT_TYPE = "so101_sim"


def _repo_id(root: Path) -> str:
    return f"local/{Path(root).name}"


def write_dataset(episodes: Iterable[Episode], root: Path, fps: int, task: str) -> int:
    """Write episodes one at a time (they are large), returning how many were written."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = None
    count = 0
    for ep in episodes:
        if len(ep) == 0:
            raise ValueError("cannot store an episode with no frames")
        if dataset is None:
            height, width = ep.images.shape[1:3]
            features = {
                IMAGE_KEY: {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]},
                STATE_KEY: {"dtype": "float32", "shape": (ep.states.shape[1],), "names": None},
                ACTION_KEY: {"dtype": "float32", "shape": (ep.actions.shape[1],), "names": None},
            }
            dataset = LeRobotDataset.create(_repo_id(root), fps=fps, features=features, root=root, robot_type=ROBOT_TYPE)
        for image, state, action in zip(ep.images, ep.states, ep.actions):
            dataset.add_frame({IMAGE_KEY: image, STATE_KEY: state, ACTION_KEY: action, "task": task})
        dataset.save_episode()
        count += 1
    if dataset is None:
        raise ValueError("no episodes to write")
    dataset.finalize()
    return count


def open_dataset(root: Path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(_repo_id(root), root=root)


def episode_bounds(dataset) -> list[tuple[int, int]]:
    """(first frame, one past last frame) for every episode, in episode order."""
    meta = dataset.meta.episodes
    return [(int(a), int(b)) for a, b in zip(meta["dataset_from_index"], meta["dataset_to_index"])]


def load_episode(dataset, start: int, stop: int, with_images: bool = True) -> Episode:
    table = dataset.hf_dataset.select(range(start, stop)).with_format("numpy")
    states = np.asarray(table[STATE_KEY], dtype=np.float32)
    actions = np.asarray(table[ACTION_KEY], dtype=np.float32)
    if with_images:
        frames = [dataset[i][IMAGE_KEY] for i in range(start, stop)]
        images = np.stack([_to_uint8_hwc(frame) for frame in frames])
    else:
        images = np.zeros((stop - start, 0, 0, 3), dtype=np.uint8)
    return Episode(images=images, states=states, actions=actions)


def read_episodes(root: Path) -> Iterator[tuple[int, Episode]]:
    dataset = open_dataset(root)
    for index, (start, stop) in enumerate(episode_bounds(dataset)):
        yield index, load_episode(dataset, start, stop)


def _to_uint8_hwc(frame) -> np.ndarray:
    array = frame.numpy() if hasattr(frame, "numpy") else np.asarray(frame)
    if array.dtype != np.uint8:
        array = np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)
    if array.shape[0] == 3:
        array = np.transpose(array, (1, 2, 0))
    return array
