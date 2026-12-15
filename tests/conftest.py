import numpy as np
import pytest

from minivla.episode import Episode


def make_episode(length: int = 120, seed: int = 0, hw: tuple[int, int] = (48, 64)) -> Episode:
    """A smooth, well-behaved synthetic episode: a red dot moving over a grey background."""
    t = np.linspace(0, 1, length, dtype=np.float32)[:, None] if length else np.zeros((0, 1), np.float32)
    phases = np.arange(6, dtype=np.float32)[None, :]
    states = np.sin(2 * t + phases).astype(np.float32)
    actions = np.sin(2 * (t + 0.02) + phases).astype(np.float32)
    images = np.full((length, *hw, 3), 200, dtype=np.uint8)
    for i in range(length):
        x = 4 + int(40 * i / max(length - 1, 1))
        images[i, 20:26, x : x + 6] = (220, 20, 20)
    return Episode(images=images, states=states, actions=actions, seed=seed)


@pytest.fixture
def clean_episode() -> Episode:
    return make_episode()
