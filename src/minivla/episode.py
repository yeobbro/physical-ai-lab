from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Episode:
    """One demonstration: what the camera saw, the joint angles, and the commands sent."""

    images: np.ndarray  # uint8 [T, H, W, 3]
    states: np.ndarray  # float32 [T, S]
    actions: np.ndarray  # float32 [T, A]
    seed: int = -1

    def __len__(self) -> int:
        return len(self.actions)
