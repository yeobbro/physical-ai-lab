"""SO-101 arm picking up a red cylinder, as a Gymnasium environment.

The robot model is the public SO-101 MuJoCo model; the scene (floor, object,
camera) and the task logic are defined here.

Observation: {"image": uint8[240, 320, 3], "state": float32[6]} (joint angles, rad)
Action:      float32[6] joint position targets (rad); index 5 is the gripper.
Success:     the object's centre is at least SUCCESS_HEIGHT above the floor.
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from robot_descriptions import so_arm101_mj_description as so101

FPS = 30
MAX_STEPS = 200
IMAGE_HW = (240, 320)
SUCCESS_HEIGHT = 0.08

HOME = np.array([0.0, -1.0, 1.0, 1.0, 0.0, 0.9])
OBJECT_RADIUS = 0.01
OBJECT_HALF_HEIGHT = 0.025
# The arm reaches along -y. The object is placed in polar coordinates around the base.
REACH_CENTRE = 0.23
REACH_HALF_WIDTH = 0.03
ANGLE_HALF_WIDTH = np.deg2rad(25.0)
_PHYSICS_STEPS_PER_CONTROL = 17  # 17 x 2 ms = one 30 fps control step


def _build_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(so101.MJCF_PATH)
    world = spec.worldbody
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.85, 0.85, 0.8, 1])
    world.add_light(pos=[0, 0, 2], dir=[0, 0, -1])
    obj = world.add_body(name="cube", pos=[0, -REACH_CENTRE, OBJECT_HALF_HEIGHT])
    obj.add_freejoint(name="cube_free")
    obj.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[OBJECT_RADIUS, OBJECT_HALF_HEIGHT, 0],
        rgba=[0.9, 0.1, 0.1, 1],
        mass=0.02,
        friction=[2.0, 0.05, 0.001],
        condim=4,
        priority=1,
    )
    # A fixed point for the camera to look at: an angled view, because the arm
    # hides the object from a camera placed directly above.
    world.add_body(name="lookat", pos=[0, -0.20, 0.06])
    world.add_camera(
        name="front",
        pos=[0.42, -0.50, 0.38],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="lookat",
    )
    model = spec.compile()
    model.opt.impratio = 10
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    return model


class PickEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(self, seed: int, cube_range: float = 1.0):
        self.model = _build_model()
        self.data = mujoco.MjData(self.model)
        self.cube_range = float(cube_range)
        self._rng = np.random.default_rng(seed)
        self._renderer: mujoco.Renderer | None = None
        self._steps = 0
        low = self.model.jnt_range[:6, 0].astype(np.float32)
        high = self.model.jnt_range[:6, 1].astype(np.float32)
        self.action_space = gym.spaces.Box(low, high, dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, (*IMAGE_HW, 3), dtype=np.uint8),
                "state": gym.spaces.Box(low, high, dtype=np.float32),
            }
        )

    def cube_pos(self) -> np.ndarray:
        return self.data.body("cube").xpos.astype(np.float32).copy()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        radius = REACH_CENTRE + self.cube_range * self._rng.uniform(-REACH_HALF_WIDTH, REACH_HALF_WIDTH)
        angle = self.cube_range * self._rng.uniform(-ANGLE_HALF_WIDTH, ANGLE_HALF_WIDTH)
        self.data.qpos[:6] = HOME
        self.data.ctrl[:] = HOME
        self.data.qpos[6:9] = [radius * np.sin(angle), -radius * np.cos(angle), OBJECT_HALF_HEIGHT]
        self.data.qpos[9:13] = [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        self._steps = 0
        return self._obs(), {"is_success": False}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), self.action_space.low, self.action_space.high)
        self.data.ctrl[:] = action
        for _ in range(_PHYSICS_STEPS_PER_CONTROL):
            mujoco.mj_step(self.model, self.data)
        self._steps += 1
        success = bool(self.data.body("cube").xpos[2] >= SUCCESS_HEIGHT)
        truncated = self._steps >= MAX_STEPS
        return self._obs(), float(success), False, truncated, {"is_success": success}

    def render(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, *IMAGE_HW)
        self._renderer.update_scene(self.data, camera="front")
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _obs(self) -> dict:
        return {"image": self.render(), "state": self.data.qpos[:6].astype(np.float32)}


def make_env(seed: int, cube_range: float = 1.0) -> PickEnv:
    return PickEnv(seed=seed, cube_range=cube_range)
