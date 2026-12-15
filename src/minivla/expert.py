"""A scripted expert: reach above the object, descend, close the gripper, lift.

The arm is controlled by joint angles, so each waypoint (a position for the
grasp point) is converted to joint angles with a small inverse-kinematics solver.
"""
from __future__ import annotations

import mujoco
import numpy as np

from minivla.env import HOME, PickEnv

GRIPPER_OPEN = 0.9
GRIPPER_CLOSED = -0.1
# Where an object sits between the two jaws, in the frame of the model's
# "gripper" site (which itself is on the tip of the fixed jaw).
GRASP_POINT_IN_SITE = np.array([0.0, -0.018, 0.018])
GRASP_HEIGHT = 0.032
HOVER_HEIGHT = 0.08
LIFT_HEIGHT = 0.10
_BLEND_STEPS = 30  # control steps taken to move between two waypoints
# (height above grasp height, gripper target, control steps)
_PHASES = (
    (HOVER_HEIGHT, GRIPPER_OPEN, 40),
    (0.0, GRIPPER_OPEN, 40),
    (0.0, GRIPPER_CLOSED, 25),
    (LIFT_HEIGHT, GRIPPER_CLOSED, 50),
    (LIFT_HEIGHT, GRIPPER_CLOSED, 30),
)


def solve_ik(model: mujoco.MjModel, start: np.ndarray, target: np.ndarray, iters: int = 300) -> np.ndarray:
    """Arm joint angles (5) that put the grasp point at `target` with the gripper pointing down."""
    data = mujoco.MjData(model)
    data.qpos[:5] = start
    site = model.site("gripper").id
    body = model.body("gripper").id
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    down = np.array([0.0, 0.0, -1.0])
    for _ in range(iters):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        rot = data.site_xmat[site].reshape(3, 3)
        grasp_point = data.site_xpos[site] + rot @ GRASP_POINT_IN_SITE
        # rot[:, 1] is the direction the gripper points.
        error = np.concatenate([target - grasp_point, 0.3 * np.cross(rot[:, 1], down)])
        mujoco.mj_jac(model, data, jac_pos, jac_rot, grasp_point, body)
        jac = np.vstack([jac_pos[:, :5], 0.3 * jac_rot[:, :5]])
        step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
        data.qpos[:5] = np.clip(data.qpos[:5] + np.clip(step, -0.2, 0.2), model.jnt_range[:5, 0], model.jnt_range[:5, 1])
    return data.qpos[:5].copy()


class ScriptedExpert:
    """Call reset() after env.reset(), then act() once per control step."""

    def __init__(self, env: PickEnv, target_offset: np.ndarray | None = None):
        self.env = env.unwrapped
        self.target_offset = np.zeros(3) if target_offset is None else np.asarray(target_offset, dtype=float)
        self._plan: list[np.ndarray] = []
        self._t = 0

    @property
    def horizon(self) -> int:
        return sum(steps for _, _, steps in _PHASES)

    def reset(self) -> None:
        base = self.env.cube_pos().astype(float) + self.target_offset
        base[2] = GRASP_HEIGHT
        arm = HOME[:5].copy()
        self._plan = []
        for height, gripper, steps in _PHASES:
            goal = solve_ik(self.env.model, arm, base + [0.0, 0.0, height])
            for i in range(steps):
                blend = min((i + 1) / _BLEND_STEPS, 1.0)
                self._plan.append(np.append(arm + blend * (goal - arm), gripper).astype(np.float32))
            arm = goal
        self._t = 0

    def act(self, obs: dict) -> np.ndarray:
        action = self._plan[min(self._t, len(self._plan) - 1)]
        self._t += 1
        return action


def rollout(env: PickEnv, expert: ScriptedExpert, max_steps: int) -> tuple[list[dict], list[np.ndarray], bool]:
    """Run one episode. Returns the observations seen, the actions taken, and whether it succeeded."""
    obs, _ = env.reset()
    expert.reset()
    observations, actions = [], []
    info = {"is_success": False}
    for _ in range(min(max_steps, expert.horizon)):
        action = expert.act(obs)
        observations.append(obs)
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    return observations, actions, bool(info["is_success"])
