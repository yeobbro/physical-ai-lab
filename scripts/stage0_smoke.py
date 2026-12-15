"""Stage 0 smoke test: SO-101 arm + red cylinder in MuJoCo, random actions, saved as mp4.

Run: MUJOCO_GL=glfw uv run python scripts/stage0_smoke.py
"""
from pathlib import Path

import imageio
import mujoco
import numpy as np
from robot_descriptions import so_arm101_mj_description as so101

OUT = Path("outputs/stage0/random.mp4")


def main() -> None:
    spec = mujoco.MjSpec.from_file(so101.MJCF_PATH)
    world = spec.worldbody
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.85, 0.85, 0.8, 1])
    world.add_light(pos=[0, 0, 2], dir=[0, 0, -1])
    obj = world.add_body(name="cube", pos=[0.0, -0.23, 0.025])
    obj.add_freejoint()
    obj.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.01, 0.025, 0], rgba=[0.9, 0.1, 0.1, 1], mass=0.02)
    world.add_camera(name="top", pos=[0.0, -0.22, 0.6], quat=[1, 0, 0, 0])
    model = spec.compile()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 240, 320)
    rng = np.random.default_rng(0)
    frames = []
    target = np.zeros(6)
    for _ in range(100):
        target = np.clip(target + rng.normal(0, 0.05, 6), model.jnt_range[:6, 0], model.jnt_range[:6, 1])
        data.ctrl[:] = target
        for _ in range(17):  # 17 physics steps of 2 ms = one 30 fps control step
            mujoco.mj_step(model, data)
        renderer.update_scene(data, camera="top")
        frames.append(renderer.render())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(OUT, frames, fps=30)
    print(f"saved {OUT} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
