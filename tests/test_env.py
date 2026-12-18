import numpy as np

from minivla.env import make_env


def test_same_seed_same_first_obs():
    a = make_env(seed=7).reset()[0]
    b = make_env(seed=7).reset()[0]
    assert np.array_equal(a["image"], b["image"])
    assert np.allclose(a["state"], b["state"])


def test_different_seed_moves_the_object():
    a = make_env(seed=1)
    b = make_env(seed=2)
    a.reset()
    b.reset()
    assert not np.allclose(a.unwrapped.cube_pos(), b.unwrapped.cube_pos())


def test_obs_shapes_and_dtypes():
    obs, _ = make_env(seed=0).reset()
    assert obs["image"].dtype == np.uint8 and obs["image"].shape == (240, 320, 3)
    assert obs["state"].dtype == np.float32 and obs["state"].shape == (6,)


def test_object_is_visible_in_first_image():
    obs, _ = make_env(seed=0).reset()
    r, g, b = (obs["image"][..., i].astype(int) for i in range(3))
    assert ((r > 150) & (g < 80) & (b < 80)).sum() > 30


def test_step_reports_no_success_while_object_rests_on_table():
    env = make_env(seed=0)
    obs, _ = env.reset()
    _, _, _, _, info = env.step(obs["state"])
    assert info["is_success"] is False


def test_smaller_cube_range_keeps_object_nearer_the_centre():
    def spread(cube_range):
        pts = []
        for s in range(15):
            env = make_env(seed=s, cube_range=cube_range)
            env.reset()
            pts.append(env.unwrapped.cube_pos()[:2])
        return np.ptp(np.array(pts), axis=0).max()

    assert spread(0.3) < 0.5 * spread(1.0)
