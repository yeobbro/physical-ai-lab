import json

import numpy as np
import pytest

from minivla.dataset_io import read_episodes, write_dataset
from minivla.generate import generate, main
from tests.conftest import make_episode


def read_labels(root):
    return [json.loads(line) for line in (root / "labels.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def mixed_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("gen") / "mixed"
    generate(out=root, n=8, defect_ratio=0.5, seed=0)
    return root


def test_generate_writes_n_episodes_and_labels(mixed_dataset):
    labels = read_labels(mixed_dataset)
    assert len(labels) == 8
    assert [row["episode_index"] for row in labels] == list(range(8))
    assert sum(row["defect"] is not None for row in labels) == 4
    assert len(list(read_episodes(mixed_dataset))) == 8


def test_generate_spreads_defects_evenly_over_kinds(mixed_dataset):
    kinds = sorted(row["defect"] for row in read_labels(mixed_dataset) if row["defect"])
    assert kinds == ["corrupt_frame", "fail", "jitter", "pause"]


def test_failed_demos_are_labelled_unsuccessful_and_others_successful(mixed_dataset):
    for row in read_labels(mixed_dataset):
        assert row["success"] is (row["defect"] != "fail")


def test_generate_same_seed_same_labels(tmp_path):
    generate(out=tmp_path / "a", n=4, defect_ratio=0.5, seed=3)
    generate(out=tmp_path / "b", n=4, defect_ratio=0.5, seed=3)
    assert read_labels(tmp_path / "a") == read_labels(tmp_path / "b")


def test_roundtrip_preserves_arrays(tmp_path):
    episodes = [make_episode(length=40, seed=s) for s in range(2)]
    write_dataset(episodes, tmp_path / "ds", fps=30, task="pick up the red cylinder")
    back = list(read_episodes(tmp_path / "ds"))
    assert [index for index, _ in back] == [0, 1]
    for original, (_, loaded) in zip(episodes, back):
        assert np.allclose(loaded.actions, original.actions, atol=1e-6)
        assert np.allclose(loaded.states, original.states, atol=1e-6)
        assert loaded.images.shape == original.images.shape and loaded.images.dtype == np.uint8
        # video compression is lossy; the picture must still be recognisably the same
        assert np.abs(loaded.images.astype(int) - original.images.astype(int)).mean() < 6


def test_generate_refuses_existing_output_dir(tmp_path):
    out = tmp_path / "taken"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    with pytest.raises(SystemExit):
        main(["--out", str(out), "--n", "2", "--defect-ratio", "0", "--seed", "0"])
    assert (out / "keep.txt").read_text() == "mine"
    assert sorted(p.name for p in out.iterdir()) == ["keep.txt"]


def test_generate_refuses_seeds_that_reach_the_evaluation_scenes(tmp_path):
    with pytest.raises(ValueError, match="evaluation"):
        generate(tmp_path / "d", n=1, defect_ratio=0.0, seed=10)
