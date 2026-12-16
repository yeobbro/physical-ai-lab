import numpy as np
import pytest

from minivla.dataset_io import read_episodes, write_dataset
from minivla.subset import take_first
from tests.conftest import make_episode


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("sub") / "full"
    write_dataset([make_episode(seed=i) for i in range(3)], root, fps=30, task="t")
    return root


def test_take_first_keeps_the_first_n_episodes_in_order(small_dataset, tmp_path):
    assert take_first(small_dataset, tmp_path / "s", 2) == 2
    kept = list(read_episodes(tmp_path / "s"))
    original = list(read_episodes(small_dataset))
    assert len(kept) == 2
    assert np.array_equal(kept[1][1].actions, original[1][1].actions)


def test_take_first_refuses_zero_or_more_than_exists(small_dataset, tmp_path):
    for n in (0, 99):
        with pytest.raises(ValueError):
            take_first(small_dataset, tmp_path / f"s{n}", n)


def test_take_first_refuses_existing_out(small_dataset, tmp_path):
    (tmp_path / "s").mkdir()
    with pytest.raises(FileExistsError):
        take_first(small_dataset, tmp_path / "s", 1)
