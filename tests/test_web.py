import json

import pytest
from fastapi.testclient import TestClient

from minivla.dataset_io import write_dataset
from minivla.quality.run import run_checks
from minivla.quality.web import create_app
from tests.conftest import make_episode
from tests.test_checks import TH


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "raw"
    episodes = [make_episode(seed=i, lifted=(i != 2)) for i in range(4)]
    write_dataset(episodes, root, fps=30, task="t")
    run_checks(root, TH)
    return root


@pytest.fixture
def client(data_root):
    return TestClient(create_app(data_root))


def test_list_returns_all_episodes(client):
    rows = client.get("/api/episodes").json()
    assert [row["episode_index"] for row in rows] == [0, 1, 2, 3]
    assert rows[2]["passed"] is False and rows[2]["reasons"] == ["task_failed"]
    assert all(row["overridden"] is False for row in rows)


def test_detail_has_metrics_and_series(client):
    detail = client.get("/api/episodes/1").json()
    assert detail["episode_index"] == 1 and detail["fps"] == 30
    assert detail["metrics"]["length"] == 120
    assert len(detail["series"]["state"]) == 120 and len(detail["series"]["state"][0]) == 6
    assert len(detail["series"]["action"]) == 120


def test_video_returns_mp4(client):
    response = client.get("/api/episodes/0/video")
    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert len(response.content) > 1000


def test_override_persists_and_shows_in_list(client, data_root):
    assert client.post("/api/episodes/2/override", json={"passed": True}).status_code == 200
    row = client.get("/api/episodes").json()[2]
    assert row["overridden"] is True and row["passed"] is False and row["final_passed"] is True
    assert json.loads((data_root / "overrides.json").read_text()) == {"2": True}
    # a new app instance (a restart) still sees it
    assert TestClient(create_app(data_root)).get("/api/episodes").json()[2]["overridden"] is True


def test_override_null_restores_automatic_verdict(client, data_root):
    client.post("/api/episodes/2/override", json={"passed": True})
    client.post("/api/episodes/2/override", json={"passed": None})
    row = client.get("/api/episodes").json()[2]
    assert row["overridden"] is False and row["final_passed"] is False
    assert json.loads((data_root / "overrides.json").read_text()) == {}


def test_unknown_episode_returns_404(client):
    assert client.get("/api/episodes/999").status_code == 404
    assert client.get("/api/episodes/999/video").status_code == 404


def test_override_unknown_episode_returns_404(client, data_root):
    assert client.post("/api/episodes/999/override", json={"passed": True}).status_code == 404
    assert not (data_root / "overrides.json").exists()


def test_index_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200 and "text/html" in response.headers["content-type"]


def test_app_refuses_a_dataset_that_was_never_checked(tmp_path):
    root = tmp_path / "unchecked"
    write_dataset([make_episode()], root, fps=30, task="t")
    with pytest.raises(FileNotFoundError):
        create_app(root)
