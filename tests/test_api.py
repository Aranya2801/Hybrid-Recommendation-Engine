import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    empty = tmp_path_factory.mktemp("nodata")
    monkeypatch_module.setenv("DATA_DIR", str(empty))
    monkeypatch_module.setenv("MODEL_PATH", str(empty / "none.pkl"))
    import importlib

    import api.app as appmod
    importlib.reload(appmod)
    with TestClient(appmod.app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and "synthetic" in r["model"]


def test_recommend_and_explain(client):
    r = client.get("/recommend", params={"user_id": 0, "k": 5, "explain_items": True}).json()
    assert len(r["items"]) == 5
    assert all("why" in it for it in r["items"])
    item = r["items"][0]["item_id"]
    e = client.get("/explain", params={"user_id": 0, "item_id": item}).json()
    assert e["item_id"] == item and e["contributions"]


def test_similar_trending(client):
    assert len(client.get("/similar", params={"item_id": 1, "k": 3}).json()["similar"]) == 3
    assert len(client.get("/trending", params={"k": 4}).json()["items"]) == 4


def test_feedback_changes_weights(client):
    before = client.get("/recommend", params={"user_id": 1}).json()["weights"]
    item = client.get("/recommend", params={"user_id": 1}).json()["items"][0]["item_id"]
    after = client.post("/feedback", json={"user_id": 1, "item_id": item, "clicked": True}).json()["weights"]
    assert after != before


def test_unknown_ids(client):
    assert client.get("/recommend", params={"user_id": 99999}).status_code == 404
