import pytest
from fastapi.testclient import TestClient

from colony.api.app import create_app
from colony.season import open_season


@pytest.fixture
def client(tmp_path):
    db = tmp_path / "colony.db"
    list(open_season(db).run(sols=0.4))
    return TestClient(create_app(db))


def test_state_and_events(client):
    state = client.get("/api/state").json()
    assert state["sol"] >= 214 and state["seq"] > 0 and not state["replay"]
    feed = client.get("/api/events", params={"since": 0}).json()
    kinds = {e["kind"] for e in feed["events"]}
    assert "thought" in kinds and feed["head"] == state["seq"]


def test_replay_is_marked(client):
    past = client.get("/api/state", params={"seq": 3}).json()
    assert past["seq"] == 3 and past["replay"]


def test_whisper_then_memory(client):
    r = client.post(
        "/api/interventions", json={"kind": "whisper", "to": "mira", "text": "Look north."}
    )
    assert r.status_code == 200 and r.json()["entry"]["kind"] == "whisper"
    mem = client.get("/api/colonists/mira/memories").json()
    assert any("Look north" in m["text"] for m in mem["memories"])
    kai = client.get("/api/colonists/kai/memories").json()
    assert not any("Look north" in m["text"] for m in kai["memories"])


def test_bad_requests(client):
    assert client.post("/api/interventions", json={"kind": "nuke"}).status_code == 400
    assert (
        client.post(
            "/api/interventions", json={"kind": "whisper", "to": "ghost", "text": "hi"}
        ).status_code
        == 400
    )
    assert client.get("/api/state", params={"timeline": "nope"}).status_code == 404


def test_fork_and_stream(client):
    r = client.post("/api/fork", json={"name": "what-if", "seq": 5})
    assert r.status_code == 200
    names = [t["name"] for t in client.get("/api/timelines").json()]
    assert "what-if" in names
    with client.stream("GET", "/api/stream", params={"once": True}) as resp:
        body = "".join(resp.iter_text())
    assert body.startswith("id: ") and "data: " in body


def test_recordings_can_refuse_interventions(tmp_path):
    app = create_app(tmp_path / "r.db", allow_interventions=False)
    c = TestClient(app)
    assert c.post("/api/interventions", json={"kind": "rain"}).status_code == 403
