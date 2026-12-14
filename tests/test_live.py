import time

from fastapi.testclient import TestClient

from colony.api.app import create_app
from colony.api.live import LiveColony
from colony.engine import interventions as iv
from colony.engine.chronicle import Chronicle
from colony.season import open_season


def wait_for(predicate, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_live_colony_keeps_turning_and_takes_queued_interventions(tmp_path):
    db = tmp_path / "live.db"
    live = LiveColony(db, turn_seconds=0.01).start()
    try:
        assert wait_for(lambda: live.turns >= 3)
        live.submit(lambda w: iv.whisper(w, "mira", "Look north."))
        tl = Chronicle(db).timeline("main")
        assert wait_for(lambda: any(s.event.type == "whisper" for s in tl.events()))
        status = live.status()
        assert status["mode"] == "live" and status["mind"] == "instinct"
    finally:
        live.stop()


def test_api_queues_interventions_into_the_live_season(tmp_path):
    db = tmp_path / "live.db"
    live = LiveColony(db, turn_seconds=0.01).start()
    try:
        client = TestClient(create_app(db, live=live))
        assert client.get("/api/runtime").json()["mode"] == "live"
        r = client.post("/api/interventions", json={"kind": "aurora"})
        assert r.json() == {"queued": True, "type": "weather"}
        assert (
            client.post(
                "/api/interventions", json={"kind": "whisper", "to": "ghost", "text": "x"}
            ).status_code
            == 400
        )
        assert wait_for(
            lambda: any(e["type"] == "weather" for e in client.get("/api/events").json()["events"])
        )

        fork = client.post("/api/fork", json={"name": "alt", "seq": 3, "run": True}).json()
        assert fork["running"] is True
        assert wait_for(lambda: live.timeline == "alt")
    finally:
        live.stop()


def test_thoughts_carry_how_they_were_made(tmp_path):
    season = open_season(tmp_path / "c.db")
    events = season.turn()
    thoughts = [s.event for s in events if s.event.type == "thought"]
    assert thoughts and all(t.model == "instinct" for t in thoughts)
    assert all(isinstance(t.recalled, list) for t in thoughts)


def test_interview_answers_from_memory_without_keys(tmp_path):
    db = tmp_path / "c.db"
    list(open_season(db).run(sols=0.1))
    client = TestClient(create_app(db))
    r = client.post("/api/colonists/ada/ask", json={"question": "Why did Kai's patch fail?"})
    body = r.json()
    assert r.status_code == 200 and body["model"] == "memory"
    assert body["recalled"] and "Sol" in body["answer"]
    assert client.post("/api/colonists/ghost/ask", json={"question": "hi"}).status_code == 404


def test_feed_entries_include_the_raw_event(tmp_path):
    db = tmp_path / "c.db"
    list(open_season(db).run(sols=0.1))
    client = TestClient(create_app(db))
    feed = client.get("/api/events", params={"limit": 3}).json()
    assert len(feed["events"]) == 3 and feed["last"] >= feed["events"][-1]["seq"]
    assert all("event" in e and e["event"]["type"] == e["type"] for e in feed["events"])
