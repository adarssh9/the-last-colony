import json
import re

from colony.agents.minds import RuleMind
from colony.engine import interventions as iv
from colony.engine.chronicle import Chronicle
from colony.replay import QUESTIONS, build, inline, write_site
from colony.season import record_season


def recorded(sols=1.5):
    ch = Chronicle()
    record_season(":memory:", sols, RuleMind(), chronicle=ch)
    return ch


def test_every_entry_once_in_order():
    ch = recorded()
    tl = ch.timeline("main")
    bundle = build(ch)
    m = bundle["manifest"]
    seqs = [e["seq"] for s in m["sols"] for e in bundle["files"][s["file"]]["events"]]
    assert seqs == sorted(seqs) and len(seqs) == len(set(seqs))
    spoken = {s.seq for s in tl.events() if s.event.type == "spoke"}
    assert spoken <= set(seqs)
    assert m["head"]["seq"] == tl.head.seq and m["head_state"]["seq"] == tl.head.seq
    assert [s["sol"] for s in m["sols"]] == sorted({s.sol for s in tl.events()})


def test_states_match_the_chronicle():
    ch = recorded()
    tl = ch.timeline("main")
    bundle = build(ch)
    for s in bundle["manifest"]["sols"]:
        chunk = bundle["files"][s["file"]]
        assert chunk["states"][0]["seq"] == s["first"] - 1
        for state in chunk["states"]:
            truth = tl.state_at(state["seq"]).model_dump(mode="json")
            assert {k: v for k, v in state.items() if k != "stamp"} == truth


def test_fork_replay_carries_its_history():
    ch = recorded()
    record_season(":memory:", 0.5, RuleMind(), action="rewind", rewind_to_sol=215, chronicle=ch)
    m = build(ch)["manifest"]
    assert m["timeline"] == "main-sol215" and m["sols"][0]["first"] == 1
    assert len(m["seasons"]) == 2 and m["runtime"]["mode"] == "replay"


def test_interviews_and_memories_need_no_model():
    m = build(recorded())["manifest"]
    assert set(m["interviews"]["kai"]) == set(QUESTIONS)
    answer = m["interviews"]["kai"][QUESTIONS[0]]
    assert answer["model"] == "memory" and answer["answer"]
    assert m["memories"]["mira"]["memories"]


def test_inline_survives_hostile_text(tmp_path):
    ch = recorded(0.25)
    tl = ch.timeline("main")
    tl.record(iv.whisper(tl.head, "mira", "</script><script>alert(1)</script>"))
    bundle = build(ch)
    html = inline("<html><head><title>x</title></head><body></body></html>", bundle)
    tag = re.search(r'id="replay-bundle">(.*?)</script>', html, re.S)
    assert html.count("</script>") == 1
    back = json.loads(tag.group(1))
    texts = [e["text"] for f in back["files"].values() for e in f["events"]]
    assert "</script><script>alert(1)</script>" in texts

    paths = write_site(bundle, tmp_path / "site")
    assert (tmp_path / "site" / ".nojekyll").exists()
    assert all(p.exists() for p in paths)
