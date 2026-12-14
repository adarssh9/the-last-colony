import pytest
from fastapi.testclient import TestClient

from colony.agents.minds import RuleMind
from colony.api.app import create_app
from colony.cli import main
from colony.engine.chronicle import Chronicle
from colony.season import prepare_timeline, record_season, summary_markdown


def season(ch, sols, **kw):
    return record_season(":memory:", sols, RuleMind(), chronicle=ch, **kw)


def test_continue_rewind_restart():
    ch = Chronicle()
    first = season(ch, 1.5)
    assert first.timeline == "main" and ch.current == "main" and first.finished
    assert first.stats["events"] == len(first.events) > 0
    ledger = ch.season(first.id)
    assert ledger["end_seq"] == ch.timeline("main").head.seq and ledger["finished"]

    rewound = season(ch, 0.5, action="rewind", rewind_to_sol=215)
    assert rewound.timeline == "main-sol215" and ch.current == "main-sol215"
    assert rewound.start.sol == 214 and rewound.start.hour > 23  # the start of Sol 215
    assert ch.timeline("main").head.seq == ledger["end_seq"]  # the old history is untouched

    again = season(ch, 0.25)
    assert again.timeline == "main-sol215"  # continue follows the current timeline

    era = season(ch, 0.25, action="restart")
    assert era.timeline == "era-2" and era.start.seq == 0 and ch.current == "era-2"

    inherited = [s["id"] for s in ch.timeline("main-sol215").seasons()]
    assert inherited == [first.id, rewound.id, again.id]
    assert [s["id"] for s in ch.timeline("era-2").seasons()] == [era.id]


def test_rewind_needs_a_past_sol():
    ch = Chronicle()
    season(ch, 0.25)
    with pytest.raises(ValueError):
        prepare_timeline(ch, "rewind", rewind_to_sol=400)
    with pytest.raises(ValueError):
        prepare_timeline(ch, "rewind")
    assert prepare_timeline(ch, "rewind", rewind_to_sol=214).head.seq == 0


def test_time_limit_stops_cleanly():
    ch = Chronicle()
    result = season(ch, 2, max_minutes=0)
    assert not result.events and not result.finished
    assert "time limit" in summary_markdown(result)


def test_summary_reads_like_a_report():
    ch = Chronicle()
    result = season(ch, 1)
    md = summary_markdown(result, "https://example.test/run/1")
    assert md.startswith(f"## Season {result.id}")
    assert "| Born |" in md and "instinct" in md and "example.test/run/1" in md


def test_current_survives_reopening(tmp_path):
    db = tmp_path / "colony.db"
    record_season(db, 0.5, RuleMind())
    record_season(db, 0.25, RuleMind(), action="restart")
    assert Chronicle(db).current == "era-2"
    client = TestClient(create_app(db))
    assert client.get("/api/runtime").json()["timeline"] == "era-2"
    assert client.get("/api/state").json()["timeline"] == "era-2"
    assert client.get("/api/state", params={"timeline": "main"}).json()["timeline"] == "main"


def test_cli_season_and_export(tmp_path, capsys):
    db, out, md = str(tmp_path / "c.db"), tmp_path / "site", tmp_path / "s.md"
    main(["--db", db, "season", "--sols", "0.5", "--offline", "--quiet", "--summary", str(md)])
    main(["--db", db, "season", "--sols", "0.25", "--offline", "--rewind-to-sol", "214"])
    main(["--db", db, "timelines"])
    text = capsys.readouterr().out
    assert "* main-sol214 from main" in text and "season 2" in text
    assert md.read_text(encoding="utf-8").startswith("## Season 1")
    main(["--db", db, "export", "--out", str(out)])
    assert (out / "replay.html").exists() and (out / "replay" / "manifest.json").exists()


def test_summary_counts_turns_and_key_calls_separately():
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    from colony.agents.llm import Member, Pool, Router
    from colony.agents.minds import LLMMind
    from colony.config import Settings
    from colony.engine.intents import AgentTurn

    def turn(_messages):
        raw = AIMessage(
            content="", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
        )
        return {"raw": raw, "parsed": AgentTurn(thought="Hold the line."), "parsing_error": None}

    def broken(_messages):
        raise RuntimeError("connection reset")

    fast = Pool([[Member("groq#1", "groq", RunnableLambda(broken)),
                  Member("groq#2", "groq", RunnableLambda(turn))]])  # fmt: skip
    deep = Pool([[Member("gemini#1", "google_genai", RunnableLambda(lambda _m: "A thought."))]])
    router = Router(
        Settings(_env_file=None), chains={("fast", "AgentTurn"): fast, ("deep", "text"): deep}
    )
    result = record_season(":memory:", 0.5, LLMMind(router), chronicle=Chronicle())
    st = result.stats
    thoughts = st["types"]["thought"]
    assert st["model_calls"] == thoughts == fast.members[1].calls  # every turn shows in the table
    assert st["calls"] == thoughts + deep.members[0].calls
    assert st["failed"] == fast.members[0].failures > 0
    md = summary_markdown(result)
    assert f"Models answered {thoughts} colonist turns" in md
    assert f"the keys answered {st['calls']} calls; {st['failed']} more failed and went to" in md
