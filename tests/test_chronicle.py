import pytest

from colony.engine import interventions as iv
from colony.engine import seed_world
from colony.engine.chronicle import Chronicle
from colony.engine.events import Discovery
from colony.engine.physics import simulate


def run(timeline, hours):
    _, events = simulate(timeline.head, hours)
    timeline.record_all(events)


def test_replay_matches_the_live_state():
    chron = Chronicle()
    main = chron.create("main", seed_world())
    run(main, 10)
    main.record(iv.meteor_shower(main.head))
    main.record(Discovery(by="ilya", key="algae", title="Algae can breathe for us"))
    run(main, 30)

    live = main.head
    rebuilt = main.state_at(live.seq)
    assert rebuilt == live


def test_any_past_sol_can_be_rebuilt():
    chron = Chronicle()
    main = chron.create("main", seed_world())
    run(main, 60)
    past = main.state_at_sol(215)
    assert past.sol == 215
    assert past.seq < main.head.seq
    assert main.state_at_sol(214).sol == 214
    assert main.state_at_sol(999) == main.head


def test_fork_shares_history_then_diverges():
    chron = Chronicle()
    main = chron.create("main", seed_world())
    run(main, 8)
    fork_point = main.head.seq
    run(main, 8)
    main.record(iv.quake(main.head))

    alt = chron.fork("main", fork_point, "what-if")
    assert alt.head == main.state_at(fork_point)
    alt.record(iv.rain(alt.head))
    run(alt, 8)

    assert alt.head.weather != main.head.weather or alt.head.resources != main.head.resources
    assert [s.seq for s in alt.events()][:fork_point] == list(range(1, fork_point + 1))
    assert all(s.event.type != "quake" for s in alt.events())
    assert alt.state_at(alt.head.seq) == alt.head


def test_history_survives_a_restart(tmp_path):
    path = tmp_path / "colony.db"
    chron = Chronicle(path)
    main = chron.create("main", seed_world())
    run(main, 5)
    head = main.head

    reopened = Chronicle(path).timeline("main")
    assert reopened.head == head


def test_milestones_and_bad_forks():
    chron = Chronicle()
    main = chron.create("main", seed_world())
    main.record(iv.aurora(main.head))
    assert [m["type"] for m in main.milestones()] == ["weather"]
    with pytest.raises(ValueError):
        chron.fork("main", 999, "nope")
