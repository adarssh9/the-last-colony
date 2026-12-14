"""Running a season: open a timeline, give the colonists minds, let time pass.

A recorded season can continue the current timeline, restart the colony as a
new era, or rewind to an earlier sol and let history go another way. Every
season is written into the chronicle's ledger with what it cost and produced.
"""

from __future__ import annotations

import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from .agents.graph import Colony, build_graph
from .agents.memory import MemoryBank
from .agents.minds import LLMMind, Mind, RuleMind
from .engine.chronicle import Chronicle, Stored, Timeline
from .engine.models import WorldState
from .engine.planet import LABELS
from .engine.world import seed_world
from .narrate import line, plain

Action = Literal["continue", "restart", "rewind"]
HIGHLIGHTS = {
    "proposal_made",
    "proposal_resolved",
    "discovery",
    "child_born",
    "colonist_died",
    "colonist_joined",
    "came_of_age",
    "artifact_found",
    "whisper",
    "earth_message",
    "meteor_shower",
    "quake",
    "weather",
    "breakdown",
    "structure_completed",
    "expedition_left",
    "expedition_returned",
    "fell_ill",
    "quarrel",
    "earth_standing",
}


@dataclass
class Season:
    chronicle: Chronicle
    timeline: Timeline
    colony: Colony
    graph: object

    def turn(self) -> list[Stored]:
        """Run one turn of the graph and return the events it recorded."""
        before = self.timeline.head.seq
        self.graph.invoke(
            {},
            config={"configurable": {"thread_id": self.timeline.name}},
            context=self.colony,
        )
        return self.timeline.events(since=before)

    def clock(self) -> float:
        head = self.timeline.head
        return head.sol + head.hour / 24

    def run(
        self,
        sols: float,
        on_event: Callable[[Stored], None] | None = None,
        deadline: float | None = None,
    ) -> Iterator[Stored]:
        """Let `sols` pass, or stop at `deadline` (a time.monotonic() value)."""
        end = self.clock() + sols
        while self.clock() < end:
            if deadline is not None and time.monotonic() >= deadline:
                return
            for stored in self.turn():
                if on_event:
                    on_event(stored)
                yield stored


def choose_mind(offline: bool) -> Mind:
    if offline:
        return RuleMind()
    mind = LLMMind()
    if not mind.router.available():
        raise SystemExit(
            "No provider key found. Add GROQ_API_KEY, GOOGLE_API_KEY or OPENROUTER_API_KEY "
            "to .env, or run with --offline to use instinct only."
        )
    return mind


def open_season(
    db: str | Path = ":memory:",
    timeline: str | None = None,
    mind: Mind | None = None,
    seed: int = 214,
    hours_per_turn: float = 1.0,
    chronicle: Chronicle | None = None,
    checkpoints: bool = True,
    planet: bool = True,
) -> Season:
    chronicle = chronicle or Chronicle(db)
    timeline = timeline or chronicle.current
    try:
        tl = chronicle.timeline(timeline)
    except KeyError:
        tl = chronicle.create(timeline, seed_world(seed))

    memory = MemoryBank()
    memory.seed(seed_world(tl.head.seed))
    memory.catch_up(tl)  # memory is rebuilt from history on every start

    if str(db) == ":memory:" or not checkpoints:
        saver = InMemorySaver()
    else:
        graph_db = Path(db).with_suffix(".graph.db")
        saver = SqliteSaver(sqlite3.connect(str(graph_db), check_same_thread=False))

    colony = Colony(
        timeline=tl,
        memory=memory,
        mind=mind or RuleMind(),
        hours_per_turn=hours_per_turn,
        planet=planet,
    )
    return Season(chronicle, tl, colony, build_graph(saver))


def _free_name(chronicle: Chronicle, base: str) -> str:
    names = {t["name"] for t in chronicle.timelines()}
    if base not in names:
        return base
    n = 2
    while f"{base}-{n}" in names:
        n += 1
    return f"{base}-{n}"


def prepare_timeline(
    chronicle: Chronicle,
    action: Action = "continue",
    rewind_to_sol: int | None = None,
    seed: int | None = None,
) -> Timeline:
    """Pick (or make) the timeline a season writes to, and make it current.

    continue: the current timeline (founded from the seed world if empty).
    restart:  a new era, a fresh colony on its own timeline. Old eras stay.
    rewind:   a fork of the current timeline from the start of `rewind_to_sol`.
    """
    current = chronicle.current
    names = {t["name"] for t in chronicle.timelines()}
    if action == "continue":
        if current in names:
            tl = chronicle.timeline(current)
        else:
            tl = chronicle.create(current, seed_world(214 if seed is None else seed))
    elif action == "restart":
        n = 2
        while f"era-{n}" in names:
            n += 1
        tl = chronicle.create(f"era-{n}", seed_world(seed if seed is not None else 214 + n))
    elif action == "rewind":
        if rewind_to_sol is None:
            raise ValueError("rewind needs the sol to go back to")
        src = chronicle.timeline(current)
        at = src.sol_start(rewind_to_sol)
        base = f"{src.name.split('-sol')[0]}-sol{rewind_to_sol}"
        tl = chronicle.fork(src.name, at.seq, _free_name(chronicle, base))
    else:
        raise ValueError(f"unknown action {action!r}")
    chronicle.set_current(tl.name)
    return tl


@dataclass
class SeasonResult:
    id: int
    timeline: str
    action: str
    mind: str
    start: WorldState
    end: WorldState
    events: list[Stored]
    seconds: float
    planned_sols: float
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        start = self.start.sol + self.start.hour / 24
        return self.end.sol + self.end.hour / 24 >= start + self.planned_sols - 1e-6


def _generation(world: WorldState, cid: str) -> int:
    """Founders are generation 1; a child is one more than its older parent."""
    c = world.colonists.get(cid)
    if c is None or not c.parents:
        return 1
    return 1 + max(_generation(world, p) for p in c.parents)


def season_stats(
    events: list[Stored], start: WorldState, end: WorldState, mind: Mind, seconds: float
) -> dict[str, Any]:
    """What a season produced and what it cost, for the ledger and the summary."""
    types = Counter(s.event.type for s in events)
    thoughts = [s.event for s in events if s.event.type == "thought"]
    served = Counter(t.model for t in thoughts if t.model and t.model != "instinct")
    highlights = []
    for s in events:
        if s.event.type in HIGHLIGHTS:
            entry = line(end, s)
            if entry:
                highlights.append(plain(entry, end))
    router = getattr(mind, "router", None)
    keys = router.stats() if router else {}
    attempts = [k for chain in keys.values() for k in chain]
    r = end.resources
    living = end.living()
    return {
        "events": len(events),
        "types": dict(types),
        "thoughts": len(thoughts),
        "model_calls": sum(served.values()),  # colonist turns a model answered
        "calls": sum(k["calls"] for k in attempts),  # every answered call, reflections too
        "failed": sum(k["failures"] for k in attempts),  # each retried on another key
        "tokens": sum(t.tokens or 0 for t in thoughts),
        "fallbacks": sum(1 for t in thoughts if t.fallback),
        "served": dict(served),
        "keys": keys,
        "seconds": round(seconds, 1),
        "from": start.stamp,
        "to": end.stamp,
        "alive": len(living),
        "generations": len({_generation(end, c.id) for c in living}),
        "born": [c.short for c in end.colonists.values() if c.id not in start.colonists],
        "died": [
            c.short
            for c in end.colonists.values()
            if not c.alive and c.id in start.colonists and start.colonists[c.id].alive
        ],
        "discoveries": [d for d in end.discoveries if d not in start.discoveries],
        "planet": [
            LABELS.get(e.kind, e.kind)
            for e in (s.event for s in events)
            if e.type == "planet_stirred"
        ],
        "resources": {
            "oxygen": round(r.oxygen),
            "food": round(r.food),
            "water": round(r.water),
            "power": round(r.power),
            "morale": round(r.morale),
            "materials": round(r.materials),
        },
        "earth": round(end.earth.standing),
        "rules": list(end.rules),
        "built": [
            b.name for b in end.buildings.values() if b.built and not start.buildings[b.id].built
        ]
        if all(bid in start.buildings for bid in end.buildings)
        else [],
        "highlights": highlights[-40:],
    }


def record_season(
    db: str | Path,
    sols: float,
    mind: Mind,
    action: Action = "continue",
    rewind_to_sol: int | None = None,
    seed: int | None = None,
    note: str = "",
    max_minutes: float | None = None,
    hours_per_turn: float = 1.0,
    on_event: Callable[[Season, Stored], None] | None = None,
    chronicle: Chronicle | None = None,
    planet: bool = True,
) -> SeasonResult:
    """Record one season into the chronicle and write it into the ledger."""
    chronicle = chronicle or Chronicle(db)
    tl = prepare_timeline(chronicle, action, rewind_to_sol, seed)
    season_id = chronicle.begin_season(tl.name, mind.name, note)
    season = open_season(
        db,
        tl.name,
        mind=mind,
        hours_per_turn=hours_per_turn,
        chronicle=chronicle,
        checkpoints=False,  # turn bookkeeping is rebuilt; the chronicle is the record
        planet=planet,
    )
    start = tl.head
    t0 = time.monotonic()
    deadline = t0 + max_minutes * 60 if max_minutes is not None else None
    events: list[Stored] = []
    try:
        for stored in season.run(sols, deadline=deadline):
            events.append(stored)
            if on_event:
                on_event(season, stored)
    finally:
        end = tl.head
        seconds = time.monotonic() - t0
        stats = season_stats(events, start, end, mind, seconds)
        chronicle.end_season(season_id, stats)
    return SeasonResult(
        season_id, tl.name, action, mind.name, start, end, events, seconds, sols, stats
    )


def _planet_row(stirs: list[str]) -> str:
    if not stirs:
        return "stayed quiet"
    times = "once" if len(stirs) == 1 else f"{len(stirs)} times"
    return f"stirred {times}: " + ", ".join(stirs)


def _duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


def summary_markdown(result: SeasonResult, run_url: str | None = None) -> str:
    """A season report for the GitHub job summary and the release notes."""
    st = result.stats
    how = "language models" if st.get("model_calls") else "instinct (no model calls)"
    lines = [
        f"## Season {result.id} · {st['from']} → {st['to']} · timeline `{result.timeline}`",
        "",
        f"Recorded with {how} in {_duration(result.seconds)}: {st['events']} events, "
        f"{st['thoughts']} thoughts.",
    ]
    if result.action != "continue":
        lines.append(f"This season began with **{result.action}**.")
    if not result.finished:
        lines.append(
            "Stopped at the time limit before every planned sol was recorded; "
            "the next season picks up from here."
        )
    r = st["resources"]
    rows = [
        ("Alive", f"{st['alive']} colonists, {st['generations']} generation(s)"),
        ("Born", ", ".join(st["born"]) or "nobody"),
        ("Died", ", ".join(st["died"]) or "nobody"),
        ("Discoveries", ", ".join(st["discoveries"]) or "none"),
        ("The planet", _planet_row(st.get("planet", []))),
        (
            "Resources at the end",
            f"O2 {r['oxygen']}% · food {r['food']}% · water {r['water']}% · "
            f"power {r['power']}% · morale {r['morale']}% · materials {r.get('materials', 0)}%",
        ),
        ("Built", ", ".join(st.get("built", [])) or "nothing new"),
        ("Rules in force", ", ".join(st.get("rules", [])) or "none"),
        ("Earth's trust", f"{st.get('earth', 55)}/100"),
    ]
    lines += ["", "| | |", "|---|---|", *[f"| {k} | {v} |" for k, v in rows]]
    if st["highlights"]:
        lines += ["", "### What happened", ""]
        lines += [f"- {h}" for h in st["highlights"][-15:]]
    if st["keys"]:
        lines += [
            "",
            "### Model calls",
            "",
            f"Models answered {st['model_calls']} colonist turns "
            f"({st['tokens']:,} tokens); {st['fallbacks']} fell back to instinct. "
            f"Counting reflections, the keys answered {st.get('calls', 0)} calls; "
            f"{st.get('failed', 0)} more failed and went to another key.",
            "",
            "| Chain | Key | Served | Failed |",
            "|---|---|---|---|",
        ]
        for chain, keys in st["keys"].items():
            for k in keys:
                lines.append(f"| {chain} | {k['key']} | {k['calls']} | {k['failures']} |")
    if run_url:
        lines += ["", f"Recorded by [this workflow run]({run_url})."]
    return "\n".join(lines) + "\n"
