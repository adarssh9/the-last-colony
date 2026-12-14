"""Running a season: open a timeline, give the colonists minds, let time pass."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from .agents.graph import Colony, build_graph
from .agents.memory import MemoryBank
from .agents.minds import LLMMind, Mind, RuleMind
from .engine.chronicle import Chronicle, Stored, Timeline
from .engine.world import seed_world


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

    def run(
        self, sols: float, on_event: Callable[[Stored], None] | None = None
    ) -> Iterator[Stored]:
        def now() -> float:
            return self.timeline.head.sol + self.timeline.head.hour / 24

        end = now() + sols
        while now() < end:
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
    timeline: str = "main",
    mind: Mind | None = None,
    seed: int = 214,
    hours_per_turn: float = 1.0,
) -> Season:
    chronicle = Chronicle(db)
    try:
        tl = chronicle.timeline(timeline)
    except KeyError:
        tl = chronicle.create(timeline, seed_world(seed))

    memory = MemoryBank()
    memory.seed(seed_world(seed))
    memory.catch_up(tl)  # memory is rebuilt from history on every start

    if str(db) == ":memory:":
        saver = InMemorySaver()
    else:
        graph_db = Path(db).with_suffix(".graph.db")
        saver = SqliteSaver(sqlite3.connect(str(graph_db), check_same_thread=False))

    colony = Colony(
        timeline=tl, memory=memory, mind=mind or RuleMind(), hours_per_turn=hours_per_turn
    )
    return Season(chronicle, tl, colony, build_graph(saver))
