"""One colony turn as a LangGraph graph.

    perceive ─► think (one Send per awake agent) ─► act ─► remember ─► planet ─► advance
        └───────────── nobody awake ─────────────────────────────────────┘

- perceive: turn new events into memories and decide who wakes up. Waking is
  event-driven (a whisper, an open vote, a broken building) and capped, which
  is what keeps the token bill small.
- think: each awake agent recalls memories and asks its mind for a turn. If
  the model fails or the budget is spent, instinct takes over.
- act: the engine validates every intent, records the events and settles votes.
- remember: memories catch up; agents occasionally reflect.
- planet: the storyteller may make something happen if the colony has been
  calm too long (engine/planet.py). It is seeded, so replays never re-roll.
- advance: physics moves the world forward.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from ..engine.chronicle import Stored, Timeline
from ..engine.council import birth, tally
from ..engine.events import Reflected
from ..engine.intents import AgentTurn, resolve
from ..engine.intents import think as thought_event
from ..engine.models import Role, WorldState
from ..engine.physics import simulate
from ..engine.planet import stir
from .memory import MemoryBank
from .minds import Mind, RuleMind

MAX_AWAKE = 4
VOTE_WINDOW = 60  # events after which an open proposal is settled with the votes it has
REFLECT_EVERY = 8  # an agent reflects every this many turns it is awake


def collect(current: list | None, new: list | None) -> list:
    """List reducer; sending None clears it at the start of a turn."""
    if new is None:
        return []
    return [*(current or []), *new]


def merge(current: dict | None, new: dict | None) -> dict:
    return {**(current or {}), **(new or {})}


class TurnState(TypedDict, total=False):
    turn: int
    seen: int
    awake: list[str]
    decisions: Annotated[list[dict], collect]
    last_reflection: Annotated[dict[str, int], merge]


@dataclass
class Colony:
    """Everything a turn needs that is not graph state: the runtime context."""

    timeline: Timeline
    memory: MemoryBank
    mind: Mind
    instinct: Mind = field(default_factory=RuleMind)
    hours_per_turn: float = 1.0
    max_awake: int = MAX_AWAKE
    planet: bool = True  # False: only visitors make things happen


ALL_WAKE = {
    "meteor_shower",
    "quake",
    "weather",
    "breakdown",
    "creature_arrived",
    "artifact_found",
    "colonist_died",
    "child_born",
    "resource_alarm",
    "colonist_joined",
    "discovery",
    "proposal_resolved",
}


def wake(world: WorldState, new: list[Stored], turn: int, cap: int) -> list[str]:
    """Who gets to think this turn, most urgent first."""
    score: dict[str, float] = defaultdict(float)
    living = sorted(c.id for c in world.living())
    for s in new:
        e = s.event
        if e.type == "whisper":
            score[e.to] += 5
        elif e.type == "spoke" and e.channel == "private" and e.to:
            score[e.to] += 4
        elif e.type == "spoke":
            for cid in living:
                if cid != e.speaker:
                    score[cid] += 0.6
        elif e.type == "earth_message":
            if e.kind == "letter" and e.to:
                score[e.to] += 4
            else:
                for cid in living:
                    score[cid] += 2
        elif e.type in ALL_WAKE:
            for cid in living:
                score[cid] += 2
    for p in world.proposals.values():
        if p.status == "open":
            for c in world.voters():
                if c.id not in p.votes:
                    score[c.id] += 3
    damaged = any(
        b.built and b.health < 99.5 and not b.repairing_by for b in world.buildings.values()
    )
    for c in world.living():
        if damaged and c.role == Role.ENGINEER:
            score[c.id] += 2.5
    if living:
        score[living[turn % len(living)]] += 1.2  # someone always gets a moment to think
    ranked = sorted((cid for cid in score if cid in living), key=lambda cid: (-score[cid], cid))
    return [cid for cid in ranked if score[cid] >= 1][:cap]


def _query(world: WorldState, agent_id: str) -> str:
    parts = [p.title for p in world.proposals.values() if p.status == "open"]
    parts += [b.name for b in world.buildings.values() if b.built and b.health < 80]
    r = world.resources
    parts += [name for name in ("oxygen", "food", "water", "power") if getattr(r, name) < 40]
    return " ".join(parts) or world.colonists[agent_id].role.value


def perceive(state: TurnState, runtime: Runtime[Colony]) -> dict[str, Any]:
    ctx = runtime.context
    ctx.memory.catch_up(ctx.timeline)
    world = ctx.timeline.head
    turn = state.get("turn", 0)
    seen = state.get("seen")
    if seen is None:  # a fresh graph on old history: only what came after the last time step
        recent = ctx.timeline.events(since=max(0, world.seq - 60))
        steps = [s.seq for s in recent if s.event.type == "time_passed"]
        seen = steps[-1] if steps else max(0, world.seq - 60)
    new = ctx.timeline.events(since=seen)
    return {
        "awake": wake(world, new, turn, ctx.max_awake),
        "seen": world.seq,
        "turn": turn + 1,
        "decisions": None,
    }


def route(state: TurnState) -> list[Send] | str:
    return [Send("think", {"agent": a}) for a in state.get("awake", [])] or "planet"


def think(payload: dict, runtime: Runtime[Colony]) -> dict[str, Any]:
    ctx = runtime.context
    world = ctx.timeline.head
    agent = world.colonists[payload["agent"]]
    recalled = ctx.memory.recall(agent, _query(world, agent.id), world)
    recent = ctx.memory.recent(agent.id, 6)
    refused = [m for m in ctx.memory.recent(agent.id, 40) if m.text.startswith("I couldn't")][-3:]
    recent = refused + [m for m in recent if m not in refused]
    fallback = None
    try:
        decision = ctx.mind.decide(agent, world, recalled, recent)
    except Exception as exc:  # any model failure falls back to instinct
        fallback = f"{type(exc).__name__}: {str(exc)[:160]}"
        decision = ctx.instinct.decide(agent, world, recalled, recent)
    return {
        "decisions": [
            {
                "agent": agent.id,
                "turn": decision.turn.model_dump(mode="json"),
                "model": decision.model,
                "tokens": decision.tokens,
                "recalled": [(m.sol, m.text, m.score) for m in recalled],
                "fallback": fallback,
            }
        ]
    }


def act(state: TurnState, runtime: Runtime[Colony]) -> dict[str, Any]:
    tl = runtime.context.timeline
    order = {cid: i for i, cid in enumerate(state.get("awake", []))}
    for d in sorted(state.get("decisions", []), key=lambda d: order.get(d["agent"], 99)):
        who, turn = d["agent"], AgentTurn.model_validate(d["turn"])
        if turn.thought:
            how = {k: d.get(k) for k in ("model", "tokens", "recalled", "fallback")}
            tl.record(thought_event(who, turn.thought, **how))
        for intent in turn.intents:
            for event in resolve(tl.head, who, intent):
                tl.record(event)
    for pid, p in list(tl.head.proposals.items()):
        if p.status != "open":
            continue
        stale = tl.head.seq - int(pid.lstrip("p") or 0) > VOTE_WINDOW
        result = tally(tl.head, pid, force=stale)
        if result is None:
            continue
        tl.record(result)
        if result.approved and p.effect.kind == "child":
            tl.record(birth(tl.head, p.effect.parents))
    return {}


def remember(state: TurnState, runtime: Runtime[Colony]) -> dict[str, Any]:
    ctx = runtime.context
    ctx.memory.catch_up(ctx.timeline)
    turn, last = state.get("turn", 0), state.get("last_reflection", {})
    updates: dict[str, int] = {}
    for d in state.get("decisions", []):
        who = d["agent"]
        if turn - last.get(who, 0) < REFLECT_EVERY:
            continue
        world = ctx.timeline.head
        agent = world.colonists[who]
        memories = ctx.memory.recall(agent, "what matters most to me", world, k=5)
        try:
            text = ctx.mind.reflect(agent, memories)
        except Exception:
            text = ctx.instinct.reflect(agent, memories)
        if text:
            ctx.timeline.record(Reflected(colonist=who, text=text))
        updates[who] = turn
    ctx.memory.catch_up(ctx.timeline)
    return {"last_reflection": updates}


def planet(state: TurnState, runtime: Runtime[Colony]) -> dict[str, Any]:
    ctx = runtime.context
    if ctx.planet:
        tl = ctx.timeline
        tl.record_all(stir(tl.head, ctx.hours_per_turn, tl.name))
    return {}


def advance(state: TurnState, runtime: Runtime[Colony]) -> dict[str, Any]:
    ctx = runtime.context
    _, events = simulate(ctx.timeline.head, ctx.hours_per_turn)
    ctx.timeline.record_all(events)
    return {}


def build_graph(checkpointer=None):
    g = StateGraph(TurnState, context_schema=Colony)
    g.add_node("perceive", perceive)
    g.add_node("think", think)
    g.add_node("act", act)
    g.add_node("remember", remember)
    g.add_node("planet", planet)
    g.add_node("advance", advance)
    g.add_edge(START, "perceive")
    g.add_conditional_edges("perceive", route, ["think", "planet"])
    g.add_edge("think", "act")
    g.add_edge("act", "remember")
    g.add_edge("remember", "planet")
    g.add_edge("planet", "advance")
    g.add_edge("advance", END)
    return g.compile(checkpointer=checkpointer)
