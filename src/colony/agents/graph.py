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

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from ..engine.chronicle import Stored, Timeline
from ..engine.council import birth, tally
from ..engine.events import Reflected, Woke
from ..engine.intents import AgentTurn, can_treat, resolve
from ..engine.intents import think as thought_event
from ..engine.models import Role, WorldState
from ..engine.physics import simulate
from ..engine.planet import stir
from ..engine.rulebook import depart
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
    "expedition_returned",
    "earth_standing",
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


def urgency(
    world: WorldState, new: list[Stored], turn: int
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """How much each colonist needs to think this turn, and why."""
    score: dict[str, float] = defaultdict(float)
    why: dict[str, list[str]] = defaultdict(list)
    living = sorted(c.id for c in world.present())

    def add(cid: str, points: float, reason: str) -> None:
        score[cid] += points
        if reason not in why[cid]:
            why[cid].append(reason)

    for s in new:
        e = s.event
        if e.type == "whisper":
            add(e.to, 5, "a whisper")
        elif e.type == "spoke" and e.channel == "private" and e.to:
            add(e.to, 4, "a private message")
        elif e.type == "spoke":
            for cid in living:
                if cid != e.speaker:
                    add(cid, 0.6, "someone spoke")
        elif e.type == "earth_message":
            if e.kind == "letter" and e.to:
                add(e.to, 4, "a letter from home")
            else:
                for cid in living:
                    add(cid, 2, "news from Earth")
        elif e.type == "quarrel":
            for cid in living:
                if cid in (e.a, e.b):
                    add(cid, 3, "a quarrel")
                else:
                    add(cid, 1, "a quarrel nearby")
        elif e.type == "fell_ill" and e.colonist in living:
            add(e.colonist, 2, "feeling ill")
        elif e.type in ALL_WAKE:
            for cid in living:
                add(cid, 2, e.type.replace("_", " "))
    for p in world.proposals.values():
        if p.status == "open":
            for c in world.voters():
                if c.id not in p.votes:
                    add(c.id, 3, f"a vote on {p.id}")
    damaged = any(
        b.built and b.health < 99.5 and not b.repairing_by for b in world.buildings.values()
    )
    sick = any(c.ill for c in world.present())
    for c in world.present():
        if damaged and c.role == Role.ENGINEER and not c.ill:
            add(c.id, 2.5, "something needs repair")
        if sick and can_treat(world, c.id) and not c.ill:
            add(c.id, 2.5, "someone needs care")
    if living:
        add(living[turn % len(living)], 1.2, "their turn")  # someone always gets a moment
    return dict(score), dict(why)


def woke(world: WorldState, new: list[Stored], turn: int, cap: int) -> Woke:
    """The routing decision: the most urgent colonists, up to the cap, and why."""
    score, why = urgency(world, new, turn)
    living = {c.id for c in world.present()}
    ranked = sorted((cid for cid in score if cid in living), key=lambda cid: (-score[cid], cid))
    wanted = [cid for cid in ranked if score[cid] >= 1]
    return Woke(
        turn=turn,
        awake=wanted[:cap],
        why={cid: why[cid] for cid in wanted},
        skipped=wanted[cap:],
    )


def wake(world: WorldState, new: list[Stored], turn: int, cap: int) -> list[str]:
    """Who gets to think this turn, most urgent first."""
    return woke(world, new, turn, cap).awake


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
    decision = woke(world, new, turn, ctx.max_awake)
    ctx.timeline.record(decision)
    return {
        "awake": decision.awake,
        "seen": ctx.timeline.head.seq,  # the decision itself is not news next turn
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
    started = time.monotonic()
    try:
        decision = ctx.mind.decide(agent, world, recalled, recent)
    except Exception as exc:  # any model failure falls back to instinct
        fallback = f"{type(exc).__name__}: {str(exc)[:160]}"
        decision = ctx.instinct.decide(agent, world, recalled, recent)
    turn = decision.turn.model_dump(mode="json")
    return {
        "decisions": [
            {
                "agent": agent.id,
                "turn": turn,
                "model": decision.model,
                "tokens": decision.tokens,
                "recalled": [(m.sol, m.text, m.score) for m in recalled],
                "fallback": fallback,
                "intents": turn["intents"],
                # wall-clock latency of a model call; instinct runs stay byte-for-byte reproducible
                "ms": None
                if ctx.mind.name == "instinct"
                else round((time.monotonic() - started) * 1000),
            }
        ]
    }


def act(state: TurnState, runtime: Runtime[Colony]) -> dict[str, Any]:
    tl = runtime.context.timeline
    order = {cid: i for i, cid in enumerate(state.get("awake", []))}
    for d in sorted(state.get("decisions", []), key=lambda d: order.get(d["agent"], 99)):
        who, turn = d["agent"], AgentTurn.model_validate(d["turn"])
        if turn.thought:
            keys = ("model", "tokens", "recalled", "fallback", "intents", "ms")
            how = {k: d[k] for k in keys if d.get(k) is not None}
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
        if not result.approved or result.blocked:
            continue
        if p.effect.kind == "child":
            tl.record(birth(tl.head, p.effect.parents))
        if p.effect.kind == "expedition":
            leaving = depart(tl.head, p.effect)
            if leaving:
                tl.record(leaving)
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
