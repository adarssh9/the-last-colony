"""The wider rulebook: expeditions, settlers from Earth, quarrels and stress.

Like every other builder, these roll their random outcome when the event is
created, from the seeded stream, so applying the event later is pure and a
replay never re-rolls. The tables they read live in catalog.py.
"""

from __future__ import annotations

import random

from .catalog import EXPEDITIONS, STRESS_BREAKING
from .events import ColonistJoined, ExpeditionLeft, Quarrel
from .models import (
    Colonist,
    Expedition,
    ExpeditionEffect,
    ExpeditionOutcome,
    Role,
    Traits,
    WorldState,
)
from .rng import stream

QUARREL_GAP = 12.0  # hours between arguments, at least
QUARREL_ODDS = 0.2  # each hour that two strained colonists share the colony
QUARREL_TRUST = 0.5  # below this, a strained colonist picks a fight
QUARREL_STRESS = 0.45  # and only once they are this strained
TOPICS = ["rations", "the repair queue", "who gets the lab", "the noise at night", "old mistakes"]


def can_travel(world: WorldState, cid: str) -> bool:
    c = world.colonists.get(cid)
    return bool(c and c.present and c.stage != "child" and c.ill is None)


def depart(world: WorldState, effect: ExpeditionEffect) -> ExpeditionLeft | None:
    """The council said yes: whoever can still go walks out, carrying a rolled future."""
    members = [m for m in effect.members if can_travel(world, m)]
    if not members:
        return None
    hours, risk, _ = EXPEDITIONS[effect.destination]
    rng = stream(world.seed, "expedition", world.seq, effect.destination)
    out = ExpeditionOutcome()
    found = set(world.discoveries)
    match effect.destination:
        case "ice_fields":
            out.water = round(rng.uniform(10, 22), 1)
            out.materials = round(rng.uniform(0, 6), 1)
            if "clean_aquifer" not in found and rng.random() < 0.25:
                out.find = "clean_aquifer"
        case "old_lander":
            out.materials = round(rng.uniform(18, 36), 1)
            out.food = round(rng.uniform(0, 5), 1)
            if "lander_logs" not in found and rng.random() < 0.35:
                out.find = "lander_logs"
        case "north_ridge":
            out.materials = round(rng.uniform(8, 20), 1)
            if "north_signal" in found and "ridge_beacon" not in found and rng.random() < 0.55:
                out.find = "ridge_beacon"
            elif "ridge_tracks" not in found and rng.random() < 0.3:
                out.find = "ridge_tracks"
    top = 40 if effect.destination == "north_ridge" else 28
    for m in members:
        if rng.random() < risk:
            out.injuries[m] = round(rng.uniform(10, top), 1)
    x = Expedition(
        id=f"x{world.seq + 1}",
        destination=effect.destination,
        members=members,
        left_at=world.clock,
        back_at=world.clock + hours,
        outcome=out,
    )
    return ExpeditionLeft(expedition=x)


# People Mission control can send once it trusts the colony: (name, role, skills, bio).
SETTLERS: list[tuple[str, Role, dict[str, float], str]] = [
    (
        "Aiko Mori",
        Role.SCIENTIST,
        {"medicine": 0.75, "biochemistry": 0.55},
        "Physician on her first posting off Earth. Counts everyone's heartbeats.",
    ),
    (
        "Lena Ortiz",
        Role.ENGINEER,
        {"repair": 0.65, "construction": 0.6},
        "Mechanical engineer from Valparaiso. Hums while she works.",
    ),
    (
        "June Park",
        Role.BOTANIST,
        {"farming": 0.7, "cooking": 0.4},
        "Hydroponics specialist. Talks to seedlings and expects answers.",
    ),
    (
        "Sami Haddad",
        Role.SCIENTIST,
        {"research": 0.65, "logistics": 0.4},
        "Geologist. Collects rocks nobody asked for.",
    ),
    (
        "Tomas Reyes",
        Role.SETTLER,
        {"logistics": 0.6, "construction": 0.45},
        "Former firefighter. Calm in a crisis, restless otherwise.",
    ),
]


def earth_settler(world: WorldState, rng: random.Random) -> ColonistJoined | None:
    """Mission control sends someone the colony has not met yet."""
    names = {c.name for c in world.colonists.values()}
    left = [s for s in SETTLERS if s[0] not in names]
    if not left:
        return None
    name, role, skills, bio = rng.choice(left)
    cid = name.split()[0].lower()
    while cid in world.colonists:
        cid += "2"
    colonist = Colonist(
        id=cid,
        name=name,
        short=name.split()[0],
        role=role,
        age=round(rng.uniform(26, 44), 1),
        lifespan=round(rng.uniform(80, 90), 1),
        traits=Traits.from_values([rng.uniform(0.3, 0.9) for _ in range(5)]),
        home="domeB",
        bio=bio,
        skills=skills,
        trust={c.id: 0.5 for c in world.present()},
    )
    return ColonistJoined(colonist=colonist, source="earth")


def quarrel(world: WorldState) -> Quarrel | None:
    """Maybe two strained colonists who distrust each other argue this hour."""
    last = world.planet.last_quarrel
    if last is not None and world.clock - last < QUARREL_GAP:
        return None
    adults = [c for c in world.present() if c.stage != "child"]
    pairs = []
    for a in adults:
        if a.stress < QUARREL_STRESS:
            continue
        for b in adults:
            if b.id != a.id and a.trust.get(b.id, 0.5) < QUARREL_TRUST:
                pairs.append((a.trust.get(b.id, 0.5) - a.stress, a.id, b.id))
    if not pairs:
        return None
    rng = stream(world.seed, "quarrel", world.seq)
    if rng.random() >= QUARREL_ODDS:
        return None
    _, a, b = min(pairs)
    about = "rations" if "food_ration" in world.rules else rng.choice(TOPICS)
    open_votes = [p for p in world.proposals.values() if p.status == "open"]
    if open_votes and rng.random() < 0.5:
        about = f'the vote on "{open_votes[0].title}"'
    return Quarrel(a=a, b=b, about=about)


def stress_target(world: WorldState, c: Colonist) -> float:
    """Where a colonist's stress drifts to, given how the colony and they are doing."""
    r = world.resources
    t = 0.05 + 0.35 * c.traits.neuroticism + max(0.0, 60 - r.morale) / 100
    crowd = sum(1 for x in world.present() if x.stage != "child")
    t += 0.03 * max(0, crowd - 5)  # domes built for five
    if c.ill:
        t += 0.25
    if c.away and c.away != "exiled":
        t += 0.1
    if "food_ration" in world.rules:
        t += 0.08
    if "double_shifts" in world.rules and any(
        b.repairing_by == c.id for b in world.buildings.values()
    ):
        t += 0.15
    if c.id in world.pets.values():
        t -= 0.08
    return max(0.0, min(1.0, t))


def strained(c: Colonist) -> bool:
    return c.stress >= STRESS_BREAKING
