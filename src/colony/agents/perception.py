"""Who perceives what.

Every recorded event is turned into first-person memories for exactly the
colonists who could have witnessed it. A private message reaches two minds; a
whisper reaches one; a meteor reaches everyone. This is the partial
observability that makes secrets and rumors possible.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..engine.catalog import FINDS, PLACES
from ..engine.chronicle import Stored
from ..engine.models import WorldState


@dataclass(frozen=True)
class Percept:
    agent: str
    text: str
    importance: float
    kind: str = "episode"  # episode | private | secret | thought | reflection


def _name(world: WorldState, cid: str | None) -> str:
    c = world.colonists.get(cid or "")
    return c.short if c else (cid or "someone")


def _changes(changes: dict[str, float]) -> str:
    return ", ".join(f"{k} {v:+.0f}" for k, v in changes.items())


def perceive(world: WorldState, stored: Stored) -> list[Percept]:
    """First-person memories created by one event. `world` is the state after it."""
    e = stored.event
    everyone = [c.id for c in world.present()]  # nobody hears the colony from the ridge
    out: list[Percept] = []

    def all_(text: str, imp: float, skip: set[str] | None = None) -> None:
        out.extend(Percept(a, text, imp) for a in everyone if a not in (skip or set()))

    match e.type:
        case "spoke" if e.channel == "private" and e.to:
            out.append(
                Percept(
                    e.speaker, f"I told {_name(world, e.to)} privately: {e.text}", 0.6, "private"
                )
            )
            out.append(
                Percept(
                    e.to, f"{_name(world, e.speaker)} told me privately: {e.text}", 0.7, "private"
                )
            )
        case "spoke":
            out.append(Percept(e.speaker, f"I said: {e.text}", 0.25))
            for a in everyone:
                if a == e.speaker:
                    continue
                me = world.colonists[a]
                imp = 0.55 if me.short.lower() in e.text.lower() else 0.35
                out.append(Percept(a, f"{_name(world, e.speaker)} said: {e.text}", imp))
        case "thought":
            out.append(Percept(e.colonist, f"I thought: {e.text}", 0.45, "thought"))
        case "reflected":
            out.append(Percept(e.colonist, e.text, 0.8, "reflection"))
        case "whisper":
            out.append(
                Percept(
                    e.to,
                    f'A thought I cannot place keeps coming back to me: "{e.text}"',
                    0.75,
                    "secret",
                )
            )
        case "earth_message" if e.kind == "letter" and e.to:
            out.append(Percept(e.to, f"Letter from {e.sender}: {e.text}", 0.9, "private"))
            all_(f"{_name(world, e.to)} got a letter from Earth.", 0.3, {e.to})
        case "earth_message":
            all_(f"Message from {e.sender}: {e.text}", 0.6)
        case "meteor_shower" | "quake":
            hit = ", ".join(world.buildings[i.building].name for i in e.impacts)
            what = (
                "Meteors fell"
                if e.type == "meteor_shower"
                else f"A magnitude {e.magnitude} quake hit"
            )
            all_(f"{what} on the colony. Damaged: {hit}.", 0.85)
        case "weather":
            label = {
                "dust_storm": "A dust storm rolled in",
                "rain": "It rained",
                "aurora": "We watched an aurora",
            }
            all_(f"{label[e.kind]}.", 0.6 if e.kind == "aurora" else 0.5)
        case "resource_shift":
            all_(
                f"A {e.reason} changed things: {_changes(e.changes)}.",
                0.5,
            )
        case "creature_arrived":
            all_(f"A {e.species} wandered into the colony. Someone called it {e.name}.", 0.6)
        case "breakdown":
            b = world.buildings[e.building]
            all_(f"{e.cause} {b.name} is down to {b.health:.0f}%.", 0.7)
        case "expedition_left":
            x = e.expedition
            names = " and ".join(_name(world, m) for m in x.members)
            where = PLACES.get(x.destination, x.destination)
            for m in x.members:
                out.append(Percept(m, f"I set out for {where}.", 0.75))
            all_(f"{names} left for {where}.", 0.6)
        case "expedition_returned":
            x, o = e.expedition, e.expedition.outcome
            where = PLACES.get(x.destination, x.destination)
            found = f" We found {FINDS[o.find][0].lower()}." if o.find in FINDS else ""
            for m in x.members:
                hurt = " I got hurt out there." if m in o.injuries else ""
                out.append(Percept(m, f"I came back from {where}.{hurt}{found}", 0.85))
            names = " and ".join(_name(world, m) for m in x.members)
            all_(f"{names} came back from {where}.{found}", 0.65, set(x.members))
        case "fell_ill":
            out.append(Percept(e.colonist, "I woke up burning with fever.", 0.85))
            all_(f"{_name(world, e.colonist)} came down with a fever.", 0.6, {e.colonist})
        case "treated" if e.by == e.patient:
            out.append(Percept(e.by, "I patched up my own injury.", 0.6))
        case "treated":
            out.append(Percept(e.patient, f"{_name(world, e.by)} looked after me.", 0.75))
            out.append(Percept(e.by, f"I treated {_name(world, e.patient)}.", 0.55))
        case "quarrel":
            a, b = _name(world, e.a), _name(world, e.b)
            out.append(Percept(e.a, f"I lost my temper with {b} about {e.about}.", 0.8))
            out.append(Percept(e.b, f"{a} went for me about {e.about}.", 0.8))
            all_(f"{a} and {b} argued about {e.about}.", 0.5, {e.a, e.b})
        case "reconciled":
            a, b = _name(world, e.a), _name(world, e.b)
            out.append(Percept(e.a, f"I made peace with {b}.", 0.7))
            out.append(Percept(e.b, f"{a} came to make peace with me.", 0.7))
        case "earth_standing":
            all_(f"Mission control's opinion of us changed: {e.reason}.", 0.55)
        case "artifact_found":
            all_("The drill hit something that is not ice: a pulsing crystal.", 0.85)
        case "colonist_joined":
            c = e.colonist
            out.append(Percept(c.id, "I stepped off the shuttle into orange air.", 0.9))
            all_(f"{c.short} joined the colony as our {c.role.value}.", 0.6, {c.id})
        case "colonist_died":
            dead = world.colonists[e.colonist]
            all_(f"{dead.short} died of {e.cause}.", 0.97)
        case "child_born":
            c = e.child
            for p in c.parents:
                out.append(Percept(p, f"My child {c.short} was born.", 0.98))
            all_(
                f"{c.short} was born to {' and '.join(_name(world, p) for p in c.parents)}.",
                0.85,
                set(c.parents),
            )
        case "came_of_age":
            all_(f"{_name(world, e.colonist)} came of age.", 0.6)
        case "proposal_made":
            p = e.proposal
            all_(f"{_name(world, p.by)} proposed: {p.title}. {p.detail}".strip(), 0.5)
        case "vote_cast":
            out.append(
                Percept(
                    e.voter,
                    f"I voted {'yes' if e.yes else 'no'} on {e.proposal}. {e.reason}".strip(),
                    0.35,
                )
            )
        case "proposal_resolved":
            p = world.proposals[e.proposal]
            verdict = "approved" if e.approved else "rejected"
            yes = sum(p.votes.values())
            said = f"The council {verdict} '{p.title}', {yes} to {len(p.votes) - yes}"
            if e.blocked:
                all_(f"{said}, but it could not go ahead: {e.blocked}.", 0.65)
            else:
                all_(f"{said}.", 0.6)
        case "discovery":
            all_(f"{_name(world, e.by)} discovered: {e.title}. {e.detail}".strip(), 0.8)
            out.append(Percept(e.by, f"I discovered: {e.title}.", 0.92))
        case "structure_completed" | "building_repaired":
            b = world.buildings[e.building]
            all_(f"{b.name} is {'built' if e.type == 'structure_completed' else 'repaired'}.", 0.45)
        case "resource_alarm":
            all_(f"{e.resource.capitalize()} dropped to {e.value:.0f}%.", 0.55)
        case "trust_changed":
            how = "more" if e.delta > 0 else "less"
            out.append(
                Percept(e.source, f"I trust {_name(world, e.target)} {how} now: {e.reason}", 0.5)
            )
        case "intent_rejected":
            out.append(Percept(e.colonist, f"I couldn't do that: {e.reason}.", 0.35))
    return out
