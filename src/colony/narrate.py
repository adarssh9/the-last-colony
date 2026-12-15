"""Turn recorded events into lines a person can read: the council feed."""

from __future__ import annotations

from typing import Any

from .engine.catalog import FINDS, PLACES
from .engine.chronicle import Stored
from .engine.models import WorldState
from .engine.planet import describe


def _n(world: WorldState, cid: str | None) -> str:
    c = world.colonists.get(cid or "")
    return c.short if c else (cid or "?")


def line(world: WorldState, stored: Stored) -> dict[str, Any] | None:
    """A feed entry for one event, or None for silent bookkeeping (time passing).

    `kind` tells the frontend how to style it: say, private, thought, system,
    proposal, verdict, discovery, birth, death, law, earth, whisper, planet. The glass box
    also gets graph (who woke and why), vote and tick (an hour of physics).
    """
    e = stored.event
    base = {"seq": stored.seq, "sol": stored.sol, "hour": round(stored.hour, 2), "type": e.type}

    def out(kind: str, text: str, **extra: Any) -> dict[str, Any]:
        return {**base, "kind": kind, "text": text, **extra}

    match e.type:
        case "time_passed":
            return out("tick", f"{e.hours:g} hour of physics.", hours=e.hours)
        case "vote_cast":
            how = "yes" if e.yes else "no"
            reason = f": {e.reason}" if e.reason else "."
            text = f"{_n(world, e.voter)} voted {how} on {e.proposal}{reason}"
            return out("vote", text, actor=e.voter, proposal=e.proposal, yes=e.yes)
        case "woke":
            if not e.awake:
                return out("graph", "Nobody needed to think; the colony carries on.", awake=[])
            parts = [f"{_n(world, c)} ({', '.join(e.why.get(c, []))})" for c in e.awake]
            text = "Awake: " + "; ".join(parts) + "."
            if e.skipped:
                text += f" Waiting for a turn: {', '.join(_n(world, c) for c in e.skipped)}."
            return out("graph", text, awake=e.awake, why=e.why, skipped=e.skipped)
        case "repair_assigned":
            b = world.buildings[e.building].name
            text = f"{_n(world, e.worker)} took the repair job on {b}."
            return out("system", text, actor=e.worker, building=e.building)
        case "spoke" if e.channel == "private":
            return out("private", e.text, actor=e.speaker, to=e.to)
        case "spoke":
            return out("say", e.text, actor=e.speaker, channel=e.channel)
        case "thought":
            how = {
                "model": e.model,
                "tokens": e.tokens,
                "recalled": e.recalled,
                "fallback": e.fallback,
            }
            return out("thought", e.text, actor=e.colonist, **how)
        case "reflected":
            return out("thought", e.text, actor=e.colonist, reflection=True)
        case "whisper":
            return out("whisper", e.text, to=e.to)
        case "proposal_made":
            p = e.proposal
            return out("proposal", p.title, actor=p.by, detail=p.detail, proposal=p.id)
        case "proposal_resolved":
            p = world.proposals[e.proposal]
            yes = sum(p.votes.values())
            verdict = "Approved" if e.approved else "Rejected"
            votes = {k: v for k, v in p.votes.items()}
            text = f"{verdict}, {yes} to {len(p.votes) - yes}"
            if e.blocked:
                text += f", but it cannot go ahead: {e.blocked}"
            return out(
                "verdict",
                text,
                proposal=p.id,
                title=p.title,
                votes=votes,
                approved=e.approved,
                blocked=e.blocked,
            )
        case "discovery":
            return out("discovery", e.title, actor=e.by, detail=e.detail)
        case "child_born":
            c = e.child
            return out("birth", c.name, detail=c.bio, actor=c.id)
        case "colonist_died":
            return out("death", f"{_n(world, e.colonist)} died of {e.cause}.", actor=e.colonist)
        case "came_of_age":
            return out("system", f"{_n(world, e.colonist)} came of age.", actor=e.colonist)
        case "colonist_joined":
            c = e.colonist
            return out("system", f"{c.short} joined the colony as {c.role.value}.", actor=c.id)
        case "earth_message":
            to = f" for {_n(world, e.to)}" if e.to else ""
            return out(
                "earth", f"{e.kind.capitalize()} from {e.sender}{to}", detail=e.text, to=e.to
            )
        case "meteor_shower" | "quake":
            hit = ", ".join(
                f"{world.buildings[i.building].name} -{i.damage:.0f}" for i in e.impacts
            )
            what = (
                "Meteor shower" if e.type == "meteor_shower" else f"Quake, magnitude {e.magnitude}"
            )
            return out("system", f"{what}. {hit}.")
        case "weather":
            label = {"dust_storm": "Dust storm", "rain": "Rain", "aurora": "Aurora"}[e.kind]
            return out("system", f"{label} for about {e.hours:.0f} hours.")
        case "resource_shift":
            changes = ", ".join(f"{k} {v:+.0f}" for k, v in e.changes.items())
            return out("system", f"{e.reason.capitalize()}: {changes}.")
        case "creature_arrived":
            return out("system", f"A {e.species} wandered in. They are calling it {e.name}.")
        case "expedition_left":
            x = e.expedition
            names = " and ".join(_n(world, m) for m in x.members)
            where = PLACES.get(x.destination, x.destination)
            hours = x.back_at - x.left_at
            text = f"{names} set out for {where}, back in about {hours:.0f} hours."
            return out("system", text, members=x.members, destination=x.destination, hours=hours)
        case "expedition_returned":
            x, o = e.expedition, e.expedition.outcome
            names = " and ".join(_n(world, m) for m in x.members)
            haul = [
                f"{v:+.0f} {k}"
                for k, v in (("materials", o.materials), ("water", o.water), ("food", o.food))
                if v
            ]
            text = f"{names} came back from {PLACES.get(x.destination, x.destination)}"
            text += f": {', '.join(haul)}." if haul else " empty-handed."
            hurt = [f"{_n(world, m)} is hurt" for m in o.injuries]
            if hurt:
                text += " " + "; ".join(hurt) + "."
            if o.find:
                text += f" They found something: {FINDS.get(o.find, (o.find, ''))[0]}."
            return out("system", text, members=x.members, find=o.find, injuries=o.injuries)
        case "fell_ill":
            how = "came down with a fever" if e.kind == "fever" else "is hurt"
            return out("system", f"{_n(world, e.colonist)} {how}.", actor=e.colonist, ill=e.kind)
        case "treated":
            text = (
                f"{_n(world, e.by)} treated their own injury."
                if e.by == e.patient
                else f"{_n(world, e.by)} treated {_n(world, e.patient)}."
            )
            return out("system", text, actor=e.by, to=e.patient)
        case "quarrel":
            text = f"{_n(world, e.a)} and {_n(world, e.b)} argued about {e.about}."
            return out("quarrel", text, actor=e.a, to=e.b, about=e.about)
        case "reconciled":
            text = f"{_n(world, e.a)} made peace with {_n(world, e.b)}."
            return out("trust", text, actor=e.a, to=e.b)
        case "earth_standing":
            text = f"Mission control: {e.reason} (trust {e.delta:+.0f})."
            return out("earth", text, delta=e.delta)
        case "artifact_found":
            return out(
                "discovery", "Something under the drill", detail="A pulsing crystal lattice."
            )
        case "breakdown":
            b = world.buildings[e.building].name
            return out("system", f"{e.cause} {b} -{e.damage:.0f}.", building=e.building)
        case "planet_stirred":
            return out("planet", describe(e), mood=e.mood, odds=e.odds)
        case "building_repaired":
            return out("system", f"{world.buildings[e.building].name} restored to 100%.")
        case "structure_completed":
            return out("system", f"{world.buildings[e.building].name} is complete.")
        case "resource_alarm":
            return out("system", f"{e.resource.capitalize()} below {e.value:.0f}%.", alarm=True)
        case "trust_changed":
            sign = "+" if e.delta > 0 else ""
            who = f"{_n(world, e.source)} → {_n(world, e.target)}"
            text = f"{who} {sign}{e.delta * 100:.0f} ({e.reason})"
            return out("trust", text, actor=e.source, to=e.target)
        case "intent_rejected":
            text = f"Engine refused {_n(world, e.colonist)}: {e.reason}."
            return out("system", text, rejected=True, actor=e.colonist)
        case "sol_started":
            return out("system", f"Sol {e.number} begins.")
    return out("system", e.type.replace("_", " "))


def plain(entry: dict[str, Any], world: WorldState) -> str:
    """One terminal line for an entry, with ASCII arrows so any console can print it."""
    entry = {**entry, "text": str(entry["text"]).replace("→", "->")}
    who = _n(world, entry.get("actor")) if entry.get("actor") else ""
    stamp = f"[Sol {entry['sol']} {int(entry['hour']):02d}:{int(entry['hour'] % 1 * 60):02d}]"
    match entry["kind"]:
        case "say":
            return f"{stamp} {who}: {entry['text']}"
        case "private":
            return f"{stamp} {who} -> {_n(world, entry.get('to'))} (private): {entry['text']}"
        case "thought":
            return f"{stamp} {who} thinks: {entry['text']}"
        case "proposal":
            return f"{stamp} PROPOSAL by {who}: {entry['text']}"
        case "verdict":
            return f"{stamp} VOTE on '{entry['title']}': {entry['text']}"
        case "discovery":
            by = f" by {who}" if who else ""
            return f"{stamp} DISCOVERY{by}: {entry['text']}"
        case "birth":
            return f"{stamp} BORN: {entry['text']}. {entry.get('detail', '')}"
        case "whisper":
            return f"{stamp} (a voice, to {_n(world, entry.get('to'))}): {entry['text']}"
    return f"{stamp} {entry['text']}"
