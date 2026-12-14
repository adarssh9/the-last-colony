"""What an agent is allowed to try, and how the engine decides whether it may.

Language models propose; the engine disposes. Each turn an agent returns an
`AgentTurn`: a private thought plus up to three intents. `resolve()` checks each
intent against the world and returns the events it causes, or an
`IntentRejected` event explaining why not. Rejections are shown in the glass box.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

from .events import (
    Discovery,
    Event,
    IntentRejected,
    ProposalMade,
    RepairAssigned,
    Spoke,
    Thought,
    TrustChanged,
    VoteCast,
)
from .models import Effect, Proposal, Role, WorldState

Text = Annotated[str, Field(min_length=1, max_length=280)]


class SayIntent(BaseModel):
    kind: Literal["say"] = "say"
    channel: Literal["council", "nearby", "private"] = "council"
    to: str | None = Field(default=None, description="Required for private messages")
    text: Text


class ProposeIntent(BaseModel):
    kind: Literal["propose"] = "propose"
    title: Annotated[str, Field(min_length=3, max_length=80)]
    detail: Annotated[str, Field(max_length=200)] = ""
    effect: Effect


class VoteIntent(BaseModel):
    kind: Literal["vote"] = "vote"
    proposal: str
    yes: bool
    reason: Annotated[str, Field(max_length=160)] = ""


class RepairIntent(BaseModel):
    kind: Literal["repair"] = "repair"
    building: str


RESEARCH = {
    "algae": (
        "biochemistry",
        0.7,
        None,
        "Algae can breathe for us",
        "The greenhouse vats can cover about a third of oxygen demand on light we already pay for.",
    ),
    "artifact_study": (
        "research",
        0.6,
        "artifact",
        "A crystal lattice that keeps time",
        "It pulses on a 41-minute cycle, the same period as the north signal.",
    ),
}


class ResearchIntent(BaseModel):
    kind: Literal["research"] = "research"
    topic: Literal["algae", "artifact_study"]


class FeelIntent(BaseModel):
    """A shift in how much this colonist trusts another."""

    kind: Literal["feel"] = "feel"
    target: str
    delta: Annotated[float, Field(ge=-0.2, le=0.2)]
    reason: Annotated[str, Field(max_length=120)]


Intent = Annotated[
    SayIntent | ProposeIntent | VoteIntent | RepairIntent | ResearchIntent | FeelIntent,
    Field(discriminator="kind"),
]


ALIASES = {
    "speak": "say",
    "talk": "say",
    "message": "say",
    "whisper": "say",
    "proposal": "propose",
    "suggest": "propose",
    "fix": "repair",
    "study": "research",
    "trust": "feel",
}


class AgentTurn(BaseModel):
    """The structured output an agent's model must return."""

    thought: Annotated[str, Field(max_length=400)] = Field(
        description="Private reasoning. Other colonists never see this."
    )
    intents: list[Intent] = Field(default_factory=list, max_length=3)

    @model_validator(mode="before")
    @classmethod
    def _tolerate(cls, data: Any) -> Any:
        """Forgive the small slips every model makes: synonyms, overlong text, extra intents."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if isinstance(data.get("thought"), str):
            data["thought"] = data["thought"][:400]
        fixed = []
        for item in (data.get("intents") or [])[:3]:
            if isinstance(item, dict):
                item = dict(item)
                kind = str(item.get("kind", "")).strip().lower()
                if kind == "whisper":
                    item.setdefault("channel", "private")
                item["kind"] = ALIASES.get(kind, kind)
                if isinstance(item.get("text"), str):
                    item["text"] = item["text"][:280]
            fixed.append(item)
        data["intents"] = fixed
        return data


def _lookup(world: WorldState) -> tuple[dict[str, str], dict[str, str]]:
    people: dict[str, str] = {}
    for c in world.colonists.values():
        for alias in {c.id, c.short, c.name, c.name.split()[-1]}:
            people[alias.lower()] = c.id
    places: dict[str, str] = {}
    firsts: dict[str, list[str]] = {}
    for b in world.buildings.values():
        places[b.id.lower()] = b.id
        places[b.name.lower()] = b.id
        firsts.setdefault(b.name.split()[0].lower(), []).append(b.id)
    for word, ids in firsts.items():
        if len(ids) == 1:
            places.setdefault(word, ids[0])
    return people, places


def canonical(world: WorldState, intent: Intent) -> Intent:
    """Map names a model used ('Kai', 'Oxygen plant') to the ids the engine uses."""
    people, places = _lookup(world)

    def who(ref: str | None) -> str | None:
        return people.get(ref.strip().lower(), ref) if ref else ref

    def where(ref: str) -> str:
        return places.get(ref.strip().lower(), ref)

    match intent:
        case SayIntent():
            return intent.model_copy(update={"to": who(intent.to)})
        case RepairIntent():
            return intent.model_copy(update={"building": where(intent.building)})
        case FeelIntent():
            return intent.model_copy(update={"target": who(intent.target)})
        case ProposeIntent():
            e = intent.effect
            update: dict[str, Any] = {}
            if hasattr(e, "building"):
                update["building"] = where(e.building)
            for name in ("worker", "owner"):
                if hasattr(e, name):
                    update[name] = who(getattr(e, name))
            if hasattr(e, "parents"):
                update["parents"] = tuple(who(p) for p in e.parents)
            return intent.model_copy(update={"effect": e.model_copy(update=update)})
    return intent


REPAIR_SKILLS = ("repair", "construction")


def _can_repair(world: WorldState, who: str) -> bool:
    c = world.colonists.get(who)
    if c is None or not c.alive or c.stage == "child":
        return False
    return c.role == Role.ENGINEER or any(c.skills.get(s, 0) >= 0.4 for s in REPAIR_SKILLS)


def _same_decision(a: Effect, b: Effect) -> bool:
    """Two effects decide the same question (same repair, same child, same policy)."""
    if a.kind != b.kind:
        return False
    if a.kind in ("repair", "build"):
        return a.building == b.building
    if a.kind == "child":
        return set(a.parents) == set(b.parents)
    if a.kind == "adopt":
        return a.pet == b.pet
    if a.kind == "law":
        return a.text.strip().lower() == b.text.strip().lower()
    return a.kind in ("ration", "lights", "earth_reply")


def check_effect(world: WorldState, effect: Effect) -> str | None:
    """Return why an effect is impossible, or None if the engine can apply it."""
    b = world.buildings
    match effect.kind:
        case "repair":
            if effect.building not in b or not b[effect.building].built:
                return f"there is no working {effect.building} to repair"
            if b[effect.building].health >= 99.5:
                return f"{b[effect.building].name} is not damaged"
            if b[effect.building].repairing_by:
                who = b[effect.building].repairing_by
                return f"{b[effect.building].name} is already being repaired by {who}"
            if not _can_repair(world, effect.worker):
                return f"{effect.worker} cannot do repairs"
        case "build":
            if effect.building not in b or b[effect.building].built:
                return f"{effect.building} cannot be built"
            if f"blueprint:{effect.building}" not in world.discoveries:
                return "nobody has the blueprint"
            if not _can_repair(world, effect.worker):
                return f"{effect.worker} cannot build"
        case "child":
            for pid in effect.parents:
                p = world.colonists.get(pid)
                if p is None or not p.alive or p.stage != "adult":
                    return f"{pid} cannot be a parent"
            if world.resources.food < 35 or world.resources.oxygen < 40:
                return "the colony cannot support a child right now"
        case "adopt":
            if effect.pet not in world.strays:
                return f"there is no stray called {effect.pet}"
            if effect.owner not in world.colonists:
                return f"{effect.owner} is not a colonist"
    return None


def resolve(world: WorldState, who: str, intent: Intent) -> list[Event]:
    """Validate one intent from colonist `who` and return the resulting events."""
    intent = canonical(world, intent)
    me = world.colonists.get(who)
    if me is None or not me.alive:
        return [IntentRejected(colonist=who, reason="only living colonists can act")]

    def no(reason: str) -> list[Event]:
        return [IntentRejected(colonist=who, reason=reason)]

    match intent:
        case SayIntent(channel="private", to=to) if to == who or to not in world.colonists:
            return no(f"cannot whisper to {to!r}")
        case SayIntent(channel="private", to=to) if not world.colonists[to].alive:
            return no(f"{to} is no longer alive")
        case SayIntent():
            to = intent.to if intent.channel == "private" else None
            return [Spoke(speaker=who, channel=intent.channel, to=to, text=intent.text.strip())]
        case ProposeIntent():
            if me.stage == "child":
                return no("children cannot table proposals")
            if why := check_effect(world, intent.effect):
                return no(why)
            for p in world.proposals.values():
                if p.status == "open" and _same_decision(p.effect, intent.effect):
                    return no(f"that is already proposed as {p.id}; vote on it instead")
            p = Proposal(
                id=f"p{world.seq + 1}",
                by=who,
                title=intent.title,
                detail=intent.detail,
                effect=intent.effect,
                sol=world.sol,
            )
            return [ProposalMade(proposal=p)]
        case VoteIntent():
            p = world.proposals.get(intent.proposal)
            if p is None or p.status != "open":
                return no(f"no open proposal {intent.proposal!r}")
            if me.stage == "child":
                return no("children do not vote")
            if who in p.votes:
                return no("already voted")
            return [VoteCast(proposal=p.id, voter=who, yes=intent.yes, reason=intent.reason)]
        case RepairIntent(building=bid):
            if bid not in world.buildings:
                return no(f"no building {bid!r}")
            b = world.buildings[bid]
            if b.repairing_by:
                return no(f"{b.repairing_by} is already on it")
            if not b.built or b.health >= 99.5:
                return no(f"{b.name} needs no repair")
            if not _can_repair(world, who):
                return no("not qualified to repair")
            return [RepairAssigned(building=bid, worker=who)]
        case ResearchIntent(topic=topic):
            skill, level, needs, title, detail = RESEARCH[topic]
            if topic in world.discoveries:
                return no("nothing new to learn there")
            if needs and needs not in world.discoveries:
                return no(f"there is no {needs} to study")
            if me.skills.get(skill, 0) < level:
                return no(f"needs {skill} skill of at least {level}")
            return [Discovery(by=who, key=topic, title=title, detail=detail)]
        case FeelIntent(target=t) if t == who or t not in world.colonists:
            return no(f"cannot feel anything about {t!r}")
        case FeelIntent():
            return [
                TrustChanged(
                    source=who, target=intent.target, delta=intent.delta, reason=intent.reason
                )
            ]
    return no("unknown intent")


def think(who: str, text: str, **how) -> Thought:
    """A thought event. Keyword arguments may carry model, tokens, recalled, fallback."""
    return Thought(colonist=who, text=text.strip()[:400], **how)
