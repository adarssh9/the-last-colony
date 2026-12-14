"""What an agent is allowed to try, and how the engine decides whether it may.

Language models propose; the engine disposes. Each turn an agent returns an
`AgentTurn`: a private thought plus up to three intents. `resolve()` checks each
intent against the world and returns the events it causes, or an
`IntentRejected` event explaining why not. Rejections are shown in the glass box.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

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


class AgentTurn(BaseModel):
    """The structured output an agent's model must return."""

    thought: Annotated[str, Field(max_length=400)] = Field(
        description="Private reasoning. Other colonists never see this."
    )
    intents: list[Intent] = Field(default_factory=list, max_length=3)


REPAIR_SKILLS = ("repair", "construction")


def _can_repair(world: WorldState, who: str) -> bool:
    c = world.colonists.get(who)
    if c is None or not c.alive or c.stage == "child":
        return False
    return c.role == Role.ENGINEER or any(c.skills.get(s, 0) >= 0.4 for s in REPAIR_SKILLS)


def check_effect(world: WorldState, effect: Effect) -> str | None:
    """Return why an effect is impossible, or None if the engine can apply it."""
    b = world.buildings
    match effect.kind:
        case "repair":
            if effect.building not in b or not b[effect.building].built:
                return f"there is no working {effect.building} to repair"
            if b[effect.building].health >= 99.5:
                return f"{b[effect.building].name} is not damaged"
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


def think(who: str, text: str) -> Thought:
    return Thought(colonist=who, text=text.strip()[:400])
