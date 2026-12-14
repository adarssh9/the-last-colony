"""Events: the only way the world changes.

Every event is plain data. `apply()` is a pure function from (state, event) to the
next state, so folding the event log over the founding world reproduces any
moment of history exactly, without calling a model.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter

from .models import Colonist, Effect, Proposal, Role, WorldState


class _Event(BaseModel):
    """Base for all events. `sol` and `hour` are stamped by the log when recorded."""

    sol: int | None = None
    hour: float | None = None


# --- time and physics --------------------------------------------------------


class TimePassed(_Event):
    type: Literal["time_passed"] = "time_passed"
    hours: Annotated[float, Field(gt=0, le=24)]


class SolStarted(_Event):
    type: Literal["sol_started"] = "sol_started"
    number: int


class BuildingRepaired(_Event):
    type: Literal["building_repaired"] = "building_repaired"
    building: str


class StructureCompleted(_Event):
    type: Literal["structure_completed"] = "structure_completed"
    building: str


class RepairAssigned(_Event):
    type: Literal["repair_assigned"] = "repair_assigned"
    building: str
    worker: str


class ResourceAlarm(_Event):
    type: Literal["resource_alarm"] = "resource_alarm"
    resource: str
    value: float


class ColonistDied(_Event):
    type: Literal["colonist_died"] = "colonist_died"
    colonist: str
    cause: str


class CameOfAge(_Event):
    type: Literal["came_of_age"] = "came_of_age"
    colonist: str


# --- interventions: outcomes are rolled when created, never when applied -------


class Impact(BaseModel):
    building: str
    damage: Annotated[float, Field(ge=0, le=100)]


class MeteorShower(_Event):
    type: Literal["meteor_shower"] = "meteor_shower"
    impacts: list[Impact]


class Quake(_Event):
    type: Literal["quake"] = "quake"
    magnitude: float
    impacts: list[Impact]


class WeatherChange(_Event):
    type: Literal["weather"] = "weather"
    kind: Literal["dust_storm", "rain", "aurora"]
    hours: Annotated[float, Field(gt=0, le=72)]


class ResourceShift(_Event):
    """A one-off change to resources, e.g. a supply pod or a festival."""

    type: Literal["resource_shift"] = "resource_shift"
    reason: str
    changes: dict[Literal["oxygen", "food", "water", "power", "morale"], float]


class EarthMessage(_Event):
    type: Literal["earth_message"] = "earth_message"
    kind: Literal["letter", "blueprint", "order", "news"]
    to: str | None = None
    sender: str
    text: str


class Whisper(_Event):
    """A visitor speaks into one colonist's ear. Only that colonist perceives it."""

    type: Literal["whisper"] = "whisper"
    to: str
    text: Annotated[str, Field(max_length=200)]


class CreatureArrived(_Event):
    type: Literal["creature_arrived"] = "creature_arrived"
    species: str
    name: str


class ArtifactFound(_Event):
    type: Literal["artifact_found"] = "artifact_found"
    near: str


class ColonistJoined(_Event):
    type: Literal["colonist_joined"] = "colonist_joined"
    colonist: Colonist


# --- the planet's own doing (engine/planet.py) ---------------------------------


class Breakdown(_Event):
    """Wear and tear: something in the colony fails without anyone's help."""

    type: Literal["breakdown"] = "breakdown"
    building: str
    damage: Annotated[float, Field(ge=0, le=100)]
    cause: str


class PlanetStirred(_Event):
    """The storyteller chose what happens next. Recorded just before it, for the glass box."""

    type: Literal["planet_stirred"] = "planet_stirred"
    kind: str
    mood: Literal["test", "gift", "story"]
    calm_hours: float | None  # None: nothing had happened yet on this timeline
    comfort: float
    odds: float


# --- agents and the council ---------------------------------------------------


class Spoke(_Event):
    type: Literal["spoke"] = "spoke"
    speaker: str
    channel: Literal["council", "nearby", "private"]
    to: str | None = None
    text: str


class Thought(_Event):
    """A private thought, with how it was produced (for the glass box)."""

    type: Literal["thought"] = "thought"
    colonist: str
    text: str
    model: str | None = None
    tokens: int = 0
    recalled: list[tuple[int, str, float]] = Field(default_factory=list)
    fallback: str | None = None
    intents: list[dict] = Field(default_factory=list)  # the structured output, as returned
    ms: int | None = None  # how long the mind took to answer


class Reflected(_Event):
    """An insight an agent drew from its own memories."""

    type: Literal["reflected"] = "reflected"
    colonist: str
    text: str


class ProposalMade(_Event):
    type: Literal["proposal_made"] = "proposal_made"
    proposal: Proposal


class VoteCast(_Event):
    type: Literal["vote_cast"] = "vote_cast"
    proposal: str
    voter: str
    yes: bool
    reason: str = ""


class ProposalResolved(_Event):
    type: Literal["proposal_resolved"] = "proposal_resolved"
    proposal: str
    approved: bool


class TrustChanged(_Event):
    type: Literal["trust_changed"] = "trust_changed"
    source: str
    target: str
    delta: float
    reason: str


class Discovery(_Event):
    type: Literal["discovery"] = "discovery"
    by: str
    key: str
    title: str
    detail: str = ""


class ChildBorn(_Event):
    type: Literal["child_born"] = "child_born"
    child: Colonist


class Woke(_Event):
    """Who the graph woke this turn and why: the routing decision, for the glass box."""

    type: Literal["woke"] = "woke"
    turn: int
    awake: list[str]
    why: dict[str, list[str]] = Field(default_factory=dict)
    skipped: list[str] = Field(default_factory=list)  # wanted to think, past the cap


class IntentRejected(_Event):
    """The engine refused something an agent tried to do. Shown in the glass box."""

    type: Literal["intent_rejected"] = "intent_rejected"
    colonist: str
    reason: str


Event = Annotated[
    TimePassed
    | SolStarted
    | BuildingRepaired
    | StructureCompleted
    | RepairAssigned
    | ResourceAlarm
    | ColonistDied
    | CameOfAge
    | MeteorShower
    | Quake
    | WeatherChange
    | ResourceShift
    | EarthMessage
    | Whisper
    | CreatureArrived
    | ArtifactFound
    | ColonistJoined
    | Breakdown
    | PlanetStirred
    | Spoke
    | Thought
    | Reflected
    | ProposalMade
    | VoteCast
    | ProposalResolved
    | TrustChanged
    | Discovery
    | ChildBorn
    | Woke
    | IntentRejected,
    Field(discriminator="type"),
]

EventAdapter: TypeAdapter[Event] = TypeAdapter(Event)

NARRATIVE_ONLY = (
    Spoke,
    Thought,
    Reflected,
    Whisper,
    SolStarted,
    ResourceAlarm,
    IntentRejected,
    Woke,
)

# Happenings that end a calm stretch, whoever caused them: the planet, Earth, a
# visitor, or the colonists themselves. The storyteller waits on these.
STIRS = (
    MeteorShower,
    Quake,
    WeatherChange,
    ResourceShift,
    EarthMessage,
    CreatureArrived,
    ArtifactFound,
    ColonistJoined,
    Breakdown,
    ColonistDied,
    ChildBorn,
    Discovery,
)
RECENT_CHOICES = 3  # how many of its own choices the storyteller avoids repeating


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, v))


def _saw(world: WorldState, kind: str) -> None:
    if kind not in world.planet.seen:
        world.planet.seen.append(kind)


def _damage(world: WorldState, impacts: list[Impact]) -> None:
    for hit in impacts:
        b = world.buildings.get(hit.building)
        if b and b.built:
            b.health = max(6.0, b.health - hit.damage)


def _apply_effect(world: WorldState, effect: Effect) -> None:
    match effect.kind:
        case "repair":
            world.buildings[effect.building].repairing_by = effect.worker
        case "build":
            world.buildings[effect.building].repairing_by = effect.worker
            world.resources.power = _clamp(world.resources.power - 20)
        case "ration":
            world.policy.water_ration = effect.water
        case "lights":
            world.policy.essential_lights_only = effect.essential_only
        case "law":
            world.laws.append(effect.text)
        case "adopt":
            world.pets[effect.pet] = effect.owner
            if effect.pet in world.strays:
                world.strays.remove(effect.pet)
            world.resources.morale = _clamp(world.resources.morale + 6)
        case "earth_reply":
            world.resources.water = _clamp(world.resources.water - 8 * effect.fraction)
            if "order:answered" not in world.planet.told:
                world.planet.told.append("order:answered")
        case "child" | "none":
            pass  # a child arrives through ChildBorn; "none" changes nothing


def apply(world: WorldState, event: Event) -> WorldState:
    """Return the state after `event`. Never mutates the input."""
    from . import physics  # local import: physics depends on event types

    w = world.model_copy(deep=True)
    w.seq += 1
    if isinstance(event, STIRS):
        w.planet.last_stir = w.clock
    match event:
        case TimePassed(hours=h):
            physics.advance(w, h)
        case BuildingRepaired() | StructureCompleted():
            b = w.buildings[event.building]
            b.health, b.built, b.repairing_by = 100.0, True, None
        case ColonistDied(colonist=cid, cause=cause):
            c = w.colonists[cid]
            c.alive, c.died_sol, c.cause_of_death = False, w.sol, cause
            for b in w.buildings.values():
                if b.repairing_by == cid:
                    b.repairing_by = None
            w.resources.morale = _clamp(w.resources.morale - 15)
        case CameOfAge(colonist=cid):
            w.colonists[cid].role = Role.SETTLER
        case MeteorShower(impacts=impacts):
            _damage(w, impacts)
            _saw(w, "meteor_shower")
        case Quake(impacts=impacts):
            _damage(w, impacts)
            _saw(w, "quake")
        case Breakdown(building=bid, damage=damage):
            _damage(w, [Impact(building=bid, damage=damage)])
            _saw(w, "breakdown")
        case PlanetStirred(kind=kind):
            w.planet.recent = [*w.planet.recent, kind][-RECENT_CHOICES:]
        case WeatherChange(kind=kind, hours=h):
            attr = f"{kind}_hours"
            setattr(w.weather, attr, getattr(w.weather, attr) + h)
            _saw(w, kind)
        case ResourceShift(changes=changes):
            for name, delta in changes.items():
                setattr(w.resources, name, _clamp(getattr(w.resources, name) + delta))
        case CreatureArrived(name=name):
            if name not in w.strays and name not in w.pets:
                w.strays.append(name)
        case RepairAssigned(building=bid, worker=who):
            w.buildings[bid].repairing_by = who
        case ArtifactFound():
            if "artifact" not in w.discoveries:
                w.discoveries.append("artifact")
        case ColonistJoined(colonist=c):
            w.colonists[c.id] = c.model_copy(deep=True)
        case ProposalMade(proposal=p):
            w.proposals[p.id] = p.model_copy(deep=True)
        case VoteCast(proposal=pid, voter=voter, yes=yes):
            w.proposals[pid].votes[voter] = yes
        case ProposalResolved(proposal=pid, approved=ok):
            p = w.proposals[pid]
            p.status = "approved" if ok else "rejected"
            if ok:
                _apply_effect(w, p.effect)
        case TrustChanged(source=src, target=dst, delta=d):
            trust = w.colonists[src].trust
            trust[dst] = round(_clamp(trust.get(dst, 0.5) + d, 0.0, 1.0), 3)
        case Discovery(key=key):
            if key not in w.discoveries:
                w.discoveries.append(key)
        case ChildBorn(child=child):
            w.colonists[child.id] = child.model_copy(deep=True)
            for pid in child.parents:
                w.colonists[pid].children.append(child.id)
            w.resources.morale = _clamp(w.resources.morale + 8)
        case _ if isinstance(event, NARRATIVE_ONLY):
            pass
        case EarthMessage(kind="blueprint", text=text):
            key = "blueprint:workshop" if "workshop" in text.lower() else "blueprint:unknown"
            if key not in w.discoveries:
                w.discoveries.append(key)
        case EarthMessage(kind="letter", to=to) if to:
            if f"letter:{to}" not in w.planet.told:
                w.planet.told.append(f"letter:{to}")
        case EarthMessage(kind="order"):
            if "order" not in w.planet.told:
                w.planet.told.append("order")
        case EarthMessage():
            pass
        case _:
            raise TypeError(f"no rule to apply {type(event).__name__}")
    return w
