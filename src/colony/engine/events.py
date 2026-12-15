"""Events: the only way the world changes.

Every event is plain data. `apply()` is a pure function from (state, event) to the
next state, so folding the event log over the founding world reproduces any
moment of history exactly, without calling a model.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, TypeAdapter

from .catalog import BUILDABLE
from .models import Colonist, Effect, Expedition, Proposal, Role, WorldState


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
    changes: dict[Literal["oxygen", "food", "water", "power", "morale", "materials"], float]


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
    source: Literal["visitor", "earth"] = "visitor"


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


# --- the wider rulebook: expeditions, health, quarrels, Earth --------------------


class ExpeditionLeft(_Event):
    """Colonists walk out of the colony. What they will bring back is already rolled."""

    type: Literal["expedition_left"] = "expedition_left"
    expedition: Expedition


class ExpeditionReturned(_Event):
    """The trip comes home, carrying what was rolled when it left."""

    type: Literal["expedition_returned"] = "expedition_returned"
    expedition: Expedition


class FellIll(_Event):
    type: Literal["fell_ill"] = "fell_ill"
    colonist: str
    kind: Literal["fever", "injury"] = "fever"


class Treated(_Event):
    type: Literal["treated"] = "treated"
    patient: str
    by: str


class Quarrel(_Event):
    """Two strained colonists who trust each other little have it out."""

    type: Literal["quarrel"] = "quarrel"
    a: str
    b: str
    about: str


class Reconciled(_Event):
    type: Literal["reconciled"] = "reconciled"
    a: str
    b: str


class EarthStanding(_Event):
    """Mission control's opinion of the colony changes for a reason of its own."""

    type: Literal["earth_standing"] = "earth_standing"
    delta: float
    reason: str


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
    """The council's verdict. `blocked` is why a passed proposal could not go ahead:
    the world changed between tabling and the last vote (another build spent the
    materials, the patient recovered, the stray was adopted)."""

    type: Literal["proposal_resolved"] = "proposal_resolved"
    proposal: str
    approved: bool
    blocked: str | None = None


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
    | ExpeditionLeft
    | ExpeditionReturned
    | FellIll
    | Treated
    | Quarrel
    | Reconciled
    | EarthStanding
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
    ExpeditionLeft,
    ExpeditionReturned,
    FellIll,
    Quarrel,
    EarthStanding,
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


def _stress(c: Colonist, delta: float) -> None:
    c.stress = round(_clamp(c.stress + delta, 0.0, 1.0), 4)


def _trust(world: WorldState, a: str, b: str, delta: float) -> None:
    for x, y in ((a, b), (b, a)):
        t = world.colonists[x].trust
        t[y] = round(_clamp(t.get(y, 0.5) + delta, 0.0, 1.0), 3)


def _standing(world: WorldState, delta: float) -> None:
    world.earth.standing = round(_clamp(world.earth.standing + delta), 2)


def _apply_effect(world: WorldState, effect: Effect) -> None:
    match effect.kind:
        case "repair":
            world.buildings[effect.building].repairing_by = effect.worker
        case "build":
            _, materials, power = BUILDABLE.get(effect.building, ("", 0.0, 20.0))
            b = world.buildings[effect.building]
            if b.health <= 0:  # resuming a half-built one costs nothing more
                world.resources.power = _clamp(world.resources.power - power)
                world.resources.materials = _clamp(world.resources.materials - materials)
            b.repairing_by = effect.worker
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
            _standing(world, 12 * effect.fraction - 4)
            world.earth.order_since = None
        case "rule":
            if effect.on and effect.rule not in world.rules:
                world.rules.append(effect.rule)
            elif not effect.on and effect.rule in world.rules:
                world.rules.remove(effect.rule)
        case "exile":
            c = world.colonists[effect.colonist]
            c.away = "exiled"
            for b in world.buildings.values():
                if b.repairing_by == c.id:
                    b.repairing_by = None
            world.resources.morale = _clamp(world.resources.morale - 10)
            for other in world.present():
                _stress(other, 0.08)
        case "pardon":
            c = world.colonists[effect.colonist]
            if c.away == "exiled":
                c.away = None
                world.resources.morale = _clamp(world.resources.morale + 5)
        case "child" | "none" | "expedition":
            pass  # a child arrives through ChildBorn, an expedition through ExpeditionLeft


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
            _standing(w, -4)
            for other in w.present():
                if other.trust.get(cid, 0) > 0.7:
                    _stress(other, 0.2)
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
        case ColonistJoined(colonist=c, source=source):
            w.colonists[c.id] = c.model_copy(deep=True)
            if source == "earth":
                w.earth.last_settler = w.clock
        case ExpeditionLeft(expedition=x):
            w.expeditions[x.id] = x.model_copy(deep=True)
            for m in x.members:
                w.colonists[m].away = x.id
                for b in w.buildings.values():  # nobody repairs from the ice fields
                    if b.repairing_by == m:
                        b.repairing_by = None
            w.resources.food = _clamp(w.resources.food - 1.5 * len(x.members))
        case ExpeditionReturned(expedition=trip):
            xid = trip.id
            x = w.expeditions.pop(xid, trip)
            out, r = x.outcome, w.resources
            r.materials = _clamp(r.materials + out.materials)
            r.water = _clamp(r.water + out.water)
            r.food = _clamp(r.food + out.food)
            r.morale = _clamp(r.morale + 4)
            for m in x.members:
                c = w.colonists[m]
                if c.away == xid:
                    c.away = None
                hurt = out.injuries.get(m, 0.0)
                if hurt and c.alive:
                    c.health = max(5.0, c.health - hurt)
                    if hurt >= 12:
                        c.ill = "injury"
                        _saw(w, "injury")
                    _stress(c, 0.1)
            if out.find and out.find not in w.discoveries:
                w.discoveries.append(out.find)
            _saw(w, "expedition")
        case FellIll(colonist=cid, kind=kind):
            c = w.colonists[cid]
            c.ill = kind
            _stress(c, 0.1)
            _saw(w, kind)
        case Treated(patient=pid):
            c = w.colonists[pid]
            c.ill = None
            c.health = _clamp(c.health + 8)
            _stress(c, -0.05)
        case Quarrel(a=a, b=b):
            _trust(w, a, b, -0.06)
            for x in (a, b):
                _stress(w.colonists[x], 0.05)
            w.resources.morale = _clamp(w.resources.morale - 3)
            w.planet.last_quarrel = w.clock
        case Reconciled(a=a, b=b):
            _trust(w, a, b, 0.08)
            for x in (a, b):
                _stress(w.colonists[x], -0.08)
        case EarthStanding(delta=d):
            _standing(w, d)
            if w.earth.order_since is not None and d < 0:
                w.earth.order_since = None
                if "order:ignored" not in w.planet.told:
                    w.planet.told.append("order:ignored")
        case ProposalMade(proposal=p):
            w.proposals[p.id] = p.model_copy(deep=True)
        case VoteCast(proposal=pid, voter=voter, yes=yes):
            w.proposals[pid].votes[voter] = yes
        case ProposalResolved(proposal=pid, approved=ok, blocked=why):
            p = w.proposals[pid]
            p.status = "rejected" if not ok else "blocked" if why else "approved"
            if p.status == "approved":
                _apply_effect(w, p.effect)
            elif p.status == "rejected" and p.by in w.colonists:
                # losing a vote stings, most of all against friends
                author = w.colonists[p.by]
                _stress(author, 0.1)
                for voter, yes in p.votes.items():
                    if not yes and voter != p.by:
                        t = author.trust
                        t[voter] = round(_clamp(t.get(voter, 0.5) - 0.03, 0.0, 1.0), 3)
        case TrustChanged(source=src, target=dst, delta=d):
            trust = w.colonists[src].trust
            trust[dst] = round(_clamp(trust.get(dst, 0.5) + d, 0.0, 1.0), 3)
        case Discovery(key=key):
            if key not in w.discoveries:
                w.discoveries.append(key)
                _standing(w, 2)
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
                w.earth.order_since = w.clock
        case EarthMessage(kind="news"):
            mark = f"warning:{w.sol // 5}"
            if mark not in w.planet.told:
                w.planet.told.append(mark)
        case EarthMessage():
            pass
        case _:
            raise TypeError(f"no rule to apply {type(event).__name__}")
    return w
