"""Physics of the colony: resource flows, repairs, aging and health.

Rates are per in-game hour. A sol is 24 hours; aging is compressed by
`YEARS_PER_SOL` so that a recorded season can span generations.
"""

from __future__ import annotations

from .events import (
    BuildingRepaired,
    CameOfAge,
    ColonistDied,
    EarthStanding,
    Event,
    ExpeditionReturned,
    ResourceAlarm,
    SolStarted,
    StructureCompleted,
    TimePassed,
    apply,
)
from .models import CHILDHOOD_ENDS, YEARS_PER_SOL, WorldState
from .rulebook import quarrel, strained, stress_target

ORDER_PATIENCE = 48.0  # hours Mission control waits for an answer before giving up

ALARM_LEVELS = (30.0, 15.0)
WATCHED = ("oxygen", "food", "water", "power")


def _clamp(v: float) -> float:
    return max(0.0, min(100.0, v))


def _eff(w: WorldState, bid: str) -> float:
    b = w.buildings.get(bid)
    return b.efficiency if b else 0.0


def advance(w: WorldState, h: float) -> None:
    """Move `w` forward by `h` hours, in place. Called only from `apply()`."""
    b, r, wx = w.buildings, w.resources, w.weather
    pop = sum(1 for c in w.living() if c.away != "exiled")
    storm = 1.0 if wx.dust_storm_hours > 0 else 0.0
    rain = 1.0 if wx.rain_hours > 0 else 0.0
    aurora = 1.0 if wx.aurora_hours > 0 else 0.0
    light = w.daylight
    learned = set(w.discoveries)
    algae = 0.55 if "algae" in learned else 0.0
    repairs = sum(1 for x in b.values() if x.repairing_by)

    storm_loss = 0.4 if "storm_reading" in learned else 0.8
    solar = b["solar"].efficiency * light * (1 - storm_loss * storm)
    wind = (0.35 + 0.7 * storm) * b["turbine"].efficiency
    load = (0.5 if w.policy.essential_lights_only else 0.7) - 0.1 * _eff(w, "battery")
    r.power = _clamp(r.power + (solar * 1.45 + wind * 0.5 - load - 0.15 * repairs) * 2.5 * h)
    if b["workshop"].built and r.power > 25:
        r.materials = _clamp(r.materials + 0.3 * b["workshop"].efficiency * h)
    r.oxygen = _clamp(r.oxygen + (b["o2"].efficiency * 1.1 + algae - 0.85 - pop * 0.03) * 2.5 * h)
    lit = 1.0 if r.power > 12 else 0.3
    crops = 1.2 if "cold_tomatoes" in learned else 1.0
    food = (
        b["greenhouse"].efficiency * 0.62 * lit * crops + rain * 0.4 + b["field"].efficiency * 0.2
    )
    eat = (0.66 + pop * 0.02) * (0.85 if "food_ration" in w.rules else 1.0)
    r.food = _clamp(r.food + (food - eat) * 1.35 * h)
    use = 0.58 * w.policy.water_ration / 0.9 * (1 - 0.25 * _eff(w, "recycler"))
    ice = (1.25 if "deep_ice" in learned else 1.0) + (0.15 if "clean_aquifer" in learned else 0)
    r.water = _clamp(r.water + (b["drill"].efficiency * 0.62 * ice + rain * 1.8 - use) * 1.8 * h)
    wonder = 5 if "north_signal" in learned else 0
    strain = (4 if "food_ration" in w.rules else 0) + (2 if "double_shifts" in w.rules else 0)
    target = (r.oxygen + r.food + r.water + r.power) / 4 * 0.85 + rain * 15 + aurora * 10
    target += wonder - strain
    r.morale = _clamp(r.morale + (target - r.morale) * min(1.0, 0.1 * h))

    for x in b.values():
        if not x.repairing_by:
            continue
        worker = w.colonists.get(x.repairing_by)
        if worker is None or not worker.present:
            x.repairing_by = None
            continue
        skill = worker.skills.get("repair" if x.built else "construction", 0.3)
        rate = (6.0 if x.built else 3.5) * (0.5 + skill)
        rate /= sum(1 for y in b.values() if y.repairing_by == worker.id)  # one pair of hands
        if "double_shifts" in w.rules:
            rate *= 1.5
        if strained(worker):
            rate *= 0.6
        if worker.ill:
            rate *= 0.3
        x.health = min(100.0, x.health + rate * h)

    infirmary = w.built("infirmary")
    for c in w.living():
        c.age = round(c.age + h / 24 * YEARS_PER_SOL, 4)
        here = c.away is None  # the colony's air and stores only fail those inside it
        if here and r.oxygen < 15:
            c.health = _clamp(c.health - 6 * h)
        elif here and (r.food < 8 or r.water < 8):
            c.health = _clamp(c.health - 1.5 * h)
        elif c.ill == "fever":  # a fever wears you down until someone treats it
            c.health = _clamp(c.health + (0.5 if infirmary else -0.4) * h)
        elif c.ill == "injury":  # injuries mend slowly on their own, faster with care
            c.health = _clamp(c.health + (0.8 if infirmary else 0.2) * h)
            if c.health >= 95:
                c.ill = None
        else:
            c.health = _clamp(c.health + 1.0 * h)
        if c.away != "exiled":
            t = stress_target(w, c)
            c.stress = round(max(0.0, min(1.0, c.stress + (t - c.stress) * min(1.0, 0.04 * h))), 4)

    for attr in ("dust_storm_hours", "rain_hours", "aurora_hours"):
        setattr(wx, attr, max(0.0, getattr(wx, attr) - h))

    w.hour += h
    while w.hour >= 24:
        w.hour -= 24
        w.sol += 1


def derive(before: WorldState, after: WorldState) -> list[Event]:
    """Consequences of a time step that deserve their own event."""
    out: list[Event] = []
    for n in range(before.sol + 1, after.sol + 1):
        out.append(SolStarted(number=n))

    for bid, b in after.buildings.items():
        prev = before.buildings[bid]
        if b.repairing_by and b.health >= 100:
            out.append(
                StructureCompleted(building=bid)
                if not prev.built
                else BuildingRepaired(building=bid)
            )

    for cid, c in after.colonists.items():
        if not c.alive:
            continue
        if c.health <= 0:
            r, here = after.resources, c.away is None
            if here and r.oxygen < 15:
                cause = "lack of oxygen"
            elif here and (r.food < 8 or r.water < 8):
                cause = "hunger and thirst"
            else:
                cause = {"fever": "fever", "injury": "their injuries"}.get(
                    c.ill or "", "exhaustion"
                )
            out.append(ColonistDied(colonist=cid, cause=cause))
        elif c.age >= c.lifespan:
            out.append(ColonistDied(colonist=cid, cause="old age"))
        elif before.colonists[cid].age < CHILDHOOD_ENDS <= c.age:
            out.append(CameOfAge(colonist=cid))

    for name in WATCHED:
        was, now = getattr(before.resources, name), getattr(after.resources, name)
        for level in ALARM_LEVELS:
            if was >= level > now:
                out.append(ResourceAlarm(resource=name, value=round(now, 1)))

    for x in after.expeditions.values():
        if before.clock < x.back_at <= after.clock:
            out.append(ExpeditionReturned(expedition=x.model_copy(deep=True)))

    since = after.earth.order_since
    if since is not None and before.clock - since < ORDER_PATIENCE <= after.clock - since:
        reason = "Mission control stopped waiting for the ice it asked for"
        out.append(EarthStanding(delta=-12, reason=reason))

    if int(before.clock) != int(after.clock):  # once an hour, two strained colonists may argue
        fight = quarrel(after)
        if fight:
            out.append(fight)
    return out


def simulate(world: WorldState, hours: float, step: float = 1.0) -> tuple[WorldState, list[Event]]:
    """Run physics for `hours`, returning the new state and every event it produced."""
    events: list[Event] = []
    left = hours
    while left > 1e-9:
        h = min(step, left)
        tick = TimePassed(hours=h)
        nxt = apply(world, tick)
        derived = derive(world, nxt)
        events.append(tick)
        for e in derived:
            nxt = apply(nxt, e)
        events.extend(derived)
        world, left = nxt, left - h
    return world, events
