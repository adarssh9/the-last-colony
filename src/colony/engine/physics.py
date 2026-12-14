"""Physics of the colony: resource flows, repairs, aging and health.

Rates are per in-game hour. A sol is 24 hours; aging is compressed by
`YEARS_PER_SOL` so that a recorded season can span generations.
"""

from __future__ import annotations

from .events import (
    BuildingRepaired,
    CameOfAge,
    ColonistDied,
    Event,
    ResourceAlarm,
    SolStarted,
    StructureCompleted,
    TimePassed,
    apply,
)
from .models import CHILDHOOD_ENDS, YEARS_PER_SOL, WorldState

ALARM_LEVELS = (30.0, 15.0)
WATCHED = ("oxygen", "food", "water", "power")


def _clamp(v: float) -> float:
    return max(0.0, min(100.0, v))


def advance(w: WorldState, h: float) -> None:
    """Move `w` forward by `h` hours, in place. Called only from `apply()`."""
    b, r, wx = w.buildings, w.resources, w.weather
    pop = len(w.living())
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
    load = 0.5 if w.policy.essential_lights_only else 0.7
    r.power = _clamp(r.power + (solar * 1.45 + wind * 0.5 - load - 0.15 * repairs) * 2.5 * h)
    r.oxygen = _clamp(r.oxygen + (b["o2"].efficiency * 1.1 + algae - 0.85 - pop * 0.03) * 2.5 * h)
    lit = 1.0 if r.power > 12 else 0.3
    crops = 1.2 if "cold_tomatoes" in learned else 1.0
    food = (
        b["greenhouse"].efficiency * 0.62 * lit * crops + rain * 0.4 + b["field"].efficiency * 0.2
    )
    r.food = _clamp(r.food + (food - 0.66 - pop * 0.02) * 1.35 * h)
    use = 0.58 * w.policy.water_ration / 0.9
    ice = 1.25 if "deep_ice" in learned else 1.0
    r.water = _clamp(r.water + (b["drill"].efficiency * 0.62 * ice + rain * 1.8 - use) * 1.8 * h)
    wonder = 5 if "north_signal" in learned else 0
    target = (r.oxygen + r.food + r.water + r.power) / 4 * 0.85 + rain * 15 + aurora * 10 + wonder
    r.morale = _clamp(r.morale + (target - r.morale) * min(1.0, 0.1 * h))

    for x in b.values():
        if not x.repairing_by:
            continue
        worker = w.colonists.get(x.repairing_by)
        if worker is None or not worker.alive:
            x.repairing_by = None
            continue
        skill = worker.skills.get("repair" if x.built else "construction", 0.3)
        rate = (6.0 if x.built else 3.5) * (0.5 + skill)
        x.health = min(100.0, x.health + rate * h)

    for c in w.living():
        c.age = round(c.age + h / 24 * YEARS_PER_SOL, 4)
        if r.oxygen < 15:
            c.health = _clamp(c.health - 6 * h)
        elif r.food < 8 or r.water < 8:
            c.health = _clamp(c.health - 1.5 * h)
        else:
            c.health = _clamp(c.health + 1.0 * h)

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
            cause = "lack of oxygen" if after.resources.oxygen < 15 else "hunger and thirst"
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
