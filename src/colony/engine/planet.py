"""The planet as a storyteller: what happens when nobody is watching.

Visitors can drop meteors and send letters, but a recorded season has no
visitors, and a colony left alone settles into comfort and runs out of things
to decide. The planet keeps the story moving the way a game director does:

- When: nothing stirs for `QUIET_HOURS` after anything happens. After that,
  the odds of something happening climb with every calm hour, up to
  `MAX_ODDS` an hour, so a quiet colony gets about two happenings a sol.
- What: a thriving colony gets tested (breakdowns, storms, meteors, quakes,
  demands from Earth). A struggling one is never tested; it gets a break
  (rain, an aurora, a supply pod) or a story instead. One-time stories (an
  artifact under the drill, a blueprint, a stray, letters from home) come
  once each, and the planet avoids repeating its last few choices.

Every roll comes from the seeded stream and is recorded as ordinary events
(a `PlanetStirred` that explains the choice, then the happening itself), so a
replay never re-rolls. The timeline's name is part of the roll, so a rewound
timeline gets a different planet and history can go another way.
"""

from __future__ import annotations

import random

from . import interventions as iv
from .events import Breakdown, EarthMessage, Event, FellIll, PlanetStirred
from .models import WorldState
from .rng import stream
from .rulebook import earth_settler

QUIET_HOURS = 6.0  # nothing stirs this soon after the last happening
PATIENCE = 24.0  # calm hours, past the quiet, for the odds to reach their cap
MAX_ODDS = 0.5  # the most likely an hour can be to bring something
DANGER = 30.0  # below this level of any supply, the planet stops testing
REPEAT = 0.3  # weight kept by a choice the planet made recently

# What the planet can do, by mood, with base weights.
TESTS = {
    "breakdown": 3.0,
    "dust_storm": 1.5,
    "meteor_shower": 1.0,
    "quake": 0.8,
    "earth_order": 0.8,
    "fever": 1.0,
}
GIFTS = {"rain": 1.0, "aurora": 0.8, "supply_pod": 0.6}
STORIES = {
    "artifact": 1.2,
    "blueprint": 1.2,
    "stray": 0.8,
    "letter": 1.0,
    "settler": 1.5,
    "earth_warning": 2.0,
}
SETTLER_STANDING = 70.0  # Mission control sends people to a colony it trusts
WARNING_STANDING = 25.0
SETTLER_GAP = 96.0  # hours between settlers from Earth
MAX_COLONISTS = 8

LABELS = {
    "breakdown": "something breaks",
    "dust_storm": "a dust storm",
    "meteor_shower": "a meteor shower",
    "quake": "a quake",
    "earth_order": "a demand from Earth",
    "rain": "rain",
    "aurora": "an aurora",
    "supply_pod": "a supply pod",
    "artifact": "something under the drill",
    "blueprint": "a blueprint from Earth",
    "stray": "a stray",
    "letter": "a letter from home",
    "fever": "a fever",
    "settler": "a new colonist from Earth",
    "earth_warning": "a warning from Mission control",
}

# Wear and tear: how likely each building is to fail, and what failing looks like.
WEAR: dict[str, tuple[float, list[str]]] = {
    "o2": (
        3.0,
        ["A seal on the oxygen plant cracked again.", "The oxygen plant's cells are running hot."],
    ),
    "drill": (
        2.0,
        ["The ice drill's bit jammed in frozen regolith.", "The ice drill's pump lost pressure."],
    ),
    "solar": (
        2.0,
        ["Fine dust scoured a row of solar panels.", "A solar tracker motor stalled."],
    ),
    "greenhouse": (
        2.0,
        ["A greenhouse vent stuck shut.", "A bank of grow lights burned out."],
    ),
    "turbine": (1.2, ["A turbine bearing seized."]),
    "domeA": (1.0, ["Dome A sprang a slow leak."]),
    "domeB": (1.0, ["Dome B sprang a slow leak."]),
    "comms": (0.8, ["The comms mast drifted out of alignment."]),
    "cmd": (0.8, ["The command center's air scrubber faulted."]),
    "workshop": (0.8, ["The workshop printer's nozzle clogged."]),
    "lab": (0.6, ["The lab centrifuge shook itself off its mount."]),
    "field": (0.6, ["An irrigation line in the crop field froze and split."]),
    "pad": (0.3, ["A landing light on the pad shorted out."]),
    "battery": (1.0, ["A cell in the battery bank swelled and tripped the breaker."]),
    "recycler": (1.0, ["The water recycler's membrane clogged with grit."]),
    "infirmary": (0.5, ["The infirmary's air filter failed its check."]),
}


def calm_hours(world: WorldState) -> float | None:
    """Hours since anything happened, or None if nothing has on this timeline."""
    last = world.planet.last_stir
    return None if last is None else max(0.0, world.clock - last)


def comfort(world: WorldState) -> float:
    """How well the colony is doing, from 0 to 1: supplies, then upkeep."""
    r = world.resources
    supplies = (r.oxygen + r.food + r.water + r.power) / 400
    built = [b.health for b in world.buildings.values() if b.built]
    upkeep = sum(built) / (100 * len(built)) if built else 0.0
    return round(0.7 * supplies + 0.3 * upkeep, 3)


def in_danger(world: WorldState) -> bool:
    r = world.resources
    low = min(r.oxygen, r.food, r.water, r.power) < DANGER
    return low or any(c.health < 50 for c in world.living())


def odds(world: WorldState, hours: float = 1.0) -> float:
    """The chance that something happens in the next `hours`."""
    calm = calm_hours(world)
    if calm is not None and calm < QUIET_HOURS:
        return 0.0
    hourly = MAX_ODDS if calm is None else min(MAX_ODDS, (calm - QUIET_HOURS) / PATIENCE)
    return round(min(1.0, hourly * hours), 4)


def _worn(world: WorldState) -> list[str]:
    """Buildings in good enough shape to break."""
    return [
        bid
        for bid, b in world.buildings.items()
        if bid in WEAR and b.built and b.health >= 70 and not b.repairing_by
    ]


def _unlettered(world: WorldState) -> list[str]:
    return [
        c.id
        for c in world.living()
        if c.id in iv.LETTERS and f"letter:{c.id}" not in world.planet.told
    ]


def _could_fall_ill(world: WorldState) -> list[str]:
    return [c.id for c in world.present() if not c.ill and c.stage != "child"]


def _settler_due(world: WorldState) -> bool:
    e = world.earth
    if e.standing < SETTLER_STANDING or len(world.present()) >= MAX_COLONISTS:
        return False
    return e.last_settler is None or world.clock - e.last_settler >= SETTLER_GAP


def options(world: WorldState) -> dict[str, tuple[str, float]]:
    """Everything the planet could do now: kind -> (mood, weight)."""
    c = comfort(world)
    out: dict[str, tuple[str, float]] = {}
    if not in_danger(world):
        for kind, base in TESTS.items():
            out[kind] = ("test", base * 2 * c * (_wear_odds(world) if kind == "breakdown" else 1))
    for kind, base in GIFTS.items():
        out[kind] = ("gift", base * (0.3 + 2 * (1 - c)))
    pod = out["supply_pod"]
    out["supply_pod"] = (pod[0], pod[1] * world.earth.standing / 55)
    for kind, base in STORIES.items():
        out[kind] = ("story", base)

    b, told = world.buildings, world.planet.told
    possible = {
        "breakdown": bool(_worn(world)),
        "earth_order": "order" not in told,
        "artifact": "artifact" not in world.discoveries and b["drill"].built,
        "blueprint": "blueprint:workshop" not in world.discoveries and not b["workshop"].built,
        "stray": bool(iv.free_strays(world)),
        "letter": bool(_unlettered(world)),
        "fever": bool(_could_fall_ill(world)),
        "settler": _settler_due(world),
        "earth_warning": world.earth.standing < WARNING_STANDING
        and f"warning:{world.sol // 5}" not in told,
    }
    out = {k: v for k, v in out.items() if possible.get(k, True)}
    return {
        k: (mood, w * (REPEAT if k in world.planet.recent else 1.0)) for k, (mood, w) in out.items()
    }


def _wear_odds(world: WorldState) -> float:
    """Machine listening catches failures early: breakdowns come half as often."""
    return 0.5 if "machine_listening" in world.discoveries else 1.0


def breakdown(world: WorldState, rng: random.Random) -> Breakdown:
    worn = _worn(world)
    bid = rng.choices(worn, weights=[WEAR[x][0] for x in worn])[0]
    return Breakdown(
        building=bid, damage=round(rng.uniform(15, 32), 1), cause=rng.choice(WEAR[bid][1])
    )


def happen(kind: str, world: WorldState, rng: random.Random) -> Event:
    """Build the event for `kind`, rolling its outcome now."""
    match kind:
        case "breakdown":
            return breakdown(world, rng)
        case "letter":
            return iv.letter(world, to=rng.choice(_unlettered(world)))
        case "fever":
            return FellIll(colonist=rng.choice(_could_fall_ill(world)), kind="fever")
        case "settler":
            joined = earth_settler(world, rng)
            if joined:
                return joined
            return iv.supply_pod(world)
        case "earth_warning":
            return EarthMessage(
                kind="news",
                sender="Mission control",
                text="The board is reviewing whether to keep funding the colony. "
                "Answer our requests and send us results.",
            )
        case _:
            return iv.CATALOG[kind][1](world)


def stir(world: WorldState, hours: float = 1.0, *keys: object) -> list[Event]:
    """Maybe make something happen in the next `hours`. `keys` vary the dice per timeline."""
    p = odds(world, hours)
    rng = stream(world.seed, "planet", *keys, world.seq)
    if p <= 0 or rng.random() >= p:
        return []
    choices = options(world)
    if not choices:
        return []
    kinds = sorted(choices)
    kind = rng.choices(kinds, weights=[choices[k][1] for k in kinds])[0]
    calm = calm_hours(world)
    why = PlanetStirred(
        kind=kind,
        mood=choices[kind][0],
        calm_hours=None if calm is None else round(calm, 1),
        comfort=comfort(world),
        odds=p,
    )
    return [why, happen(kind, world, rng)]


def describe(e: PlanetStirred) -> str:
    """One line for the feed: what the planet chose and why."""
    after = "a long quiet" if e.calm_hours is None else f"{e.calm_hours:.0f} quiet hours"
    what = LABELS.get(e.kind, e.kind.replace("_", " "))
    lead = f"The planet stirs after {after}"
    if e.mood == "test":
        return f"{lead}. The colony is doing well ({e.comfort:.0%}), so it is tested: {what}."
    if e.mood == "gift":
        return f"{lead}. The colony is struggling ({e.comfort:.0%}), so it gets a break: {what}."
    return f"{lead}: {what}."
