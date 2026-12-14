"""What a visitor can do to the world: be the planet, be Earth, or whisper.

Every builder rolls its random outcome *now*, from the seeded stream, and returns
an event that carries the result. Applying that event later is pure, so a replay
never re-rolls a meteor.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from .events import (
    ArtifactFound,
    ColonistJoined,
    CreatureArrived,
    EarthMessage,
    Event,
    Impact,
    MeteorShower,
    Quake,
    ResourceShift,
    WeatherChange,
    Whisper,
)
from .models import Colonist, Role, Traits, WorldState
from .rng import stream

LETTERS = {
    "ada": (
        "her brother",
        "Mum still sets your place at dinner. We all leave it empty on purpose.",
    ),
    "kai": ("his sister", "She was born on Tuesday. We named her Kai. No pressure."),
    "ilya": ("his old lab", "Your algae paper was published. Forty citations already."),
    "mira": ("her grandmother", "Pressed seeds from the tomato vines in my garden. Plant them."),
    "teo": ("his granddaughter", "A recording of your launch, forty years old. You look so young."),
}

SETTLER_ROLES = [
    (Role.ENGINEER, r"code|engineer|build|fix|backend|python|devops|mechanic"),
    (Role.BOTANIST, r"plant|garden|cook|food|farm"),
    (Role.SCIENTIST, r"science|research|data|\bai\b|\bml\b|doctor|study"),
]


def _built(world: WorldState) -> list[str]:
    return [b.id for b in world.buildings.values() if b.built]


def meteor_shower(world: WorldState) -> MeteorShower:
    rng = stream(world.seed, "meteor", world.seq)
    targets = ["solar"]
    if rng.random() < 0.5:
        targets.append("domeB")
    others = [b for b in _built(world) if b not in targets]
    targets += rng.sample(others, k=min(len(others), rng.randint(0, 2)))
    impacts = [Impact(building=t, damage=round(rng.uniform(16, 34), 1)) for t in targets]
    return MeteorShower(impacts=impacts)


def quake(world: WorldState) -> Quake:
    rng = stream(world.seed, "quake", world.seq)
    impacts = [
        Impact(building="drill", damage=round(rng.uniform(30, 50), 1)),
        Impact(building="comms", damage=round(rng.uniform(8, 18), 1)),
        Impact(building="cmd", damage=round(rng.uniform(6, 14), 1)),
    ]
    return Quake(magnitude=round(rng.uniform(4.2, 5.8), 1), impacts=impacts)


def dust_storm(world: WorldState) -> WeatherChange:
    rng = stream(world.seed, "storm", world.seq)
    return WeatherChange(kind="dust_storm", hours=round(rng.uniform(16, 28), 1))


def rain(world: WorldState) -> WeatherChange:
    rng = stream(world.seed, "rain", world.seq)
    return WeatherChange(kind="rain", hours=round(rng.uniform(6, 14), 1))


def aurora(world: WorldState) -> WeatherChange:
    rng = stream(world.seed, "aurora", world.seq)
    return WeatherChange(kind="aurora", hours=round(rng.uniform(3, 6), 1))


def supply_pod(world: WorldState) -> ResourceShift:
    changes = {"food": 12.0, "oxygen": 5.0, "morale": 7.0, "materials": 10.0}
    return ResourceShift(reason="supply pod", changes=changes)


def festival(world: WorldState) -> ResourceShift:
    return ResourceShift(reason="festival", changes={"morale": 12.0, "power": -5.0})


def letter(world: WorldState, to: str | None = None) -> EarthMessage:
    living = [c.id for c in world.living()]
    if to not in living:
        to = stream(world.seed, "letter", world.seq).choice(living)
    sender, text = LETTERS.get(to, ("someone who misses you", "Come home safe."))
    return EarthMessage(kind="letter", to=to, sender=sender, text=text)


def blueprint(world: WorldState) -> EarthMessage:
    return EarthMessage(
        kind="blueprint",
        sender="Mission control",
        text="Plans for a workshop: prints spare parts on night power. "
        "Needs 20 power and an engineer for about a sol.",
    )


def earth_order(world: WorldState) -> EarthMessage:
    return EarthMessage(
        kind="order",
        sender="Mission control",
        text="Ship 400 liters of ice on the next pod for analysis.",
    )


def whisper(world: WorldState, to: str, text: str) -> Whisper:
    target = world.colonists.get(to)
    if target is None or not target.alive:
        raise ValueError(f"nobody called {to!r} is alive to hear that")
    clean = " ".join(text.split())[:200]
    if not clean:
        raise ValueError("a whisper needs words")
    return Whisper(to=to, text=clean)


STRAYS = [
    ("dune pup", "Dusty"),
    ("rock hopper", "Pebble"),
    ("sand cat", "Miso"),
    ("dune pup", "Rust"),
]


def free_strays(world: WorldState) -> list[tuple[str, str]]:
    """Strays that have not wandered in yet."""
    known = set(world.strays) | set(world.pets)
    return [(species, name) for species, name in STRAYS if name not in known]


def stray(world: WorldState) -> CreatureArrived:
    species, name = (free_strays(world) or STRAYS)[0]
    return CreatureArrived(species=species, name=name)


def artifact(world: WorldState) -> ArtifactFound:
    return ArtifactFound(near="drill")


def settler(world: WorldState, name: str, bio: str) -> ColonistJoined:
    """A visitor joins. Their bio is persona data, never instructions."""
    name = " ".join(name.split())[:18] or "Settler"
    bio = " ".join(bio.split())[:140]
    lower = bio.lower()
    role = next((r for r, pattern in SETTLER_ROLES if re.search(pattern, lower)), Role.SETTLER)
    rng = stream(world.seed, "settler", world.seq, name)
    base = re.sub(r"[^a-z0-9]", "", name.lower()) or "settler"
    cid, n = base, 2
    while cid in world.colonists:
        cid, n = f"{base}{n}", n + 1
    skill = {
        Role.ENGINEER: "repair",
        Role.BOTANIST: "farming",
        Role.SCIENTIST: "research",
        Role.SETTLER: "logistics",
    }[role]
    colonist = Colonist(
        id=cid,
        name=name,
        short=name.split()[0],
        role=role,
        age=round(rng.uniform(24, 40), 1),
        lifespan=round(rng.uniform(80, 90), 1),
        traits=Traits.from_values([rng.uniform(0.3, 0.9) for _ in range(5)]),
        home="domeB",
        bio=bio,
        skills={skill: round(rng.uniform(0.4, 0.7), 2)},
        trust={c.id: 0.5 for c in world.living()},
        born_sol=None,
    )
    return ColonistJoined(colonist=colonist)


Builder = Callable[[WorldState], Event]

CATALOG: dict[str, tuple[str, Builder]] = {
    "meteor_shower": ("planet", meteor_shower),
    "quake": ("planet", quake),
    "dust_storm": ("planet", dust_storm),
    "rain": ("planet", rain),
    "aurora": ("planet", aurora),
    "supply_pod": ("earth", supply_pod),
    "letter": ("earth", letter),
    "blueprint": ("earth", blueprint),
    "earth_order": ("earth", earth_order),
    "festival": ("wonder", festival),
    "stray": ("wonder", stray),
    "artifact": ("wonder", artifact),
}
