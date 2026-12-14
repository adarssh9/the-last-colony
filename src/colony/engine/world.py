"""The founding colony on Sol 214: five colonists, twelve structures, one cracked seal."""

from __future__ import annotations

from .models import Building, Colonist, Resources, Role, Traits, WorldState

BUILDINGS: list[tuple[str, str]] = [
    ("cmd", "Command center"),
    ("domeA", "Dome A"),
    ("domeB", "Dome B"),
    ("o2", "Oxygen plant"),
    ("greenhouse", "Greenhouse"),
    ("field", "Crop field"),
    ("lab", "Research lab"),
    ("drill", "Ice drill"),
    ("solar", "Solar array"),
    ("pad", "Landing pad"),
    ("comms", "Comms mast"),
    ("turbine", "Wind turbines"),
    ("workshop", "Workshop"),
]

FOUNDERS: list[dict] = [
    {
        "id": "ada",
        "name": "Ada Okafor",
        "short": "Ada",
        "role": Role.COMMANDER,
        "age": 41,
        "lifespan": 86,
        "traits": [0.55, 0.92, 0.6, 0.38, 0.3],
        "home": "domeA",
        "skills": {"leadership": 0.8, "logistics": 0.6},
        "bio": "Second commander of the colony. Trusts numbers over hope.",
    },
    {
        "id": "kai",
        "name": "Kai Moreno",
        "short": "Kai",
        "role": Role.ENGINEER,
        "age": 33,
        "lifespan": 84,
        "traits": [0.7, 0.6, 0.75, 0.7, 0.45],
        "home": "domeB",
        "skills": {"repair": 0.85, "construction": 0.7},
        "bio": "Fixes anything, promises a little too much.",
    },
    {
        "id": "ilya",
        "name": "Dr. Ilya Brandt",
        "short": "Ilya",
        "role": Role.SCIENTIST,
        "age": 58,
        "lifespan": 83,
        "traits": [0.95, 0.7, 0.3, 0.55, 0.5],
        "home": "domeA",
        "skills": {"biochemistry": 0.9, "research": 0.8},
        "bio": "Biochemist. Talks to the algae, and sometimes they answer.",
    },
    {
        "id": "mira",
        "name": "Mira Sol",
        "short": "Mira",
        "role": Role.BOTANIST,
        "age": 29,
        "lifespan": 88,
        "traits": [0.8, 0.65, 0.65, 0.85, 0.4],
        "home": "domeB",
        "skills": {"farming": 0.85, "cooking": 0.5},
        "bio": "Grew the first tomato on this planet and has not stopped since.",
    },
    {
        "id": "teo",
        "name": "Teodor Vance",
        "short": "Teo",
        "role": Role.ELDER,
        "age": 77,
        "lifespan": 85,
        "traits": [0.6, 0.5, 0.5, 0.8, 0.2],
        "home": "domeA",
        "skills": {"storytelling": 0.9, "leadership": 0.6},
        "bio": "Founder and first commander. His memory is fading; his stories are not.",
    },
]

FOUNDING_TRUST: dict[str, dict[str, float]] = {
    "ada": {"kai": 0.48, "ilya": 0.8, "mira": 0.66, "teo": 0.9},
    "kai": {"ada": 0.55, "ilya": 0.7, "mira": 0.94, "teo": 0.75},
    "ilya": {"ada": 0.78, "kai": 0.62, "mira": 0.7, "teo": 0.85},
    "mira": {"ada": 0.6, "kai": 0.94, "ilya": 0.72, "teo": 0.8},
    "teo": {"ada": 0.88, "kai": 0.7, "ilya": 0.8, "mira": 0.77},
}


def seed_world(seed: int = 214) -> WorldState:
    """The colony as it stands when the story starts."""
    buildings = {bid: Building(id=bid, name=name) for bid, name in BUILDINGS}
    buildings["o2"].health = 42.0
    buildings["workshop"].built = False
    buildings["workshop"].health = 0.0

    colonists = {}
    for spec in FOUNDERS:
        data = dict(spec)
        data["traits"] = Traits.from_values(data["traits"])
        data["trust"] = dict(FOUNDING_TRUST[spec["id"]])
        colonists[spec["id"]] = Colonist(**data)

    world = WorldState(
        seed=seed,
        resources=Resources(),
        buildings=buildings,
        colonists=colonists,
        laws=[
            "Rule 1: nobody walks the ridge alone",
            "Rule 2: oxygen before comfort",
            "Rule 3: the council votes; the commander may veto once per sol",
        ],
        discoveries=[],
    )
    world.planet.last_stir = world.clock  # a new colony gets a few quiet hours to settle in
    return world
