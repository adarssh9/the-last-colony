"""Pydantic models for everything that exists in the colony.

The world is plain data. Nothing here calls an LLM or touches the clock: the same
state plus the same events always produces the same next state.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field

Unit = Annotated[float, Field(ge=0.0, le=1.0)]
Percent = Annotated[float, Field(ge=0.0, le=100.0)]

# One sol is compressed to a quarter year of aging so generations fit in a season.
YEARS_PER_SOL = 0.25
CHILDHOOD_ENDS = 16.0
ELDER_FRACTION = 0.8


class Role(StrEnum):
    COMMANDER = "commander"
    ENGINEER = "engineer"
    SCIENTIST = "scientist"
    BOTANIST = "botanist"
    ELDER = "elder"
    CHILD = "child"
    SETTLER = "settler"


class Traits(BaseModel):
    """Big Five personality, the part of the 'genome' a child inherits."""

    openness: Unit
    conscientiousness: Unit
    extraversion: Unit
    agreeableness: Unit
    neuroticism: Unit

    def values(self) -> list[float]:
        return [
            self.openness,
            self.conscientiousness,
            self.extraversion,
            self.agreeableness,
            self.neuroticism,
        ]

    @classmethod
    def from_values(cls, v: list[float]) -> Traits:
        names = list(cls.model_fields)
        return cls(**{n: round(min(1.0, max(0.0, x)), 3) for n, x in zip(names, v, strict=True)})


class Colonist(BaseModel):
    id: str
    name: str
    short: str
    role: Role
    age: float
    lifespan: float
    traits: Traits
    home: str
    bio: str = ""
    skills: dict[str, Unit] = Field(default_factory=dict)
    trust: dict[str, Unit] = Field(default_factory=dict)
    parents: list[str] = Field(default_factory=list)
    children: list[str] = Field(default_factory=list)
    location: str = "plaza"
    health: Percent = 100.0
    alive: bool = True
    born_sol: int | None = None
    died_sol: int | None = None
    cause_of_death: str | None = None

    @property
    def stage(self) -> Literal["child", "adult", "elder"]:
        if self.age < CHILDHOOD_ENDS:
            return "child"
        if self.age >= self.lifespan * ELDER_FRACTION:
            return "elder"
        return "adult"

    @property
    def memory_k(self) -> int:
        """How many memories this agent can pull into one thought.

        Children start small and grow; elders slowly lose recall.
        """
        if self.stage == "child":
            return 2 + int(self.age // 4)
        if self.stage == "elder":
            over = self.age - self.lifespan * ELDER_FRACTION
            return max(2, 7 - int(over // 2))
        return 8

    @property
    def model_tier(self) -> Literal["small", "large"]:
        return "small" if self.stage == "child" else "large"


class Building(BaseModel):
    id: str
    name: str
    health: Percent = 100.0
    built: bool = True
    repairing_by: str | None = None

    @property
    def efficiency(self) -> float:
        return self.health / 100.0 if self.built else 0.0


class Resources(BaseModel):
    oxygen: Percent = 61.0
    food: Percent = 72.0
    water: Percent = 66.0
    power: Percent = 44.0
    morale: Percent = 58.0


class Weather(BaseModel):
    dust_storm_hours: float = 0.0
    rain_hours: float = 0.0
    aurora_hours: float = 0.0


class Policy(BaseModel):
    water_ration: Annotated[float, Field(ge=0.5, le=1.0)] = 0.9
    essential_lights_only: bool = False


class Planet(BaseModel):
    """What the planet's storyteller keeps track of (see engine/planet.py).

    Like everything else in the world, it changes only by applying events.
    """

    last_stir: float | None = None  # colony clock, in hours, of the last thing that happened
    recent: list[str] = Field(default_factory=list)  # the storyteller's last few choices
    told: list[str] = Field(default_factory=list)  # one-time stories already told
    seen: list[str] = Field(default_factory=list)  # trouble lived through, which opens research


# Effects are what an approved proposal does to the world. The council can only
# vote on effects the engine knows how to apply.


class RepairEffect(BaseModel):
    kind: Literal["repair"] = "repair"
    building: str
    worker: str


class RationEffect(BaseModel):
    kind: Literal["ration"] = "ration"
    water: Annotated[float, Field(ge=0.5, le=1.0)]


class LightsEffect(BaseModel):
    kind: Literal["lights"] = "lights"
    essential_only: bool


class BuildEffect(BaseModel):
    kind: Literal["build"] = "build"
    building: str
    worker: str


class LawEffect(BaseModel):
    kind: Literal["law"] = "law"
    text: Annotated[str, Field(min_length=5, max_length=160)]


class ChildEffect(BaseModel):
    kind: Literal["child"] = "child"
    parents: tuple[str, str]


class AdoptEffect(BaseModel):
    kind: Literal["adopt"] = "adopt"
    pet: str
    owner: str


class EarthReplyEffect(BaseModel):
    kind: Literal["earth_reply"] = "earth_reply"
    order: str
    fraction: Unit


class NoEffect(BaseModel):
    """A decision with no mechanical effect, such as 'stay near the domes'."""

    kind: Literal["none"] = "none"


Effect = Annotated[
    RepairEffect
    | RationEffect
    | LightsEffect
    | BuildEffect
    | LawEffect
    | ChildEffect
    | AdoptEffect
    | EarthReplyEffect
    | NoEffect,
    Field(discriminator="kind"),
]


class Proposal(BaseModel):
    id: str
    by: str
    title: str
    detail: str = ""
    effect: Effect
    sol: int
    votes: dict[str, bool] = Field(default_factory=dict)
    status: Literal["open", "approved", "rejected"] = "open"


class WorldState(BaseModel):
    seed: int
    sol: int = 214
    hour: float = 15.6
    seq: int = 0
    resources: Resources = Field(default_factory=Resources)
    buildings: dict[str, Building]
    colonists: dict[str, Colonist]
    weather: Weather = Field(default_factory=Weather)
    policy: Policy = Field(default_factory=Policy)
    laws: list[str] = Field(default_factory=list)
    proposals: dict[str, Proposal] = Field(default_factory=dict)
    discoveries: list[str] = Field(default_factory=list)
    pets: dict[str, str] = Field(default_factory=dict)
    strays: list[str] = Field(default_factory=list)
    planet: Planet = Field(default_factory=Planet)

    def living(self) -> list[Colonist]:
        return [c for c in self.colonists.values() if c.alive]

    def voters(self) -> list[Colonist]:
        return [c for c in self.living() if c.stage != "child"]

    @property
    def daylight(self) -> float:
        """0 at night, 1 at noon."""
        elev = math.sin((self.hour - 6.0) / 12.0 * math.pi)
        return max(0.0, min(1.0, (elev + 0.05) / 0.35))

    @property
    def clock(self) -> float:
        """Hours since Sol 0, for measuring how long something has lasted."""
        return self.sol * 24 + self.hour

    @property
    def is_night(self) -> bool:
        return self.hour >= 22.6 or self.hour < 5.3

    @property
    def stamp(self) -> str:
        h = int(self.hour)
        m = int((self.hour - h) * 60)
        return f"Sol {self.sol}, {h:02d}:{m:02d}"
