"""The rulebook's tables: what can be built, where expeditions go, which rules exist.

Plain data, imported by the events, the physics and the prompts alike, so every
part of the engine reads the same numbers.
"""

from __future__ import annotations

# building: (what unlocks it, materials it costs, power it costs)
BUILDABLE: dict[str, tuple[str, float, float]] = {
    "workshop": ("blueprint:workshop", 0.0, 20.0),
    "battery": ("battery_design", 35.0, 10.0),
    "recycler": ("water_recycling", 40.0, 10.0),
    "infirmary": ("field_medicine", 30.0, 10.0),
}
BUILT_DOES = {
    "workshop": "prints spare parts: materials slowly grow while power holds",
    "battery": "stores the day's sun: steadier power at night",
    "recycler": "reclaims grey water: a quarter less water used",
    "infirmary": "sick and injured colonists recover instead of weakening; anyone can treat",
}

# destination: (hours away, chance each member is hurt, how the colonists describe it)
EXPEDITIONS: dict[str, tuple[float, float, str]] = {
    "ice_fields": (10.0, 0.12, "the ice fields east of the drill: water, some scrap"),
    "old_lander": (14.0, 0.2, "the first lander's wreck: plenty of salvage"),
    "north_ridge": (20.0, 0.3, "the north ridge, where the signal comes from: dangerous"),
}
PLACES = {
    "ice_fields": "the ice fields",
    "old_lander": "the old lander",
    "north_ridge": "the north ridge",
}

# What an expedition can find: key -> (title, detail).
FINDS: dict[str, tuple[str, str]] = {
    "clean_aquifer": (
        "A clean aquifer under the ice",
        "Fresh water under a crust of dirty ice. The drill can reach it.",
    ),
    "lander_logs": (
        "The first lander's logs",
        "Navigation logs and a cache of parts from Sol 1, and a note in Teo's handwriting.",
    ),
    "ridge_tracks": ("Tracks on the ridge", "Too regular to be wind. They stop at a cliff."),
    "ridge_beacon": (
        "A beacon on the ridge",
        "Something built, not grown, ticking on the same 41-minute cycle as the crystal.",
    ),
}

RULES: dict[str, str] = {
    "food_ration": "food rationing: everyone eats 15% less, and morale and stress suffer",
    "double_shifts": "double shifts: repairs and building go 50% faster, and workers wear down",
}

STRESS_BREAKING = 0.75  # past this a colonist works slowly and picks fights
