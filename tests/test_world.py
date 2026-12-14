from colony.engine import Role, WorldState, seed_world
from colony.engine.models import Colonist, Traits
from colony.engine.rng import roll, stream


def test_seed_world_matches_the_story_opening():
    world = seed_world()
    assert world.sol == 214
    assert set(world.colonists) == {"ada", "kai", "ilya", "mira", "teo"}
    assert world.buildings["o2"].health == 42.0
    assert world.buildings["workshop"].built is False
    assert world.colonists["kai"].trust["mira"] > 0.9


def test_world_round_trips_through_json():
    world = seed_world()
    again = WorldState.model_validate_json(world.model_dump_json())
    assert again == world


def test_life_stages_drive_memory_window():
    base = {
        "id": "x",
        "name": "X Y",
        "short": "X",
        "role": Role.SETTLER,
        "lifespan": 80,
        "home": "domeA",
        "traits": Traits.from_values([0.5] * 5),
    }
    child = Colonist(age=4, **base)
    adult = Colonist(age=30, **base)
    elder = Colonist(age=76, **base)
    assert (child.stage, adult.stage, elder.stage) == ("child", "adult", "elder")
    assert child.memory_k < adult.memory_k
    assert elder.memory_k < adult.memory_k
    assert child.model_tier == "small" and adult.model_tier == "large"


def test_teo_is_an_elder_with_a_shrinking_memory():
    teo = seed_world().colonists["teo"]
    assert teo.stage == "elder"
    assert teo.memory_k < 8


def test_randomness_is_stable_across_processes():
    assert roll(214, "meteor", 3) == roll(214, "meteor", 3)
    assert roll(214, "meteor", 3) != roll(214, "meteor", 4)
    assert stream(1, "a").random() == stream(1, "a").random()
