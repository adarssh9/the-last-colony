"""Council rules: counting votes and making children."""

from __future__ import annotations

from .events import ChildBorn, ProposalResolved
from .intents import check_effect
from .models import Colonist, Role, Traits, WorldState
from .rng import stream

CHILD_NAMES = ["Nova", "Juno", "Rio", "Sela", "Tycho", "Ione", "Kiran", "Lumi", "Ash", "Vela"]
MUTATION = 0.12
INHERIT = 0.35


def tally(world: WorldState, proposal_id: str, force: bool = False) -> ProposalResolved | None:
    """Resolve a proposal once every voter has voted, or now if `force`.

    A simple majority of votes cast wins; ties fail. A proposal was possible when
    it was tabled, but votes take hours: a passed one is checked again against the
    world as it is now, so two builds approved together cannot spend the same
    materials twice.
    """
    p = world.proposals[proposal_id]
    if p.status != "open":
        return None
    voters = {c.id for c in world.voters()}
    if not force and not voters.issubset(p.votes):
        return None
    yes = sum(1 for v in p.votes.values() if v)
    approved = yes * 2 > len(p.votes)
    blocked = check_effect(world, p.effect) if approved else None
    return ProposalResolved(proposal=p.id, approved=approved, blocked=blocked)


def birth(world: WorldState, parents: tuple[str, str]) -> ChildBorn:
    """A child agent: crossed-over traits, a little mutation, inherited skills."""
    a, b = (world.colonists[p] for p in parents)
    rng = stream(world.seed, "birth", world.seq, *parents)
    genes = [
        (x if rng.random() < 0.5 else y) + rng.uniform(-MUTATION, MUTATION)
        for x, y in zip(a.traits.values(), b.traits.values(), strict=True)
    ]
    skills: dict[str, float] = {}
    for parent in (a, b):
        for skill, level in parent.skills.items():
            if level >= 0.3:
                skills[skill] = round(max(skills.get(skill, 0.0), level * INHERIT), 2)
    taken = {c.short for c in world.colonists.values()}
    first = next((n for n in CHILD_NAMES if n not in taken), f"Child{world.seq}")
    surname = f"{a.name.split()[-1]}-{b.name.split()[-1]}"
    cid = first.lower()
    child = Colonist(
        id=cid,
        name=f"{first} {surname}",
        short=first,
        role=Role.CHILD,
        age=0.0,
        lifespan=round(rng.uniform(84, 92), 1),
        traits=Traits.from_values(genes),
        home=a.home,
        bio=f"Born on Sol {world.sol} to {a.short} and {b.short}.",
        skills=skills,
        trust={a.id: 0.95, b.id: 0.95},
        parents=list(parents),
        born_sol=world.sol,
    )
    return ChildBorn(child=child)
