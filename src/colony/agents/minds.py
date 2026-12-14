"""Minds decide what an agent does with its turn.

`LLMMind` asks a language model for a structured `AgentTurn`. `RuleMind` is the
colony's instinct: deterministic heuristics that need no key. It records demo
seasons offline and takes over whenever a model call fails or the token budget
for the sol is spent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..engine.intents import (
    RESEARCH_HINTS,
    AgentTurn,
    FeelIntent,
    ProposeIntent,
    RepairIntent,
    ResearchIntent,
    SayIntent,
    VoteIntent,
    open_research,
    researchers,
)
from ..engine.models import (
    AdoptEffect,
    BuildEffect,
    ChildEffect,
    Colonist,
    LightsEffect,
    Proposal,
    RationEffect,
    Role,
    WorldState,
)
from ..engine.rng import stream
from .llm import Budget, Router, usage_tokens
from .memory import Recalled
from .prompts import messages, reflection_messages


@dataclass
class Decision:
    turn: AgentTurn
    tokens: int = 0
    model: str = "instinct"
    recalled: list[Recalled] = field(default_factory=list)


class Mind(Protocol):
    name: str

    def decide(
        self, agent: Colonist, world: WorldState, memories: list[Recalled], recent: list[Recalled]
    ) -> Decision: ...

    def reflect(self, agent: Colonist, memories: list[Recalled]) -> str | None: ...


class LLMMind:
    name = "llm"

    def __init__(self, router: Router | None = None, budget: Budget | None = None) -> None:
        self.router = router or Router()
        self.budget = budget or Budget(self.router.settings.sol_token_budget)

    def decide(self, agent, world, memories, recent) -> Decision:
        if not self.budget.allows(world.sol):
            raise BudgetSpent(world.sol)
        tier = "small" if agent.model_tier == "small" else "fast"
        out = self.router.chain(tier, AgentTurn).invoke(messages(agent, world, memories, recent))
        raw, parsed = out.get("raw"), out.get("parsed")
        tokens = usage_tokens(raw)
        self.budget.spend(world.sol, tokens or 2500)
        if parsed is None:
            raise ValueError(f"model returned no valid turn: {out.get('parsing_error')}")
        name = (
            out.get("served_by") or getattr(raw, "response_metadata", {}).get("model_name") or tier
        )
        return Decision(turn=parsed, tokens=tokens, model=str(name), recalled=memories)

    def reflect(self, agent, memories) -> str | None:
        if not memories:
            return None
        msg = self.router.chain("deep").invoke(reflection_messages(agent, memories))
        text = (msg.text if hasattr(msg, "text") else str(msg)).strip().strip('"')
        return text[:300] or None


class BudgetSpent(RuntimeError):
    def __init__(self, sol: int) -> None:
        super().__init__(f"token budget for sol {sol} is spent")


ROLE_LINES = {
    Role.COMMANDER: ["Status reports by dusk, everyone.", "We keep two days of reserve. Always."],
    Role.ENGINEER: ["If it rattles, I can fix it.", "Who borrowed my torque wrench?"],
    Role.SCIENTIST: ["The numbers are interesting. Also worrying.", "Algae count is up again."],
    Role.BOTANIST: ["The tomatoes look sad today.", "Seedlings are up in bed two!"],
    Role.ELDER: [
        "In my day we had one dome and a lot of hope.",
        "Write things down. I forget now.",
    ],
    Role.CHILD: ["Why is the sky orange?", "Can I ride the rover?"],
    Role.SETTLER: ["Still learning where everything is.", "Is it always this windy?"],
}


class RuleMind:
    """Instinct: what each colonist would plausibly do, decided by plain code."""

    name = "instinct"

    def decide(self, agent, world, memories, recent) -> Decision:
        rng = stream(world.seed, "instinct", world.seq, agent.id)
        intents: list = []
        thought = ""
        adult = agent.stage != "child"
        r = world.resources
        open_props = [p for p in world.proposals.values() if p.status == "open"]

        if adult:
            for p in open_props:
                if agent.id not in p.votes and len(intents) < 2:
                    yes, why = self._lean(agent, world, p)
                    intents.append(VoteIntent(proposal=p.id, yes=yes, reason=why))
                    thought = f"{p.title}? {why}"

        busy = any(b.repairing_by == agent.id for b in world.buildings.values())
        can_fix = agent.role == Role.ENGINEER or agent.skills.get("repair", 0) >= 0.4
        if adult and can_fix and not busy and len(intents) < 3:
            damaged = sorted(
                (
                    b
                    for b in world.buildings.values()
                    if b.built and b.health < 99.5 and not b.repairing_by
                ),
                key=lambda b: (b.id != "o2", b.health),
            )
            if damaged:
                intents.append(RepairIntent(building=damaged[0].id))
                thought = f"{damaged[0].name} is at {damaged[0].health:.0f}%. On it."

        if (
            agent.skills.get("biochemistry", 0) >= 0.7
            and "algae" not in world.discoveries
            and r.oxygen < 65
        ):
            intents.append(ResearchIntent(topic="algae"))
            thought = (
                "The algae in vat 3 doubled once. If they can do that, they can breathe for us."
            )
        elif len(intents) < 3 and (
            mine := [
                t
                for t in open_research(world)
                if t != "algae" and agent.id in researchers(world, t)
            ]
        ):
            intents.append(ResearchIntent(topic=mine[0]))
            thought = f"Time to work out {RESEARCH_HINTS[mine[0]]}."

        if agent.role == Role.COMMANDER and len(intents) < 3:
            kinds = {p.effect.kind for p in open_props}
            if r.water < 40 and world.policy.water_ration > 0.8 and "ration" not in kinds:
                intents.append(
                    ProposeIntent(title="Ration water to 80%", effect=RationEffect(water=0.8))
                )
                thought = "Water is the slow emergency. Ration before it becomes a fast one."
            elif r.power < 20 and not world.policy.essential_lights_only and "lights" not in kinds:
                intents.append(
                    ProposeIntent(
                        title="Essential lights only", effect=LightsEffect(essential_only=True)
                    )
                )
            elif (
                "blueprint:workshop" in world.discoveries
                and not world.buildings["workshop"].built
                and not world.buildings["workshop"].repairing_by
                and "build" not in kinds
            ):
                worker = next((c.id for c in world.voters() if c.role == Role.ENGINEER), None)
                if worker:
                    intents.append(
                        ProposeIntent(
                            title="Build the workshop",
                            detail="Spare parts on night power",
                            effect=BuildEffect(building="workshop", worker=worker),
                        )
                    )

        if (
            world.strays
            and agent.traits.agreeableness > 0.75
            and adult
            and len(intents) < 3
            and not any(p.effect.kind == "adopt" for p in open_props)
        ):
            owner = min(world.living(), key=lambda c: c.age).id
            intents.append(
                ProposeIntent(
                    title=f"Keep {world.strays[0]}",
                    effect=AdoptEffect(pet=world.strays[0], owner=owner),
                )
            )

        partner = self._partner(agent, world)
        if (
            partner
            and len(intents) < 3
            and rng.random() < 0.25
            and not any(p.effect.kind == "child" for p in open_props)
        ):
            intents.append(
                ProposeIntent(
                    title="Raise a child",
                    detail=f"{agent.short} and {partner.short} ask the council",
                    effect=ChildEffect(parents=(agent.id, partner.id)),
                )
            )
            thought = f"{partner.short} and I are ready. The oxygen says we can be."

        secret = next((m for m in reversed(recent) if m.kind == "secret"), None)
        if secret and len(intents) < 3:
            confidant = self._most_trusted(agent, world)
            named = [
                c
                for c in world.living()
                if c.id != agent.id and c.short.lower() in secret.text.lower()
            ]
            if named and agent.traits.neuroticism > 0.3:
                intents.append(
                    FeelIntent(target=named[0].id, delta=-0.1, reason="something I heard")
                )
            if confidant:
                heard = secret.text.split(":", 1)[-1].strip().strip('"')
                intents.append(
                    SayIntent(channel="private", to=confidant.id, text=f"Between us: {heard}")
                )
                thought = "I should not believe this. I should not keep it to myself either."

        if not intents and rng.random() < 0.3 + 0.4 * agent.traits.extraversion:
            intents.append(SayIntent(channel="nearby", text=rng.choice(ROLE_LINES[agent.role])))

        return Decision(turn=AgentTurn(thought=thought, intents=intents[:3]), recalled=memories)

    @staticmethod
    def _lean(agent: Colonist, world: WorldState, p: Proposal) -> tuple[bool, str]:
        t, r = agent.traits, world.resources
        match p.effect.kind:
            case "repair":
                return True, "Broken things only get more broken."
            case "ration":
                ok = r.water < 50 or t.conscientiousness > 0.7
                return ok, "Water first." if ok else "Not yet; the crops need it."
            case "lights":
                return r.power < 30, "Power is low." if r.power < 30 else "Power is fine."
            case "build":
                ok = r.power > 30 or t.openness > 0.7
                return ok, "Build for the long run." if ok else f"With {r.power:.0f}% power?"
            case "child":
                if r.food <= 50 or r.oxygen <= 50:
                    return False, "Not with these reserves."
                if t.agreeableness <= 0.45:
                    return False, "A child is a decade of rations. Not yet."
                return True, "Life should go on."
            case "adopt":
                ok = agent.role != Role.SCIENTIST
                return ok, "It is happy to see us." if ok else "Unknown biology. Quarantine first."
            case "law":
                return t.agreeableness > 0.35, "Rules keep us alive."
        return True, "Fine by me."

    @staticmethod
    def _most_trusted(agent: Colonist, world: WorldState) -> Colonist | None:
        living = {c.id: c for c in world.living() if c.id != agent.id}
        ranked = sorted(((v, i) for i, v in agent.trust.items() if i in living), reverse=True)
        return living[ranked[0][1]] if ranked else None

    @staticmethod
    def _partner(agent: Colonist, world: WorldState) -> Colonist | None:
        if agent.stage != "adult" or agent.children:
            return None
        if world.resources.food < 55 or world.resources.oxygen < 55:
            return None
        for cid, trust in agent.trust.items():
            other = world.colonists.get(cid)
            if (
                other
                and other.alive
                and other.stage == "adult"
                and not other.children
                and trust > 0.9
                and other.trust.get(agent.id, 0) > 0.9
            ):
                return other
        return None

    def reflect(self, agent, memories) -> str | None:
        weighty = [m for m in memories if m.score > 0.6]
        if len(weighty) < 2:
            return None
        return f"I keep coming back to Sol {weighty[0].sol}: {weighty[0].text}"
