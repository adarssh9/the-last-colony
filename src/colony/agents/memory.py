"""Long-term memory, one namespace per agent, on top of a LangGraph store.

Memory is a read model of the event log: every memory comes from an event an
agent perceived, so a replay or a fork can rebuild it exactly. Recall scores
each candidate by recency, importance and relevance, Generative-Agents style,
and an agent recalls only as many memories as its age allows.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from ..engine.chronicle import Stored, Timeline
from ..engine.events import apply
from ..engine.models import Colonist, WorldState
from .perception import Percept, perceive

DIMS = 256
_STOPWORDS = """
a an the and or but of to in on at for with is are was were be been it its this that
i me my we our you your he she they them his her their there here as by from not no
so if then than too very can will would should could do did done have has had
"""
STOP = frozenset(_STOPWORDS.split())

# Memories the founders carry from before the story starts (sol, text, importance).
FOUNDING_MEMORIES: dict[str, list[tuple[int, str, float]]] = {
    "ada": [
        (150, "Took command when Teo stepped down.", 0.95),
        (102, "Lost two solar rows to the meteor storm.", 0.9),
        (188, "Kai's first patch on the oxygen generator failed within a week.", 0.88),
        (201, "Rationed water to 90% after the drill scare.", 0.7),
    ],
    "kai": [
        (214, "The seal on the oxygen generator cracked again.", 0.92),
        (188, "My generator patch failed. Ada never let me forget it.", 0.85),
        (160, "Rebuilt the ice drill from rover parts.", 0.8),
    ],
    "ilya": [
        (176, "Algae in vat 3 doubled overnight under the grow lights.", 0.93),
        (120, "Mapped the north ridge signal. Periodic. Not wind?", 0.76),
        (34, "Arrived on the second ship.", 0.6),
    ],
    "mira": [
        (20, "First harvest: fourteen tomatoes.", 0.86),
        (102, "Hid in Dome B with Kai during the meteor storm.", 0.8),
        (198, "Kai fixed the greenhouse vents without being asked.", 0.7),
    ],
    "teo": [
        (1, "Landed with three others. One dome, a lot of hope.", 0.98),
        (102, "The second meteor wave came at dusk.", 0.95),
        (150, "Handed command to Ada.", 0.9),
    ],
}


class HashEmbeddings(Embeddings):
    """Signed feature-hashing bag of words: free, offline and deterministic.

    Good enough to find "the generator patch on Sol 188" when someone mentions
    the generator. Swap in a real embedding model through the same interface.
    """

    def __init__(self, dims: int = DIMS) -> None:
        self.dims = dims

    def _embed(self, text: str) -> list[float]:
        hashes = []
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in STOP or len(tok) < 2:
                continue
            tok = tok[:-1] if tok.endswith("s") and len(tok) > 3 else tok
            hashes.append(
                int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "big")
            )
        v = [0.0] * self.dims
        for h in hashes:
            v[h % self.dims] += 1.0 if (h >> 31) & 1 else -1.0
        if hashes and not any(v):  # words that cancel out, like "solar array": drop the signs
            for h in hashes:
                v[h % self.dims] += 1.0
        norm = math.sqrt(sum(x * x for x in v))
        if not norm:  # only stopwords: equally close to everything, never a zero vector
            return [1 / math.sqrt(self.dims)] * self.dims
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def memory_store() -> InMemoryStore:
    return InMemoryStore(index={"dims": DIMS, "embed": HashEmbeddings(), "fields": ["text"]})


@dataclass(frozen=True)
class Recalled:
    text: str
    sol: int
    score: float
    kind: str


class MemoryBank:
    def __init__(self, store: BaseStore | None = None) -> None:
        self.store = store or memory_store()
        self.seen = 0  # last event seq turned into memories

    @staticmethod
    def _ns(agent: str) -> tuple[str, str]:
        return ("memory", agent)

    def add(
        self, agent: str, text: str, importance: float, kind: str, sol: int, hour: float, key: str
    ) -> None:
        value = {"text": text, "importance": importance, "kind": kind, "sol": sol, "hour": hour}
        self.store.put(self._ns(agent), key, value)

    def seed(self, world: WorldState) -> None:
        for agent, items in FOUNDING_MEMORIES.items():
            if agent in world.colonists:
                for i, (sol, text, imp) in enumerate(items):
                    self.add(agent, text, imp, "episode", sol, 12.0, f"seed-{i}")

    def ingest(self, world: WorldState, stored: Stored) -> list[Percept]:
        """Turn one recorded event into memories for whoever perceived it."""
        percepts = perceive(world, stored)
        for i, p in enumerate(percepts):
            self.add(
                p.agent, p.text, p.importance, p.kind, stored.sol, stored.hour, f"e{stored.seq}-{i}"
            )
        self.seen = max(self.seen, stored.seq)
        return percepts

    def catch_up(self, timeline: Timeline) -> int:
        """Ingest every event recorded since the last call. Returns how many."""
        new = timeline.events(since=self.seen)
        world = timeline.state_at(self.seen) if new else None
        for stored in new:
            world = apply(world, stored.event)
            self.ingest(world, stored)
        return len(new)

    def count(self, agent: str) -> int:
        return len(self.store.search(self._ns(agent), limit=10_000))

    def recall(
        self, agent: Colonist, query: str, now: WorldState, k: int | None = None
    ) -> list[Recalled]:
        """Top memories for `query`, ranked by recency + importance + relevance."""
        k = k or agent.memory_k
        hits = self.store.search(
            self._ns(agent.id), query=query or agent.role.value, limit=max(12, k * 4)
        )
        now_h = now.sol * 24 + now.hour
        scored = []
        for item in hits:
            v = item.value
            age_h = max(0.0, now_h - (v["sol"] * 24 + v["hour"]))
            recency = 0.995**age_h
            relevance = max(0.0, item.score or 0.0)
            score = (recency + v["importance"] + relevance) / 3
            scored.append(Recalled(v["text"], v["sol"], round(score, 3), v["kind"]))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def recent(self, agent: str, n: int = 6) -> list[Recalled]:
        items = self.store.search(self._ns(agent), limit=10_000)
        items.sort(key=lambda it: (it.value["sol"], it.value["hour"], it.key))
        return [
            Recalled(it.value["text"], it.value["sol"], 0.0, it.value["kind"]) for it in items[-n:]
        ]
