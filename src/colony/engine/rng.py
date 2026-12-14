"""Deterministic randomness.

Python's `hash()` is salted per process, so randomness is derived from a stable
digest of the seed plus whatever keys describe the decision. The same world and
the same question always get the same answer, which is what makes replays exact.
"""

from __future__ import annotations

import hashlib
import random


def stream(seed: int, *keys: object) -> random.Random:
    """A private RNG for one decision, e.g. `stream(seed, "meteor", sol, seq)`."""
    material = ":".join([str(seed), *map(str, keys)]).encode()
    digest = hashlib.blake2b(material, digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def roll(seed: int, *keys: object) -> float:
    """A single uniform number in [0, 1)."""
    return stream(seed, *keys).random()
