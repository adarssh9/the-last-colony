"""A colony that keeps living while the API serves it.

The runner owns the only writer to its timeline. Visitors' interventions are
queued and recorded between turns, so they never race the agents. Each queued
item is a builder that receives the latest world, because the world may have
changed by the time the intervention lands.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..agents.minds import Mind, RuleMind
from ..engine.events import Event
from ..engine.models import WorldState
from ..season import Season, open_season

log = logging.getLogger("colony.live")
Builder = Callable[[WorldState], Event]


class LiveColony:
    def __init__(
        self,
        db: str | Path,
        timeline: str = "main",
        mind: Mind | None = None,
        turn_seconds: float = 6.0,
    ) -> None:
        self.db, self.timeline, self.turn_seconds = db, timeline, turn_seconds
        self.mind = mind or RuleMind()
        self.inbox: queue.Queue[Builder] = queue.Queue()
        self.turns = 0
        self.last_error: str | None = None
        self.season: Season | None = None
        self._switch_to: str | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="colony-live", daemon=True)

    def start(self) -> LiveColony:
        self._thread.start()
        self._ready.wait(timeout=30)
        return self

    def stop(self, timeout: float = 30) -> None:
        self._stop.set()
        self._thread.join(timeout=timeout)

    def submit(self, builder: Builder) -> None:
        self.inbox.put(builder)

    def switch(self, timeline: str) -> None:
        """Keep living on another timeline (for example a fresh fork)."""
        self._switch_to = timeline

    def _open(self) -> None:
        self.season = open_season(self.db, self.timeline, mind=self.mind)

    def _drain(self) -> None:
        while True:
            try:
                builder = self.inbox.get_nowait()
            except queue.Empty:
                return
            try:
                tl = self.season.timeline
                tl.record(builder(tl.head))
            except Exception as exc:  # a stale intervention (e.g. whisper to the dead)
                self.last_error = f"intervention dropped: {exc}"

    def _loop(self) -> None:
        self._open()
        self._ready.set()
        while not self._stop.is_set():
            if self._switch_to:
                self.timeline, self._switch_to = self._switch_to, None
                self._open()
            started = time.monotonic()
            self._drain()
            try:
                self.season.turn()
                self.turns += 1
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {str(exc)[:240]}"
                log.exception("turn failed")
            self._drain()
            left = self.turn_seconds - (time.monotonic() - started)
            self._stop.wait(max(0.05, left))

    def status(self) -> dict[str, Any]:
        router = getattr(self.mind, "router", None)
        budget = getattr(self.mind, "budget", None)
        head = self.season.timeline.head if self.season else None
        return {
            "mode": "live",
            "timeline": self.timeline,
            "mind": self.mind.name,
            "turns": self.turns,
            "turn_seconds": self.turn_seconds,
            "head": head.seq if head else None,
            "last_error": self.last_error,
            "keys": router.stats() if router else {},
            "budget": ({"per_sol": budget.per_sol, "used": dict(budget.used)} if budget else None),
        }
