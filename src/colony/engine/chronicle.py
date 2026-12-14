"""The chronicle: an append-only event store with snapshots, replay and forks.

Each timeline is a sequence of events. A fork shares its parent's history up to
the fork point and continues on its own, like a git branch. Any moment can be
rebuilt by loading the nearest snapshot and folding the remaining events.

The chronicle also remembers which timeline is current (the one seasons
continue) and keeps a ledger of seasons: who recorded what, and when.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .events import Event, EventAdapter, apply
from .models import WorldState

SNAPSHOT_EVERY = 200

SCHEMA = """
CREATE TABLE IF NOT EXISTS timelines (
    name TEXT PRIMARY KEY,
    parent TEXT,
    fork_seq INTEGER NOT NULL DEFAULT 0,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS events (
    timeline TEXT NOT NULL,
    seq INTEGER NOT NULL,
    sol INTEGER NOT NULL,
    hour REAL NOT NULL,
    type TEXT NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (timeline, seq)
);
CREATE TABLE IF NOT EXISTS snapshots (
    timeline TEXT NOT NULL,
    seq INTEGER NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (timeline, seq)
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS seasons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timeline TEXT NOT NULL,
    mind TEXT NOT NULL,
    start_seq INTEGER NOT NULL,
    start_stamp TEXT NOT NULL,
    end_seq INTEGER,
    end_stamp TEXT,
    started TEXT NOT NULL,
    finished TEXT,
    note TEXT NOT NULL DEFAULT '',
    stats TEXT NOT NULL DEFAULT '{}'
);
"""

SEASON_COLUMNS = (
    "id, timeline, mind, start_seq, start_stamp, end_seq, end_stamp, started, finished, note, stats"
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _season(row) -> dict:
    keys = SEASON_COLUMNS.split(", ")
    out = dict(zip(keys, row, strict=True))
    out["stats"] = json.loads(out["stats"] or "{}")
    return out


MILESTONE_TYPES = {
    "meteor_shower",
    "quake",
    "breakdown",
    "expedition_left",
    "expedition_returned",
    "quarrel",
    "weather",
    "earth_message",
    "whisper",
    "creature_arrived",
    "artifact_found",
    "colonist_joined",
    "colonist_died",
    "child_born",
    "came_of_age",
    "discovery",
    "proposal_resolved",
    "structure_completed",
}


class _Rows(list):
    def fetchone(self):
        return self[0] if self else None

    def fetchall(self):
        return list(self)


class LockedDB:
    """One SQLite connection shared safely by threads (agents think in parallel).

    Every statement runs under a re-entrant lock and its rows are fetched before
    the lock is released. Using it as a context manager holds the lock for a
    whole transaction.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()

    def execute(self, sql: str, args: tuple | list = ()) -> _Rows:
        with self._lock:
            return _Rows(self._conn.execute(sql, args).fetchall())

    def executescript(self, sql: str) -> None:
        with self._lock:
            self._conn.executescript(sql)

    def __enter__(self) -> LockedDB:
        self._lock.acquire()
        self._conn.__enter__()
        return self

    def __exit__(self, *exc) -> bool | None:
        try:
            return self._conn.__exit__(*exc)
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


@dataclass(frozen=True)
class Stored:
    """An event as recorded: its position in history and when it happened."""

    seq: int
    sol: int
    hour: float
    event: Event


class Chronicle:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), check_same_thread=False, timeout=10)
        if path != ":memory:":
            conn.execute("PRAGMA journal_mode=WAL")  # readers never block the writer
        self.db = LockedDB(conn)
        self.db.executescript(SCHEMA)
        self._open: dict[str, Timeline] = {}

    def create(self, name: str, world: WorldState) -> Timeline:
        with self.db:
            self.db.execute("INSERT INTO timelines (name) VALUES (?)", (name,))
            self._snapshot(name, world)
        return self.timeline(name)

    def fork(self, source: str, at_seq: int, name: str) -> Timeline:
        parent = self.timeline(source)
        if not 0 <= at_seq <= parent.head.seq:
            raise ValueError(f"{source} has no event {at_seq}")
        with self.db:
            self.db.execute(
                "INSERT INTO timelines (name, parent, fork_seq) VALUES (?, ?, ?)",
                (name, source, at_seq),
            )
            self._snapshot(name, parent.state_at(at_seq))
        return self.timeline(name)

    def timeline(self, name: str) -> Timeline:
        if name not in self._open:
            row = self.db.execute(
                "SELECT parent, fork_seq FROM timelines WHERE name = ?", (name,)
            ).fetchone()
            if row is None:
                raise KeyError(f"no timeline {name!r}")
            self._open[name] = Timeline(self, name, row[0], row[1])
        return self._open[name]

    def timelines(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT name, parent, fork_seq, created FROM timelines ORDER BY created"
        ).fetchall()
        return [{"name": n, "parent": p, "fork_seq": s, "created": c} for n, p, s, c in rows]

    def _snapshot(self, timeline: str, world: WorldState) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO snapshots (timeline, seq, data) VALUES (?, ?, ?)",
            (timeline, world.seq, world.model_dump_json()),
        )

    @property
    def current(self) -> str:
        """The timeline that seasons continue and visitors see first."""
        row = self.db.execute("SELECT value FROM meta WHERE key = 'current'").fetchone()
        if row:
            return row[0]
        names = [t["name"] for t in self.timelines()]
        return "main" if "main" in names or not names else names[0]

    def set_current(self, name: str) -> None:
        self.timeline(name)  # must exist
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('current', ?)", (name,)
            )

    def begin_season(self, timeline: str, mind: str, note: str = "") -> int:
        head = self.timeline(timeline).head
        with self.db:
            self.db.execute(
                "INSERT INTO seasons (timeline, mind, start_seq, start_stamp, started, note) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (timeline, mind, head.seq, head.stamp, _now(), note),
            )
            return self.db.execute("SELECT last_insert_rowid()").fetchone()[0]

    def end_season(self, season_id: int, stats: dict | None = None) -> dict:
        row = self.db.execute("SELECT timeline FROM seasons WHERE id = ?", (season_id,)).fetchone()
        if row is None:
            raise KeyError(f"no season {season_id}")
        head = self.timeline(row[0]).head
        with self.db:
            self.db.execute(
                "UPDATE seasons SET end_seq = ?, end_stamp = ?, finished = ?, stats = ? "
                "WHERE id = ?",
                (head.seq, head.stamp, _now(), json.dumps(stats or {}), season_id),
            )
        return self.season(season_id)

    def season(self, season_id: int) -> dict:
        row = self.db.execute(
            f"SELECT {SEASON_COLUMNS} FROM seasons WHERE id = ?", (season_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no season {season_id}")
        return _season(row)

    def seasons(self) -> list[dict]:
        rows = self.db.execute(f"SELECT {SEASON_COLUMNS} FROM seasons ORDER BY id").fetchall()
        return [_season(r) for r in rows]

    def close(self) -> None:
        """Fold the write-ahead log into the file and close, so the file is safe to copy."""
        try:
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            self.db.close()


class Timeline:
    def __init__(self, chronicle: Chronicle, name: str, parent: str | None, fork_seq: int):
        self.chronicle, self.name, self.parent, self.fork_seq = chronicle, name, parent, fork_seq
        self._head: WorldState | None = None

    @property
    def db(self) -> LockedDB:
        return self.chronicle.db

    def _lineage(self, until: int | None = None) -> list[tuple[str, int, int | None]]:
        """(timeline, after_seq, up_to_seq) ranges that make up this history."""
        own = (self.name, self.fork_seq, until)
        if self.parent is None:
            return [own]
        limit = self.fork_seq if until is None else min(self.fork_seq, until)
        parent = self.chronicle.timeline(self.parent)._lineage(limit)
        if until is not None and until <= self.fork_seq:
            return parent
        return [*parent, own]

    def events(self, since: int = 0, until: int | None = None) -> list[Stored]:
        out: list[Stored] = []
        for name, after, upto in self._lineage(until):
            lo = max(after, since)
            query = "SELECT seq, sol, hour, data FROM events WHERE timeline = ? AND seq > ?"
            args: list = [name, lo]
            if upto is not None:
                query += " AND seq <= ?"
                args.append(upto)
            for seq, sol, hour, data in self.db.execute(query + " ORDER BY seq", args):
                out.append(Stored(seq, sol, hour, EventAdapter.validate_json(data)))
        return out

    def _nearest_snapshot(self, seq: int) -> WorldState:
        best: tuple[int, str] | None = None
        for name, after, upto in self._lineage(seq):
            hi = seq if upto is None else min(seq, upto)
            row = self.db.execute(
                "SELECT seq, data FROM snapshots WHERE timeline = ? AND seq >= ? AND seq <= ? "
                "ORDER BY seq DESC LIMIT 1",
                (name, after, hi),
            ).fetchone()
            if row and (best is None or row[0] > best[0]):
                best = row
        if best is None:
            raise LookupError(f"no snapshot before event {seq}")
        return WorldState.model_validate_json(best[1])

    def state_at(self, seq: int) -> WorldState:
        """The world exactly as it was after event `seq`. No model is called."""
        world = self._nearest_snapshot(seq)
        for stored in self.events(since=world.seq, until=seq):
            world = apply(world, stored.event)
        return world

    def state_at_sol(self, sol: int) -> WorldState:
        """The world at the end of `sol` (or now, if that sol is still running).

        A sol ends with the time step that crosses midnight, which is followed
        immediately by its SolStarted event, so the answer is the state just
        before that crossing step.
        """
        for name, after, upto in self._lineage():
            q = (
                "SELECT MIN(seq) FROM events WHERE timeline = ? AND seq > ? "
                "AND type = 'sol_started' AND sol > ?"
            )
            args: list = [name, after, sol]
            if upto is not None:
                q += " AND seq <= ?"
                args.append(upto)
            boundary = self.db.execute(q, args).fetchone()[0]
            if boundary is not None:
                return self.state_at(max(self.fork_seq if name == self.name else 0, boundary - 2))
        return self.head

    @property
    def head(self) -> WorldState:
        """The latest state, refreshed if another writer has appended since."""
        last = self.db.execute(
            "SELECT MAX(seq) FROM events WHERE timeline = ?", (self.name,)
        ).fetchone()[0]
        last = last if last is not None else self.fork_seq
        if self._head is None or self._head.seq != last:
            self._head = self.state_at(last)
        return self._head

    def record(self, event: Event) -> Stored:
        """Apply an event to the head of this timeline and append it."""
        world = self.head
        stamped = event.model_copy(update={"sol": world.sol, "hour": round(world.hour, 3)})
        nxt = apply(world, stamped)
        with self.db:
            self.db.execute(
                "INSERT INTO events (timeline, seq, sol, hour, type, data) VALUES (?,?,?,?,?,?)",
                (
                    self.name,
                    nxt.seq,
                    world.sol,
                    world.hour,
                    stamped.type,
                    EventAdapter.dump_json(stamped).decode(),
                ),
            )
            if nxt.seq % SNAPSHOT_EVERY == 0:
                self.chronicle._snapshot(self.name, nxt)
        self._head = nxt
        return Stored(nxt.seq, world.sol, world.hour, stamped)

    def record_all(self, events: Iterable[Event]) -> list[Stored]:
        return [self.record(e) for e in events]

    def lineage(self) -> list[tuple[str, int, int | None]]:
        """The (timeline, after_seq, up_to_seq) ranges this history is made of, oldest first."""
        return self._lineage()

    def seasons(self) -> list[dict]:
        """Seasons that wrote this history, including those inherited from ancestors."""
        out = []
        for name, after, upto in self._lineage():
            for s in self.chronicle.seasons():
                if s["timeline"] != name or s["start_seq"] < after:
                    continue
                if upto is not None and s["start_seq"] >= upto:
                    continue
                out.append(s)
        return out

    def sol_start(self, sol: int) -> WorldState:
        """The world just before `sol` began (the start of history for its first sol)."""
        first = self.state_at(0)
        if sol <= first.sol:
            return first
        if sol > self.head.sol:
            raise ValueError(f"Sol {sol} has not happened yet on {self.name}")
        return self.state_at_sol(sol - 1)

    def milestones(self) -> list[dict]:
        """Notable moments for the timeline scrubber."""
        out = []
        for s in self.events():
            if s.event.type in MILESTONE_TYPES:
                body = json.loads(EventAdapter.dump_json(s.event))
                out.append({"seq": s.seq, "sol": s.sol, "type": s.event.type, "event": body})
        return out
