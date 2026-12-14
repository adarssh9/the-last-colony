"""HTTP API: the frontend's window into the chronicle.

Reads never call a model: state, events and replays are rebuilt from history.
Writes (forks, interventions) become events like everything else. With a live
runner attached, interventions are queued into the running season.

    uv run colony serve                    # play recordings
    uv run colony serve --live --offline   # keep the colony living on instinct
    uv run colony serve --live             # keep it living with language models
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..agents.interview import interview
from ..agents.memory import MemoryBank
from ..engine import interventions as iv
from ..engine.chronicle import Chronicle, Timeline
from ..engine.events import Event, EventAdapter
from ..engine.models import WorldState
from ..engine.world import seed_world
from ..narrate import line
from .live import LiveColony

FRONTEND = Path(__file__).resolve().parents[3] / "frontend" / "index.html"
NAME = r"^[a-z0-9][a-z0-9-]{1,31}$"


class ForkRequest(BaseModel):
    timeline: str | None = None
    name: str = Field(pattern=NAME)
    seq: int | None = None
    sol: int | None = None
    run: bool = False


class InterventionRequest(BaseModel):
    timeline: str | None = None
    kind: str
    to: str | None = None
    text: str | None = Field(default=None, max_length=200)
    name: str | None = Field(default=None, max_length=18)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=240)
    timeline: str | None = None


def builder_for(req: InterventionRequest) -> Callable[[WorldState], Event]:
    """Turn a request into a function that builds the event against a given world."""
    if req.kind == "whisper":
        return lambda w: iv.whisper(w, req.to or "", req.text or "")
    if req.kind == "letter":
        return lambda w: iv.letter(w, req.to)
    if req.kind == "settler":
        return lambda w: iv.settler(w, req.name or "Settler", req.text or "")
    if req.kind in iv.CATALOG:
        return iv.CATALOG[req.kind][1]
    raise HTTPException(400, f"unknown intervention {req.kind!r}")


def create_app(
    db: str | Path = "runs/colony.db",
    allow_interventions: bool = True,
    live: LiveColony | None = None,
) -> FastAPI:
    app = FastAPI(title="The Last Colony", version=__version__)
    write_lock = threading.Lock()
    memories: dict[str, tuple[int, MemoryBank]] = {}

    boot = Chronicle(db)
    if not boot.timelines():
        boot.create("main", seed_world())

    def timeline(name: str | None) -> Timeline:
        """A timeline by name; no name means the current one."""
        try:
            chron = Chronicle(db)
            return chron.timeline(name or chron.current)
        except KeyError as exc:
            raise HTTPException(404, f"no timeline {name!r}") from exc

    def entries(tl: Timeline, since: int, limit: int) -> tuple[list[dict[str, Any]], int]:
        """Feed entries after `since`, and the last event seq that was scanned."""
        world = tl.head
        out: list[dict[str, Any]] = []
        last = since
        for stored in tl.events(since=since):
            if len(out) >= limit:
                break
            last = stored.seq
            entry = line(world, stored)
            if entry:
                entry["event"] = json.loads(EventAdapter.dump_json(stored.event))
                out.append(entry)
        return out, last

    def bank_for(name: str, tl: Timeline) -> MemoryBank:
        head = tl.head
        cached = memories.get(name)
        if cached is None or cached[0] != head.seq:
            bank = MemoryBank()
            bank.seed(seed_world(head.seed))
            bank.catch_up(tl)
            memories[name] = (head.seq, bank)
        return memories[name][1]

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.get("/api/runtime")
    def runtime() -> dict[str, Any]:
        if live is None:
            return {
                "mode": "recording",
                "timeline": Chronicle(db).current,
                "interventions": allow_interventions,
            }
        return {**live.status(), "interventions": allow_interventions}

    @app.get("/api/timelines")
    def timelines() -> list[dict]:
        return Chronicle(db).timelines()

    @app.get("/api/state")
    def state(
        timeline_name: str | None = Query(None, alias="timeline"),
        seq: int | None = None,
        sol: int | None = None,
    ) -> JSONResponse:
        tl = timeline(timeline_name)
        head = tl.head
        if seq is not None:
            world = tl.state_at(min(seq, head.seq))
        elif sol is not None:
            world = tl.state_at_sol(sol)
        else:
            world = head
        body = world.model_dump(mode="json")
        body["stamp"] = world.stamp
        body["timeline"] = tl.name
        body["head"] = head.seq
        body["replay"] = world.seq != head.seq
        return JSONResponse(body)

    @app.get("/api/events")
    def events(
        timeline_name: str | None = Query(None, alias="timeline"),
        since: int = Query(0, ge=0),
        limit: int = Query(500, ge=1, le=5000),
    ) -> dict[str, Any]:
        tl = timeline(timeline_name)
        found, last = entries(tl, since, limit)
        return {"head": tl.head.seq, "last": last, "events": found}

    @app.get("/api/stream")
    async def stream(
        timeline_name: str | None = Query(None, alias="timeline"),
        since: int = Query(0, ge=0),
        once: bool = False,
    ) -> StreamingResponse:
        name = timeline(timeline_name).name  # 404 early; stay on it if current changes

        async def feed():
            cursor = since
            while True:
                tl = timeline(name)
                batch, cursor = entries(tl, cursor, 500)
                head = tl.head.seq
                for entry in batch:
                    yield f"id: {entry['seq']}\ndata: {json.dumps(entry)}\n\n"
                yield f"event: head\ndata: {head}\n\n"
                if once:
                    return
                await asyncio.sleep(1.0)

        return StreamingResponse(feed(), media_type="text/event-stream")

    @app.get("/api/milestones")
    def milestones(timeline_name: str | None = Query(None, alias="timeline")) -> list[dict]:
        return timeline(timeline_name).milestones()

    @app.get("/api/colonists/{cid}/memories")
    def recall(
        cid: str,
        timeline_name: str | None = Query(None, alias="timeline"),
        q: str = "",
        k: int = Query(8, ge=1, le=30),
    ) -> dict[str, Any]:
        tl = timeline(timeline_name)
        world = tl.head
        if cid not in world.colonists:
            raise HTTPException(404, f"no colonist {cid!r}")
        bank = bank_for(tl.name, tl)
        agent = world.colonists[cid]
        found = bank.recall(agent, q, world, k=k) if q else bank.recent(cid, k)
        return {
            "colonist": cid,
            "memory_k": agent.memory_k,
            "memories": [
                {"sol": m.sol, "text": m.text, "score": m.score, "kind": m.kind} for m in found
            ],
        }

    @app.post("/api/colonists/{cid}/ask")
    def ask(cid: str, req: AskRequest) -> dict[str, Any]:
        tl = timeline(req.timeline)
        world = tl.head
        agent = world.colonists.get(cid)
        if agent is None or not agent.alive:
            raise HTTPException(404, f"no living colonist {cid!r}")
        mind = live.mind if live is not None else None
        return interview(agent, world, bank_for(tl.name, tl), req.question, mind)

    @app.post("/api/fork")
    def fork(req: ForkRequest) -> dict[str, Any]:
        src = timeline(req.timeline)
        seq = req.seq if req.seq is not None else src.state_at_sol(req.sol or src.head.sol).seq
        with write_lock:
            try:
                alt = Chronicle(db).fork(src.name, seq, req.name)
            except Exception as exc:
                raise HTTPException(400, str(exc)) from exc
        running = False
        if req.run and live is not None:
            live.switch(req.name)
            running = True
        return {
            "name": req.name,
            "from": src.name,
            "seq": seq,
            "stamp": alt.head.stamp,
            "running": running,
        }

    @app.post("/api/interventions")
    def intervene(req: InterventionRequest) -> dict[str, Any]:
        if not allow_interventions:
            raise HTTPException(403, "interventions are off; this colony is a recording")
        tl = timeline(req.timeline)
        build = builder_for(req)
        try:
            event = build(tl.head)  # validate now, against the latest world
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if live is not None and live.timeline == tl.name:
            live.submit(build)
            return {"queued": True, "type": event.type}
        with write_lock:
            stored = tl.record(event)
        return {"queued": False, "seq": stored.seq, "entry": line(tl.head, stored)}

    @app.get("/", include_in_schema=False)
    def index():
        if FRONTEND.exists():
            return FileResponse(FRONTEND)
        return JSONResponse({"ok": True, "hint": "frontend/index.html not found"})

    return app
