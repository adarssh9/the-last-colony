"""HTTP API: the frontend's window into the chronicle.

Reads never call a model: state, events and replays are rebuilt from history.
The only writes are forks and interventions, which become events like
everything else.

    uv run colony serve            # http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..agents.memory import MemoryBank
from ..engine import interventions as iv
from ..engine.chronicle import Chronicle, Timeline
from ..engine.world import seed_world
from ..narrate import line

FRONTEND = Path(__file__).resolve().parents[3] / "frontend" / "index.html"
NAME = r"^[a-z0-9][a-z0-9-]{1,31}$"


class ForkRequest(BaseModel):
    timeline: str = "main"
    name: str = Field(pattern=NAME)
    seq: int | None = None
    sol: int | None = None


class InterventionRequest(BaseModel):
    timeline: str = "main"
    kind: str
    to: str | None = None
    text: str | None = Field(default=None, max_length=200)
    name: str | None = Field(default=None, max_length=18)


def create_app(db: str | Path = "runs/colony.db", allow_interventions: bool = True) -> FastAPI:
    app = FastAPI(title="The Last Colony", version=__version__)
    write_lock = threading.Lock()
    memories: dict[str, tuple[int, MemoryBank]] = {}

    boot = Chronicle(db)
    if not boot.timelines():
        boot.create("main", seed_world())

    def timeline(name: str) -> Timeline:
        try:
            return Chronicle(db).timeline(name)
        except KeyError as exc:
            raise HTTPException(404, f"no timeline {name!r}") from exc

    def entries(tl: Timeline, since: int, limit: int) -> list[dict[str, Any]]:
        world = tl.head
        out = []
        for stored in tl.events(since=since)[:limit]:
            entry = line(world, stored)
            if entry:
                out.append(entry)
        return out

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": __version__}

    @app.get("/api/timelines")
    def timelines() -> list[dict]:
        return Chronicle(db).timelines()

    @app.get("/api/state")
    def state(
        timeline_name: str = Query("main", alias="timeline"),
        seq: int | None = None,
        sol: int | None = None,
    ) -> JSONResponse:
        tl = timeline(timeline_name)
        if seq is not None:
            world = tl.state_at(seq)
        elif sol is not None:
            world = tl.state_at_sol(sol)
        else:
            world = tl.head
        body = world.model_dump(mode="json")
        body["stamp"] = world.stamp
        body["replay"] = world.seq != tl.head.seq
        return JSONResponse(body)

    @app.get("/api/events")
    def events(
        timeline_name: str = Query("main", alias="timeline"),
        since: int = Query(0, ge=0),
        limit: int = Query(500, ge=1, le=5000),
    ) -> dict[str, Any]:
        tl = timeline(timeline_name)
        return {"head": tl.head.seq, "events": entries(tl, since, limit)}

    @app.get("/api/stream")
    async def stream(
        timeline_name: str = Query("main", alias="timeline"),
        since: int = Query(0, ge=0),
        once: bool = False,
    ) -> StreamingResponse:
        timeline(timeline_name)  # 404 early if missing

        async def feed():
            cursor = since
            while True:
                tl = timeline(timeline_name)
                batch = entries(tl, cursor, 500)
                cursor = max(cursor, tl.head.seq) if not batch else batch[-1]["seq"]
                for entry in batch:
                    yield f"id: {entry['seq']}\ndata: {json.dumps(entry)}\n\n"
                if once:
                    return
                yield ": keep-alive\n\n"
                await asyncio.sleep(1.0)

        return StreamingResponse(feed(), media_type="text/event-stream")

    @app.get("/api/milestones")
    def milestones(timeline_name: str = Query("main", alias="timeline")) -> list[dict]:
        return timeline(timeline_name).milestones()

    @app.get("/api/colonists/{cid}/memories")
    def recall(
        cid: str,
        timeline_name: str = Query("main", alias="timeline"),
        q: str = "",
        k: int = Query(8, ge=1, le=30),
    ) -> dict[str, Any]:
        tl = timeline(timeline_name)
        world = tl.head
        if cid not in world.colonists:
            raise HTTPException(404, f"no colonist {cid!r}")
        cached = memories.get(timeline_name)
        if cached is None or cached[0] != world.seq:
            bank = MemoryBank()
            bank.seed(seed_world(world.seed))
            bank.catch_up(tl)
            memories[timeline_name] = (world.seq, bank)
        bank = memories[timeline_name][1]
        agent = world.colonists[cid]
        found = bank.recall(agent, q, world, k=k) if q else bank.recent(cid, k)
        return {
            "colonist": cid,
            "memory_k": agent.memory_k,
            "memories": [
                {"sol": m.sol, "text": m.text, "score": m.score, "kind": m.kind} for m in found
            ],
        }

    @app.post("/api/fork")
    def fork(req: ForkRequest) -> dict[str, Any]:
        src = timeline(req.timeline)
        seq = req.seq if req.seq is not None else src.state_at_sol(req.sol or src.head.sol).seq
        with write_lock:
            try:
                alt = Chronicle(db).fork(req.timeline, seq, req.name)
            except (ValueError, Exception) as exc:
                raise HTTPException(400, str(exc)) from exc
        return {"name": req.name, "from": req.timeline, "seq": seq, "stamp": alt.head.stamp}

    @app.post("/api/interventions")
    def intervene(req: InterventionRequest) -> dict[str, Any]:
        if not allow_interventions:
            raise HTTPException(403, "interventions are off; this colony is a recording")
        tl = timeline(req.timeline)
        world = tl.head
        try:
            if req.kind == "whisper":
                event = iv.whisper(world, req.to or "", req.text or "")
            elif req.kind == "letter":
                event = iv.letter(world, req.to)
            elif req.kind == "settler":
                event = iv.settler(world, req.name or "Settler", req.text or "")
            elif req.kind in iv.CATALOG:
                event = iv.CATALOG[req.kind][1](world)
            else:
                raise HTTPException(400, f"unknown intervention {req.kind!r}")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        with write_lock:
            stored = tl.record(event)
        return {"seq": stored.seq, "entry": line(tl.head, stored)}

    @app.get("/", include_in_schema=False)
    def index():
        if FRONTEND.exists():
            return FileResponse(FRONTEND)
        return JSONResponse({"ok": True, "hint": "frontend/index.html not found"})

    return app
