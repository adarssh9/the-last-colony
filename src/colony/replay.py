"""Static replays: a recorded timeline packed for a page that needs no server.

The bundle is a manifest plus one file per sol. Each sol file carries the feed
entries the API would stream and a few world states to sync to, so the
frontend can play, scrub and inspect a season from plain files. Interviews in
a replay are answered from memory (no model), and nudges are switched off.

    site/index.html          the frontend, which finds replay/manifest.json
    site/replay/...          manifest and sol files (for GitHub Pages)
    site/replay.html         everything in one file (opens from disk)
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .agents.interview import interview
from .agents.memory import MemoryBank
from .engine.chronicle import Chronicle, Stored
from .engine.events import EventAdapter, apply
from .engine.models import WorldState
from .engine.world import seed_world
from .narrate import line

FORMAT = 1
STATE_EVERY = 50  # events between synced world states inside a sol
QUESTIONS = (
    "What do you remember most?",
    "Who do you trust here?",
    "What worries you right now?",
)
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "index.html"


def _state(world: WorldState) -> dict[str, Any]:
    body = world.model_dump(mode="json")
    body["stamp"] = world.stamp
    return body


def _entry(head: WorldState, stored: Stored) -> dict[str, Any] | None:
    entry = line(head, stored)
    if entry:
        entry["event"] = json.loads(EventAdapter.dump_json(stored.event))
    return entry


def build(chronicle: Chronicle, timeline: str | None = None) -> dict[str, Any]:
    """Pack a timeline (with the history it inherits) into a replay bundle."""
    name = timeline or chronicle.current
    tl = chronicle.timeline(name)
    head = tl.head
    world = tl.state_at(0)
    by_sol: dict[int, list[Stored]] = defaultdict(list)
    history = tl.events()
    for stored in history:
        by_sol[stored.sol].append(stored)

    files: dict[str, Any] = {}
    sols: list[dict[str, Any]] = []
    for sol in sorted(by_sol):
        events = by_sol[sol]
        states = [_state(world)]  # the world just before this sol's first event
        entries = []
        for i, stored in enumerate(events):
            world = apply(world, stored.event)
            entry = _entry(head, stored)
            if entry:
                entries.append(entry)
            if (i + 1) % STATE_EVERY == 0 and i + 1 < len(events):
                states.append(_state(world))
        file = f"sols/{sol:04d}.json"
        files[file] = {"sol": sol, "states": states, "events": entries}
        sols.append(
            {
                "sol": sol,
                "file": file,
                "first": events[0].seq,
                "last": events[-1].seq,
                "states": [s["seq"] for s in states],
                "entries": len(entries),
            }
        )

    bank = MemoryBank()
    bank.seed(seed_world(head.seed))
    bank.catch_up(tl)
    memories, interviews = {}, {}
    for cid, agent in head.colonists.items():
        memories[cid] = {
            "colonist": cid,
            "memory_k": agent.memory_k,
            "memories": [
                {"sol": m.sol, "text": m.text, "score": m.score, "kind": m.kind}
                for m in bank.recent(cid, 10)
            ],
        }
        if agent.alive:
            interviews[cid] = {q: interview(agent, head, bank, q, None) for q in QUESTIONS}

    seasons = tl.seasons()
    served: Counter[str] = Counter()
    for s in seasons:
        served.update(s["stats"].get("served", {}))
    last = seasons[-1] if seasons else None
    exported = datetime.now(UTC).isoformat(timespec="seconds")
    manifest = {
        "format": FORMAT,
        "title": "The Last Colony",
        "timeline": name,
        "current": chronicle.current,
        "exported": exported,
        "head": {"seq": head.seq, "sol": head.sol, "hour": head.hour, "stamp": head.stamp},
        "head_state": _state(head),
        "sols": sols,
        "milestones": tl.milestones(),
        "seasons": [
            {k: v for k, v in s.items() if k != "stats"}
            | {"summary": {k: s["stats"].get(k) for k in ("events", "model_calls", "tokens")}}
            for s in seasons
        ],
        "timelines": chronicle.timelines(),
        "memories": memories,
        "interviews": interviews,
        "runtime": {
            "mode": "replay",
            "timeline": name,
            "seasons": len(seasons),
            "recorded": last["finished"] if last else None,
            "mind": last["mind"] if last else None,
            "served": dict(served),
            "keys": last["stats"].get("keys", {}) if last else {},
            "exported": exported,
            "interventions": False,
        },
    }
    return {"manifest": manifest, "files": files}


def _dump(data: Any) -> str:
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def inline(html: str, bundle: dict[str, Any]) -> str:
    """The frontend with the whole bundle embedded, so one file plays offline."""
    data = _dump(bundle).replace("<", "\\u003c")  # nothing in it can close the tag
    tag = f'<script type="application/json" id="replay-bundle">{data}</script>'
    if "</head>" not in html:
        raise ValueError("frontend has no </head> to put the replay in")
    return html.replace("</head>", tag + "\n</head>", 1)


def write_site(bundle: dict[str, Any], out: str | Path, frontend: Path = FRONTEND) -> list[Path]:
    """Write a static site: index.html, replay/ files, and a one-file replay.html."""
    out = Path(out)
    root = out / "replay"
    (root / "sols").mkdir(parents=True, exist_ok=True)
    written = []
    for name, data in bundle["files"].items():
        path = root / name
        path.write_text(_dump(data), encoding="utf-8")
        written.append(path)
    manifest = root / "manifest.json"
    manifest.write_text(_dump(bundle["manifest"]), encoding="utf-8")
    html = frontend.read_text(encoding="utf-8")
    index, single = out / "index.html", out / "replay.html"
    index.write_text(html, encoding="utf-8")
    single.write_text(inline(html, bundle), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return [manifest, *written, index, single]
