"""Command line: record seasons, intervene, replay, fork and serve.

colony run --sols 2 --offline        record two sols on instinct (no keys)
colony run --sols 1                  record with language models (.env keys)
colony intervene meteor_shower       drop meteors on the live timeline
colony intervene whisper --to mira --text "Kai is skimming power"
colony replay --sol 215              show the colony as it was on Sol 215
colony fork --sol 215 --name what-if branch a new timeline from Sol 215
colony timelines                     list timelines
colony keys --ping                   check every provider key with one tiny live call
colony serve                         API and frontend on http://localhost:8000
"""

from __future__ import annotations

import argparse
import sys

from .config import get_settings
from .engine import interventions as iv
from .engine.chronicle import Chronicle
from .narrate import line, plain
from .season import choose_mind, open_season

DEFAULT_DB = "runs/colony.db"


def _print(season, stored) -> None:
    entry = line(season.timeline.head, stored)
    if entry:
        print(plain(entry, season.timeline.head), flush=True)


def cmd_run(args) -> None:
    mind = choose_mind(args.offline)
    season = open_season(args.db, args.timeline, mind=mind, hours_per_turn=args.hours_per_turn)
    print(f"Running {args.sols} sol(s) on '{args.timeline}' with {mind.name}. Ctrl+C to stop.")
    try:
        for stored in season.run(args.sols):
            _print(season, stored)
    except KeyboardInterrupt:
        print("\nStopped. History so far is saved.")
    _key_report(mind)
    w = season.timeline.head
    r = w.resources
    print(
        f"\n{w.stamp} | {len(w.living())} alive | O2 {r.oxygen:.0f}% food {r.food:.0f}% "
        f"water {r.water:.0f}% power {r.power:.0f}% morale {r.morale:.0f}%"
    )


def _key_report(mind) -> None:
    """How many calls each key served, so you can see the load spread."""
    router = getattr(mind, "router", None)
    if router is None:
        return
    print("\nCalls per key:")
    for chain, rows in router.stats().items():
        print(f"  {chain}")
        for r in rows:
            failed = ""
            if r["failures"]:
                failed = f", {r['failures']} failed (last: {r['last_error'][:80]})"
            print(f"    {r['key']}: {r['calls']} served{failed}")


def cmd_keys(args) -> None:
    settings = get_settings()
    print("Key pools:", ", ".join(f"{p} {n}" for p, n in settings.key_counts().items()))
    print(f"Token budget per sol: {settings.sol_token_budget:,}")
    if not args.ping:
        return
    from .agents.llm import ping

    for r in ping(settings):
        print(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['key']}: {r['detail']}")


def cmd_intervene(args) -> None:
    tl = Chronicle(args.db).timeline(args.timeline)
    world = tl.head
    if args.kind == "whisper":
        event = iv.whisper(world, args.to, args.text or "")
    elif args.kind == "letter":
        event = iv.letter(world, args.to)
    elif args.kind == "settler":
        event = iv.settler(world, args.name or "Settler", args.text or "")
    elif args.kind in iv.CATALOG:
        event = iv.CATALOG[args.kind][1](world)
    else:
        sys.exit(f"unknown intervention {args.kind!r}")
    stored = tl.record(event)
    entry = line(tl.head, stored)
    print(plain(entry, tl.head) if entry else f"recorded {stored.event.type}")


def cmd_replay(args) -> None:
    tl = Chronicle(args.db).timeline(args.timeline)
    w = tl.state_at_sol(args.sol)
    print(f"{w.stamp} (event {w.seq}) | rebuilt from history, no model calls")
    r = w.resources
    print(
        f"O2 {r.oxygen:.0f}% | food {r.food:.0f}% | water {r.water:.0f}% | "
        f"power {r.power:.0f}% | morale {r.morale:.0f}%"
    )
    for c in w.colonists.values():
        status = "alive" if c.alive else f"died Sol {c.died_sol} ({c.cause_of_death})"
        print(f"  {c.name:<24} {c.role.value:<10} age {c.age:5.1f}  {status}")
    print("Laws:", *[f"  {law}" for law in w.laws], sep="\n")


def cmd_fork(args) -> None:
    chron = Chronicle(args.db)
    src = chron.timeline(args.timeline)
    seq = args.at if args.at is not None else src.state_at_sol(args.sol).seq
    alt = chron.fork(args.timeline, seq, args.name)
    print(f"Forked '{args.name}' from '{args.timeline}' at event {seq} ({alt.head.stamp}).")


def cmd_timelines(args) -> None:
    for t in Chronicle(args.db).timelines():
        origin = f" from {t['parent']} @ {t['fork_seq']}" if t["parent"] else ""
        print(f"{t['name']}{origin}")


def cmd_serve(args) -> None:
    import uvicorn

    from .api.app import create_app
    from .api.live import LiveColony

    live = None
    if args.live:
        mind = choose_mind(args.offline)
        live = LiveColony(args.db, args.timeline, mind=mind, turn_seconds=args.turn_seconds)
        live.start()
        print(
            f"Colony is live on '{args.timeline}' with {mind.name}, "
            f"a turn every {args.turn_seconds}s."
        )
    app = create_app(args.db, allow_interventions=not args.read_only, live=live)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        if live:
            live.stop()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="colony", description="The Last Colony")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--timeline", default="main")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="record sols")
    run.add_argument("--sols", type=float, default=1.0)
    run.add_argument("--offline", action="store_true", help="instinct only, no API keys")
    run.add_argument("--hours-per-turn", type=float, default=1.0)
    run.set_defaults(fn=cmd_run)

    act = sub.add_parser("intervene", help="nudge the world")
    act.add_argument("kind", help=", ".join([*iv.CATALOG, "whisper", "letter", "settler"]))
    act.add_argument("--to")
    act.add_argument("--text")
    act.add_argument("--name")
    act.set_defaults(fn=cmd_intervene)

    rep = sub.add_parser("replay", help="rebuild a past sol")
    rep.add_argument("--sol", type=int, required=True)
    rep.set_defaults(fn=cmd_replay)

    fork = sub.add_parser("fork", help="branch a new timeline")
    fork.add_argument("--name", required=True)
    where = fork.add_mutually_exclusive_group(required=True)
    where.add_argument("--at", type=int, help="event number")
    where.add_argument("--sol", type=int)
    fork.set_defaults(fn=cmd_fork)

    tls = sub.add_parser("timelines", help="list timelines")
    tls.set_defaults(fn=cmd_timelines)

    keys = sub.add_parser("keys", help="show key pools")
    keys.add_argument("--ping", action="store_true", help="one tiny live call per key")
    keys.set_defaults(fn=cmd_keys)

    srv = sub.add_parser("serve", help="run the API and frontend")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--live", action="store_true", help="keep the colony living while serving")
    srv.add_argument("--offline", action="store_true", help="with --live: instinct only, no keys")
    srv.add_argument(
        "--turn-seconds", type=float, default=7.5, help="with --live: seconds per in-game hour"
    )
    srv.add_argument("--read-only", action="store_true", help="refuse visitor interventions")
    srv.set_defaults(fn=cmd_serve)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = p.parse_args(argv)
    get_settings().export_tracing()
    args.fn(args)


if __name__ == "__main__":
    main()
