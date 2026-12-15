"""Command line: record seasons, intervene, replay, fork and serve.

colony run --sols 2 --offline        record two sols on instinct (no keys)
colony run --sols 1                  record with language models (.env keys)
colony season --sols 1               record a season into the ledger (what CI runs)
colony season --rewind-to-sol 216    go back to Sol 216 and let history go another way
colony season --restart              found a new era; old timelines stay playable
colony export --out site             static replay: site/index.html and site/replay.html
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
from pathlib import Path

from .config import get_settings
from .engine import interventions as iv
from .engine.chronicle import Chronicle
from .narrate import line, plain
from .season import choose_mind, open_season, record_season, summary_markdown

DEFAULT_DB = "runs/colony.db"


STILL = "the planet never acts on its own; only visitors make things happen"


def _print(season, stored) -> None:
    entry = line(season.timeline.head, stored)
    if entry and entry["kind"] != "tick":
        print(plain(entry, season.timeline.head), flush=True)


def cmd_run(args) -> None:
    mind = choose_mind(args.offline)
    season = open_season(
        args.db,
        args.timeline,
        mind=mind,
        hours_per_turn=args.hours_per_turn,
        planet=not args.still_planet,
    )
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
                failed = f", {r['failures']} failed (last: {r['last_error'][:140]})"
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


def _timeline(args):
    chron = Chronicle(args.db)
    return chron.timeline(args.timeline or chron.current)


def cmd_season(args) -> None:
    mind = choose_mind(args.offline)
    chron = Chronicle(args.db)
    if args.timeline:
        chron.set_current(args.timeline)
    action = "continue"
    if args.restart:
        action = "restart"
    elif args.rewind_to_sol is not None:
        action = "rewind"
    print(f"Season: {action}, {args.sols} sol(s) with {mind.name}.", flush=True)

    def show(season, stored) -> None:
        if not args.quiet:
            _print(season, stored)

    try:
        result = record_season(
            args.db,
            args.sols,
            mind,
            action=action,
            rewind_to_sol=args.rewind_to_sol,
            seed=args.seed,
            note=args.note or "",
            max_minutes=args.max_minutes,
            hours_per_turn=args.hours_per_turn,
            on_event=show,
            chronicle=chron,
            planet=not args.still_planet,
        )
    finally:
        _key_report(mind)
    report = summary_markdown(result, args.run_url)
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(report, encoding="utf-8")
    chron.close()
    print(
        f"\nSeason {result.id} on '{result.timeline}': {result.stats['from']} -> "
        f"{result.stats['to']}, {result.stats['events']} events"
        f"{'' if result.finished else ' (stopped at the time limit)'}."
    )


def cmd_export(args) -> None:
    from .replay import build, write_site

    chron = Chronicle(args.db)
    if not chron.timelines():
        sys.exit(f"Nothing recorded in {args.db} yet. Run `colony season` first.")
    bundle = build(chron, args.timeline)
    paths = write_site(bundle, args.out)
    m = bundle["manifest"]
    single = Path(args.out) / "replay.html"
    print(
        f"Replay of '{m['timeline']}' up to {m['head']['stamp']} "
        f"({len(m['sols'])} sols, {len(m['seasons'])} seasons): {len(paths)} files in {args.out}"
    )
    print(f"  {single} plays from disk ({single.stat().st_size / 1e6:.1f} MB)")


def cmd_intervene(args) -> None:
    tl = _timeline(args)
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
    tl = _timeline(args)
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
    src = chron.timeline(args.timeline or chron.current)
    seq = args.at if args.at is not None else src.state_at_sol(args.sol).seq
    alt = chron.fork(src.name, seq, args.name)
    print(f"Forked '{args.name}' from '{src.name}' at event {seq} ({alt.head.stamp}).")


def cmd_timelines(args) -> None:
    chron = Chronicle(args.db)
    current = chron.current
    for t in chron.timelines():
        origin = f" from {t['parent']} @ {t['fork_seq']}" if t["parent"] else ""
        mark = "*" if t["name"] == current else " "
        print(f"{mark} {t['name']}{origin}")
    for s in chron.seasons():
        st = s["stats"]
        print(
            f"  season {s['id']}: {s['timeline']} {s['start_stamp']} -> {s['end_stamp'] or '?'} "
            f"({s['mind']}, {st.get('events', 0)} events)"
        )


def cmd_serve(args) -> None:
    import uvicorn

    from .api.app import create_app
    from .api.live import LiveColony

    live = None
    if args.live:
        mind = choose_mind(args.offline)
        name = args.timeline or Chronicle(args.db).current
        live = LiveColony(args.db, name, mind=mind, turn_seconds=args.turn_seconds)
        live.start()
        print(f"Colony is live on '{name}' with {mind.name}, a turn every {args.turn_seconds}s.")
    app = create_app(args.db, allow_interventions=not args.read_only, live=live)
    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        if live:
            live.stop()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="colony", description="The Last Colony")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--timeline", help="default: the current timeline")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="record sols")
    run.add_argument("--sols", type=float, default=1.0)
    run.add_argument("--offline", action="store_true", help="instinct only, no API keys")
    run.add_argument("--hours-per-turn", type=float, default=1.0)
    run.add_argument("--still-planet", action="store_true", help=STILL)
    run.set_defaults(fn=cmd_run)

    sea = sub.add_parser("season", help="record a season into the ledger")
    sea.add_argument("--sols", type=float, default=1.0)
    sea.add_argument("--offline", action="store_true", help="instinct only, no API keys")
    how = sea.add_mutually_exclusive_group()
    how.add_argument("--restart", action="store_true", help="found a new era")
    how.add_argument("--rewind-to-sol", type=int, help="fork from the start of this sol")
    sea.add_argument("--seed", type=int, help="with --restart: the new world's seed")
    sea.add_argument("--note", help="a line kept in the season ledger")
    sea.add_argument("--max-minutes", type=float, help="stop cleanly after this long")
    sea.add_argument("--hours-per-turn", type=float, default=1.0)
    sea.add_argument("--summary", help="write a markdown report here")
    sea.add_argument("--run-url", help="link to the CI run, for the report")
    sea.add_argument("--quiet", action="store_true", help="do not print every event")
    sea.add_argument("--still-planet", action="store_true", help=STILL)
    sea.set_defaults(fn=cmd_season)

    exp = sub.add_parser("export", help="write a static replay site")
    exp.add_argument("--out", default="site")
    exp.set_defaults(fn=cmd_export)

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
