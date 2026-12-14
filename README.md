# The Last Colony

A small colony on a red planet, run by AI agents that age, remember, argue, vote,
keep secrets and raise children. You watch it like a strategy game, nudge it like
a planet (or like mission control, or like a voice in one colonist's ear), and
then open the glass box to see exactly how each decision was made.

> Status: the frontend is a playable, scripted prototype. The backend is being
> built in phases (see [Roadmap](#roadmap)).

## What it shows

- **Multi-agent orchestration with LangGraph**: a colony turn is a graph
  (perceive, route, recall, think, council, resolve, remember, narrate) with one
  sub-run per colonist fanned out in parallel.
- **A deterministic world engine**: physics, resources, damage and aging are plain
  Python and Pydantic, seeded and reproducible. Agents only *propose* actions;
  the engine validates and applies them.
- **Persistent, per-agent memory**: episodic memories scored by recency,
  importance and relevance, with reflection, trust between colonists, private
  goals and inherited traits.
- **Event sourcing and time travel**: every change is an event, so any sol can be
  replayed without a single LLM call, and any point can be forked into a new
  timeline.
- **Cost control**: instincts are code, deliberation is an LLM call, and a budget
  governor decides who gets to think.

## Repository layout

```
frontend/    Playable 3D prototype (Three.js, single HTML file)
src/colony/  Python package: engine, agents, API (added phase by phase)
tests/       Pytest suite
```

## Roadmap

| Phase | Scope | State |
| --- | --- | --- |
| 0 | Repo, tooling, CI, frontend prototype | in progress |
| 1 | Deterministic world engine, event log, replay | planned |
| 2 | LangGraph agents, LLM router, memory | planned |
| 3 | FastAPI streaming API, CLI to record seasons | planned |
| 4 | Frontend wired to recorded and live runs | planned |
