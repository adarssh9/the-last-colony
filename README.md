# The Last Colony

A small colony on a red planet, run by AI agents that age, remember, argue, vote,
keep secrets and raise children. You watch it like a strategy game, nudge it like
a planet (or like mission control, or like a voice in one colonist's ear), and
then open the glass box to see exactly how each decision was made.

![CI](https://github.com/adarssh9/the-last-colony/actions/workflows/ci.yml/badge.svg)
![Season](https://github.com/adarssh9/the-last-colony/actions/workflows/season.yml/badge.svg)

## What it shows

- **Multi-agent orchestration with LangGraph.** A colony turn is a graph. Awake
  agents think in parallel (one `Send` per agent), then the engine acts, the
  council settles votes, memories update and time advances. Graph state is
  checkpointed in SQLite.
- **Language models propose, the engine disposes.** Agents return a typed
  `AgentTurn` (a private thought plus up to three intents). A deterministic
  Pydantic engine validates every intent and records rejections with a reason.
- **Event sourcing and time travel.** Every change is an event. Any moment can be
  rebuilt by folding events over a snapshot, without a single model call, and any
  point can be forked into a new timeline.
- **Memory as a projection of history.** Each agent has its own memory namespace
  in a LangGraph store. Memories come only from events the agent perceived, so a
  whisper reaches one mind and a private message two. Recall ranks by recency,
  importance and relevance, sized by age: children recall little, elders forget.
- **A planet that tells stories.** Left alone, a colony settles into comfort and runs
  out of things to decide. A seeded storyteller in the turn graph watches how long
  the colony has been calm and how well it is doing: a thriving colony gets tested
  (breakdowns, dust storms, meteors, quakes, demands from Earth), a struggling one
  gets a break, and one-time stories (an artifact, a blueprint, a stray, letters
  from home) arrive on their own. Each choice is recorded with its reason, so the
  glass box shows why it happened and a replay never re-rolls it. Living through
  trouble opens research that changes the physics: after a dust storm the colony
  can learn to keep its panels working through the next one.
- **A rulebook that grows.** Beyond survival the colony can build (a battery bank, a
  water recycler, an infirmary: each needs research, materials and power), send
  expeditions to the ice fields, the old lander or the north ridge (members leave the
  colony, come back with salvage, finds or injuries, and nobody walks the ridge alone),
  govern with rules that bite (food rationing, double shifts, exile and pardon), fall ill
  and treat each other, quarrel when strained and make peace, and keep or lose Mission
  control's trust, which decides the supply pods and whether Earth sends new colonists.
  Every random outcome is rolled when its event is written, so replays never re-roll.
- **Generations.** Children inherit crossed-over personality traits with mutation
  and a fraction of their parents' skills, then come of age.
- **Cost control.** Waking is event-driven and capped, a per-sol token budget
  governs spend, providers fall back to one another (Groq, Gemini, OpenRouter),
  and when a model fails or the budget runs out the colonist acts on instinct.
- **Seasons recorded in CI.** A GitHub Actions workflow records a season with the
  keys in the repository's secrets, keeps the chronicle between runs, and
  publishes a replay that plays in any browser without a server.

## Architecture

```mermaid
flowchart LR
    V[Visitor<br/>planet · Earth · whispers] -->|interventions| API
    API[FastAPI<br/>REST + SSE] --> C[(Chronicle<br/>SQLite event log<br/>+ snapshots)]
    subgraph Turn[LangGraph colony turn]
        P[perceive<br/>who wakes?] -->|Send per agent| T[think<br/>recall + mind]
        T --> A[act<br/>validate intents<br/>settle votes]
        A --> R[remember<br/>+ reflect]
        R --> W[planet<br/>storyteller]
        W --> X[advance<br/>physics]
    end
    C --> P
    A --> C
    W --> C
    X --> C
    T <--> M[(Memory store<br/>per agent)]
    T <--> L[Model router<br/>Groq · Gemini · OpenRouter<br/>or instinct]
    C --> F[3D frontend<br/>feed · glass box · timeline]
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run colony run --sols 2 --offline   # record two sols on instinct, no keys needed
uv run colony serve                    # API + frontend at http://127.0.0.1:8000
```

To let language models drive the colonists, copy `.env.example` to `.env`, add any
one of `GROQ_API_KEY`, `GEMINI_API_KEY` or `OPENROUTER_API_KEY`, and drop `--offline`.

### Using several keys

Add as many keys per provider as you have (`GROQ_API_KEY_2`, `GEMINI_API_KEY_2`, or a
comma-separated `GROQ_API_KEYS`). Keys from different organizations or projects carry
separate quotas, and the router uses all of them:

- every key gets its own client, rate limiter and token pacing, so calls stay under each
  key's tokens-per-minute quota instead of collecting 429s;
- each tier prefers one provider (Groq for everyday turns, Gemini for reflection) and
  rotates through that provider's keys, then falls through to the others;
- a key that is rate limited rests for as long as the provider asks, a daily limit or a
  bad key rests much longer, and parallel agents never share a paced key;
- the OpenRouter free tier is held in reserve for when no other key can recover soon;
- `colony keys --ping` checks every key with one tiny call, and every run ends with how
  many turns each key served. With `LANGSMITH_*` set in `.env`, runs are traced.

### Watching it

| Command | What you see at http://127.0.0.1:8000 |
| --- | --- |
| `colony serve` | The recorded chronicle, played back from the start. Scrub the timeline to jump; nudges are written into it. |
| `colony serve --live --offline` | A colony that keeps living on instinct, no keys needed. Nudges are queued into the next turn. |
| `colony serve --live` | The same with language models thinking for every colonist. |

The page plays real events: speech and private messages, thoughts with the memories
recalled and the key that served them, council votes, discoveries, births, deaths,
repairs and weather. Click a colonist to see memories from the chronicle and interview
them. Without the API it plays an exported replay if it finds one (see below), and
otherwise the scripted demo; `?demo=1` forces the demo, `?api=<url>` points it at
another server.

The **glass box** tab draws the LangGraph turn and lights each node as its events
replay: who the router woke and why (and who waited past the cap), each parallel model
call with its key, tokens, latency, recalled memories and the structured `AgentTurn` it
returned, the engine's verdict on every intent, the planet's roll and the physics step.
**Expand** widens it into two columns.

Keys: **H** hides every panel for a clear view of the colony, **F** goes full screen,
**G** opens the glass box. Each panel can also be closed on its own.

## Seasons on GitHub Actions

The [Season workflow](.github/workflows/season.yml) records the colony in CI. Each run
downloads the chronicle from the `chronicle` release, records a season, and saves it
back, so history accumulates across runs. Start one from **Actions → Season → Run
workflow**:

| Input | |
| --- | --- |
| `sols` | How many sols to record (default 1) |
| `action` | `continue` the current timeline, `rewind` to the start of `rewind_to_sol` and let history go another way, or `restart` as a new era. Old timelines are never deleted. |
| `mind` | `llm` for language models, `instinct` for rules only (no keys, no cost) |
| `dry_run` | Record and build the replay but save nothing, to try the pipeline |
| `max_minutes` | Stop cleanly at this point; the next season carries on from there |

**Secrets** (Settings → Secrets and variables → Actions), any subset:
`GROQ_API_KEY`, `GROQ_API_KEY_2`, `GROQ_API_KEY_3`, `GEMINI_API_KEY`, `GEMINI_API_KEY_2`,
`OPENROUTER_API_KEY`, and `LANGSMITH_API_KEY` for tracing (with an optional
`LANGSMITH_PROJECT` variable).

Nothing runs on a timer: time in the colony moves only when you run a season.

**Variables** (optional): `SEASON_SOLS` and `SEASON_MAX_MINUTES` change the defaults of
those inputs; `PUBLISH_PAGES=true` also deploys the replay to GitHub Pages (Pages needs a
public repository or a paid plan).

### Hosting the replay on Vercel

The [Publish workflow](.github/workflows/publish.yml) builds the replay site from the
chronicle and deploys it to Vercel. It runs after every saved season and from **Actions →
Publish → Run workflow** (do that after changing the frontend). Vercel never reads the
repository, so it works with a private one: the workflow uploads the built files.

| Where | Name | Value |
| --- | --- | --- |
| Secret | `VERCEL_TOKEN` | A token from Vercel → Account Settings → Tokens, scoped to the team that owns the project |
| Variable | `VERCEL_ORG_ID` | The team id (`team_...`) |
| Variable | `VERCEL_PROJECT_ID` | The project id (`prj_...`) |

The project needs no framework or build settings. Keep Deployment Protection on
Standard, so the production domain is public and previews stay private; the workflow
checks that the live site answers without a login.

**What a run leaves behind:**

- a job summary with what happened: births, deaths, discoveries, votes, resources,
  and how many calls each key served;
- the `chronicle` release, holding `colony.db` (the whole history) and `replay.html`;
- the live site on Vercel, once it is set up;
- a `replay-<run>` artifact with the static site, kept for 30 days.

`replay.html` is the frontend with the whole recording inside: download it and open it,
no server or install needed. It plays, scrubs and shows the glass box; colonists answer
the suggested interview questions from their recorded memories. Nudges and forks need a
running colony, so a replay is read-only. The same works locally:

```bash
uv run colony season --sols 1                 # record into the season ledger
uv run colony season --rewind-to-sol 216      # go back to Sol 216 on a new timeline
uv run colony season --restart                # a new era, a fresh colony
uv run colony export --out site               # site/index.html, site/replay/, site/replay.html
```

### CLI

| Command | What it does |
| --- | --- |
| `colony run --sols N [--offline]` | Record N sols of the current timeline (`--still-planet`: only visitors make things happen) |
| `colony season --sols N [--rewind-to-sol S \| --restart]` | Record a season into the ledger, with a markdown report (`--summary`) and a time limit (`--max-minutes`) |
| `colony export --out site` | Write a static replay site and a one-file `replay.html` |
| `colony intervene meteor_shower` | Nudge the world (`quake`, `rain`, `aurora`, `supply_pod`, `blueprint`, `festival`, ...) |
| `colony intervene whisper --to mira --text "..."` | Say something only one colonist hears |
| `colony replay --sol 215` | Rebuild a past sol from history |
| `colony fork --sol 215 --name what-if` | Branch a new timeline |
| `colony timelines` | List timelines (the current one is starred) and the season ledger |

### API

| Endpoint | |
| --- | --- |
| `GET /api/state?timeline=&seq=&sol=` | World state now or at any past point (the current timeline unless named) |
| `GET /api/events?since=` | Narrated feed entries |
| `GET /api/stream` | Server-sent events for the live feed |
| `GET /api/milestones` | Notable moments for the timeline scrubber |
| `GET /api/colonists/{id}/memories?q=` | What a colonist would recall |
| `POST /api/interventions` | Planet, Earth, whisper or new settler |
| `POST /api/fork` | Branch a timeline |

## Repository layout

```
frontend/              3D prototype (Three.js, single HTML file)
src/colony/engine/     world models, events, physics, intents, council, planet, chronicle
src/colony/agents/     perception, memory, prompts, model router, minds, LangGraph turn
src/colony/api/        FastAPI app and the live runner
src/colony/season.py   seasons: continue, rewind, restart, ledger and report
src/colony/replay.py   static replay export
src/colony/cli.py      command line
.github/workflows/     CI, and the Season workflow that records and publishes
tests/                 pytest suite (runs offline)
```

## Roadmap

| Phase | Scope | State |
| --- | --- | --- |
| 0 | Repo, tooling, CI, frontend prototype | done |
| 1 | Deterministic world engine, event log, replay, forks | done |
| 2 | LangGraph agents, model router, memory, instinct fallback | done |
| 3 | Narration, CLI, FastAPI with live stream | done |
| 4 | Frontend driven by recorded and live events instead of scripts | done |
| 5 | GitHub Actions to record seasons and publish replays | done |
