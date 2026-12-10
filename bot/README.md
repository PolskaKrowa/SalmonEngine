# SalmonBot — distributed Lichess gateway for SalmonEngine

A pure-C Lichess bot client that plays **SalmonEngine** across a
**ZeroMQ star network of many machines**, so many players can play
against it at the same time — with an **FLTK console on the master**
in the best X11 tradition: chunky 1-bit XPM icons, engraved grey boxes
and monospaced list views.  If it works, don't fix it.

```
                ┌──────────────── master (--master) ───────────────┐
                │ SalmonNet Console (FLTK GUI)                     │
                │  • every current game + engine statistics        │
                │  • worker enrolment & network key management     │
                │  • engine profile & lichess settings             │
                │ ROUTER tcp://0.0.0.0:5555   ┌──────────────┐     │
                │  ├─ lichess event stream    │ salmonengine │     │
                │  └─ assigns games           └──────────────┘     │
                └──────┬────────────────────┬──────────────────────┘
         authenticated │                    │  authenticated
      ┌── worker ──────▼─┐       ┌── worker ▼──────────┐
      │ DEALER, --worker │       │ DEALER, --worker    │
      │ ┌──────────────┐ │       │ ┌──────────────┐    │
      │ │ salmonengine │ │  ...  │ │ salmonengine │    │
      │ └──────────────┘ │       │ └──────────────┘    │
      └──────────────────┘       └─────────────────────┘
```

**One master per lichess account.**  It binds a ZeroMQ ROUTER, opens the
event stream, filters and accepts challenges, and hands every game to the
least-loaded authenticated worker — or plays it itself.  **Any number of
workers.**  Each one dials the master, proves possession of the shared
network key with a sha256 challenge/response (the key itself never
crosses the wire), and then receives *everything* — lichess token, engine
profile, limits — from the master.  A worker needs no config file at all:
just the master's address, a node id and the network key.

## Roles & flags

| invocation | behaviour |
|---|---|
| `salmonbot --master` | the network master: FLTK GUI, lichess event stream, game assignment.  `--headless` runs the same master without a GUI (for servers) |
| `salmonbot --worker` | a worker: dial the master, authenticate, play assigned games, report stats |
| `salmonbot` | **no role flag = worker** (per convention) |

```
salmonbot --master [--headless] [--listen tcp://0.0.0.0:5555]
                     [-c config.yml] [--upgrade]
salmonbot --worker --connect tcp://master:5555 --node-id NAME
                     (--key KEY | --key-file FILE | $SALMONBOT_KEY)
                     [--engine-path PATH] [-c config.yml]
salmonbot --worker --mesh-probe      # TCP-probe the master endpoint, exit
```

- `--node-id` defaults to `$SALMONBOT_NODE_ID` or the hostname; worker
  ids must be unique.
- `--key` also comes from `$SALMONBOT_KEY` or a `./salmonnet.key` file.
- `--engine-path` lets a worker keep a different engine location than
  the master's (otherwise the pushed `engine.dir/name` is used).
- `--check-config/-t` dumps the resolved settings; `--upgrade/-u`
  upgrades the lichess account to a BOT (once, irreversible).

## Build

```
cd bot && make
```

Dependencies: `libzmq` (the runtime `.so.5` suffices — a minimal ABI
header is bundled in `src/zmqdecl.h`), `libpthread`, the `curl` CLI
(used as an HTTP subprocess — no libcurl dev headers needed), the
engine sources (`../src/board.c` etc. are linked for FEN/SAN/move
handling; the engine binary itself is spawned per game), and
**optionally FLTK 1.3** (`fltk-config` on PATH or
`FLTK_CONFIG=/path/to/fltk-config make`) which builds the master's GUI.
Without FLTK the master still runs (`--headless` implied with a notice).

## The GUI (SalmonNet Console)

`salmonbot --master` opens the console; every current game on the
network is shown live:

- **Games tab** — every game (on the master *and* every worker), the
  worker playing it, opponent, colour, category, ply, evaluation,
  search depth, nodes, NPS and the move source (engine / polyglot /
  chessdb / tablebase / explorer).  Selecting a game fills a detail
  pane with the xboard-style evaluation bar, last moves (SAN), clocks
  and all engine statistics — refreshed from each worker's heartbeat.
- **Workers tab** — the worker fleet: id, state (AUTHENTICATED /
  handshaking / rejected + reason), load, heartbeat age, uptime, note;
  add/remove/kick buttons; the network settings (listen endpoint,
  heartbeat, timeouts, per-worker game cap, master-plays toggle) which
  are saved to `salmonnet.yml`; and the **network key** with one-click
  **enrollment command** (`--worker --connect ... --node-id ... --key
  ...`) to paste on the worker machine.
- **Engine tab** — the engine profile pushed to every worker: engine
  binary, Threads/Hash/OwnBook, **go command policy** (max search depth
  and per-move time caps, globally, per game speed, and by time-control
  rules), polyglot books, online books (chessdb / cloud / explorer /
  online endgame tablebase) with all their knobs, book endpoint
  overrides (mirrors), draw/resign policy, coaching settings.
  *Apply to network* pushes immediately.
- **Lichess tab** — token (secret field), URL, challenge filter,
  time controls, matchmaking, PGN directory; *Save & activate*
  writes `config.yml`.
- **Log tab** — the running log, colour-coded by level.

Dev hook: `SALMONBOT_GUI_SHOT=file.ppm SALMONBOT_GUI_TAB=n
SALMONBOT_GUI_SHOT_SECS=5 ./salmonbot --master` renders tab *n* once
and exits (used to test the GUI headlessly under Xvfb).

## Configuration — and what happened to `salmon:`

`config.yml` keeps the **lichess-bot-compatible** schema (token, engine
dir/name, polyglot, online_moves, draw_or_resign, challenge,
correspondence, greeting, matchmaking — the same keys as upstream
`lichess-bot`), and `config.yml.default` documents it.

**The old `salmon:` section is gone from config.yml.**  Those settings
are defined in the master's GUI now and stored in **`salmonnet.yml`**
(the file the GUI writes; a headless master can hand-edit it):

```yaml
listen: "tcp://0.0.0.0:5555"     # master ROUTER bind endpoint
network_key: <64 hex chars>      # shared key; generated on first run
heartbeat_ms: 5000               # worker heartbeat period
worker_timeout_ms: 15000         # heartbeat silence = worker dead
max_games_per_worker: 8         # per-worker game cap
master_plays: true               # the master itself also plays games
workers:                        # allowlist (absent = open enrolment)
  - id: garage-1
    note: the rack in the garage
chessdb_base: "https://www.chessdb.cn"     # book endpoints (mirrors
tablebase_base: "https://tablebase.lichess.ovh"  # welcome) + coaching
explorer_base: "https://explorer.lichess.ovh"     # knobs, all pushed
cloud_base: "https://lichess.org"                 # to the workers
chat_commands_enabled: true
annotate_default: false
analysis_depth: 12
analysis_movetime_ms: 1000
accept_draw_when_losing_cp: 600
summary_on_finish: true
go_policy:                       # go-command policy (Engine tab):
  max_depth: 24                  #   depth / per-move time caps, 0 = off
  max_movetime_ms: 8000          #   per field the first set wins:
  min_movetime_ms: 200           #   time-control rule > game-speed
  speeds:                        #   override > global; nothing set =
    bullet:                      #   the clock-aware budget plus
      depth: 10                  #   config.yml engine.go_commands
      movetime_ms: 800
  time_controls:                 # first match wins (base/inc in s)
    - base_at_least: 60
      inc_at_least: 1
      depth: 20
      movetime_ms: 3000
```

The **go command policy** decides what the bot may put on the `go` line
it sends the engine on each move: a hard **depth cap** and a **per-move
time cap**/**floor**.  Three levels, most specific first per field — a
time-control rule matching the game's initial clock (`base_at_least` /
`inc_at_least`, in seconds, first matching rule wins), the per-game-speed
override (bullet / blitz / rapid / classical / correspondence;
ultraBullet rides the bullet slot), and the global caps.  The budget
itself stays clock-aware — the caps only clamp it, so the bot can never
flag itself; a floor must also fit the remaining clock or it is ignored.
Nothing set anywhere keeps the legacy behaviour: the clock-aware budget
plus `config.yml`'s `engine.go_commands` overrides (which the engine now
also honours — `go nodes N` used to be parsed but ignored).

Workers receive all of this (plus the token and the lichess-bot
settings) in the master's `welcome` message after authentication, and
runtime updates whenever the GUI's *Apply to network* fires.

### Security model

- Workers prove possession of the shared network key:
  `proof = sha256_hex(key + "|" + node_id + "|" + nonce)` — the key
  never crosses the wire, and both sides are authenticated (the master
  must prove it too before the worker trusts its pushed config).
- The allowlist (when non-empty) pins which node ids may join; unknown
  ids and bad proofs are rejected with a reason that shows up in the
  GUI's worker list.
- The master pushes the lichess token to authenticated workers —
  treat the mesh like the account: keep the key private.

## What players get in game chat

The opponent can type commands (default prefix `!`):

| command | reply |
|---|---|
| `!nps` | nodes / time / **nps** / depth of the engine's last move |
| `!eval` | engine's current evaluation from both sides |
| `!togglehelp` | turns move-quality coaching on/off **for that game** |
| `!help` | the command list |
| `!ping` | which node answered + how many games it runs |
| `!about` | version blurb |

Coaching (see `bot/src/classify.c`) is the same playful
blunder/brilliance commentary as before; the settings now live in the
GUI / `salmonnet.yml`.

## Engineering notes

- **ZeroMQ protocol** (JSON over ROUTER/DEALER; the routing id is the
  worker's node id): `hello`/`welcome` (mutual sha256 authentication +
  the config bundle), `hb` heartbeats (every `heartbeat_ms`, carrying
  the worker's **live per-game statistics** for the GUI), `assign` /
  `ack` / `nack` for game partitioning, `cfg` for runtime reconfig
  pushes, `kick` / `bye` for lifecycle.  Workers whose heartbeat is
  silent for `worker_timeout_ms` are treated as dead; the master
  reassigns and plays their new games itself.
- **Master restart** is crash-safe: workers keep playing the games they
  already hold (they keep their lichess game streams open) and re-auth
  with the restarted master; the master rescans `/api/account/playing`
  and reassigns anything orphaned.
- **Config at runtime**: the GUI edits the live `g_cfg`/`g_netcfg`
  under their mutexes; *Apply* broadcasts a bundle that idle workers
  take immediately and busy workers apply when their games finish.
- **Online books** ride the same transport as before (chessdb.cn,
  lichess cloud-eval, the opening explorer and lichess/chessdb online
  tablebases), with URL-escaped FENs, per-game out-of-book counters
  and wdl-driven draw/resign verdicts.
- **Testing**: `mock/mock_lichess.py` is a mock lichess server
  (python-chess) implementing the endpoints including chessdb.cn
  `cdb.php`, tablebase, explorer and cloud-eval mocks.
  `mock/e2e_test.sh` runs the complete system — master + worker +
  a rogue worker with a wrong key (must be rejected), five games,
  an unsupported-variant decline, a polyglot `.bin` move-1 hit,
  chessdb book plies, an online-EGTB endgame, the chat command
  script, injected blunders, PGN export and a worker-killing
  failover.  From this directory:

  ```
  pip install python-chess
  bash mock/e2e_test.sh
  ```

  Latest run: 94 bot moves with zero illegal moves, books verified
  (polyglot + chessdb + tablebase), all six chat commands answered,
  blunder/mistake annotations firing, 5 PGNs exported, and the master
  takes over after the worker dies.

## Troubleshooting

- **`no network key: pass --key ...`** (worker) — the key is shown in
  the master's GUI (Workers tab) or in `salmonnet.yml`; pass it with
  `--key`, `--key-file`, `$SALMONBOT_KEY` or a `./salmonnet.key` file.
- **Worker says "master refused us: bad key proof"** — wrong network
  key.  If the key was regenerated in the GUI, existing workers must
  be restarted with the new `--key`.
- **Worker says "node_id not in the allowlist"** — add it from the
  GUI's Workers tab (or empty the `workers:` list in salmonnet.yml for
  open enrolment).
- **`master failed authentication`** on a worker — something answered
  on that port, but it did not prove possession of the key; check for
  a second master / wrong address.
- **Event stream open/dropped loop** — only the master opens the event
  stream; make sure a single master uses the token (one stream per
  account).  Workers never open one.
- **GUI not appearing** — no X display or no FLTK: the master falls
  back to headless with a notice; pass `--headless` to silence it.
