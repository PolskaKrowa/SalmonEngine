# SalmonBot — distributed Lichess gateway for SalmonEngine

A pure-C Lichess bot client that runs **SalmonEngine** across a
**ZeroMQ-meshed pair of machines**, so many players can play against it at
the same time. One binary, **one lichess-bot-style `config.yml` per machine**.

SalmonBot's configuration schema and API behaviour mirror
[`lichess-bot-devs/lichess-bot`](https://github.com/lichess-bot-devs/lichess-bot)
(the upstream Python bot framework): the same key names, the same semantics,
plus SalmonBot-only extras under `salmon:`. Upstream's real
`config.yml.default` parses as-is (verified by the test suite), and the
`config.yml.default` shipped here is a drop-in cousin.

```
        ┌──────────── machine 1 (node "alpha") ────────────┐
        │ salmonbot ── ROUTER :5555   ┌──────────────┐    │
        │  ├─ lichess event stream    │ salmonengine │    │ ← one engine
        │  ├─ game threads × N        └──────────────┘    │   per game
        │  └─ chat + blunder coaching                      │
        └───────────────────────┬─────────────────────────┘
                                │ ZeroMQ (assign/ack/hb)
        ┌──────────── machine 2 (node "beta") ─────────────┐
        │ salmonbot ── ROUTER :5556   ┌──────────────┐     │
        │  ├─ game threads × N        │ salmonengine │     │
        │  └─ chat + blunder coaching └──────────────┘     │
        └───────────────────────────────────────────────────┘
```

Both machines hold tokens of the **same Lichess bot account**.  The node with
the lowest `node_id` that is alive is the *leader*: it alone opens the Lichess
event stream, applies the challenge filter, and on every `gameStart` decides
which machine plays the game (fewer games wins; ties stay local).  The other
node opens that game's own stream with its own token and plays it with its own
engine.  If a node dies (>15 s without heartbeats) the survivor takes over
everything; when it returns, the higher-id node steps down automatically.

## Build

```
cd bot && make
```

Dependencies: `libzmq` (the runtime `.so.5` suffices — a minimal ABI header
is bundled in `src/zmqdecl.h`; install `libzmq3-dev` for the official one),
`libpthread`, the `curl` CLI (used as an HTTP subprocess — no libcurl dev
headers needed), and the engine sources (`../src/board.c` etc. are linked for
FEN/SAN/move handling; the engine binary itself is spawned per game).

## Configure (per machine)

Copy `config.yml.default` to `config.yml`. The important bits:

```yaml
token: "xxxxxxxx"                  # lichess.org → API tokens
engine:
  dir: "../build-avx512/src"       # engine binary location
  name: "engine"
challenge:
  concurrency: 2                   # account-wide game cap (split across nodes)
salmon:
  node_id: alpha                   # beta on machine 2 — LOWER id leads
  mesh_listen: "tcp://0.0.0.0:5555"
  mesh_peer:   "tcp://beta.lan:5555"
```

Token scopes: `bot:play`, `challenge:accept`, `challenge:decline`.  The
account must be upgraded to a bot account once — run
`./salmonbot --upgrade` (irreversible) or
`curl -X POST https://lichess.org/api/bot/account/upgrade -H "Authorization: Bearer $TOKEN"`.

Run: `./salmonbot` (from the directory holding `config.yml`;
`./salmonbot --config FILE` to relocate it, `./salmonbot --check-config`
to dump the parsed settings and exit).

### lichess-bot-compatible sections (same keys, same semantics)

- **`engine.online_moves`** — the headline feature:
  - `chessdb_book` — [chessdb.cn](https://www.chessdb.cn/) opening book.
    `move_quality: all|good|best` maps to the real cdb actions
    `query`/`querybest`/`querypv` (best additionally honours `min_depth`).
    Gated on remaining time (`min_time`) and starting clock (`max_time`).
  - `lichess_cloud_analysis` — lichess `/api/cloud-eval` (good/best
    qualities, `max_score_difference`, `min_depth`, `min_knodes`).
  - `lichess_opening_explorer` — explorer.lichess.ovh (`source:
    lichess|masters|player`, `sort: winrate|games_played`, `min_games`).
  - `online_egtb` — online endgame tablebase, `source: lichess`
    (tablebase.lichess.ovh, wdl from `category`, honouring `max_pieces`,
    no-castling gate) or `source: chessdb` (querypv/queryall with chessdb's
    score→wdl mapping).  `move_quality: best|suggest`.
  - `max_out_of_book_moves` stops the online *opening* books after N misses
    (tablebases keep working); `max_depth` limits book plies; `max_retries`
    retries failed lookups.
  - Move priority exactly as upstream `play_move()`: polyglot → online EGTB
    → chessdb → cloud → explorer → engine.
- **`engine.polyglot`** — offline polyglot `.bin` books with upstream's
  `weighted_random` / `uniform_random` / `best_move` selection,
  `min_weight` + `normalization: none|sum|max`, `max_depth`.  The polyglot
  zobrist table is the published one (verified against python-chess on
  startpos and a middlegame FEN).
- **`engine.draw_or_resign`** — `resign_enabled`/`resign_score`/`resign_moves`
  (consecutive bad scores), `offer_draw_*` (near-draw rolling scores +
  piece cap), `resign_for_egtb_minus_two` / `offer_draw_for_egtb_zero`
  driven by tablebase wdl.
- **`engine.uci_options`** — `Threads`, `Hash`, `OwnBook` (others are sent
  verbatim; salmonengine ignores unknown options) and `go_commands`
  (`movetime`/`nodes`/`depth` overrides of the clock budget).
- **`challenge`** — upstream `model.py` filter semantics: `variants`,
  `time_controls` (speed list; clock games bounded by `min/max_base`,
  `min/max_increment`; correspondence by `min/max_days`; unlimited needs
  `max_days: .inf`), `modes`, `accept_bot`/`only_bot`, `min_rating`/
  `max_rating`/`rating_difference` (against your own perf rating),
  `block_list`/`allow_list`, `max_simultaneous_games_per_user`,
  `concurrency` + `games_reserved_for_humans` + `sort_by`/`preference`.
  Supported challenges are **queued** and accepted as capacity frees, with
  the same decline reasons (`noBot`, `onlyBot`, `timeControl`, `variant`,
  `casual`/`rated`, `generic`, `later`).
- **timing / lifecycle** — `move_overhead`, `abort_time` (abortable-game
  inactivity abort), `fake_think_time` (upstream's
  `remaining*0.025*0.99^(ply-10)`), `rate_limiting_delay`,
  `max_takebacks_accepted` (accepted takebacks are counted),
  `quit_after_all_games_finish`, `correspondence` (`move_time`,
  `checkin_period` rescans of `/api/account/playing`, `disconnect_time`),
  `greeting` (`{me}`/`{opponent}` substitution, player + spectator rooms,
  goodbye at game end), `pgn_directory` (finished games exported from
  `/game/export/{id}`), `matchmaking` (idle-time challenges to random online
  bots within your rating window).
- **First move** budget is fixed 10 s (lichess's 30 s first-move limit),
  correspondence uses `correspondence.move_time`, clock games use
  `wtime/30 + winc/2` minus overhead — the bot computes the budget itself
  because salmonengine's `go` has a depth-limited default that would
  otherwise ignore clock games.

### SalmonBot-only extras (`salmon:`)

`node_id`, `mesh_listen`/`mesh_peer`/`partition`/`max_games_per_node`
(the mesh), `engine_path` (override when engine.dir/name doesn't resolve),
`chessdb_base`/`tablebase_base`/`explorer_base`/`cloud_base` (point books at
mirrors or a local mock), `chat_commands_enabled`,
coaching (`annotate_default`, `analysis_depth`, `analysis_movetime_ms`,
`accept_draw_when_losing_cp`, `summary_on_finish`), `log_file`,
`token_file` (secret kept out of the config).

## What players get in game chat

The opponent can type commands (default prefix `!`):

| command | reply |
|---|---|
| `!nps` | nodes / time / **nps** / depth of the engine's last move |
| `!eval` | engine's current evaluation from both sides |
| `!togglehelp` | turns move-quality coaching on/off **for that game** |
| `!help` | the command list |
| `!ping` | which mesh node answered + how many games it runs |
| `!about` | version blurb |

With coaching ON (off by default, enabled per game via `!togglehelp`),
after every opponent move the bot classifies it and replies in a friendly,
playful tone, e.g.:

- Blunder — *"Ouch! Qb6 dropped 1013cp — the engine liked Nc6. Shake it off,
  plenty of fight left!"*
- Mistake — *"Hmm, h5 let 384cp slip away... Rxb8 keeps things tidy."*
- Brilliant — *"Brilliant!! Nf3 — the engine's #1 pick in a spot that looked
  scary. Superb!"* (played the engine's best move while material-down or
  while losing)

Classification model (cheap and explainable): while the opponent is
thinking, the engine pre-analyses their position (depth
`analysis_depth`, time-capped).  When they move and the engine searches its
reply, `loss = eval_before(opponent POV) + eval_reply(engine POV)`.  Loss
bands: ≤20 excellent, ≤90 good, ≤200 inaccuracy, ≤450 mistake, worse =
blunder; matching the pre-analysis best move = best; best move **and** (sac
or saving-move context) = brilliant.  At game end the bot posts a short tally
if coaching was on.

## Engineering notes

- **ZeroMQ protocol** (JSON over ROUTER/DEALER): `hb` (5 s heartbeats with
  load + capacity), `assign`/`ack`/`nack` for game partitioning, `bye` for
  clean shutdown.  Leader election = lowest live `node_id`; 15 s peer
  timeout triggers failover; the loser steps down on the next heartbeat.
  Mesh health is now logged explicitly: `mesh: peer 'X' is reachable`
  on the first heartbeat, a warning when a peer goes silent, a 60 s status
  line (`peer alive, load, who leads`), and a `no heartbeat from any peer
  after 20s` warning when the mesh never comes up — check mesh_listen /
  mesh_peer / firewall when you see it.
- **Lichess wire format** matched to the official spec: the event stream
  is `GET /api/stream/event` (v2.0.1 — the previously used
  `/api/bot/account/stream` does not exist upstream and 404s), online-bot
  matchmaking opponents come from `GET /api/bot/online` (NDJSON).  Game
  stream moves are UCI with **king-to-rook castling** (e1h1) — accepted and
  normalised to the engine's e1g1, and our castling POSTs fall back to
  king-to-rook if lichess ever rejects e1g1.  NDJSON streams are long-lived
  `curl -N` subprocesses that append the HTTP status as their final line
  (via `-w`), so every reconnect logs *why* the stream died (401/403 =
  token problem, 429 = rate limited → 120 s backoff, 0 = network); the
  event stream also warns when it keeps dying within seconds, which is the
  signature of a second instance fighting over the same account.  State is
  re-derived from the authoritative full move list
  on every event, so stream reconnects are crash-proof.  On startup and
  every `checkin_period` the leader rescans `/api/account/playing` and
  rejoins games neither node knows about (crash recovery).
- **Online books** ride the same transport: `url_encode`d FENs, up to
  `max_retries` attempts, per-game out-of-book counters, and wdl-driven
  draw/resign verdicts identical to upstream's `get_online_egtb_move`.
- **Safety nets**: engine death mid-search restarts the engine and retries
  once; wedged search is `stop`ped and the game resigned if truly unusable;
  draw offers are accepted only per `draw_or_resign`/`salmon` policy;
  illegal-move POSTs never loop (state resyncs from the next gameState).
- Not implemented (parsed but ignored): local syzygy/gaviota TBs (use
  `online_egtb`), xboard/homemade engines, matchmaking `overrides`.

## Testing

`mock/mock_lichess.py` is a mock Lichess server (python-chess) implementing
the endpoints above **including chessdb.cn cdb.php, tablebase, explorer and
cloud-eval mocks**, and `mock/e2e_test.sh` runs the complete system: two
nodes, five games, an unsupported-variant decline, a polyglot `.bin`
move-1 hit, chessdb book plies, an online-EGTB endgame, chat command
script, injected blunders, PGN export and a node-killing failover.
From this directory:

```
pip install python-chess
bash mock/e2e_test.sh
```

Latest run: 102 bot moves with zero illegal moves, book sources verified
(polyglot + chessdb + tablebase), all six chat commands answered,
blunder/mistake annotations firing, 5 PGNs exported, alpha takes over
after beta dies.  The online-book URLs were additionally verified live
against chessdb.cn and tablebase.lichess.ovh.
