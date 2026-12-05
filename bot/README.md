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
  peer_id: beta                   # the OTHER machine's node_id (fencing)
  mesh_listen: "tcp://0.0.0.0:5555"
  mesh_peer:   "tcp://beta.lan:5555"
```

Set `peer_id` on **both** machines (A: `node_id: alpha`/`peer_id: beta`,
B: `node_id: beta`/`peer_id: alpha`).  It enables split-brain fencing: the
higher `node_id` never self-elects leader while `mesh_peer` is configured,
so even with the mesh completely down the two machines cannot fight over the
account's event stream (see *Mesh troubleshooting* below).

Token scopes: `bot:play`, `challenge:accept`, `challenge:decline`.  The
account must be upgraded to a bot account once — run
`./salmonbot --upgrade` (irreversible) or
`curl -X POST https://lichess.org/api/bot/account/upgrade -H "Authorization: Bearer $TOKEN"`.

Run: `./salmonbot` (from the directory holding `config.yml`;
`./salmonbot --config FILE` to relocate it, `./salmonbot --check-config`
to dump the parsed settings and exit, `./salmonbot --mesh-probe` to test TCP
reachability of `mesh_peer` from this machine and exit).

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
mirrors or a local mock; production hosts are **compiled-in defaults**, so
these keys are optional — unset or empty values are repaired at startup
and reported with a WARN), `chat_commands_enabled`,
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

## Mesh troubleshooting

Both nodes print `leadership: I am the leader now` and the event stream
loops `open → dropped → reconnect`?  That is the split-brain signature: the
two machines cannot see each other's heartbeats, so both self-elect and then
fight over the same account's event stream (Lichess allows one stream per
account and kills the older one on each reconnect).

1. **Prove which direction is broken** — on each machine run

   ```
   ./salmonbot --mesh-probe
   ```

   It TCP-connects to this machine's `salmon.mesh_peer` and says exactly:
   - `TCP connect OK` — network fine; look at configs/node ids next.
   - `REFUSED` — the peer machine is up but nothing listens: salmonbot is
     not running there, or its `mesh_listen` port differs.
   - `TIMED OUT` — packets dropped: firewall / security group / NAT, or the
     peer is down.  Note the peer's ROUTER must be reachable from here AND
     our ROUTER from there — test on BOTH machines.
   - DNS failure — the hostname in `mesh_peer` does not resolve.

   The running bot performs the same probe automatically at startup and
   every 15 s while the peer is unseen, so the log (`mesh: no heartbeats
   from peer — ...`) names the failure mode without any manual run.

2. **Config cross-check** — A's `mesh_peer` must be B's `mesh_listen`
   address and vice versa (`0.0.0.0` may appear in `mesh_listen`, never in
   `mesh_peer`); `node_id` must be unique per machine (`alpha`/`beta`).
   A heartbeat arriving with *our own* `node_id` is flagged as a config
   error (duplicate ids or `mesh_peer` pointing back at ourselves).

3. **Fence the account while you fix the network** — set `peer_id` on both
   machines (A: `peer_id: beta`, B: `peer_id: alpha`).  The higher node then
   never self-elects while `mesh_peer` is set, so a broken mesh degrades to
   "the lower node serves the whole account" with no event-stream war.
   Cost: while the mesh is down the higher node idles even if the lower
   node is dead — acceptable while repairing, and the log says so
   (`mesh: fenced ... staying follower`).

## Engineering notes

- **ZeroMQ protocol** (JSON over ROUTER/DEALER): `hb` heartbeats (first one
  sent immediately at boot, then one every `hb_interval_ms` = 5 s with
  load + capacity), `assign`/`ack`/`nack` for game partitioning, `bye` for
  clean shutdown.  Leader election = lowest live `node_id`; 15 s peer
  timeout triggers failover; the loser steps down on the next heartbeat.
  With `salmon.peer_id` set, the higher node is *fenced*: it never
  self-elects while the mesh is configured, so a dead mesh degrades to
  "lowest node serves the whole account" instead of two nodes fighting
  over the account's event stream.
- **Mesh observability** (v2.0.2): a raw-TCP probe of `mesh_peer`
  (no ZeroMQ involved) runs at startup, then every 15 s while the peer is
  unseen, and the log states the exact failure mode — `REFUSED` (peer up,
  wrong port / salmonbot not running there), `TIMED OUT` (firewall/NAT/
  peer down), DNS failure, or `TCP OK but no heartbeat` (peer's outbound
  to us blocked or wrong node_id — a heartbeat carrying our own node_id is
  flagged loudly as a duplicate-config bug).  The 60 s status line reports
  heartbeat/message counters.  `--mesh-probe` runs the same test from the
  command line for deployment checks.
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

## Troubleshooting

- **`curl: (3) URL rejected: No host part in the URL` +
  `online book: HTTP 0 from /cdb.php...`** — a v2.0.2 defect: with a
  `salmon:` section in config.yml, every string key it *omits* had its
  compiled-in default erased (undefined `snprintf(dst, "%s", dst)`
self-assignment in the config loader), so `chessdb_base` could end up
  empty and the book URL became the host-less `/cdb.php`.  Fixed in
  v2.0.3 (defaults are kept when keys are absent, explicitly-empty bases
  are repaired to the production hosts with a WARN, malformed URLs are
  refused before curl spawns, and curl no longer leaks `curl: (N)` lines
  onto the console).  Run `./salmonbot --check-config -c config.yml` —
  the `salmon endpoints:` lines must show real hosts; the startup log
  prints `online books: chessdb=... tablebase=...` too.
- **Event stream open/dropped loop** — the account has ONE event stream
  per token; a second instance (or both mesh nodes thinking they are
  leader) will fight over it.  Keep `salmon.peer_id` set on both
  machines (the lower `node_id` fences leadership) and run
  `./salmonbot --mesh-probe` on both to verify the mesh ports.
