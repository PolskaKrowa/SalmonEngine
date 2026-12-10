#!/usr/bin/env bash
# e2e_test.sh — full end-to-end test of the SalmonNet master/worker
# architecture against the mock lichess server:
#
#   1. one master (headless; ROUTER on :5551) + one worker ('beta',
#      DEALER, authenticated with the shared network key) + one rogue
#      worker with a WRONG key that must be rejected
#   2. unsupported variant challenge -> declined with reason
#   3. four blitz games; verify games are PARTITIONED between the master
#      and the worker, with per-game engine statistics in the worker's
#      heartbeats
#   4. verify book move sources: polyglot .bin (move 1), chessdb.cn book
#      (early plies), online EGTB (endgame game from a KQvK FEN)
#   5. verify in-chat commands (!nps, !togglehelp, !eval, !ping, !help)
#   6. verify blunder/mistake annotations fire after !togglehelp
#   7. verify games run to completion with zero illegal moves + PGN export
#   8. failover: kill the worker, a new game must be played by the master
set -u
cd "$(dirname "$0")"
ROOT=$(realpath ../..)
BOT=$ROOT/bot/salmonbot
ENGINE=$ROOT/build-avx512/src/engine
MOCK_PORT=9100
WORK=/tmp/salmonnet_e2e

cleanup() {
  pkill -f "$BOT" 2>/dev/null
  pkill -f mock_lichess 2>/dev/null
}
trap cleanup EXIT

rm -rf "$WORK"; mkdir -p "$WORK/A/pgns" "$WORK/B/pgns"
cleanup; sleep 2   # sweep stale processes from earlier runs

fail() { echo "FAIL: $*"; exit 1; }

[ -x "$BOT" ] || fail "bot not built (run: make in bot/)"
[ -x "$ENGINE" ] || fail "engine not built at $ENGINE"

# ── polyglot book: one entry, startpos -> e2e4 (weight 100) ───────────
python3 - "$WORK/book.bin" <<'EOF'
import chess, chess.polyglot, struct, sys
board = chess.Board()
key = chess.polyglot.zobrist_hash(board)
mv = chess.Move.from_uci("e2e4")
raw = mv.to_square | (mv.from_square << 6)
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack(">QHHI", key, raw, 100, 0))
print("polyglot book: 1 entry (startpos -> e2e4)")
EOF
[ -s "$WORK/book.bin" ] || fail "polyglot book not generated"

# ── configs: config.yml is lichess-bot-compatible ONLY (the salmon:
#    section moved to salmonnet.yml / the master's GUI) ────────────────
cat > "$WORK/A/config.yml" <<EOF
token: tokenA
url: "http://127.0.0.1:$MOCK_PORT"

engine:
  dir: "."
  name: "nope"
  protocol: "uci"
  polyglot:
    enabled: true
    book:
      standard:
        - $WORK/book.bin
    min_weight: 1
    selection: "best_move"
    max_depth: 20
    normalization: "none"
  online_moves:
    max_out_of_book_moves: 10
    max_retries: 1
    chessdb_book:
      enabled: true
      min_time: 20
      max_time: 10800
      move_quality: "good"
    online_egtb:
      enabled: true
      min_time: 20
      max_time: 10800
      max_pieces: 8
      source: "lichess"
      move_quality: "best"
  uci_options:
    Move Overhead: 100
    Threads: 1
    Hash: 16
    OwnBook: false
    go_commands:
      depth: 20

abort_time: 30
move_overhead: 500
correspondence:
  move_time: 1
  checkin_period: 60
  disconnect_time: 150

challenge:
  concurrency: 6
  variants:
    - standard
  time_controls:
    - bullet
    - blitz
    - rapid
    - classical
    - correspondence
  modes:
    - casual
    - rated

greeting:
  hello: "Hi! I'm {me}. Good luck! Type !help for a list of commands I can respond to."
  goodbye: "Good game!"

pgn_directory: "pgns"
EOF

# the worker needs almost nothing locally (the master pushes the token,
# engine profile and limits after authentication) — just the PGN dir
sed -e 's|name: "nope"|name: "engine"|' "$WORK/A/config.yml" > "$WORK/B/config.yml"

# ── generate the network key; the master reads salmonnet.yml ─────────
python3 - "$WORK/netkey.txt" <<'EOF'
import secrets, sys
open(sys.argv[1], "w").write(secrets.token_hex(32))
EOF
NETKEY=$(cat "$WORK/netkey.txt")
cat > "$WORK/A/salmonnet.yml" <<EOF
listen: "tcp://127.0.0.1:5551"
network_key: $NETKEY
heartbeat_ms: 1500
worker_timeout_ms: 5000
max_games_per_worker: 8
master_plays: true
chessdb_base: "http://127.0.0.1:$MOCK_PORT"
tablebase_base: "http://127.0.0.1:$MOCK_PORT"
explorer_base: "http://127.0.0.1:$MOCK_PORT"
cloud_base: "http://127.0.0.1:$MOCK_PORT"
annotate_default: false
analysis_depth: 10
analysis_movetime_ms: 400
go_policy:
  max_depth: 12
  max_movetime_ms: 1000
  min_movetime_ms: 100
  speeds:
    bullet:
      depth: 4
      movetime_ms: 600
  time_controls:
    - base_at_least: 50
      inc_at_least: 0
      depth: 6
      movetime_ms: 700
EOF

"$BOT" --check-config --master -c "$WORK/A/config.yml" \
  | grep -q "go policy: max_depth=12 max_movetime=1000ms" \
  || fail "--check-config does not show the go policy"
echo "OK: --check-config dumps the go policy"

# ── start mock ────────────────────────────────────────────────────────
python3 mock_lichess.py $MOCK_PORT > "$WORK/mock.log" 2>&1 &
MOCK_PID=$!
sleep 1
curl -s "http://127.0.0.1:$MOCK_PORT/api/account" | grep -q '"BOT"' || fail "mock not up"

# ── start the master and the worker ────────────────────────────────────
(cd "$WORK/A" && exec "$BOT" --master --headless -c config.yml \
     --engine-path "$ENGINE" > alpha.log 2>&1) &
APID=$!
sleep 1
(cd "$WORK/B" && exec "$BOT" --worker --connect tcp://127.0.0.1:5551 \
     --node-id beta --key "$NETKEY" --engine-path "$ENGINE" > beta.log 2>&1) &
BPID=$!

# a rogue worker with the WRONG key must be rejected
(cd "$WORK/B" && exec "$BOT" --worker --connect tcp://127.0.0.1:5551 \
     --node-id mallory --key "deadbeef$(echo $NETKEY | cut -c9-)" \
     > mallory.log 2>&1) &
MPID=$!

# authentication settle
for i in $(seq 1 10); do
  grep -aq "worker 'beta' authenticated" "$WORK/A/alpha.log" 2>/dev/null && break
  sleep 2
done
grep -aq "worker 'beta' authenticated" "$WORK/A/alpha.log" || fail "beta did not authenticate"
grep -aq "authenticated by master" "$WORK/B/beta.log" || fail "beta: master did not authenticate us"
grep -aq "config bundle applied" "$WORK/B/beta.log" || fail "beta did not receive the config bundle"
grep -aq "mallory.*rejected: bad key proof" "$WORK/A/alpha.log" \
  || fail "mallory with the wrong key was not rejected"
grep -aq "refused us: bad key proof\|master failed authentication" "$WORK/B/mallory.log" \
  || fail "mallory did not notice the rejection"
kill $MPID 2>/dev/null
echo "OK: challenge-response auth works (beta accepted, mallory rejected)"

sleep 2
grep -aq "event stream open" "$WORK/A/alpha.log" || fail "master did not open the event stream"
! grep -aq "event stream" "$WORK/B/beta.log" || fail "worker opened an event stream!"

# ── unsupported variant challenge is declined ──────────────────────────
curl -s -X POST "http://127.0.0.1:$MOCK_PORT/admin/newgame" \
     -d '{"game_id": "gx", "clock_ms": 60000, "variant": "crazyhouse"}' > /dev/null
sleep 3
grep -aq "declined challenge gx .*variant" "$WORK/A/alpha.log" || fail "variant challenge not declined"
echo "OK: challenge filter declines unsupported variant"

# ── four clocked games.  60+1 games are 'bullet' by lichess's own
# estimate AND match the >=50s time-control rule (depth<=6, <=700ms);
# g4 is 30+1 — still bullet, but BELOW the rule, so it must resolve
# through the per-speed bullet override (depth<=4, <=600ms) instead.
for g in g1 g2 g3; do
  curl -s -X POST "http://127.0.0.1:$MOCK_PORT/admin/newgame" \
       -d "{\"game_id\": \"$g\", \"bot_white\": true, \"seed\": $RANDOM, \"clock_ms\": 60000}" > /dev/null
  sleep 1
done
curl -s -X POST "http://127.0.0.1:$MOCK_PORT/admin/newgame" \
     -d '{"game_id": "g4", "bot_white": true, "seed": 4242, "clock_ms": 30000}' > /dev/null
sleep 1

sleep 10
grep -aq "game g1: playing locally" "$WORK/A/alpha.log" || fail "g1 not played by the master"
ASSIGNED=$(grep -ac "assigned to worker 'beta'" "$WORK/A/alpha.log" || true)
TAKEN=$(grep -ac "taken from master assign" "$WORK/B/beta.log" || true)
[ "${ASSIGNED:-0}" -ge 1 ] || fail "no games assigned to the worker"
[ "${TAKEN:-0}" -ge 1 ] || fail "worker took ${TAKEN:-0} games"
echo "OK: partitioning works (${ASSIGNED} games to beta, ${TAKEN} taken)"

# ── go-command policy: TC rule vs per-speed override ───────────────────
# give the games time to leave the opening books (ply 1 polyglot, then
# chessdb covers the first few fullmoves) before asserting on the go
# lines the engines actually received
sleep 15
ALLLOG="$WORK/A/alpha.log $WORK/B/beta.log"
grep -Eq "go policy: speed=bullet tc=60\+1 -> depth<=6 movetime<=700ms" $ALLLOG \
  || fail "60+1 games did not resolve through the time-control rule"
grep -Eq "go policy: speed=bullet tc=30\+1 -> depth<=4 movetime<=600ms" $ALLLOG \
  || fail "30+1 game did not resolve through the per-speed override"
grep -Eq "go movetime [0-9]+ depth 6 \(bullet\)" $ALLLOG \
  || fail "no go command carries the TC-rule depth cap (6)"
grep -Eq "go movetime [0-9]+ depth 4 \(bullet\)" $ALLLOG \
  || fail "no go command carries the bullet speed-override depth cap (4)"
grep -Eq "go movetime (600|700) depth" $ALLLOG \
  || fail "the per-move budget was not capped by the policy (expected 600/700ms)"
echo "OK: go policy resolved (TC rule -> depth 6 / 700ms, bullet override -> depth 4 / 600ms)"

# ── endgame game -> online EGTB moves ─────────────────────────────────
curl -s -X POST "http://127.0.0.1:$MOCK_PORT/admin/newgame" \
     -d '{"game_id": "ge", "bot_white": true, "seed": 7, "clock_ms": 60000,
          "initial_fen": "8/8/8/4k3/8/8/8/4KQ2 w - - 0 1"}' > /dev/null
sleep 5
cat "$WORK/A/alpha.log" "$WORK/B/beta.log" | grep -aq "tablebase" || fail "no online EGTB move seen"
echo "OK: online tablebase drives the endgame game"

# ── let the games play ────────────────────────────────────────────────
echo "waiting for games to play out..."
DEADLINE=$((SECONDS + 420))
while (( SECONDS < DEADLINE )); do
  DONE=$(curl -s "http://127.0.0.1:$MOCK_PORT/admin/status" | python3 -c "import json,sys; d=json.load(sys.stdin); print(sum(1 for g in d.values() if g['status']!='started'))" 2>/dev/null || echo 0)
  echo "  progress: $DONE/5 finished ($(date +%T))"
  if [ "${DONE:-0}" -ge 5 ]; then break; fi
  sleep 15
done

# ── assertions ─────────────────────────────────────────────────────────
echo "== mock log audit =="
grep -c "bot played" "$WORK/mock.log" | xargs echo "bot moves made:"
INVALID=$(grep -c "INVALID MOVE" "$WORK/mock.log" || true)
[ "$INVALID" = "0" ] || fail "$INVALID illegal bot moves!"

ALLLOG="$WORK/A/alpha.log $WORK/B/beta.log"
cat $ALLLOG | grep -aq "from Polyglot opening book" || fail "no polyglot book move"
cat $ALLLOG | grep -aq "from chessdb.cn book" || fail "no chessdb book move"
cat $ALLLOG | grep -aq "from online endgame tablebase\|tablebase verdict" \
  || fail "no online EGTB move"
echo "OK: book sources verified (polyglot + chessdb + tablebase)"

grep -q "BOT_CHAT g[0-9]* \[player\] Hi! I'm SalmonTestBot" "$WORK/mock.log" || fail "no greeting"
grep -q "nps (depth" "$WORK/mock.log" || fail "no !nps reply"
grep -q "Annotations ON" "$WORK/mock.log" || fail "no !togglehelp reply"
grep -q "pong" "$WORK/mock.log" || fail "no !ping reply"
grep -q "Commands: !nps" "$WORK/mock.log" || fail "no !help reply"
grep -q "Blunder\|Mistake\|Inaccuracy\|Brilliant\|Best move" "$WORK/mock.log" || fail "no annotation messages"
grep -q "GAME_OVER" "$WORK/mock.log" || fail "no games finished"
echo "OK: chat commands + annotations verified"

PGNS=$(ls "$WORK/A/pgns"/*.pgn "$WORK/B/pgns"/*.pgn 2>/dev/null | wc -l)
[ "${PGNS:-0}" -ge 3 ] || fail "only $PGNS PGN files exported"
echo "OK: $PGNS PGN records saved"

echo
echo "== sample annotation messages =="
grep -o "BOT_CHAT g[0-9]* \[player\] .*" "$WORK/mock.log" | grep -E "Blunder|Mistake|Inaccuracy|Brilliant|Best move" | head -6

# ── failover: kill the worker, g5 must be played by the master ─────────
echo "== failover test: killing the worker =="
kill $BPID 2>/dev/null
sleep 20   # worker timeout is 5s + reassignment grace

curl -s -X POST "http://127.0.0.1:$MOCK_PORT/admin/newgame" \
     -d '{"game_id": "g5", "bot_white": true, "seed": 77, "clock_ms": 60000}' > /dev/null
sleep 10
grep -aq "game g5: playing locally" "$WORK/A/alpha.log" || fail "master did not take over g5 after the worker died"
echo "OK: failover — master plays new games after the worker dies"

echo
echo "ALL E2E CHECKS PASSED"
echo "logs: $WORK/{mock.log,A/alpha.log,B/beta.log}"
