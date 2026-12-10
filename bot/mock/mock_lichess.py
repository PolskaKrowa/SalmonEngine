#!/usr/bin/env python3
"""
mock_lichess.py — a mock Lichess Bot-API server for end-to-end testing of
salmonbot WITHOUT touching lichess.org (the sandbox has no outbound access
to lichess, and tests shouldn't need real tokens).

Implements exactly the endpoints salmonbot uses:
  GET  /api/account                  (title BOT + perfs)
  GET  /api/account/playing         (correspondence checkin / rejoin)
  GET  /api/stream/event             (challenge / gameStart / gameFinish —
                                      the REAL lichess endpoint; the legacy
                                      /api/bot/account/stream alias also works)
  GET  /api/bot/game/stream/{gid}   (gameFull / gameState / chatLine)
  POST /api/bot/game/{gid}/move/{m} (validated with python-chess)
  POST /api/bot/game/{gid}/chat
  POST /api/bot/game/{gid}/resign
  POST /api/bot/game/{gid}/takeback/{accept,decline}
  POST /api/challenge/{id}/accept  and  /decline
  POST /api/bot/account/upgrade
  GET  /api/bot/online?nb=512       (matchmaking opponents, NDJSON —
                                      the REAL endpoint; /api/bot/users alias
                                      returns a JSON array)

Online-book endpoints (all on the same port; salmon.*_base points here):
  GET  /cdb.php?action=query|querybest|querypv|queryall&board=FEN
  GET  /standard?fen=FEN           (tablebase.lichess.ovh mock)
  GET  /lichess|/masters?fen=FEN    (explorer.lichess.ovh mock)
  GET  /api/cloud-eval?fen=FEN      (cloud analysis mock)
  GET  /game/export/{gid}           (PGN export)

Admin controls (for the test driver):
  POST /admin/newgame   {game_id, bot_white, opp_name, seed,
                         clock_ms, inc_ms, blunder_plies}
  GET  /admin/status
  POST /admin/shutdown

Every token is accepted; every token maps to the SAME account
("SalmonTestBot") — matching the two-tokens-one-account deployment.

The mock opponent plays random legal moves (seeded) with deliberate
blunders injected at chosen plies, and chats scripted commands
(!nps, !togglehelp, !help, !eval, !ping, !about) at chosen move counts.

Wire format matched to the Lichess spec: gameState.moves are UCI with
king-to-rook castling (e1h1) — the form lichess actually streams.
"""
import json
import random
import sys
import threading
import time
import chess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote
import queue

LOCK = threading.RLock()
GAMES = {}            # gid -> MockGame
EVENTS = []           # event-stream connections: queues of ndjson lines
EVENTS_SEQ = 0

PIECE_VAL = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
             chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

BOT_NAME = "SalmonTestBot"
BOT_ID = "salmonacct"


def log(msg):
    print(f"[mock {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def uci_lichess(board, move):
    """UCI in lichess's stream convention: castling as king-to-rook."""
    if board.is_castling(move):
        rook_from = chess.square_file(move.from_square) < chess.square_file(move.to_square)
        first = chess.square_rank(move.from_square)
        rook_sq = chess.square(7 if rook_from else 0, first)
        return chess.SQUARE_NAMES[move.from_square] + chess.SQUARE_NAMES[rook_sq]
    return move.uci()


class MockGame:
    def __init__(self, gid, opp_name, bot_white, clock_ms, inc_ms, seed,
                 blunder_plies, initial_fen=None, variant="standard",
                 rated=False, speed=None):
        self.id = gid
        self.initial_fen = initial_fen
        self.board = chess.Board(initial_fen) if initial_fen else chess.Board()
        self.variant = variant
        self.rated = rated
        self.speed_override = speed
        self.opp_name = opp_name or "OpponentGuy"
        self.bot_white = bot_white
        self.clock_ms = clock_ms or 0
        self.inc_ms = inc_ms or 1000
        self.rng = random.Random(seed or 42)
        self.blunder_plies = set(blunder_plies or [])
        self.moves = []              # lichess-convention uci strings
        self.status = "started"
        self.winner = None
        self.streams = []            # queue.Queue per open game stream
        self.accepted = False
        self.opp_moves_made = 0
        self.bot_moves_made = 0
        self.invalid_moves = 0

        # chat script: after the opponent's Nth move. !nps/!eval late so
        # the engine (not the books) produced the stats being asked about,
        # and twice (also at 9/10) because a chat pushed while the bot is
        # inside its stream-reconnect window is dropped — lichess does not
        # replay old chat either, so a retry is the honest expectation.
        self.chat_script = {
            1: "!togglehelp",
            2: "!ping",
            3: "!about",
            4: "!help",
            7: "!nps",
            8: "!eval",
            9: "!nps",
            10: "!eval",
        }

    # ── lichess fields ────────────────────────────────────────
    def speed_of(self):
        """The 'speed'/'perf' lichess reports for this game's clock:
        categorised the way lichess does (base + 40 moves * inc), so the
        bot's per-speed go policy and stats are exercised for real
        (gameFull always said 'correspondence' before, which the bot
        believed)."""
        if self.speed_override:
            return self.speed_override
        if not self.clock_ms:
            return "correspondence"
        est = self.clock_ms / 1000 + (self.inc_ms / 1000) * 40
        if est < 180:
            return "bullet"
        if est < 480:
            return "blitz"
        if est < 1500:
            return "rapid"
        return "classical"

    # ── streams ────────────────────────────────────────────────────
    def broadcast(self, obj):
        line = json.dumps(obj, separators=(",", ":")) + "\n"
        for q in self.streams:
            q.put(line.encode())

    def game_state_obj(self, final=False):
        d = {
            "type": "gameState",
            "moves": " ".join(self.moves),
            "winc": self.inc_ms, "binc": self.inc_ms,
            "status": self.status,
        }
        if self.clock_ms:
            d["wtime"] = self.clock_ms
            d["btime"] = self.clock_ms
        else:
            d["wtime"] = 86400 * 1000
            d["btime"] = 86400 * 1000
        if self.winner:
            d["winner"] = self.winner
        return d

    def game_full_obj(self):
        wname, bname = (BOT_NAME, self.opp_name) if self.bot_white else \
                       (self.opp_name, BOT_NAME)
        wid, bid = (BOT_ID, "opp1") if self.bot_white else ("opp1", BOT_ID)
        d = {
            "type": "gameFull",
            "id": self.id,
            "variant": {"key": "standard", "name": "Standard", "short": "Std"},
            "speed": self.speed_of(),
            "perf": {"name": self.speed_of().title()},
            "rated": False,
            "createdAt": int(time.time() * 1000),
            "white": {"id": wid, "name": wname, "title": None, "rating": 1500},
            "black": {"id": bid, "name": bname, "title": None, "rating": 1500},
            "initialFen": self.initial_fen or "startpos",
            "state": self.game_state_obj(),
        }
        if self.clock_ms:
            d["clock"] = {"initial": self.clock_ms, "increment": self.inc_ms}
        else:
            d["daysPerTurn"] = 2
        return d

    def challenge_obj(self):
        tc = ({"type": "correspondence", "daysPerTurn": 2} if not self.clock_ms
              else {"type": "clock",
                    "limit": self.clock_ms // 1000,
                    "increment": max(1, self.inc_ms // 1000)})
        speed = self.speed_of()
        return {
            "type": "challenge",
            "challenge": {
                "id": self.id,
                "url": f"https://lichess.org/{self.id}",
                "status": "created",
                "challenger": {"id": "opp1", "name": self.opp_name,
                                "title": None, "rating": 1500, "online": True},
                "variant": {"key": self.variant, "name": self.variant.title()},
                "rated": self.rated,
                "speed": speed,
                "perf": {"name": speed.title()},
                "timeControl": tc,
                "color": "white" if self.bot_white else "black",
            },
        }

    # ── game mechanics ─────────────────────────────────────────────
    def opponent_color(self):
        return not self.bot_white

    def bot_color(self):
        return chess.WHITE if self.bot_white else chess.BLACK

    def bot_turn(self):
        return (self.board.turn == chess.WHITE) == self.bot_white

    def _check_over(self):
        b = self.board
        if b.is_checkmate():
            self.winner = "white" if b.turn == chess.BLACK else "black"
            self.status = "mate"
        elif b.is_stalemate():
            self.status = "stalemate"
        elif b.is_insufficient_material() or b.can_claim_fifty_moves():
            self.status = "draw"
        elif len(self.moves) >= 48:
            self.status = "draw"
        return self.status != "started"

    def apply_move(self, uci):
        """Apply a move (either side) and broadcast. Returns ok."""
        try:
            mv = self.board.parse_uci(uci)
        except ValueError:
            # king-to-rook castling form
            try:
                f, t = uci[0:2], uci[2:4]
                mapped = None
                if f[0] == "e" and t[0] in ("h", "a") and self.board.is_castling(chess.Move.from_uci(f + ("g" if t[0] == "h" else "c") + f[1])):
                    mapped = f + ("g" if t[0] == "h" else "c") + f[1]
                if mapped is None:
                    raise
                mv = self.board.parse_uci(mapped)
            except Exception:
                return False
        self.board.push(mv)
        self.moves.append(uci_lichess(self.board, mv) if False else uci)
        return True

    def opp_pick_move(self):
        """Random legal move, with material-losing blunders injected."""
        b = self.board
        legal = list(b.legal_moves)
        if not legal:
            return None
        def material(board):
            s = 0
            for sq, pc in board.piece_map().items():
                v = PIECE_VAL[pc.piece_type]
                s += v if pc.color == self.bot_color() else -v
            return s

        if len(self.moves) in self.blunder_plies:
            # pick the move that most increases the BOT's best capture
            def bot_capture_gain(move):
                b.push(move)
                gain = 0
                for m in b.legal_moves:
                    if b.is_capture(m):
                        pc = b.piece_at(m.to_square)
                        v = PIECE_VAL[pc.piece_type] if pc else 100
                        gain = max(gain, v)
                b.pop()
                return gain
            worst = max(legal, key=bot_capture_gain)
            return worst

        # greedy material (ties broken randomly): survives far longer
        # than random play while still losing positionally
        scored = []
        for mv in legal:
            b.push(mv)
            scored.append((material(b), self.rng.random(), mv))
            b.pop()
        scored.sort(reverse=True)
        return scored[0][2]

    def opponent_move(self):
        with LOCK:
            if self.status != "started" or self.bot_turn():
                return
            mv = self.opp_pick_move()
            if mv is None:
                return
            ok = self.apply_move(mv.uci())
            self.opp_moves_made += 1
            self.broadcast(self.game_state_obj())
            log(f"game {self.id}: opp played {mv.uci()} (ply {len(self.moves)})")
            if self._check_over():
                self.finish()
                return
            # scripted chat
            n = self.opp_moves_made
            if n in self.chat_script:
                text = self.chat_script[n]
                threading.Timer(0.4, lambda t=text: self.push_chat(t)).start()

    def bot_move(self, uci):
        with LOCK:
            if self.status != "started":
                return 409, "game over"
            if not self.bot_turn():
                return 400, "not your turn"
            try:
                self.board.parse_uci(uci)
            except ValueError:
                self.invalid_moves += 1
                log(f"INVALID MOVE game {self.id}: {uci} !!")
                return 400, "illegal"
            self.apply_move(uci)
            self.bot_moves_made += 1
            self.broadcast(self.game_state_obj())
            log(f"game {self.id}: bot played {uci} (ply {len(self.moves)})")
            if self._check_over():
                self.finish()
                return 200, "ok"
            # schedule opponent reply
            threading.Timer(1.0, self.opponent_move).start()
            return 200, "ok"

    def push_chat(self, text, username=None):
        line = json.dumps({"type": "chatLine", "room": "player",
                            "username": username or self.opp_name,
                            "text": text}) + "\n"
        for q in self.streams:
            q.put(line.encode())
        log(f"chat->bot game {self.id}: {text!r}")

    def bot_chat(self, room, text):
        log(f"BOT_CHAT {self.id} [{room}] {text}")
        return 200

    def finish(self):
        if self.status == "started":
            self.status = "draw"
        self.broadcast(self.game_state_obj(final=True))
        for q in self.streams:
            q.put(None)          # EOF
        event_push({"type": "gameFinish", "game": {"id": self.id}})
        log(f"GAME_OVER {self.id} status={self.status} winner={self.winner} "
            f"plies={len(self.moves)} invalid={self.invalid_moves}")

    def pgn_text(self):
        """Simple PGN replay for /game/export/{id}."""
        board = chess.Board(self.initial_fen) if self.initial_fen else chess.Board()
        sans = []
        for uci in self.moves:
            try:
                sans.append(board.san(board.parse_uci(uci)))
            except ValueError:
                sans.append("?")
        if self.winner == "white":
            res = "1-0"
        elif self.winner == "black":
            res = "0-1"
        else:
            res = "*"
        white, black = ((BOT_NAME, self.opp_name) if self.bot_white
                        else (self.opp_name, BOT_NAME))
        return (f'[Event "Mock game"]\n[Site "mock"]\n'
                f'[White "{white}"]\n[Black "{black}"]\n[Result "{res}"]\n\n'
                f'{" ".join(sans)} {res}\n')


def event_push(obj):
    line = json.dumps(obj, separators=(",", ":")) + "\n"
    with LOCK:
        for q in EVENTS:
            q.put(line.encode())


# ── HTTP plumbing ────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"   # streams: read-until-close

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _ok(self):
        self._json(200, {"ok": True})

    def auth_token(self):
        h = self.headers.get("Authorization", "")
        return h.replace("Bearer ", "") or None

    def _read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    # ── GET ──────────────────────────────────────────────────────────
    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        qs = parse_qs(url.query)
        if path in ("/api/account", "/api/account/me"):
            self._json(200, {
                "id": BOT_ID, "username": BOT_NAME, "online": True,
                "title": "BOT",
                "perfs": {
                    "blitz": {"rating": 1550, "games": 10},
                    "bullet": {"rating": 1550, "games": 10},
                    "rapid": {"rating": 1550, "games": 10},
                    "classical": {"rating": 1550, "games": 10},
                    "correspondence": {"rating": 1550, "games": 10},
                },
            })
        elif path == "/api/account/playing":
            with LOCK:
                games = [{"gameId": g.id, "isMyTurn": g.bot_turn(),
                          "opponent": {"username": g.opp_name},
                          "speed": ("correspondence" if not g.clock_ms else "blitz")}
                         for g in GAMES.values() if g.status == "started"]
            self._json(200, {"nowPlaying": games})
        elif path in ("/api/bot/users", "/api/bot/online"):
            # real lichess: GET /api/bot/online returns NDJSON, one user per line
            users = [
                {"id": "other1", "username": "OtherBot", "title": "BOT",
                 "perfs": {"blitz": {"rating": 1500}}},
                {"id": "other2", "username": "SecondBot", "title": "BOT",
                 "perfs": {"blitz": {"rating": 1600}}},
            ]
            if path == "/api/bot/users":
                self._json(200, users)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for u in users:
                    self.wfile.write((json.dumps(u) + "\n").encode())
        elif path in ("/api/bot/account/stream", "/api/stream/event"):
            # /api/stream/event is the real endpoint lichess serves
            q = queue.Queue()
            with LOCK:
                EVENTS.append(q)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            log("event stream opened")
            try:
                while True:
                    item = q.get()
                    if item is None:
                        break
                    self.wfile.write(item)
                    self.wfile.flush()
            except Exception:
                pass
            finally:
                with LOCK:
                    if q in EVENTS:
                        EVENTS.remove(q)
        elif path.startswith("/api/bot/game/stream/"):
            gid = path.rsplit("/", 1)[1]
            with LOCK:
                g = GAMES.get(gid)
            if not g:
                self._json(404, {"error": "no such game"})
                return
            q = queue.Queue()
            with LOCK:
                g.streams.append(q)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            # gameFull first
            self.wfile.write((json.dumps(g.game_full_obj()) + "\n").encode())
            self.wfile.flush()
            if g.status != "started":
                self.wfile.write((json.dumps(g.game_state_obj()) + "\n").encode())
                self.wfile.flush()
                q.put(None)
            try:
                while True:
                    item = q.get(timeout=600)
                    if item is None:
                        break
                    self.wfile.write(item)
                    self.wfile.flush()
            except queue.Empty:
                pass
            except Exception:
                pass
            finally:
                with LOCK:
                    if q in g.streams:
                        g.streams.remove(q)
            log(f"game stream {gid} closed")
        elif path == "/admin/status":
            with LOCK:
                snap = {gid: {"plies": len(g.moves), "status": g.status,
                              "invalid": g.invalid_moves}
                        for gid, g in GAMES.items()}
            self._json(200, snap)
        elif path == "/cdb.php":
            self._mock_chessdb(qs)
        elif path == "/standard":
            self._mock_tablebase(qs)
        elif path in ("/lichess", "/masters", "/player"):
            self._mock_explorer(qs)
        elif path == "/api/cloud-eval":
            self._mock_cloud_eval(qs)
        elif path.startswith("/game/export/"):
            gid = path.rsplit("/", 1)[1]
            with LOCK:
                g = GAMES.get(gid)
            if not g:
                self._json(404, {"error": "no such game"})
                return
            pgn = g.pgn_text()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-chess-pgn")
            self.send_header("Content-Length", str(len(pgn)))
            self.end_headers()
            self.wfile.write(pgn.encode())
        else:
            self._json(404, {"error": "not found"})

    def _book_covered(self, board):
        """Mock book coverage: opening-like positions only (enough pieces,
        early game) — endgames and late middlegames fall back to the engine."""
        return len(board.piece_map()) >= 12 and board.fullmove_number <= 5

    def _fen_board(self, qs):
        fen = unquote(qs.get("board", qs.get("fen", [""]))[0])
        try:
            return fen, chess.Board(fen)
        except ValueError:
            return fen, None

    def _mock_chessdb(self, qs):
        action = qs.get("action", ["query"])[0]
        fen, b = self._fen_board(qs)
        if b is None or not self._book_covered(b):
            self._json(200, {"status": "no book"})
            return
        legal = list(b.legal_moves)
        if not legal:
            self._json(200, {"status": "no book"})
            return
        mv = random.Random().choice(legal)
        if action in ("query", "querybest"):
            self._json(200, {"status": "ok", "move": mv.uci()})
        elif action == "querypv":
            self._json(200, {"status": "ok", "score": 5, "depth": 30,
                             "pv": [mv.uci()], "pvSAN": [b.san(mv)]})
        else:  # queryall
            self._json(200, {"status": "ok", "moves": [
                {"uci": m.uci(), "san": b.san(m), "score": 5, "rank": 1,
                 "note": "! (30-00)"} for m in legal[:6]]})

    def _mock_tablebase(self, qs):
        fen, b = self._fen_board(qs)
        if b is None or len(b.piece_map()) > 8 or b.castling_rights:
            self._json(404, {"error": "not covered"})
            return
        legal = list(b.legal_moves)
        if not legal:
            self._json(200, {"category": "draw", "moves": []})
            return
        PIECE_V = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                   chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
        mat = {chess.WHITE: 0, chess.BLACK: 0}
        for _, pc in b.piece_map().items():
            mat[pc.color] += PIECE_V[pc.piece_type]
        diff = mat[b.turn] - mat[not b.turn]
        if diff > 0:
            cat = "loss"          # opponent's POV after our winning move
        elif diff < 0:
            cat = "win"
        else:
            cat = "draw"
        moves = []
        for m in legal:
            b.push(m)
            mate = b.is_checkmate()
            b.pop()
            moves.append({"uci": m.uci(), "san": b.san(m), "category": cat,
                         "dtz": 10, "precise_dtz": None, "dtm": 20,
                         "zeroing": b.is_capture(m) or b.is_zeroing(m),
                         "checkmate": mate, "stalemate": False,
                         "variant_win": False, "variant_loss": False,
                         "insufficient_material": False})
        moves.sort(key=lambda x: not x["checkmate"])
        topcat = "draw"
        if cat == "loss": topcat = "win"
        elif cat == "win": topcat = "loss"
        self._json(200, {"category": topcat, "moves": moves, "dtz": 10,
                         "dtm": 20})

    def _mock_explorer(self, qs):
        fen, b = self._fen_board(qs)
        if b is None or not self._book_covered(b):
            self._json(200, {"moves": [], "white": 0, "draws": 0, "black": 0})
            return
        legal = list(b.legal_moves)[:3]
        counts = [(90, 5, 5), (5, 5, 90), (40, 20, 40)]
        moves = [{"uci": m.uci(), "san": b.san(m),
                  "white": w, "draws": d, "black": l,
                  "averageRating": 2300} for m, (w, d, l) in zip(legal, counts)]
        self._json(200, {"moves": moves, "opening": None,
                         "topGames": [], "recentGames": []})

    def _mock_cloud_eval(self, qs):
        fen, b = self._fen_board(qs)
        if b is None or not self._book_covered(b):
            self._json(200, {"error": "not found"})
            return
        mv = random.Random().choice(list(b.legal_moves))
        self._json(200, {"fen": fen, "knodes": 1000, "depth": 25,
                         "pvs": [{"moves": mv.uci(), "cp": 25}]})

    # ── POST ────────────────────────────────────────────────────────
    def do_POST(self):
        path = urlparse(self.path).path
        body = self._read_body()

        if path == "/admin/newgame":
            cfg = json.loads(body or b"{}")
            gid = cfg.get("game_id", f"g{len(GAMES) + 1}")
            with LOCK:
                g = MockGame(gid,
                             cfg.get("opp_name"),
                             cfg.get("bot_white", True),
                             cfg.get("clock_ms", 30000),
                             cfg.get("inc_ms", 1000),
                             cfg.get("seed", 42),
                             cfg.get("blunder_plies", [10, 14, 18, 22, 26, 30]),
                             initial_fen=cfg.get("initial_fen"),
                             variant=cfg.get("variant", "standard"),
                             rated=cfg.get("rated", False),
                             speed=cfg.get("speed"))
                GAMES[gid] = g
            event_push(g.challenge_obj())
            log(f"challenge {gid} sent (bot_white={g.bot_white})")
            self._ok()

        elif path == "/admin/shutdown":
            self._ok()
            threading.Timer(0.2, lambda: sys.exit(0)).start()

        elif path.startswith("/api/challenge/") and path.endswith("/accept"):
            gid = path.split("/api/challenge/")[1].split("/")[0]
            with LOCK:
                g = GAMES.get(gid)
                if g:
                    g.accepted = True
            # gameStart event shortly after
            def start():
                event_push({"type": "gameStart", "game": {"id": gid}})
                # if the OPPONENT moves first, schedule their first move
                with LOCK:
                    gg = GAMES.get(gid)
                if gg and not gg.bot_white:
                    threading.Timer(1.0, gg.opponent_move).start()
            threading.Timer(0.4, start).start()
            log(f"challenge {gid} accepted by bot")
            self._ok()

        elif path.startswith("/api/challenge/") and path.endswith("/decline"):
            gid = path.split("/api/challenge/")[1].split("/")[0]
            log(f"challenge {gid} DECLINED")
            self._ok()

        elif "/move/" in path and path.startswith("/api/bot/game/"):
            gid = path.split("/api/bot/game/")[1].split("/")[0]
            uci = path.rsplit("/move/", 1)[1]
            with LOCK:
                g = GAMES.get(gid)
            if not g:
                self._json(404, {"error": "no game"})
                return
            code, msg = g.bot_move(uci)
            self._json(code, {"ok": code == 200, "msg": msg})

        elif path.startswith("/api/bot/game/") and path.endswith("/chat"):
            gid = path.split("/api/bot/game/")[1].split("/")[0]
            fields = self._parse_form(body)
            with LOCK:
                g = GAMES.get(gid)
            if not g:
                self._json(404, {"error": "no game"})
                return
            g.bot_chat(fields.get("room", "player"),
                       fields.get("text", ""))
            self._ok()

        elif path.startswith("/api/bot/game/") and path.endswith("/resign"):
            gid = path.split("/api/bot/game/")[1].split("/")[0]
            with LOCK:
                g = GAMES.get(gid)
            if g:
                g.status = "resign"
                g.winner = "black" if g.bot_white else "white"
                g.finish()
            self._ok()

        elif path == "/api/bot/account/upgrade":
            log("account upgraded to BOT")
            self._ok()

        elif path.endswith("/takeback/accept"):
            log("takeback accepted")
            self._ok()

        elif path.endswith("/takeback/decline"):
            self._ok()

        elif path.startswith("/api/challenge/") and path.endswith("/cancel"):
            cid = path.split("/api/challenge/")[1].split("/")[0]
            log(f"challenge {cid} cancelled by bot")
            self._ok()

        elif path.startswith("/api/challenge/") and "/accept" not in path \
                and "/decline" not in path and "/cancel" not in path \
                and path.count("/") == 3:
            # matchmaking: bot challenges {username}; mock accepts at once
            user = path.rsplit("/", 1)[1]
            gid = f"mm{len(GAMES) + 1}"
            with LOCK:
                g = MockGame(gid, user, True, 60000, 1000, 99, [])
                GAMES[gid] = g
                event_push(g.challenge_obj())
            log(f"matchmaking challenge to {user} accepted ({gid})")
            def start():
                event_push({"type": "gameStart", "game": {"id": gid}})
            threading.Timer(0.5, start).start()
            # the creation response carries the challenge id (like lichess)
            self._json(200, g.challenge_obj()["challenge"])

        else:
            self._json(404, {"error": "not found"})

    def _parse_form(self, body):
        out = {}
        for kv in (body or b"").decode().split("&"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                from urllib.parse import unquote_plus
                out[unquote_plus(k)] = unquote_plus(v).replace("+", " ")
        return out


class MockServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9100
    srv = MockServer(("127.0.0.1", port), Handler)
    log(f"mock lichess listening on 127.0.0.1:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
