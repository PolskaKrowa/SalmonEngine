/* game.c — one thread per game: lichess game stream + engine subprocess.
 *
 * Mirrors lichess-bot's play_game loop:
 *   gameFull   -> colours, clock, board resync, greeting on first move
 *   gameState  -> board resync from the authoritative full move list;
 *                 on our turn: external move chain (polyglot book ->
 *                 online EGTB -> chessdb -> cloud -> explorer) then the
 *                 engine search with upstream time management
 *                 (move_overhead, first-move budget, correspondence
 *                 move_time, go_commands overrides, fake_think_time,
 *                 rate_limiting_delay); draw_or_resign from rolling
 *                 scores; takeback offers accepted up to a limit;
 *                 abort/terminate/disconnect timers.
 *   chatLine   -> !nps / !eval / !togglehelp / !help / !ping / !about
 *
 * Move-quality coaching (see classify.c) stays a SalmonBot extra: while the
 * opponent thinks, the engine pre-analyses their position; the reply search
 * then classifies their move (loss = pre_score + reply_score).
 */
#include "bot.h"

static void *game_thread(void *arg);

/* ─────────────────────────────────────────────────────────────────── */

typedef struct {
    char        game_id[16];
    pthread_t   th;
    atomic_bool stop;
    atomic_bool done;
} GameCtx;

/* forward decls */
static void handle_game_state(Game *g, JVal *j);
static void do_our_move(Game *g, long wtime, long btime, long winc, long binc,
                        bool opp_offers_draw);

/* thread registry (main thread reaps) */
static GameCtx *g_regs[64];
static int      g_regs_n = 0;
static pthread_mutex_t g_regs_mtx = PTHREAD_MUTEX_INITIALIZER;

/* ── live stats registry (mesh heartbeats + master GUI) ─────────────
 *
 * Every running game thread owns one GameStat slot; it fills in oppo-
 * nent/clock/eval fields as it learns them, and the worker's heartbeat
 * builder + the master's GUI copy the registry out under the mutex. */

static GameStat g_statreg[64];
static bool     g_statreg_used[64];
static pthread_mutex_t g_statreg_mtx = PTHREAD_MUTEX_INITIALIZER;

static void stat_acquire(Game *g) {
    g->stat = NULL;
    pthread_mutex_lock(&g_statreg_mtx);
    for (int i = 0; i < 64; i++) {
        if (!g_statreg_used[i]) {
            g_statreg_used[i] = true;
            g->stat = &g_statreg[i];
            memset(g->stat, 0, sizeof *g->stat);
            snprintf(g->stat->game_id, sizeof g->stat->game_id, "%s", g->game_id);
            g->stat->started_ms = now_ms();
            g->stat->color = 0;
            g->stat->wtime_ms = g->stat->btime_ms = -1;
            break;
        }
    }
    pthread_mutex_unlock(&g_statreg_mtx);
}

static void stat_release(Game *g) {
    if (!g->stat) return;
    pthread_mutex_lock(&g_statreg_mtx);
    g_statreg_used[g->stat - g_statreg] = false;
    g->stat->game_id[0] = '\0';
    g->stat = NULL;
    pthread_mutex_unlock(&g_statreg_mtx);
}

int game_stats_snapshot(GameStat *out, int max) {
    int n = 0;
    pthread_mutex_lock(&g_statreg_mtx);
    for (int i = 0; i < 64 && n < max; i++)
        if (g_statreg_used[i]) out[n++] = g_statreg[i];
    pthread_mutex_unlock(&g_statreg_mtx);
    return n;
}
static game_done_cb g_done_cb = NULL;

void game_set_done_cb(game_done_cb cb) { g_done_cb = cb; }

bool game_spawn(const char *game_id) {
    GameCtx *gc = calloc(1, sizeof *gc);
    if (!gc) return false;
    snprintf(gc->game_id, sizeof gc->game_id, "%s", game_id);
    atomic_store(&gc->stop, false);
    atomic_store(&gc->done, false);

    pthread_mutex_lock(&g_regs_mtx);
    if (g_regs_n >= 64) {
        pthread_mutex_unlock(&g_regs_mtx);
        free(gc);
        LOGE("too many games to spawn");
        return false;
    }
    g_regs[g_regs_n++] = gc;
    pthread_mutex_unlock(&g_regs_mtx);

    if (pthread_create(&gc->th, NULL, game_thread, gc) != 0) {
        LOGE("pthread_create failed for game %s", game_id);
        free(gc);
        return false;
    }
    return true;
}

int game_active_count(void) {
    int n = 0;
    pthread_mutex_lock(&g_regs_mtx);
    for (int i = 0; i < g_regs_n; i++)
        if (!atomic_load(&g_regs[i]->done)) n++;
    pthread_mutex_unlock(&g_regs_mtx);
    return n;
}

/* Join finished threads; call done_cb for each (main thread context). */
void game_reap(void) {
    pthread_mutex_lock(&g_regs_mtx);
    for (int i = 0; i < g_regs_n; ) {
        GameCtx *gc = g_regs[i];
        if (atomic_load(&gc->done)) {
            pthread_join(gc->th, NULL);
            if (g_done_cb) g_done_cb(gc->game_id);
            free(gc);
            memmove(&g_regs[i], &g_regs[i + 1],
                    (size_t)(g_regs_n - i - 1) * sizeof gc);
            g_regs_n--;
        } else {
            i++;
        }
    }
    pthread_mutex_unlock(&g_regs_mtx);
}

void game_stop_all(void) {
    pthread_mutex_lock(&g_regs_mtx);
    for (int i = 0; i < g_regs_n; i++)
        atomic_store(&g_regs[i]->stop, true);
    pthread_mutex_unlock(&g_regs_mtx);
}

void game_join_all(void) {
    game_stop_all();
    for (int i = 0; i < 50; i++) {   /* <= 5s for graceful stop */
        game_reap();
        pthread_mutex_lock(&g_regs_mtx);
        int n = g_regs_n;
        pthread_mutex_unlock(&g_regs_mtx);
        if (n == 0) return;
        msleep(100);
    }
    game_reap();
}

bool game_is_active(const char *id) {
    bool active = false;
    pthread_mutex_lock(&g_regs_mtx);
    for (int i = 0; i < g_regs_n; i++) {
        if (strcmp(g_regs[i]->game_id, id) == 0 &&
            !atomic_load(&g_regs[i]->done)) {
            active = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_regs_mtx);
    return active;
}

/* ── small helpers ─────────────────────────────────────────────── */

/* record our own move (SAN + move source) into the live stats */
static void stat_note_move(Game *g, Move m, const char *srcname) {
    if (!g->stat) return;
    char san[12] = "";
    move_to_san(&g->board, m, san, sizeof san);
    pthread_mutex_lock(&g_statreg_mtx);
    snprintf(g->stat->my_last_move, sizeof g->stat->my_last_move, "%s", san);
    if (srcname)
        snprintf(g->stat->book_source, sizeof g->stat->book_source, "%s", srcname);
    pthread_mutex_unlock(&g_statreg_mtx);
}

static void post_chat(Game *g, const char *room, const char *text) {
    char path[96], f_room[16], f_text[600];
    snprintf(path, sizeof path, "/api/bot/game/%s/chat", g->game_id);
    snprintf(f_room, sizeof f_room, "room=%s", room);
    snprintf(f_text, sizeof f_text, "text=%.500s", text);
    char *fields[3] = { f_room, f_text, NULL };
    int code = lichess_post(path, fields);
    if (code != 200)
        LOGW("chat post %d (game %s)", code, g->game_id);
}

/* convert a UCI-mate score to a centipawn equivalent for arithmetic */
static int mate_to_cp(int mate_in) {
    if (mate_in > 0) return 2500 - mate_in * 20;
    if (mate_in < 0) return -2500 - mate_in * 20;
    return 0;
}

static int clamp(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* POST our move; if lichess rejects a castling encoding, retry with the
 * king-to-rook form (e1g1 -> e1h1) — both conventions exist in the wild. */
static bool post_move(Game *g, const char *uci, bool offering_draw) {
    char path[112], f_draw[32];
    snprintf(path, sizeof path, "/api/bot/game/%s/move/%s", g->game_id, uci);
    snprintf(f_draw, sizeof f_draw, "offeringDraw=%s",
             offering_draw ? "true" : "false");
    char *fields[2] = { f_draw, NULL };
    int code = lichess_post(path, fields);
    if (code == 200) return true;

    if (strlen(uci) == 4) {   /* maybe castling encoding mismatch */
        Move m = uci_to_move(&g->board, uci);
        MoveType mt = (m != NULL_MOVE) ? MOVE_TYPE(m) : 0;
        if (mt == MT_KCASTLE || mt == MT_QCASTLE) {
            int from = MOVE_FROM(m), to = MOVE_TO(m);
            int rt = (to > from) ? (from | 7) : (from & ~7);   /* rook square */
            char alt[8];
            snprintf(alt, sizeof alt, "%c%c%c%c",
                     "abcdefgh"[from & 7], "12345678"[from >> 3],
                     "abcdefgh"[rt & 7],   "12345678"[rt >> 3]);
            snprintf(path, sizeof path, "/api/bot/game/%s/move/%s",
                     g->game_id, alt);
            code = lichess_post(path, fields);
            if (code == 200) return true;
        }
    }
    LOGW("move post failed: %d (game %s, move %s)", code, g->game_id, uci);
    return false;
}

/* ── engine position setup ─────────────────────────────────────── */

static void engine_set_position(Game *g) {
    if (strcmp(g->initial_fen, "startpos") == 0)
        engine_send(g->eng, "position startpos moves %s\n", g->moves_uci);
    else
        engine_send(g->eng, "position fen %s moves %s\n",
                    g->initial_fen, g->moves_uci);
}

/* Start (or restart) the background pre-analysis for the CURRENT board
 * (which is always the opponent-to-move position when we call this). */
static void start_pre_analysis(Game *g) {
    if (g->pre_pending) return;   /* already running for this ply */
    if (g->current_ply == g->pre_ply && g->pre_valid) return;  /* fresh */
    engine_set_position(g);
    engine_send(g->eng, "go depth %d movetime %d\n",
                g_cfg.salmon.analysis_depth, g_cfg.salmon.analysis_movetime_ms);
    g->pre_pending = true;
    g->pre_valid   = false;
    g->pre_ply     = g->current_ply;
}

/* Drain async engine output (info lines / bestmove of the pre-analysis). */
static void drain_engine(Game *g) {
    char line[2048];
    SearchResult tmp = {0};
    int n;
    while ((n = engine_readline(g->eng, line, sizeof line, 0)) > 0) {
        if (strncmp(line, "info ", 5) == 0) {
            parse_info_static(line + 5, &tmp);
            g->pre_score  = tmp.score;
            g->pre_mate   = tmp.mate;
            g->pre_mate_in = tmp.mate_in;
        } else if (strncmp(line, "bestmove ", 9) == 0) {
            sscanf(line + 9, "%7s", g->pre_best);
            g->pre_pending = false;
            g->pre_valid   = true;
            return;
        }
    }
    if (n < 0) {
        g->pre_pending = false;   /* engine died; will be handled on next go */
    }
}

/* Stop a pending pre-analysis and collect its partial result. */
static void finish_pre_analysis(Game *g) {
    if (!g->pre_pending) return;
    engine_stop(g->eng);
    char line[2048];
    long t0 = now_ms();
    while (now_ms() - t0 < 3000) {
        int n = engine_readline(g->eng, line, sizeof line, 200);
        if (n < 0) break;
        if (n == 0) continue;
        if (strncmp(line, "info ", 5) == 0) {
            SearchResult tmp = {0};
            parse_info_static(line + 5, &tmp);
            g->pre_score  = tmp.score;
            g->pre_mate   = tmp.mate;
            g->pre_mate_in = tmp.mate_in;
        } else if (strncmp(line, "bestmove ", 9) == 0) {
            sscanf(line + 9, "%7s", g->pre_best);
            break;
        }
    }
    g->pre_pending = false;
    g->pre_valid   = true;   /* partial depth still useful */
}

/* ── classification of the opponent's move ─────────────────────── */

static void annotate_opponent_move(Game *g, SearchResult *r) {
    if (!g->help_on || !g->opp_moved || !g->pre_valid) return;

    /* board BEFORE the opponent's last move (for SAN + sac detection):
     * rebuild from the full list minus the final move. */
    Board before;
    {
        char cut[4096];
        snprintf(cut, sizeof cut, "%s", g->moves_uci);
        char *sp = strrchr(cut, ' ');
        if (sp) *sp = '\0'; else cut[0] = '\0';
        if (strcmp(g->initial_fen, "startpos") == 0)
            board_start_pos(&before);
        else
            board_from_fen(&before, g->initial_fen);
        apply_uci_moves(&before, cut, NULL, 0);
    }

    char last_uci[8];
    snprintf(last_uci, sizeof last_uci, "%s", g->opp_last_uci);
    Move m = uci_to_move(&before, last_uci);
    if (m == NULL_MOVE) return;   /* shouldn't happen */

    char san[16];
    move_to_san(&before, m, san, sizeof san);
    snprintf(g->opp_last_san, sizeof g->opp_last_san, "%s", san);

    int s_before = g->pre_mate ? mate_to_cp(g->pre_mate_in) : g->pre_score;
    int s_after  = r->mate ? mate_to_cp(r->mate_in) : r->score;
    /* user POV after their move = -s_after (r is from OUR pov) */
    int loss = s_before + s_after;
    loss = clamp(loss, 0, 2500);

    bool is_best = strcmp(last_uci, g->pre_best) == 0;

    /* sacrifice detection: gives up material and the destination is
     * attacked by us, yet the engine still calls it best. */
    bool is_sac = false;
    if (is_best) {
        PieceType moved_pt = piece_type(before.mailbox[MOVE_FROM(m)]);
        PieceType cap_pt   = piece_type(before.mailbox[MOVE_TO(m)]);
        cap_pt = (MOVE_TYPE(m) == MT_EP) ? PAWN : cap_pt;
        int diff = piece_material(moved_pt) - piece_material(cap_pt);
        if (diff >= 150) {
            Board after = before;
            make_move(&after, m);
            if (is_square_attacked(&after, MOVE_TO(m), (Color)(before.side)))
                is_sac = true;
        }
    }

    MoveCtx ctx = {
        .loss_cp     = loss,
        .is_best     = is_best,
        .was_losing  = s_before <= -150,
        .is_sac      = is_sac,
        .allows_mate = r->mate && r->mate_in > 0,
        .mate_in     = (r->mate && r->mate_in > 0) ? r->mate_in : 0,
    };
    QualityClass q = classify_move(&ctx);

    char best_san[16] = "";
    if (g->pre_best[0]) {
        Move bm = uci_to_move(&before, g->pre_best);
        if (bm != NULL_MOVE) move_to_san(&before, bm, best_san, sizeof best_san);
    }

    char msg[600];
    quality_message(q, &ctx, san, best_san, msg, sizeof msg);
    post_chat(g, "player", msg);
    g->ever_annotated = true;

    switch (q) {
        case QC_BRILLIANT: g->n_brill++; break;
        case QC_BEST:      g->n_best++;  break;
        case QC_EXCELLENT: g->n_excel++; break;
        case QC_GOOD:      g->n_good++;  break;
        case QC_INACCURACY:g->n_inac++; break;
        case QC_MISTAKE:   g->n_mist++; break;
        case QC_BLUNDER:   g->n_blund++; break;
    }
    LOGI("[%s] opponent move %s: %s (%dcp)", g->game_id, san, quality_name(q), loss);
}

/* ── time management (upstream semantics) ──────────────────────── */

static int compute_movetime(const Game *g, long my_time_ms, long my_inc_ms) {
    const EngineCfg *ec = &g_cfg.engine;
    if (ec->go_commands.movetime > 0)
        return (int)ec->go_commands.movetime;      /* explicit override */

    if (g->current_ply < 2) {
        /* upstream first_move_time: fixed 10 s (lichess allows 30) */
        int t = 10000;
        if (g->has_clock && my_time_ms > 0) {
            long cap = my_time_ms - g_cfg.move_overhead - 1000;
            if (cap < 500) cap = 500;
            if (t > cap) t = (int)cap;
        }
        return t;
    }

    if (!g->has_clock || my_time_ms <= 0) {
        /* correspondence: correspondence.move_time, capped by the clock */
        int t = g_cfg.correspondence.move_time * 1000;
        if (g->has_clock && my_time_ms > 0) {
            long cap = my_time_ms - g_cfg.move_overhead;
            if (cap < 500) cap = 500;
            if (t > cap) t = (int)cap;
        }
        return t;
    }

    /* real-time clock: our own budget formula — the engine's own wtime/
     * btime budgeting is a one-shot formula without move_overhead, so we
     * compute movetime here (mirrors what python-chess + Move Overhead
     * achieve) */
    long avail = my_time_ms - g_cfg.move_overhead;
    if (avail < 100) avail = 100;
    int t = (int)(avail / 30 + my_inc_ms / 2);
    if (t < 100)  t = 100;
    if (t > 15000) t = 15000;
    return t;
}

/* ── go-command policy (see bot.h's SalmonCfg block comment) ─────── */

/* index of this game's speed in g_cfg.salmon.go_speed[]:
 * gameFull's "speed" first, then perf name, then derived from the
 * initial clock the way lichess categorises (base + 40 moves * inc) */
static int go_speed_index(const Game *g) {
    const char *n = g->speed_name[0] ? g->speed_name : g->perf_name;
    if (n && *n) {
        if (!strcasecmp(n, "ultraBullet")) return 0;
        for (int i = 0; i < GO_SPEED_N; i++)
            if (!strcasecmp(n, go_speed_names[i])) return i;
    }
    if (!g->has_clock || g->is_corr) return 4;        /* correspondence */
    long est_s = g->clock_initial_ms / 1000 + g->clock_inc_ms / 1000 * 40;
    if (est_s < 180)  return 0;      /* bullet   */
    if (est_s < 480)  return 1;      /* blitz    */
    if (est_s < 1500) return 2;      /* rapid    */
    return 3;                        /* classical */
}

/* first time-control rule matching the game's initial clock, or -1 */
static int go_tc_match(const Game *g) {
    const SalmonCfg *s = &g_cfg.salmon;
    for (int i = 0; i < s->n_go_tc; i++) {
        const GoTcCfg *r = &s->go_tc[i];
        if (g->clock_initial_ms < (long)r->min_base_s * 1000) continue;
        if (g->clock_inc_ms     < (long)r->min_inc_s * 1000)  continue;
        return i;
    }
    return -1;
}

typedef struct {
    int       depth;        /* depth cap sent to the engine; 0 = none */
    int       movetime;     /* ms budget for this move */
    long long nodes;        /* node cap; 0 = none (legacy go_commands) */
} GoCmd;

/* Resolve the go command for this move: the clock-aware budget
 * (compute_movetime, including the legacy fixed-time override), then
 * capped/floored by the policy levels — time-control rule > game-speed
 * override > global — and finally clamped so we never flag ourselves.
 * Depth and nodes: first policy level that has the field wins; none set
 * falls back to config.yml's engine.go_commands (unchanged legacy). */
static void go_cmd_for(const Game *g, long my_time_ms, long my_inc_ms,
                       GoCmd *out) {
    const SalmonCfg *s = &g_cfg.salmon;
    int tc = go_tc_match(g);
    int sp = go_speed_index(g);

    int depth = tc >= 0 ? s->go_tc[tc].depth : 0;
    if (!depth && sp >= 0) depth = s->go_speed[sp].depth;
    if (!depth)            depth = s->go_max_depth;
    if (!depth)            depth = g_cfg.engine.go_commands.depth;

    int mt = compute_movetime(g, my_time_ms, my_inc_ms);
    int cap = tc >= 0 ? s->go_tc[tc].movetime_ms : 0;
    if (!cap && sp >= 0) cap = s->go_speed[sp].movetime_ms;
    if (!cap)            cap = s->go_max_movetime_ms;
    if (cap > 0 && mt > cap) mt = cap;
    if (s->go_min_movetime_ms > 0 && mt < s->go_min_movetime_ms)
        mt = s->go_min_movetime_ms;
    /* never budget past the flag (the floor too: a floor we cannot
     * afford must not eat the clock) */
    if (g->has_clock && my_time_ms > 0) {
        long safe = my_time_ms - g_cfg.move_overhead;
        if (safe < 100) safe = 100;
        if (mt > safe) mt = (int)safe;
    }

    out->depth     = depth;
    out->movetime  = mt;
    out->nodes     = g_cfg.engine.go_commands.nodes;
}

static void build_go_params(char *out, size_t cap, const GoCmd *go) {
    int n = snprintf(out, cap, "movetime %d", go->movetime);
    if (n < 0 || (size_t)n >= cap) { out[0] = '\0'; return; }
    if (go->depth > 0) {
        int w = snprintf(out + n, cap - (size_t)n, " depth %d", go->depth);
        if (w > 0 && (size_t)w < cap - (size_t)n) n += w;
    }
    if (go->nodes > 0) {
        int w = snprintf(out + n, cap - (size_t)n, " nodes %lld", go->nodes);
        if (w > 0 && (size_t)w < cap - (size_t)n) n += w;
    }
}

/* upstream fake_think_time: pretend to think when >9 moves played */
static long fake_think_ms(Game *g, long my_time_ms) {
    if (!g_cfg.fake_think_time || g->current_ply <= 10) return 0;
    long remaining = my_time_ms - g_cfg.move_overhead;
    if (remaining < 0) remaining = 0;
    double delay = remaining * 0.025;
    double accel = pow(0.99, (double)(g->current_ply - 10));
    long ms = (long)(delay * accel);
    if (ms > remaining - 500) ms = remaining - 500;
    if (ms < 0) ms = 0;
    return ms;
}

/* rolling draw/resign decision from OUR last scores (upstream logic) */
static void push_score(Game *g, int score_our_pov) {
    if (g->score_hist_n < 24) g->score_hist[g->score_hist_n++] = score_our_pov;
    else {
        memmove(g->score_hist, g->score_hist + 1, sizeof(int) * 23);
        g->score_hist[23] = score_our_pov;
    }
}

static bool rolling_resign(const Game *g) {
    const DrawResignCfg *dr = &g_cfg.engine.draw_or_resign;
    if (!dr->resign_enabled || g->score_hist_n < dr->resign_moves) return false;
    int n = dr->resign_moves;
    for (int i = g->score_hist_n - n; i < g->score_hist_n; i++)
        if (g->score_hist[i] > dr->resign_score) return false;
    return true;
}

static bool rolling_draw_offer(const Game *g) {
    const DrawResignCfg *dr = &g_cfg.engine.draw_or_resign;
    if (!dr->offer_draw_enabled || g->score_hist_n < dr->offer_draw_moves) return false;
    int n = dr->offer_draw_moves;
    if (board_piece_count(&g->board) > dr->offer_draw_pieces) return false;
    for (int i = g->score_hist_n - n; i < g->score_hist_n; i++)
        if (abs(g->score_hist[i]) > dr->offer_draw_score) return false;
    return true;
}

/* ── our move ──────────────────────────────────────────────────── */

static void do_our_move(Game *g, long wtime, long btime, long winc, long binc,
                        bool opp_offers_draw) {
    /* collect any pending pre-analysis (its score judges the last move) */
    finish_pre_analysis(g);
    engine_set_position(g);

    long my_time = (g->my_color == WHITE) ? wtime : btime;
    long my_inc  = (g->my_color == WHITE) ? winc  : binc;

    /* ── external move chain (books / tablebases) ─────────────────── */
    BookMove bm;
    books_decide(g, my_time, &bm);

    if (bm.have && bm.resign && g->current_ply >= 2) {
        LOGI("[%s] resigning on tablebase verdict (wdl -2)", g->game_id);
        char path[96];
        snprintf(path, sizeof path, "/api/bot/game/%s/resign", g->game_id);
        lichess_post(path, NULL);
        g->over = true;
        return;
    }

    if (bm.have && !bm.resign) {
        Move m = uci_to_move(&g->board, bm.uci);
        if (m != NULL_MOVE) {
            bool accept_draw = opp_offers_draw && bm.offer_draw;
            LOGI("[%s] playing %s from %s", g->game_id, bm.uci,
                 books_source_name(bm.source));
            stat_note_move(g, m, books_source_name(bm.source));
            if (post_move(g, bm.uci, accept_draw)) {
                g->submitted_plies++;
                make_move(&g->board, m);
                char mu[8]; move_to_uci(m, mu);
                if (strlen(g->moves_uci) + 8 < sizeof g->moves_uci) {
                    if (g->moves_uci[0]) strcat(g->moves_uci, " ");
                    strcat(g->moves_uci, mu);
                }
                g->current_ply++;
                g->opp_moved = false;
                msleep(g_cfg.rate_limiting_delay);
                if (g->current_ply > 0) start_pre_analysis(g);
                return;
            }
            msleep(1000);
            return;
        }
        LOGW("[%s] book move %s not legal here — searching", g->game_id, bm.uci);
    }

    /* ── engine search ────────────────────────────────────────────── */
    GoCmd go;
    go_cmd_for(g, my_time, my_inc, &go);
    char go_params[96];
    build_go_params(go_params, sizeof go_params, &go);
    LOGI("[%s] go %s (%s)", g->game_id, go_params,
         g->speed_name[0] ? g->speed_name : "no clock");

    /* the hard timeout guards against a wedged engine */
    int hard_ms = go.movetime * 20 + 5000;

    SearchResult r;
    bool ok = engine_go(g->eng, go_params, &r, hard_ms);

    /* one retry after an engine restart (engine_go leaves position lost) */
    if (!ok) {
        LOGW("[%s] engine failed during go; restarting", g->game_id);
        engine_restart(g->eng);
        engine_set_position(g);
        ok = engine_go(g->eng, go_params, &r, hard_ms);
    }
    if (!ok || !r.ok) {
        LOGE("[%s] engine unusable — resigning", g->game_id);
        char path[96];
        snprintf(path, sizeof path, "/api/bot/game/%s/resign", g->game_id);
        lichess_post(path, NULL);
        g->over = true;
        return;
    }

    g->stats_valid = true;
    g->st_nodes = r.nodes;  g->st_nps = r.nps;
    g->st_time  = r.time_ms; g->st_depth = r.depth;
    g->st_score = r.score;  g->st_mate = r.mate; g->st_mate_in = r.mate_in;

    if (g->stat) {
        pthread_mutex_lock(&g_statreg_mtx);
        g->stat->has_stats = true;
        g->stat->nodes = r.nodes; g->stat->nps = r.nps;
        g->stat->depth = r.depth;
        g->stat->eval_cp = r.mate ? mate_to_cp(r.mate_in) : r.score;
        g->stat->mate_in = r.mate ? r.mate_in : 0;
        pthread_mutex_unlock(&g_statreg_mtx);
    }

    int our_eval = r.mate ? mate_to_cp(r.mate_in) : r.score;
    push_score(g, our_eval);

    /* classify the opponent's move that led here (r is OUR pov) */
    annotate_opponent_move(g, &r);

    /* resign on rolling bad scores (draw_or_resign.resign_*) */
    if (rolling_resign(g)) {
        LOGI("[%s] resigning (score <= %d for %d moves)",
             g->game_id, g_cfg.engine.draw_or_resign.resign_score,
             g_cfg.engine.draw_or_resign.resign_moves);
        char path[96];
        snprintf(path, sizeof path, "/api/bot/game/%s/resign", g->game_id);
        lichess_post(path, NULL);
        g->over = true;
        return;
    }

    /* draw offer / acceptance policy */
    bool offer = false;
    if (rolling_draw_offer(g)) offer = true;                     /* upstream */
    if (opp_offers_draw && g_cfg.salmon.accept_draw_when_losing_cp > 0 &&
        our_eval <= -g_cfg.salmon.accept_draw_when_losing_cp)
        offer = true;                                            /* salmon ext */
    bool offering_draw = offer && opp_offers_draw;   /* only act on an offer */

    char uci[8];
    snprintf(uci, sizeof uci, "%s", r.bestmove);

    long fake = fake_think_ms(g, my_time);
    if (fake > 0) msleep((int)fake);

    if (post_move(g, uci, offering_draw)) {
        g->submitted_plies++;
        /* apply to our board copy for consistency + start next pre-analysis */
        Move m = uci_to_move(&g->board, uci);
        if (m != NULL_MOVE) {
            stat_note_move(g, m, "engine");
            make_move(&g->board, m);
            char mu[8]; move_to_uci(m, mu);
            if (strlen(g->moves_uci) + 8 < sizeof g->moves_uci) {
                if (g->moves_uci[0]) strcat(g->moves_uci, " ");
                strcat(g->moves_uci, mu);
            }
            g->current_ply++;
        }
        g->opp_moved = false;
        msleep(g_cfg.rate_limiting_delay);
        if (g->help_on) start_pre_analysis(g);
        else if (g->current_ply > 0) start_pre_analysis(g); /* cheap: !eval */
    } else {
        /* resync on the next gameState; don't loop-retry here */
        msleep(1000);
    }
}

/* ── event handlers ─────────────────────────────────────────────── */

static void say_hello(Game *g) {
    if (g->greeted || g->current_ply >= 2) return;
    char hello[512], hello_spec[512];
    greet_substitute(g_cfg.greeting.hello, g->my_name, g->opp_name,
                     hello, sizeof hello);
    greet_substitute(g_cfg.greeting.hello_spectators, g->my_name, g->opp_name,
                     hello_spec, sizeof hello_spec);
    if (hello[0]) post_chat(g, "player", hello);
    if (hello_spec[0]) post_chat(g, "spectator", hello_spec);
    g->greeted = true;
}

static void handle_game_full(Game *g, JVal *j) {
    JVal *white = j_get(j, "white");
    JVal *black = j_get(j, "black");
    const char *wn = white ? j_gets(white, "name") : NULL;
    const char *bn = black ? j_gets(black, "name") : NULL;

    const char *me = g_my_username[0] ? g_my_username : "";
    if (me[0] && wn && strcasecmp(wn, me) == 0)      g->my_color = WHITE;
    else if (me[0] && bn && strcasecmp(bn, me) == 0) g->my_color = BLACK;
    else if (wn && bn && wn[0] && (!bn[0]))
        g->my_color = WHITE;
    else {
        LOGW("[%s] cannot identify our colour (wn=%s bn=%s me=%s) — assuming white",
              g->game_id, wn ? wn : "?", bn ? bn : "?", me);
        g->my_color = WHITE;
    }
    snprintf(g->opp_name, sizeof g->opp_name, "%s",
             g->my_color == WHITE ? (bn ? bn : "opponent") : (wn ? wn : "opponent"));
    snprintf(g->my_name, sizeof g->my_name, "%s", me);

    const char *fen = j_gets(j, "initialFen");
    snprintf(g->initial_fen, sizeof g->initial_fen, "%s",
              (fen && *fen && strcmp(fen, "startpos") != 0) ? fen : "startpos");

    JVal *clock = j_get(j, "clock");
    g->has_clock = (clock != NULL);
    g->clock_initial_ms = clock ? (long)j_getn(clock, "initial") : 0;
    g->clock_inc_ms     = clock ? (long)j_getn(clock, "increment") : 0;
    const char *speed = j_gets(j, "speed");
    snprintf(g->speed_name, sizeof g->speed_name, "%s", speed ? speed : "");
    g->is_corr = speed && strcmp(speed, "correspondence") == 0;
    g->rated = j_getb(j, "rated");
    JVal *perf = j_get(j, "perf");
    snprintf(g->perf_name, sizeof g->perf_name, "%s",
             perf ? (j_gets(perf, "name") ? j_gets(perf, "name") : "") : "");

    LOGI("[%s] game vs %s — we are %s (%s%s)",
         g->game_id, g->opp_name,
         g->my_color == WHITE ? "white" : "black",
         g->has_clock ? "clock" : (g->is_corr ? "correspondence" : "?"),
         g->rated ? ", rated" : "");

    /* one line showing how the go-command policy resolves for this game,
     * so the caps are visible without digging through salmonnet.yml */
    {
        const SalmonCfg *s = &g_cfg.salmon;
        int sp = go_speed_index(g);
        int tc = go_tc_match(g);
        if (s->go_max_depth || s->go_max_movetime_ms || s->go_min_movetime_ms ||
            (sp >= 0 && (s->go_speed[sp].depth || s->go_speed[sp].movetime_ms)) ||
            tc >= 0) {
            int dep = tc >= 0 ? s->go_tc[tc].depth : 0;
            if (!dep && sp >= 0) dep = s->go_speed[sp].depth;
            if (!dep)            dep = s->go_max_depth;
            int cap = tc >= 0 ? s->go_tc[tc].movetime_ms : 0;
            if (!cap && sp >= 0) cap = s->go_speed[sp].movetime_ms;
            if (!cap)            cap = s->go_max_movetime_ms;
            char base[64] = "auto";
            if (g->clock_initial_ms > 0)
                snprintf(base, sizeof base, "%ld+%ld",
                         g->clock_initial_ms / 1000, g->clock_inc_ms / 1000);
            LOGI("[%s] go policy: speed=%s tc=%s -> depth<=%d movetime<=%dms%s",
                 g->game_id, go_speed_names[sp >= 0 ? sp : 1], base,
                 dep, cap,
                 s->go_min_movetime_ms > 0 ?
                     " (floor set)" : "");
        }
    }

    if (g->stat) {
        pthread_mutex_lock(&g_statreg_mtx);
        snprintf(g->stat->opp_name, sizeof g->stat->opp_name, "%s", g->opp_name);
        snprintf(g->stat->perf_name, sizeof g->stat->perf_name, "%s", g->perf_name);
        g->stat->color   = (g->my_color == BLACK);
        g->stat->rated   = g->rated;
        g->stat->is_corr = g->is_corr;
        pthread_mutex_unlock(&g_statreg_mtx);
    }

    /* state payload is processed like a gameState event */
    JVal *state = j_get(j, "state");
    if (state) {
        /* a fresh stream: reset bookkeeping before resync */
        g->current_ply = 0;
        g->submitted_plies = 0;
        g->moves_uci[0] = '\0';
        handle_game_state(g, state);
    }
}

static void handle_game_state(Game *g, JVal *j) {
    const char *status = j_gets(j, "status");
    if (status && strcmp(status, "started") != 0) {
        snprintf(g->final_status, sizeof g->final_status, "%s", status);
        g->over = true;
        return;
    }

    const char *moves = j_gets(j, "moves");
    long wtime = (long)j_getn(j, "wtime");
    long btime = (long)j_getn(j, "btime");
    long winc  = (long)j_getn(j, "winc");
    long binc  = (long)j_getn(j, "binc");

    /* resync board from the authoritative move list */
    Board nb;
    if (strcmp(g->initial_fen, "startpos") == 0) board_start_pos(&nb);
    else if (!board_from_fen(&nb, g->initial_fen)) {
        LOGE("[%s] bad initial fen", g->game_id);
        return;
    }
    int new_ply = apply_uci_moves(&nb, moves ? moves : "",
                                  g->moves_uci, sizeof g->moves_uci);
    if (new_ply < 0) {
        LOGE("[%s] illegal move in stream: '%.40s'", g->game_id, moves);
        return;
    }

    bool opp_moved = (new_ply > g->current_ply) && (nb.side == g->my_color);
    bool we_moved = (new_ply > g->current_ply) && (nb.side != g->my_color);

    if (opp_moved) {
        /* last move string (engine convention tail of rebuilt list) */
        char *sp = strrchr(g->moves_uci, ' ');
        snprintf(g->opp_last_uci, sizeof g->opp_last_uci, "%.7s",
                 sp ? sp + 1 : g->moves_uci);
        g->opp_moved = true;
        /* SAN of the opponent's move for the stats view: replay the
         * position before their move (cheap: once per opponent move) */
        if (g->stat) {
            Board pb;
            char cut[4096];
            snprintf(cut, sizeof cut, "%s", moves ? moves : "");
            char *last_sp = strrchr(cut, ' ');
            if (last_sp) *last_sp = '\0'; else cut[0] = '\0';
            if (strcmp(g->initial_fen, "startpos") == 0)
                board_start_pos(&pb);
            else if (!board_from_fen(&pb, g->initial_fen))
                pb = g->board;
            apply_uci_moves(&pb, cut, NULL, 0);
            Move om = uci_to_move(&pb, g->opp_last_uci);
            char osan[12] = "";
            if (om != NULL_MOVE) move_to_san(&pb, om, osan, sizeof osan);
            pthread_mutex_lock(&g_statreg_mtx);
            snprintf(g->stat->opp_last_move, sizeof g->stat->opp_last_move,
                     "%s", osan[0] ? osan : g->opp_last_uci);
            pthread_mutex_unlock(&g_statreg_mtx);
        }
    } else if (we_moved) {
        g->opp_moved = false;
    }

    g->board = nb;
    g->current_ply = new_ply;
    g->last_state_ms = now_ms();

    if (g->stat) {
        pthread_mutex_lock(&g_statreg_mtx);
        g->stat->ply = new_ply;
        g->stat->wtime_ms = wtime;
        g->stat->btime_ms = btime;
        pthread_mutex_unlock(&g_statreg_mtx);
    }

    /* our moves completed should match submitted; resync on gap */
    int our_done = (g->my_color == WHITE) ? (new_ply + 1) / 2 : new_ply / 2;
    if (g->submitted_plies < our_done && !opp_moved)
        g->submitted_plies = our_done;    /* our posted move was echoed */

    /* draw / takeback flags */
    bool opp_draw = (g->my_color == WHITE) ? j_getb(j, "bdraw")
                                           : j_getb(j, "wdraw");
    bool opp_takeback = (g->my_color == WHITE) ? j_getb(j, "btakeback")
                                                : j_getb(j, "wtakeback");
    if (opp_takeback && g->board.side != g->my_color) {
        char path[96];
        bool accept = g->takebacks_accepted < g_cfg.max_takebacks_accepted;
        snprintf(path, sizeof path, "/api/bot/game/%s/takeback/%s",
                 g->game_id, accept ? "accept" : "decline");
        lichess_post(path, NULL);
        if (accept) g->takebacks_accepted++;
        LOGI("[%s] %s takeback offer (%d/%d accepted)", g->game_id,
             accept ? "accepted" : "declined", g->takebacks_accepted,
             g_cfg.max_takebacks_accepted);
    }

    if (g->board.side == g->my_color &&
        g->submitted_plies == our_done) {
        /* our turn */
        say_hello(g);
        do_our_move(g, wtime, btime, winc, binc, opp_draw);
    } else if (g->board.side != g->my_color) {
        /* opponent to move: keep a fresh pre-analysis running */
        start_pre_analysis(g);
    }
}

/* ── activity timers (abort / terminate / correspondence disconnect) ── */

static void check_activity_timers(Game *g) {
    if (g->over || g->current_ply >= 2) return;   /* not abortable past 1 ply */

    long idle = now_ms() - g->last_state_ms;
    if (idle < (long)g_cfg.abort_time * 1000) return;

    /* abortable (<= 1 half-move) and idle past abort_time */
    char path[96];
    snprintf(path, sizeof path, "/api/bot/game/%s/abort", g->game_id);
    int code = lichess_post(path, NULL);
    LOGW("[%s] aborting after %ds inactivity (HTTP %d)",
         g->game_id, g_cfg.abort_time, code);
    g->over = true;
}

/* correspondence: opponent to move and idle past disconnect_time -> exit
 * (main loop's checkin timer will resume the game when it progresses) */
static void check_correspondence_disconnect(Game *g) {
    if (!g->is_corr || g->over) return;
    if (g->board.side == g->my_color) return;
    long idle = now_ms() - g->last_state_ms;
    if (idle > (long)g_cfg.correspondence.disconnect_time * 1000) {
        LOGI("[%s] correspondence: disconnecting (idle %lds)",
             g->game_id, idle / 1000);
        g->over = true;   /* thread exits; game is resumable via checkin */
    }
}

/* ── PGN record ─────────────────────────────────────────────────── */

static void save_pgn_record(Game *g) {
    if (!g_cfg.pgn_directory[0]) return;
    char path[256], body[8192];
    snprintf(path, sizeof path, "/game/export/%s?evals=false&lifetimes=false",
             g->game_id);
    int code = lichess_get(path, body, sizeof body);
    if (code != 200 || !body[0]) {
        LOGW("[%s] PGN export: HTTP %d", g->game_id, code);
        return;
    }
    mkdir(g_cfg.pgn_directory, 0755);
    char fname[300];
    /* "White vs Black - id.pgn" (upstream default grouping: game) */
    char white[64] = "White", black[64] = "Black";
    if (g->my_color == WHITE) {
        snprintf(white, sizeof white, "%s", g->my_name);
        snprintf(black, sizeof black, "%s", g->opp_name);
    } else {
        snprintf(white, sizeof white, "%s", g->opp_name);
        snprintf(black, sizeof black, "%s", g->my_name);
    }
    for (char *p = white; *p; p++)
        if (strchr("<>:\"/\\|?*", *p)) *p = '_';
    for (char *p = black; *p; p++)
        if (strchr("<>:\"/\\|?*", *p)) *p = '_';
    snprintf(fname, sizeof fname, "%s/%s vs %s - %s.pgn",
             g_cfg.pgn_directory, white, black, g->game_id);
    FILE *f = fopen(fname, "a");
    if (!f) { LOGW("cannot write PGN '%s'", fname); return; }
    fprintf(f, "%s\n\n", body);
    fclose(f);
    LOGI("[%s] PGN saved to %s", g->game_id, fname);
}

/* ── chat commands ──────────────────────────────────────────────── */

static void handle_chat(Game *g, JVal *j) {
    if (!g_cfg.salmon.chat_commands_enabled) return;
    const char *room = j_gets(j, "room");
    const char *user = j_gets(j, "username");
    const char *text = j_gets(j, "text");
    if (!room || !text || !user) return;
    if (g_my_username[0] && strcasecmp(user, g_my_username) == 0) return; /* self */

    /* rate guard */
    long now = now_ms();
    if (now - g->last_chat_reply_ms < 800) return;

    /* only process commands */
    if (text[0] != '!') return;
    char cmd[32] = {0};
    for (int i = 1; i < 31 && text[i] && !isspace((unsigned char)text[i]); i++)
        cmd[i - 1] = (char)tolower((unsigned char)text[i]);

    char reply[512];
    reply[0] = '\0';

    if (strcmp(cmd, "nps") == 0) {
        if (g->stats_valid && g->st_nps > 0) {
            snprintf(reply, sizeof reply,
                     "Last move: %ld nodes in %ld ms ≈ %ld nps (depth %d).",
                     g->st_nodes, g->st_time, g->st_nps, g->st_depth);
        } else {
            snprintf(reply, sizeof reply,
                     "No search data yet — I'm still warming up (or the game just started).");
        }
        post_chat(g, room, reply);
    } else if (strcmp(cmd, "eval") == 0) {
        char sc[64];
        fmt_score(g->st_score, g->st_mate, g->st_mate_in, sc, sizeof sc);
        int their_pov = -g->st_score;
        char sc2[64];
        fmt_score(their_pov, g->st_mate, g->st_mate_in, sc2, sizeof sc2);
        if (g->stats_valid) {
            snprintf(reply, sizeof reply,
                     "My engine's last look (depth %d): %s from your side, %s from mine.",
                     g->st_depth, sc2, sc);
        } else {
            snprintf(reply, sizeof reply, "Haven't searched yet — ask after my first move!");
        }
        post_chat(g, room, reply);
    } else if (strcmp(cmd, "togglehelp") == 0) {
        g->help_on = !g->help_on;
        if (g->help_on) {
            snprintf(reply, sizeof reply,
                     "Annotations ON! I'll chime in after your moves — blunders, mistakes, brilliances and all. (!togglehelp to hush me.)");
        } else {
            snprintf(reply, sizeof reply,
                     "Annotations off — going quiet. Good luck!");
        }
        post_chat(g, room, reply);
        if (g->help_on) {
            /* make sure a pre-analysis exists for the current position */
            if (g->board.side != g->my_color) start_pre_analysis(g);
        }
    } else if (strcmp(cmd, "help") == 0 || strcmp(cmd, "commands") == 0) {
        snprintf(reply, sizeof reply,
                 "Commands: !nps (my search stats), !eval (engine eval), "
                 "!togglehelp (blunder/brilliant commentary), !ping, !about.");
        post_chat(g, room, reply);
    } else if (strcmp(cmd, "ping") == 0) {
        snprintf(reply, sizeof reply,
                 "pong — node '%s' here, %d game(s) running on this machine.",
                 g_cfg.salmon.node_id, atomic_load(&g_games_active));
        post_chat(g, room, reply);
    } else if (strcmp(cmd, "about") == 0) {
        snprintf(reply, sizeof reply,
                 "%s %s — C, ZeroMQ-meshed, no NNUE. Powered by SalmonEngine "
                 "with lichess-bot-compatible config and online books.",
                 BOT_NAME, BOT_VERSION);
        post_chat(g, room, reply);
    }
    /* (a reply was posted — if one of the branches matched) */
    if (reply[0]) g->last_chat_reply_ms = now;
}

/* ── game thread main loop ──────────────────────────────────────── */

void *game_thread(void *arg) {
    GameCtx *gc = (GameCtx *)arg;
    atomic_fetch_add(&g_games_active, 1);

    Game g;
    memset(&g, 0, sizeof g);
    g.ctx = gc;
    snprintf(g.game_id, sizeof g.game_id, "%s", gc->game_id);
    g.help_on = g_cfg.salmon.annotate_default;
    g.started_ms = now_ms();
    g.last_state_ms = now_ms();
    stat_acquire(&g);

    /* engine */
    g.eng = engine_spawn();
    if (!g.eng) {
        LOGE("[%s] no engine — bailing", g.game_id);
        stat_release(&g);
        atomic_fetch_sub(&g_games_active, 1);
        atomic_store(&gc->done, true);
        return NULL;
    }

    /* game stream with reconnect */
    char path[96];
    snprintf(path, sizeof path, "/api/bot/game/stream/%s", g.game_id);
    int attempts = 0;
    for (;;) {
        g.hs = lichess_stream_open(path);
        if (g.hs) break;
        if (++attempts > 5 || atomic_load(&gc->stop)) {
            LOGE("[%s] cannot open game stream", g.game_id);
            stat_release(&g);
            engine_destroy(g.eng);
            atomic_fetch_sub(&g_games_active, 1);
            atomic_store(&gc->done, true);
            return NULL;
        }
        msleep(2000);
    }

    char line[65536];
    int  reconnects = 0;

    while (!atomic_load(&gc->stop) && !g.over) {
        int n = http_stream_getline(g.hs, line, sizeof line, 200);
        if (n == 0) {
            /* idle tick: drain async engine output, run activity timers */
            if (g.eng) drain_engine(&g);
            check_activity_timers(&g);
            check_correspondence_disconnect(&g);
            continue;
        }
        if (n < 0) {
            /* stream died: game over closes the stream too */
            int st = http_stream_last_status(g.hs);
            if (st == 404) {
                LOGW("[%s] game stream gone (HTTP 404) — closing", g.game_id);
                g.over = true;
                snprintf(g.final_status, sizeof g.final_status, "aborted");
                break;
            }
            if (st == 401 || st == 403) {
                LOGE("[%s] game stream auth error (HTTP %d) — closing",
                     g.game_id, st);
                g.over = true;
                snprintf(g.final_status, sizeof g.final_status, "aborted");
                break;
            }
            if (++reconnects > 10) break;
            LOGW("[%s] game stream dropped%s — reconnecting (try %d/10)",
                 g.game_id, st ? " (network error)" : "",
                 reconnects);
            http_stream_close(g.hs);
            g.hs = NULL;
            msleep(2000);
            g.hs = lichess_stream_open(path);
            if (!g.hs) continue;
            continue;
        }
        if (!line[0]) continue;

        JVal *j = json_parse(line);
        if (!j) { LOGW("[%s] bad stream line: %.60s", g.game_id, line); continue; }
        const char *t = j_gets(j, "type");
        if (strcmp(t ? t : "", "gameFull") == 0) {
            if (g.greeted || g.current_ply > 0) {
                /* reconnect: just resync via state */
                JVal *state = j_get(j, "state");
                if (state) {
                    g.current_ply = 0;
                    g.submitted_plies = 0;
                    g.moves_uci[0] = '\0';
                    handle_game_state(&g, state);
                }
            } else {
                handle_game_full(&g, j);
            }
        } else if (strcmp(t ? t : "", "gameState") == 0) {
            handle_game_state(&g, j);
        } else if (strcmp(t ? t : "", "chatLine") == 0) {
            handle_chat(&g, j);
        } else if (strcmp(t ? t : "", "opponentGone") == 0) {
            LOGI("[%s] opponent gone", g.game_id);
        }
        json_free(j);
    }

    /* wind down: goodbye chat (player + spectator, upstream behaviour) */
    if (strcmp(g.final_status, "aborted") != 0) {
        char gg[256], gg_spec[256];
        greet_substitute(g_cfg.greeting.goodbye, g.my_name, g.opp_name,
                         gg, sizeof gg);
        greet_substitute(g_cfg.greeting.goodbye_spectators, g.my_name, g.opp_name,
                         gg_spec, sizeof gg_spec);
        if (g.greeted) {
            if (gg[0]) post_chat(&g, "player", gg);
            if (gg_spec[0]) post_chat(&g, "spectator", gg_spec);
        }
        if (g_cfg.salmon.summary_on_finish && g.ever_annotated) {
            char sum[256];
            snprintf(sum, sizeof sum,
                     "My unofficial scoreboard: %d brilliant, %d best, %d excellent, "
                     "%d inaccuracy, %d mistake, %d blunder. gg!",
                     g.n_brill, g.n_best, g.n_excel, g.n_inac, g.n_mist, g.n_blund);
            post_chat(&g, "player", sum);
        }
    }
    save_pgn_record(&g);

    stat_release(&g);
    http_stream_close(g.hs);
    engine_destroy(g.eng);
    atomic_fetch_sub(&g_games_active, 1);
    atomic_store(&gc->done, true);
    LOGI("[%s] game thread done (%s)", g.game_id,
         g.final_status[0] ? g.final_status : "stream end");
    return NULL;
}
