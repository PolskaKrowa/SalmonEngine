/* main.c — SalmonBot entry: lichess-bot-compatible config, ZeroMQ mesh,
 * lichess event stream, upstream challenge filtering/queueing, game
 * partitioning across machines, correspondence checkin and matchmaking.
 *
 * Threads:
 *   main          — mesh polling, heartbeats, leader election, challenge
 *                   queue acceptance, dispatch, checkin/matchmaking timers
 *   event thread  — lichess /api/bot/account/stream (run by the LEADER);
 *                   challenges filtered inline, gameStart/gameFinish queued
 *   game threads  — one per assigned game (game.c)
 *
 * Challenge filtering mirrors lichess-bot's lib/model.py exactly (decline
 * reasons included); challenges are queued and accepted as capacity frees,
 * like upstream's accept_challenges().
 */
#include "bot.h"

/* ─────────────────────────────────────────────────────────────────── */
/* challenge bookkeeping (leader only) */

typedef struct {
    char id[16];
    char user[64];
    bool is_bot;
} ActiveGame;
static ActiveGame g_active[128];      /* accepted/started games of the account */
static int         g_active_n = 0;

static int active_find(const char *id) {
    for (int i = 0; i < g_active_n; i++)
        if (strcmp(g_active[i].id, id) == 0) return i;
    return -1;
}
static void active_add(const char *id, const char *user, bool is_bot) {
    if (g_active_n >= 128 || active_find(id) >= 0) return;
    snprintf(g_active[g_active_n].id, 16, "%s", id);
    snprintf(g_active[g_active_n].user, 64, "%s", user ? user : "");
    g_active[g_active_n].is_bot = is_bot;
    g_active_n++;
}
static void active_remove(const char *id) {
    int i = active_find(id);
    if (i < 0) return;
    memmove(&g_active[i], &g_active[i + 1],
            (size_t)(g_active_n - i - 1) * sizeof g_active[0]);
    g_active_n--;
}
static int count_games_vs(const char *user) {
    int n = 0;
    for (int i = 0; i < g_active_n; i++)
        if (user && strcmp(g_active[i].user, user) == 0) n++;
    return n;
}
static int count_bot_games(void) {
    int n = 0;
    for (int i = 0; i < g_active_n; i++)
        if (g_active[i].is_bot) n++;
    return n;
}

/* ── dispatch table: game ids we know about (main thread only) ──── */

typedef enum { DS_PENDING_REMOTE, DS_LOCAL, DS_REMOTE, DS_DONE } DState;
typedef struct {
    char   id[16];
    DState st;
    long   deadline;      /* for PENDING_REMOTE */
} DEntry;
static DEntry g_disp[64];
static int    g_disp_n = 0;

static DEntry *disp_find(const char *id) {
    for (int i = 0; i < g_disp_n; i++)
        if (strcmp(g_disp[i].id, id) == 0) return &g_disp[i];
    return NULL;
}
static void disp_add(const char *id, DState st) {
    if (g_disp_n >= 64) return;
    snprintf(g_disp[g_disp_n].id, sizeof g_disp[g_disp_n].id, "%s", id);
    g_disp[g_disp_n].st = st;
    g_disp[g_disp_n].deadline = 0;
    g_disp_n++;
}
static void disp_remove(const char *id) {
    for (int i = 0; i < g_disp_n; i++)
        if (strcmp(g_disp[i].id, id) == 0) {
            memmove(&g_disp[i], &g_disp[i + 1],
                    (size_t)(g_disp_n - i - 1) * sizeof g_disp[0]);
            g_disp_n--;
            return;
        }
}

/* ── event queue (event thread -> main) ───────────────────────── */

typedef enum { EV_GAME_START, EV_GAME_FINISH, EV_CHALLENGE_DECLINED } EKind;
typedef struct {
    EKind k;
    char  id[16];
    char  user[64];
    char  reason[32];
} Ev;
static Ev     g_evq[64];
static int    g_evq_n = 0;
static pthread_mutex_t g_evq_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_evq_cv  = PTHREAD_COND_INITIALIZER;

static void ev_push(EKind k, const char *id, const char *user, const char *reason) {
    pthread_mutex_lock(&g_evq_mtx);
    if (g_evq_n < 64) {
        g_evq[g_evq_n].k = k;
        snprintf(g_evq[g_evq_n].id, sizeof g_evq[g_evq_n].id, "%s", id ? id : "");
        snprintf(g_evq[g_evq_n].user, sizeof g_evq[g_evq_n].user, "%s", user ? user : "");
        snprintf(g_evq[g_evq_n].reason, sizeof g_evq[g_evq_n].reason, "%s", reason ? reason : "");
        g_evq_n++;
    }
    pthread_cond_signal(&g_evq_cv);
    pthread_mutex_unlock(&g_evq_mtx);
}

/* ─────────────────────────────────────────────────────────────────── */
/* challenge filtering — mirrors lichess-bot's model.py is_supported() */

typedef struct {
    const char *id;
    bool  rated;
    const char *variant;       /* key */
    const char *speed;        /* ultraBullet..correspondence */
    const char *perf_name;
    double base, inc, days;    /* timeControl fields */
    bool  has_clock;          /* base/inc present */
    bool  has_days;
    const char *challenger_name;
    const char *challenger_title;
    double challenger_rating;
    bool  challenger_is_bot;
} ChallengeInfo;

static bool in_list(const char *s, char const arr[][24], int n) {
    for (int i = 0; i < n; i++)
        if (s && strcasecmp(arr[i], s) == 0) return true;
    return false;
}

static bool mode_ok(bool rated) {
    const ChallengeCfg *cfg = &g_cfg.challenge;
    return in_list(rated ? "rated" : "casual", cfg->modes, cfg->n_modes);
}

static bool time_control_ok(const ChallengeInfo *c) {
    const ChallengeCfg *cfg = &g_cfg.challenge;
    if (!in_list(c->speed, cfg->time_controls, cfg->n_time_controls))
        return false;

    int inc_min = cfg->min_increment;
    if (c->challenger_is_bot && !strcmp(c->speed, "bullet") &&
        cfg->bullet_requires_increment)
        inc_min = inc_min < 1 ? 1 : inc_min;

    if (c->has_clock)
        return inc_min <= c->inc && c->inc <= cfg->max_increment &&
               cfg->min_base <= c->base && c->base <= cfg->max_base;
    if (c->has_days)
        return cfg->min_days <= c->days && c->days <= cfg->max_days;
    return isinf(cfg->max_days);   /* unlimited game */
}

static bool rating_ok(const ChallengeInfo *c) {
    const ChallengeCfg *cfg = &g_cfg.challenge;
    if (c->challenger_rating <= 0) return true;    /* provisional/unknown */
    int lo = cfg->min_rating, hi = cfg->max_rating;
    if (cfg->rating_difference > 0) {
        int my = cfg_perf_rating(c->perf_name);
        if (my > 0) {
            if (my - cfg->rating_difference > lo) lo = my - cfg->rating_difference;
            if (my + cfg->rating_difference < hi) hi = my + cfg->rating_difference;
        }
    }
    return lo <= c->challenger_rating && c->challenger_rating <= hi;
}

/* returns the decline reason, or NULL to accept/queue */
static const char *challenge_filter(const ChallengeInfo *c) {
    const ChallengeCfg *cfg = &g_cfg.challenge;

    /* noBot / onlyBot */
    if (!cfg->accept_bot && c->challenger_is_bot) return "noBot";
    if (cfg->only_bot && !c->challenger_is_bot)   return "onlyBot";
    /* time control */
    if (!time_control_ok(c))                      return "timeControl";
    /* variant */
    if (!in_list(c->variant, cfg->variants, cfg->n_variants)) return "variant";
    /* mode */
    if (!mode_ok(c->rated)) return c->rated ? "casual" : "rated";
    /* rating */
    if (!rating_ok(c))                             return "generic";
    /* block / allow lists */
    for (int i = 0; i < cfg->n_block_list; i++)
        if (c->challenger_name && strcasecmp(cfg->block_list[i], c->challenger_name) == 0)
            return "generic";
    if (cfg->n_allow_list > 0 && c->challenger_name) {
        bool allowed = false;
        for (int i = 0; i < cfg->n_allow_list; i++)
            if (strcasecmp(cfg->allow_list[i], c->challenger_name) == 0)
                allowed = true;
        if (!allowed) return "generic";
    }
    /* max simultaneous games with this user (active + queued games) */
    if (c->challenger_is_bot &&
        count_games_vs(c->challenger_name) >= cfg->max_simultaneous_games_per_user)
        return "later";
    return NULL;
}

/* ── pending challenge queue (upstream: queue, accept on capacity) ── */

typedef struct {
    char id[16];
    char user[64];
    bool is_bot;
    int  score;        /* for sort_by best: rating + rated/title bonus */
} PendingChallenge;
static PendingChallenge g_chq[32];
static int              g_chq_n = 0;

static int challenge_score(const ChallengeInfo *c) {
    int s = (int)(c->challenger_rating > 0 ? c->challenger_rating : 0);
    if (c->rated) s += 200;
    if (c->challenger_title && strcmp(c->challenger_title, "BOT") != 0) s += 200;
    return s;
}

static void queue_push(const ChallengeInfo *c) {
    if (g_chq_n >= 32) return;
    snprintf(g_chq[g_chq_n].id, 16, "%s", c->id);
    snprintf(g_chq[g_chq_n].user, 64, "%s", c->challenger_name ? c->challenger_name : "");
    g_chq[g_chq_n].is_bot = c->challenger_is_bot;
    g_chq[g_chq_n].score = challenge_score(c);
    g_chq_n++;

    const ChallengeCfg *cfg = &g_cfg.challenge;
    if (!strcmp(cfg->sort_by, "best")) {
        /* insertion sort by score desc */
        for (int i = g_chq_n - 1; i > 0; i--) {
            if (g_chq[i].score > g_chq[i-1].score) {
                PendingChallenge t = g_chq[i]; g_chq[i] = g_chq[i-1]; g_chq[i-1] = t;
            } else break;
        }
    }
    /* preference: humans or bots first */
    if (strcmp(cfg->preference, "none") != 0) {
        bool bots_first = !strcmp(cfg->preference, "bot");
        /* stable partition to the front */
        PendingChallenge tmp[32];
        int n = 0, na = 0;
        for (int i = 0; i < g_chq_n; i++) {
            if (g_chq[i].is_bot == bots_first) tmp[n++] = g_chq[i];
        }
        for (int i = 0; i < g_chq_n; i++) {
            if (g_chq[i].is_bot != bots_first) tmp[n++] = g_chq[i];
        }
        (void)na;
        memcpy(g_chq, tmp, sizeof(PendingChallenge) * (size_t)g_chq_n);
    }
}

static void challenge_queue_remove(const char *id) {
    for (int i = 0; i < g_chq_n; i++)
        if (strcmp(g_chq[i].id, id) == 0) {
            memmove(&g_chq[i], &g_chq[i + 1],
                    (size_t)(g_chq_n - i - 1) * sizeof g_chq[0]);
            g_chq_n--;
            return;
        }
}

/* total games this account is running right now (local + peer) */
static int total_active_games(void) {
    return g_active_n;
}

static void accept_challenges(void) {
    /* accept while the account has capacity (upstream accept_challenges) */
    int concurrency = g_cfg.challenge.concurrency;
    int reserved = g_cfg.challenge.games_reserved_for_humans;
    if (reserved > concurrency) reserved = concurrency;
    int max_bot_games = concurrency - reserved;

    while (g_chq_n > 0) {
        if (total_active_games() >= concurrency) break;
        PendingChallenge *ch = &g_chq[0];
        if (ch->is_bot && count_bot_games() >= max_bot_games) break;

        char path[96];
        snprintf(path, sizeof path, "/api/challenge/%s/accept", ch->id);
        int code = lichess_post(path, NULL);
        if (code == 200 || code == 404) {
            /* 404: challenge vanished; either way it's out of the queue */
            if (code == 200)
                LOGI("accepted challenge %s from %s", ch->id, ch->user);
            active_add(ch->id, ch->user, ch->is_bot);
            challenge_queue_remove(ch->id);
        } else {
            break;   /* transient failure: try again next tick */
        }
    }
}

/* ─────────────────────────────────────────────────────────────────── */
/* event stream thread (leader only) */

static atomic_bool g_ev_running = false;
static atomic_bool g_ev_stop    = false;
static pthread_t   g_ev_th;

static void challenge_decide(JVal *challenge) {
    const char *id   = j_gets(challenge, "id");
    const char *stat = j_gets(challenge, "status");
    if (!id) return;
    if (stat && strcmp(stat, "created") != 0) return;   /* already gone */

    JVal *challenger = j_get(challenge, "challenger");
    const char *title = challenger ? j_gets(challenger, "title") : NULL;
    double rating     = challenger ? j_getn(challenger, "rating") : 0;
    const char *cname = challenger ? j_gets(challenger, "name") : NULL;
    JVal *variant    = j_get(challenge, "variant");
    const char *variant_key = variant ? j_gets(variant, "key") : NULL;
    JVal *tc = j_get(challenge, "timeControl");
    const char *tc_type = tc ? j_gets(tc, "type") : NULL;
    double limit = tc ? j_getn(tc, "limit") : 0;
    double inc    = tc ? j_getn(tc, "increment") : 0;
    double days   = tc ? j_getn(tc, "daysPerTurn") : 0;
    bool  rated  = j_getb(challenge, "rated");
    const char *speed = j_gets(challenge, "speed");
    JVal *perf = j_get(challenge, "perf");
    const char *perf_name = perf ? j_gets(perf, "name") : NULL;

    ChallengeInfo c = {
        .id = id,
        .rated = rated,
        .variant = variant_key,
        .speed = speed,
        .perf_name = perf_name,
        .base = limit, .inc = inc, .days = days,
        .has_clock = tc_type && !strcmp(tc_type, "clock") && (limit > 0 || inc > 0),
        .has_days  = tc_type && !strcmp(tc_type, "correspondence"),
        .challenger_name = cname,
        .challenger_title = title,
        .challenger_rating = rating,
        .challenger_is_bot = (title && strcmp(title, "BOT") == 0),
    };
    if (tc_type && !strcmp(tc_type, "unlimited"))
        { c.has_clock = false; c.has_days = false; }

    const char *reason = challenge_filter(&c);
    if (reason) {
        char path[128];
        snprintf(path, sizeof path, "/api/challenge/%s/decline", id);
        char f[64];
        snprintf(f, sizeof f, "reason=%s", reason);
        char *fields[2] = { f, NULL };
        int code = lichess_post(path, fields);
        LOGI("declined challenge %s from %s (%s) -> HTTP %d",
             id, cname ? cname : "?", reason, code);
        return;
    }

    /* supported: queue it; accepted once capacity frees */
    queue_push(&c);
    LOGI("queued challenge %s from %s (%s %s)", id, cname ? cname : "?",
         rated ? "rated" : "casual", speed ? speed : "?");
}

static void *event_thread(void *arg) {
    (void)arg;
    atomic_store(&g_ev_stop, false);
    int  backoff     = 0;      /* extra reconnect delay, grows to 30s */
    int  quick_drops = 0;      /* consecutive streams that died <8s after open */
    long opened_ms   = 0;

    while (!atomic_load(&g_ev_stop) && !g_stop) {
        /* lichess's event stream endpoint: GET /api/stream/event.
         * (NOT /api/bot/account/stream — that path does not exist upstream;
         * it 404s and made the bot loop "open -> dropped" forever.) */
        HttpStream *hs = lichess_stream_open("/api/stream/event");
        if (!hs) {
            msleep(3000);
            continue;
        }
        backoff = 0;
        opened_ms = now_ms();
        LOGI("event stream open");
        char line[65536];
        while (!atomic_load(&g_ev_stop) && !g_stop) {
            int n = http_stream_getline(hs, line, sizeof line, 500);
            if (n == 0) continue;
            if (n < 0) break;              /* stream dropped */
            if (!line[0]) continue;

            JVal *j = json_parse(line);
            if (!j) continue;
            const char *err = j_gets(j, "error");
            const char *t = j_gets(j, "type");
            if (err && !t)
                LOGW("event stream: server error response: %s", err);
            if (strcmp(t ? t : "", "challenge") == 0) {
                JVal *ch = j_get(j, "challenge");
                if (ch) challenge_decide(ch);
            } else if (strcmp(t ? t : "", "gameStart") == 0) {
                JVal *gm = j_get(j, "game");
                const char *id = gm ? j_gets(gm, "id") : NULL;
                if (id) ev_push(EV_GAME_START, id, NULL, NULL);
            } else if (strcmp(t ? t : "", "gameFinish") == 0) {
                JVal *gm = j_get(j, "game");
                const char *id = gm ? j_gets(gm, "id") : NULL;
                if (id) ev_push(EV_GAME_FINISH, id, NULL, NULL);
            } else if (strcmp(t ? t : "", "challengeCanceled") == 0) {
                JVal *ch = j_get(j, "challenge");
                const char *id = ch ? j_gets(ch, "id") : NULL;
                if (id) {
                    challenge_queue_remove(id);
                    active_remove(id);
                    LOGI("challenge %s canceled", id);
                }
            } else if (strcmp(t ? t : "", "challengeDeclined") == 0) {
                JVal *ch = j_get(j, "challenge");
                JVal *opp = ch ? j_get(ch, "destUser") : NULL;
                const char *user = opp ? j_gets(opp, "name") : NULL;
                const char *reason = ch ? j_gets(ch, "declineReasonKey") : NULL;
                ev_push(EV_CHALLENGE_DECLINED, NULL, user ? user : "", reason ? reason : "");
            }
            json_free(j);
        }

        if (atomic_load(&g_ev_stop) || g_stop) {
            /* deliberate shutdown / leadership step-down: not a drop */
            http_stream_close(hs);
            break;
        }

        int  status  = http_stream_last_status(hs);
        long life_s   = (now_ms() - opened_ms) / 1000;
        http_stream_close(hs);

        char stbuf[40];
        if (status) snprintf(stbuf, sizeof stbuf, "HTTP %d", status);
        else snprintf(stbuf, sizeof stbuf, "no HTTP response (network error?)");

        int wait_s;
        if (status == 401 || status == 403) {
            LOGE("event stream rejected (%s) — token invalid/expired or missing "
                 "'bot:play' scope; retrying in 60s", stbuf);
            wait_s = 60;
        } else if (status == 429) {
            LOGW("event stream rate-limited (%s) — lichess throttles this endpoint "
                 "when reconnects are frequent; backing off 120s", stbuf);
            wait_s = 120;
        } else {
            wait_s = 3 + backoff;
            if (backoff < 30) backoff++;
            LOGW("event stream dropped after %lds (%s); reconnect in %ds",
                 life_s, stbuf, wait_s);
            if (life_s < 8) {
                if (++quick_drops >= 3)
                    LOGW("event stream keeps dying within seconds — lichess allows "
                         "one event stream per account: check that no other "
                         "salmonbot instance (or both mesh nodes thinking they are "
                         "leader) opens the same account's stream");
            } else {
                quick_drops = 0;
            }
        }
        msleep(wait_s * 1000);
    }
    atomic_store(&g_ev_running, false);
    return NULL;
}

static void event_thread_start(void) {
    if (atomic_load(&g_ev_running)) return;
    atomic_store(&g_ev_running, true);
    pthread_create(&g_ev_th, NULL, event_thread, NULL);
    LOGI("event stream thread started (leader)");
}
static void event_thread_stop(void) {
    if (!atomic_load(&g_ev_running)) return;
    atomic_store(&g_ev_stop, true);
    pthread_join(g_ev_th, NULL);
    atomic_store(&g_ev_running, false);
    LOGI("event stream thread stopped");
}

/* ─────────────────────────────────────────────────────────────────── */
/* game dispatch (main thread) */

static void on_mesh_assign(const char *game_id) {
    /* peer (leader) assigned this game to us */
    DEntry *e = disp_find(game_id);
    if (game_is_active(game_id) || (e && e->st == DS_LOCAL)) {
        mesh_send_ack(game_id, true);     /* we already have it */
        return;
    }
    if (game_active_count() >= g_cfg.salmon.max_games_per_node) {
        LOGI("assign %s refused (full)", game_id);
        mesh_send_ack(game_id, false);
        return;
    }
    if (game_spawn(game_id)) {
        if (!e) disp_add(game_id, DS_LOCAL);
        else e->st = DS_LOCAL;
        mesh_send_ack(game_id, true);
        LOGI("game %s: taken from peer assign", game_id);
    } else {
        mesh_send_ack(game_id, false);
    }
}

static void on_game_done(const char *game_id) {
    DEntry *e = disp_find(game_id);
    if (e && e->st != DS_PENDING_REMOTE) disp_remove(game_id);
    else if (e) e->st = DS_DONE;   /* pending will be cleaned by timeout */
    LOGI("game %s finished locally", game_id);
}

static void dispatch_game_start(const char *id, const char *user, bool is_bot) {
    if (active_find(id) < 0 && user) active_add(id, user, is_bot);
    DEntry *e = disp_find(id);
    if (e) return;   /* duplicate event */

    int my_load = game_active_count();

    if (g_cfg.salmon.partition && mesh_peer_available()) {
        int peer_load = mesh_peer_load();
        if (peer_load < my_load && peer_load < mesh_peer_max()) {
            if (mesh_send_assign(id)) {
                disp_add(id, DS_PENDING_REMOTE);
                DEntry *pe = disp_find(id);
                pe->deadline = now_ms() + 4000;
                LOGI("game %s: assigned to peer '%s' (load %d vs %d)",
                     id, g_mesh.peer_id, peer_load, my_load);
                return;
            }
        }
    }

    if (my_load >= g_cfg.salmon.max_games_per_node) {
        LOGW("game %s: local node full (%d games) — ignoring game", id, my_load);
        disp_add(id, DS_DONE);
        return;
    }
    if (game_spawn(id)) {
        disp_add(id, DS_LOCAL);
        LOGI("game %s: playing locally", id);
    }
}

/* ─────────────────────────────────────────────────────────────────── */
/* correspondence checkin: rescan /api/account/playing periodically      */

static void scan_ongoing_games(void) {
    char body[65536];
    int code = lichess_get("/api/account/playing", body, sizeof body);
    if (code != 200) {
        LOGW("checkin: /api/account/playing -> HTTP %d", code);
        return;
    }
    JVal *j = json_parse(body);
    if (!j) return;
    JVal *now_playing = j_get(j, "nowPlaying");
    if (now_playing && now_playing->t == JT_ARR) {
        for (JVal *g = now_playing->child; g; g = g->next) {
            const char *gid = j_gets(g, "gameId");
            if (!gid) continue;
            if (active_find(gid) >= 0 || disp_find(gid)) continue;
            JVal *opp = j_get(g, "opponent");
            const char *ouser = opp ? j_gets(opp, "username") : "";
            char speed[24] = "";
            snprintf(speed, sizeof speed, "%s", j_gets(g, "speed") ? j_gets(g, "speed") : "");
            bool is_corr = !strcmp(speed, "correspondence");
            /* (re-)join a game this node is not aware of: covers startup,
             * crash-recovery and correspondence checkin */
            dispatch_game_start(gid, ouser, false);
            LOGI("checkin: resuming game %s (%s)", gid, is_corr ? "correspondence" : "active");
        }
    }
    json_free(j);
}

/* ─────────────────────────────────────────────────────────────────── */
/* matchmaking (challenge other bots when idle)                         */

static long g_last_matchmaking_ms = 0;

static void matchmaking_tick(void) {
    MatchmakingCfg *m = &g_cfg.matchmaking;
    if (!m->allow_matchmaking) return;
    if (g_active_n > 0 && !m->allow_during_games) return;
    if (g_chq_n > 0) return;                    /* pending inbound */

    long idle_needed = (long)m->challenge_timeout * 60 * 1000;
    long now = now_ms();
    if (g_last_matchmaking_ms == 0) { g_last_matchmaking_ms = now; return; }
    if (now - g_last_matchmaking_ms < idle_needed) return;

    /* pick a random online bot: GET /api/bot/online?nb=512 — NDJSON,
     * one user object per line (the old /api/bot/users path is not real) */
    char body[262144];
    int code = lichess_get("/api/bot/online?nb=512", body, sizeof body);
    if (code != 200) { LOGW("matchmaking: /api/bot/online -> HTTP %d", code); return; }

    JVal *bots[512];
    int n_bots = 0;
    for (char *p = body; *p && n_bots < 512; ) {
        char *nl = strchr(p, '\n');
        if (nl) *nl = '\0';
        str_trim(p);
        if (*p) {
            JVal *b = json_parse(p);
            if (b) bots[n_bots++] = b;
        }
        if (!nl) break;
        p = nl + 1;
    }

    /* my rating for the chosen perf (approximate with blitz) */
    int my_rating = cfg_perf_rating("blitz");
    if (my_rating < 0) my_rating = 1500;

    int tries = 0;
    while (tries++ < 10 && n_bots > 0) {
        JVal *b = bots[rand() % n_bots];
        const char *uname = j_gets(b, "username");
        if (!uname || !uname[0]) continue;
        if (g_my_username[0] && strcasecmp(uname, g_my_username) == 0) continue;
        bool blocked = false;
        for (int k = 0; k < m->n_block_list; k++)
            if (strcasecmp(m->block_list[k], uname) == 0) blocked = true;
        if (blocked) continue;
        JVal *perfs = j_get(b, "perfs");
        JVal *bl = perfs ? j_get(perfs, "blitz") : NULL;
        double r = bl ? j_getn(bl, "rating") : 0;
        if (r <= 0) continue;
        if (m->opponent_rating_difference > 0 &&
            fabs(r - my_rating) > m->opponent_rating_difference) continue;
        if (r < m->opponent_min_rating || r > m->opponent_max_rating) continue;

        /* build the challenge */
        char path[96];
        snprintf(path, sizeof path, "/api/challenge/%s", uname);
        int it = m->n_initial_time > 0 ? m->initial_time[rand() % m->n_initial_time] : 60;
        int ic = m->n_increment > 0    ? m->increment[rand() % m->n_increment] : 1;
        bool rated = !strcmp(m->challenge_mode, "random")
                     ? (rand() % 2 == 0)
                     : !strcmp(m->challenge_mode, "rated");
        char f_var[32], f_rated[16], f_lim[32], f_inc[32];
        snprintf(f_var, sizeof f_var, "variant=standard");
        snprintf(f_rated, sizeof f_rated, "rated=%s", rated ? "true" : "false");
        snprintf(f_lim, sizeof f_lim, "clock.limit=%d", it);
        snprintf(f_inc, sizeof f_inc, "clock.increment=%d", ic);
        char *fields[5] = { f_var, f_rated, f_lim, f_inc, NULL };
        int rc = lichess_post(path, fields);
        LOGI("matchmaking: challenged %s (%d+%d, %s) -> HTTP %d",
             uname, it, ic, rated ? "rated" : "casual", rc);
        break;
    }
    for (int i = 0; i < n_bots; i++) json_free(bots[i]);
    g_last_matchmaking_ms = now;
}

/* ─────────────────────────────────────────────────────────────────── */
/* profile / upgrade */

static bool fetch_my_profile(bool *is_bot, bool *auth_rejected) {
    char body[8192];
    *auth_rejected = false;
    int code = lichess_get("/api/account", body, sizeof body);
    if (code == 200) {
        JVal *j = json_parse(body);
        if (j) {
            const char *u = j_gets(j, "username");
            const char *i = j_gets(j, "id");
            const char *t = j_gets(j, "title");
            if (u) snprintf(g_my_username, sizeof g_my_username, "%s", u);
            if (i) snprintf(g_cfg.my_user_id, sizeof g_cfg.my_user_id, "%s", i);
            JVal *perfs = j_get(j, "perfs");
            if (perfs && perfs->t == JT_OBJ) {
                int n = 0;
                for (JVal *p = perfs->child; p && n < 8; p = p->next) {
                    if (!p->key) continue;
                    snprintf(g_cfg.perf_names[n], sizeof g_cfg.perf_names[n], "%s", p->key);
                    g_cfg.perf_ratings[n++] = (int)j_getn(perfs, p->key);
                }
            }
            *is_bot = (t && strcmp(t, "BOT") == 0);
            json_free(j);
            LOGI("logged in as '%s' (%s)", g_my_username, *is_bot ? "BOT" : "human?");
            return true;
        }
    }
    if (code == 401 || code == 403) {
        *auth_rejected = true;
        LOGE("lichess rejected the token (HTTP %d) — check the token in "
             "config.yml and its scopes (needs bot:play)", code);
        return false;
    }
    LOGW("could not fetch profile (HTTP %d)", code);
    return false;
}

/* ─────────────────────────────────────────────────────────────────── */
/* main */

static void on_signal(int sig) {
    (void)sig;
    if (g_cfg.quit_after_all_games_finish && game_active_count() > 0) {
        /* first Ctrl-C: stop accepting, let games finish (second = force) */
        if (!g_stop) {
            LOGI("quitting after running games finish — press Ctrl-C again to force");
            g_stop = 2;    /* draining marker */
            return;
        }
    }
    g_stop = 1;
}

int main(int argc, char **argv) {
    const char *cfg_path = "config.yml";
    bool do_upgrade = false;
    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--config") || !strcmp(argv[i], "-c")) && i + 1 < argc)
            cfg_path = argv[++i];
        else if (!strcmp(argv[i], "--upgrade") || !strcmp(argv[i], "-u"))
            do_upgrade = true;
        else if (!strcmp(argv[i], "--help")) {
            printf("usage: salmonbot [--config config.yml] [--upgrade/-u]\n"
                   "       salmonbot --mesh-probe  [-c config.yml]   test TCP reachability\n"
                   "                                 of salmon.mesh_peer, then exit\n"
                   "  lichess-bot-compatible config (see config.yml.default)\n");
            return 0;
        }
    }

    char err[256];
    if (!cfg_load(cfg_path, err, sizeof err)) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }

    /* --mesh-probe: TCP-connect the configured mesh_peer, print a verdict,
     * exit — run it on BOTH machines to test both directions */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mesh-probe") || !strcmp(argv[i], "-p")) {
            char desc[512], res[64];
            int st = mesh_probe_peer(desc, sizeof desc, res, sizeof res);
            printf("mesh-peer probe\n");
            printf("  mesh_peer: %s\n", g_cfg.salmon.mesh_peer[0] ? g_cfg.salmon.mesh_peer
                   : "(not set — solo node)");
            printf("  resolved:  %s\n", res[0] ? res : "(n/a)");
            printf("  result:    %s\n", desc);
            if (st == 0)
                printf("  PASS — the peer's ROUTER port is reachable from here;\n"
                       "  if heartbeats still don't flow, run this on the OTHER\n"
                       "  machine too and check its mesh_listen port matches\n");
            else
                printf("  FAIL — fix this before expecting mesh heartbeats;\n"
                       "  run this same command on the other machine and verify\n"
                       "  the firewall opens the port in BOTH directions\n");
            return st == 0 ? 0 : 1;
        }
    }

    /* --check-config: parse, print the resolved settings, exit */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--check-config") || !strcmp(argv[i], "-t")) {
            ChallengeCfg *c = &g_cfg.challenge;
            EngineCfg *e = &g_cfg.engine;
            printf("config OK: %s\n", cfg_path);
            printf("  url=%s\n", g_cfg.url);
            printf("  engine dir=%s name=%s -> %s\n",
                   e->dir, e->name, cfg_engine_path());
            printf("  polyglot enabled=%d books=%d sel=%d norm=%d mw=%.1f depth=%d\n",
                   e->polyglot.enabled, e->polyglot.n_books, e->polyglot.selection,
                   e->polyglot.normalization, e->polyglot.min_weight, e->polyglot.max_depth);
            printf("  chessdb_book enabled=%d quality=%s min_time=%d max_time=%d\n",
                   e->online_moves.chessdb_book.enabled,
                   e->online_moves.chessdb_book.move_quality,
                   e->online_moves.chessdb_book.min_time,
                   e->online_moves.chessdb_book.max_time);
            printf("  cloud enabled=%d quality=%s\n",
                   e->online_moves.lichess_cloud_analysis.enabled,
                   e->online_moves.lichess_cloud_analysis.move_quality);
            printf("  explorer enabled=%d source=%s sort=%s min_games=%d\n",
                   e->online_moves.lichess_opening_explorer.enabled,
                   e->online_moves.lichess_opening_explorer.source,
                   e->online_moves.lichess_opening_explorer.sort,
                   e->online_moves.lichess_opening_explorer.min_games);
            printf("  online_egtb enabled=%d source=%s quality=%s pieces=%d\n",
                   e->online_moves.online_egtb.enabled,
                   e->online_moves.online_egtb.source,
                   e->online_moves.online_egtb.move_quality,
                   e->online_moves.online_egtb.max_pieces);
            printf("  out_of_book=%d retries=%d max_depth=%d\n",
                   e->online_moves.max_out_of_book_moves,
                   e->online_moves.max_retries, e->online_moves.max_depth);
            printf("  uci_options: %d\n", e->n_uci);
            for (int i2 = 0; i2 < e->n_uci; i2++)
                printf("    %s = %s\n", e->uci_key[i2], e->uci_val[i2]);
            printf("  resign=%d score=%d moves=%d draw=%d\n",
                   e->draw_or_resign.resign_enabled, e->draw_or_resign.resign_score,
                   e->draw_or_resign.resign_moves, e->draw_or_resign.offer_draw_enabled);
            printf("  abort_time=%d move_overhead=%d fake_think=%d rld=%d takebacks=%d\n",
                   g_cfg.abort_time, g_cfg.move_overhead, g_cfg.fake_think_time,
                   g_cfg.rate_limiting_delay, g_cfg.max_takebacks_accepted);
            printf("  corr move_time=%d checkin=%d disconnect=%d\n",
                   g_cfg.correspondence.move_time,
                   g_cfg.correspondence.checkin_period,
                   g_cfg.correspondence.disconnect_time);
            printf("  challenge conc=%d resv_humans=%d sort=%s pref=%s\n",
                   c->concurrency, c->games_reserved_for_humans, c->sort_by, c->preference);
            printf("    accept_bot=%d only_bot=%d base=%d..%d inc=%d..%d days=%.0f..%.0f\n",
                   c->accept_bot, c->only_bot, c->min_base, c->max_base,
                   c->min_increment, c->max_increment, c->min_days, c->max_days);
            printf("    variants(%d):", c->n_variants);
            for (int i2 = 0; i2 < c->n_variants; i2++) printf(" %s", c->variants[i2]);
            printf("\n    time_controls(%d):", c->n_time_controls);
            for (int i2 = 0; i2 < c->n_time_controls; i2++) printf(" %s", c->time_controls[i2]);
            printf("\n    modes(%d):", c->n_modes);
            for (int i2 = 0; i2 < c->n_modes; i2++) printf(" %s", c->modes[i2]);
            printf("\n    ratings=%d..%d diff=%d blocklist=%d allowlist=%d\n",
                   c->min_rating, c->max_rating, c->rating_difference,
                   c->n_block_list, c->n_allow_list);
            printf("  matchmaking=%d timeout=%d min_r=%d max_r=%d diff=%d mode=%s\n",
                   g_cfg.matchmaking.allow_matchmaking,
                   g_cfg.matchmaking.challenge_timeout,
                   g_cfg.matchmaking.opponent_min_rating,
                   g_cfg.matchmaking.opponent_max_rating,
                   g_cfg.matchmaking.opponent_rating_difference,
                   g_cfg.matchmaking.challenge_mode);
            printf("  salmon node=%s listen=%s peer=%s peer_id=%s partition=%d max/node=%d\n",
                   g_cfg.salmon.node_id, g_cfg.salmon.mesh_listen,
                   g_cfg.salmon.mesh_peer,
                   g_cfg.salmon.peer_id[0] ? g_cfg.salmon.peer_id : "(none)",
                   g_cfg.salmon.partition,
                   g_cfg.salmon.max_games_per_node);
            printf("  salmon endpoints: chessdb=%s\n"
                   "                  tablebase=%s\n"
                   "                  explorer=%s\n"
                   "                  cloud=%s\n",
                   g_cfg.salmon.chessdb_base, g_cfg.salmon.tablebase_base,
                   g_cfg.salmon.explorer_base, g_cfg.salmon.cloud_base);
            printf("  pgn_directory=%s\n", g_cfg.pgn_directory[0] ? g_cfg.pgn_directory : "(none)");
            return 0;
        }
    }

    signal(SIGINT,  on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    /* engine board tables for the SAN/UCI/FEN helpers */
    bitboard_init();
    board_init();
    srand((unsigned)time(NULL));

    LOGI("=== %s %s starting (node '%s', api %s, config %s) ===",
         BOT_NAME, BOT_VERSION, g_cfg.salmon.node_id, g_cfg.url, cfg_path);
    if (g_cfg.salmon.mesh_peer[0])
        LOGI("mesh: listen '%s' / peer '%s' / partition=%s",
             g_cfg.salmon.mesh_listen[0] ? g_cfg.salmon.mesh_listen : "(none)",
             g_cfg.salmon.mesh_peer,
             g_cfg.salmon.partition ? "on" : "off");
    {
        char desc[512];
        mesh_probe_peer(desc, sizeof desc, NULL, 0);
        if (g_cfg.salmon.mesh_peer[0])
            LOGI("mesh: peer probe: %s", desc);
    }
    if (g_cfg.salmon.mesh_peer[0] && g_cfg.salmon.peer_id[0] &&
        strcmp(g_cfg.salmon.node_id, g_cfg.salmon.peer_id) > 0)
        LOGI("mesh: fencing active — node '%s' outranks us, so we never "
             "self-elect leader while mesh_peer is set (protects the shared "
             "account's event stream from a split-brain war)",
             g_cfg.salmon.peer_id);

    bool is_bot = false, auth_rejected = false;
    if (!fetch_my_profile(&is_bot, &auth_rejected)) {
        if (auth_rejected)
            return 1;   /* loud error already logged */
        LOGW("continuing without profile (colour detection will guess)");
    }
    if (!is_bot) {
        if (do_upgrade) {
            int code = lichess_post("/api/bot/account/upgrade", NULL);
            LOGI("bot account upgrade -> HTTP %d", code);
            if (code == 200) is_bot = true;
        } else {
            fprintf(stderr,
                "account '%s' is not a BOT account; upgrade it once with:\n"
                "  salmonbot --upgrade -c config.yml\n"
                "(irreversible: the account can then only play bots)\n",
                g_my_username);
            return 1;
        }
    }

    cfg_books_init();     /* open polyglot books if configured */

    /* show the resolved online-book endpoints (config repair included) so
     * a misconfiguration is visible at startup instead of surfacing as
     * "curl: (3) No host part in the URL" mid-game */
    {
        const EngineCfg *e = &g_cfg.engine;
        if (e->online_moves.chessdb_book.enabled ||
            e->online_moves.online_egtb.enabled ||
            e->online_moves.lichess_cloud_analysis.enabled ||
            e->online_moves.lichess_opening_explorer.enabled) {
            LOGI("online books: chessdb=%s tablebase=%s explorer=%s cloud=%s",
                 g_cfg.salmon.chessdb_base, g_cfg.salmon.tablebase_base,
                 g_cfg.salmon.explorer_base, g_cfg.salmon.cloud_base);
        }
    }

    if (!mesh_init()) {
        LOGE("mesh init failed — running solo");
    }
    game_set_done_cb(on_game_done);
    mesh_set_assign_cb(on_mesh_assign);
    mesh_send_hb();           /* first heartbeat immediately: one RTT to elect */

    /* rejoin games that are already running on the account (startup HA) */
    scan_ongoing_games();

    long last_hb = now_ms();
    long boot = now_ms();
    long last_checkin = now_ms();
    bool was_leader = false;
    bool peer_was_avail = false;
    bool warned_no_peer = false;
    long last_mesh_log = now_ms();
    long last_probe = 0, last_probe_log = 0;
    int  probe_status = 42;      /* last probe status, for throttling */

    /* main loop */
    for (;;) {
        if (g_stop == 1) break;
        if (g_stop == 2) {   /* draining: no new games */
            if (game_active_count() == 0) break;
        }

        mesh_poll(200);

        /* heartbeats */
        if (now_ms() - last_hb > g_cfg.salmon.hb_interval_ms) {
            mesh_send_hb();
            last_hb = now_ms();
        }

        /* mesh peer state transitions + periodic status (observability) */
        if (g_cfg.salmon.mesh_peer[0]) {
            bool avail = mesh_peer_available();
            if (avail && !peer_was_avail)
                LOGI("mesh: peer '%s' is reachable (heartbeats flowing)",
                     g_mesh.peer_id[0] ? g_mesh.peer_id : "?");
            if (!avail && peer_was_avail)
                LOGW("mesh: peer '%s' unseen for %dms — treating as dead; "
                     "survivor takes over the games",
                     g_mesh.peer_id, g_cfg.salmon.peer_timeout_ms);
            peer_was_avail = avail;

            /* while the peer is unseen, keep probing its ROUTER port so the
             * log says WHY (refused / timeout / dns) instead of silence */
            if (!avail && now_ms() - last_probe > 15000) {
                last_probe = now_ms();
                char desc[512];
                int st = mesh_probe_peer(desc, sizeof desc, NULL, 0);
                if (st != probe_status || now_ms() - last_probe_log > 60000) {
                    LOGW("mesh: no heartbeats from peer — %s", desc);
                    probe_status = st;
                    last_probe_log = now_ms();
                }
                if (st == 0 && g_mesh.msg_recv == 0 && g_mesh.hb_sent > 1) {
                    /* TCP fine but no ZeroMQ hb: peer's salmonbot likely isn't
                     * running, or its heartbeats can't reach OUR router */
                    LOGW("mesh: peer port answers TCP but no ZeroMQ heartbeat "
                         "yet (sent %ld) — the peer may run salmonbot with a "
                         "different mesh_listen, or its outbound to us is "
                         "blocked; verify BOTH machines's configs",
                         g_mesh.hb_sent);
                }
            }

            if (!avail && !warned_no_peer && !g_mesh.peer_id[0] &&
                now_ms() - boot > 20000) {
                LOGW("mesh: no heartbeat from any peer after 20s.  With the mesh "
                     "broken BOTH nodes self-elect leader and then fight over the "
                     "same account's event stream (open/dropped loop).  Set "
                     "salmon.peer_id on both machines for deterministic "
                     "fencing (lowest node_id always leads), and fix the "
                     "mesh_peer/mesh_listen addresses or firewall");
                warned_no_peer = true;
            }
            if (now_ms() - last_mesh_log > 60000) {
                last_mesh_log = now_ms();
                if (avail)
                    LOGI("mesh: peer '%s' alive (load %d/%d, hbs sent %ld, "
                         "msgs recv %ld) — %s",
                         g_mesh.peer_id, mesh_peer_load(), mesh_peer_max(),
                         g_mesh.hb_sent, g_mesh.msg_recv,
                         mesh_i_am_leader() ? "I am leader" : "peer is leader");
                else if (g_cfg.salmon.peer_id[0] &&
                         strcmp(g_cfg.salmon.node_id, g_cfg.salmon.peer_id) > 0)
                    LOGI("mesh: fenced (node '%s' outranks us, mesh down) — "
                         "staying follower; hbs sent %ld",
                         g_cfg.salmon.peer_id, g_mesh.hb_sent);
                else
                    LOGI("mesh: peer unseen; I lead the account solo "
                         "(no partitioning) — hbs sent %ld", g_mesh.hb_sent);
            }
        }

        /* mesh inbox (acks / nacks) */
        MeshInbox in[16];
        int nin = mesh_drain_inbox(in, 16);
        for (int i = 0; i < nin; i++) {
            DEntry *e = disp_find(in[i].game);
            if (!e) continue;
            if (in[i].t) {   /* ack */
                e->st = DS_REMOTE;
                e->deadline = 0;
            } else {         /* nack */
                if (game_active_count() < g_cfg.salmon.max_games_per_node &&
                    game_spawn(in[i].game))
                    e->st = DS_LOCAL;
                else
                    e->st = DS_DONE;
            }
        }

        /* pending remote deadlines */
        for (int i = 0; i < g_disp_n; i++) {
            if (g_disp[i].st == DS_PENDING_REMOTE &&
                g_disp[i].deadline && now_ms() > g_disp[i].deadline) {
                if (game_active_count() < g_cfg.salmon.max_games_per_node) {
                    if (game_spawn(g_disp[i].id)) {
                        g_disp[i].st = DS_LOCAL;
                        LOGW("game %s: assign timed out — playing locally", g_disp[i].id);
                    } else {
                        g_disp[i].st = DS_DONE;
                    }
                } else {
                    g_disp[i].st = DS_DONE;
                }
            }
        }

        /* leadership (with a boot grace so the peer can introduce itself) */
        bool lead = mesh_i_am_leader();
        bool grace_ok = !g_cfg.salmon.mesh_peer[0] ||
                        mesh_peer_available() ||
                        (now_ms() - boot > 20000);
        if (lead && grace_ok && g_stop != 2) {
            if (!was_leader) LOGI("leadership: I am the leader now");
            was_leader = true;
            event_thread_start();
        } else if (!lead || g_stop == 2) {
            if (was_leader) LOGI("leadership: stepping down");
            was_leader = false;
            event_thread_stop();
        }

        /* event queue */
        pthread_mutex_lock(&g_evq_mtx);
        Ev evs[16];
        int nev = g_evq_n < 16 ? g_evq_n : 16;
        memcpy(evs, g_evq, (size_t)nev * sizeof evs[0]);
        g_evq_n -= nev;
        memmove(g_evq, g_evq + nev, (size_t)(g_evq_n) * sizeof evs[0]);
        pthread_mutex_unlock(&g_evq_mtx);

        for (int i = 0; i < nev; i++) {
            if (evs[i].k == EV_GAME_START)
                dispatch_game_start(evs[i].id, evs[i].user, false);
            else if (evs[i].k == EV_GAME_FINISH) {
                active_remove(evs[i].id);
                disp_remove(evs[i].id);
                LOGI("game %s finished (event stream)", evs[i].id);
            }
            /* EV_CHALLENGE_DECLINED: matchmaking outcome; nothing to do */
        }

        /* accept queued challenges while capacity allows */
        if (was_leader && g_stop != 2)
            accept_challenges();

        /* correspondence checkin (leader) */
        if (was_leader && g_stop != 2 &&
            now_ms() - last_checkin > (long)g_cfg.correspondence.checkin_period * 1000) {
            scan_ongoing_games();
            last_checkin = now_ms();
        }

        /* matchmaking when idle (leader) */
        if (was_leader && g_stop != 2)
            matchmaking_tick();

        game_reap();
    }

    /* shutdown */
    LOGI("shutting down...");
    event_thread_stop();
    mesh_send_bye();
    game_join_all();
    mesh_shutdown();
    pg_book_close_all();
    LOGI("bye");
    return 0;
}
