#define _GNU_SOURCE               /* gethostname, _DEFAULT_SOURCE (c11) */
/* main.c — SalmonBot entry: master (FLTK GUI + network coordinator) or
 * headless worker.
 *
 *   salmonbot --master [ --headless ] [ --listen tcp://0.0.0.0:5555 ]
 *   salmonbot --worker [ --connect tcp://master:5555 --node-id NAME
 *                        --key KEY | --key-file FILE ]
 *   salmonbot                 (no role flag = worker, per convention)
 *
 * The master owns the network: it binds a ZeroMQ ROUTER, runs the GUI
 * (SalmonNet Console), talks to lichess (event stream, challenges,
 * matchmaking) and assigns every game to the least-loaded authenticated
 * worker — or plays it locally when no worker has room.  Workers only
 * dial the master; after mutual authentication they receive their whole
 * configuration (lichess token, engine profile, limits) from it and run
 * the games they are assigned, reporting per-game engine statistics in
 * every heartbeat for the GUI.
 *
 * Threads (master): bot main loop (this file), event stream thread, one
 * thread per local game, plus the FLTK GUI thread.  The GUI never calls
 * bot code directly — it edits g_cfg/g_netcfg under their mutexes and
 * raises command flags polled here.
 *
 * Challenge filtering mirrors lichess-bot's lib/model.py exactly
 * (decline reasons included); challenges are queued and accepted as
 * capacity frees, like upstream's accept_challenges().
 */
#include "bot.h"
#include "netcfg.h"
#include "sha256.h"
#include "gui.h"

int  g_role     = ROLE_WORKER;   /* no flag = worker (see usage) */
int  g_headless = 0;

/* lichess status for the GUI (written by the bot thread, read by GUI) */
char g_lichess_status[64] = "starting";
bool g_leader_active      = false;

/* matchmaking status for the GUI status strip: "off", "idle 12/30min",
 * "-> SomeBot (14s)" (challenge pending), "declined by X", ... */
char g_matchmaking_status[96] = "off";

/* GUI command flags (gui.cxx raises, this loop polls) */
volatile int g_gui_cmd_broadcast = 0;   /* GUI: push config to workers */
volatile int g_gui_cmd_quit      = 0;   /* GUI window closed          */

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

/* ── dispatch table: which node plays which game (master only) ───── */

typedef enum { DS_PENDING_REMOTE, DS_LOCAL, DS_REMOTE, DS_DONE } DState;
typedef struct {
    char   id[16];
    DState st;
    char   node[64];       /* worker it went to ("" = local) */
    long   deadline;       /* for PENDING_REMOTE */
} DEntry;
static DEntry g_disp[64];
static int    g_disp_n = 0;

static DEntry *disp_find(const char *id) {
    for (int i = 0; i < g_disp_n; i++)
        if (strcmp(g_disp[i].id, id) == 0) return &g_disp[i];
    return NULL;
}
static void disp_add(const char *id, DState st, const char *node) {
    if (g_disp_n >= 64) return;
    snprintf(g_disp[g_disp_n].id, sizeof g_disp[g_disp_n].id, "%s", id);
    g_disp[g_disp_n].st = st;
    snprintf(g_disp[g_disp_n].node, sizeof g_disp[g_disp_n].node, "%s",
             node ? node : "");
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

/* ── event queue (event thread -> master main loop) ─────────────── */

typedef enum { EV_GAME_START, EV_GAME_FINISH, EV_CHALLENGE_DECLINED,
               EV_CHALLENGE_CANCELED } EKind;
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
        int n = 0;
        for (int i = 0; i < g_chq_n; i++) {
            if (g_chq[i].is_bot == bots_first) tmp[n++] = g_chq[i];
        }
        for (int i = 0; i < g_chq_n; i++) {
            if (g_chq[i].is_bot != bots_first) tmp[n++] = g_chq[i];
        }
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

/* total games this account is running right now (local + workers) */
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
/* matchmaking (challenge other bots when idle)                        */

/* Why challenges used to vanish silently: lichess drops an unanswered
 * challenge to an online bot roughly 20 seconds after creation (upstream
 * lichess-bot uses a 25s timer), declines arrive as challengeDeclined
 * events we used to drop on the floor, and the creation response (which
 * carries the challenge id) was thrown away — so nothing could be
 * correlated, nothing was cancelled and nothing was logged.  Mirroring
 * lichess-bot's matchmaking.py we now: track the outgoing challenge,
 * cancel it once lichess has expired it, log every outcome (accepted /
 * declined + reason / expired), wait >= 60s between two challenges
 * (challenge creation is rate-limited server-side), and skip opponents
 * that declined us for a day when challenge_filter is coarse/fine.
 *
 * The state lives up here (not next to matchmaking_tick) because the
 * event stream thread matches challengeCanceled events against the
 * pending outgoing challenge by id. */

#define MM_CHALLENGE_LIFE_MS  25000L    /* lichess challenge lifetime     */
#define MM_MIN_WAIT_MS       60000L    /* min wait between two challenges */
#define MM_DECLINE_SKIP_MS   86400000L  /* skip a decliner for 24h        */

static long g_mm_last_end_ms = 0;   /* last game end (or start); idle base */
static long g_mm_retry_ms    = 0;   /* earliest next challenge, any reason */
static int  g_mm_fails       = 0;   /* consecutive failed /api/bot/online  */

static struct {                     /* the pending outgoing challenge      */
    char id[16];
    char user[64];
    bool rated;
    int  base, inc;
    long created_ms;
} g_mm_pending;                      /* id[0] == 0: none pending           */

static struct { char user[64]; long until_ms; } g_mm_declined[16];
static int  g_mm_declined_n = 0;

static void mm_set_status(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_matchmaking_status, sizeof g_matchmaking_status, fmt, ap);
    va_end(ap);
}

static void mm_declined_add(const char *user, long now) {
    if (!user || !user[0]) return;
    for (int i = 0; i < g_mm_declined_n; i++)
        if (strcasecmp(g_mm_declined[i].user, user) == 0) {
            g_mm_declined[i].until_ms = now + MM_DECLINE_SKIP_MS;
            return;
        }
    if (g_mm_declined_n < 16) {
        snprintf(g_mm_declined[g_mm_declined_n].user, 64, "%s", user);
        g_mm_declined[g_mm_declined_n].until_ms = now + MM_DECLINE_SKIP_MS;
        g_mm_declined_n++;
    }
}

/* true when `user` declined us recently; also prunes expired entries */
static bool mm_declined_skip(const char *user, long now) {
    int w = 0;
    for (int i = 0; i < g_mm_declined_n; i++) {
        if (g_mm_declined[i].until_ms > now) {
            if (user && strcasecmp(g_mm_declined[i].user, user) == 0)
                return true;
            g_mm_declined[w++] = g_mm_declined[i];
        }
    }
    g_mm_declined_n = w;
    return false;
}

/* human explanation for a lichess declineReasonKey (upstream's map) */
static const char *mm_decline_hint(const char *key) {
    if (!key || !key[0]) return "no reason given";
    if (!strcasecmp(key, "tooFast"))     return "our time control is too fast for them";
    if (!strcasecmp(key, "tooSlow"))     return "our time control is too slow for them";
    if (!strcasecmp(key, "timeControl")) return "they do not accept this time control";
    if (!strcasecmp(key, "rated"))       return "they only play casual games";
    if (!strcasecmp(key, "casual"))      return "they only play rated games";
    if (!strcasecmp(key, "variant"))     return "they do not play this variant";
    if (!strcasecmp(key, "standard"))    return "they do not play standard chess";
    if (!strcasecmp(key, "noBot"))       return "they do not play bots";
    if (!strcasecmp(key, "later"))       return "they are busy right now";
    if (!strcasecmp(key, "generic"))     return "they declined without a specific reason";
    return "";
}

/* challengeDeclined (event stream): our challenge was turned down */
static void mm_on_declined(const char *id, const char *user, const char *reason) {
    const char *hint = mm_decline_hint(reason);
    if (!hint[0]) hint = "unknown reason";
    LOGI("matchmaking: %s declined our challenge — %s (declineReasonKey: %s)",
         user && user[0] ? user : "the opponent", hint,
         reason && reason[0] ? reason : "?");

    if (g_mm_pending.id[0] && (!id || !id[0] || strcmp(id, g_mm_pending.id) == 0)) {
        g_mm_retry_ms = g_mm_pending.created_ms + MM_MIN_WAIT_MS;
        g_mm_pending.id[0] = 0;
    } else {
        g_mm_retry_ms = now_ms() + MM_MIN_WAIT_MS;
    }

    const MatchmakingCfg *m = &g_cfg.matchmaking;
    if (user && user[0] && strcmp(m->challenge_filter, "none") != 0) {
        mm_declined_add(user, now_ms());
        LOGI("matchmaking: will not challenge %s for the next 24h "
             "(challenge_filter: %s)", user, m->challenge_filter);
    }
    mm_set_status("declined by %s", user && user[0] ? user : "opponent");
}

/* ─────────────────────────────────────────────────────────────────── */
/* event stream thread (master only) */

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
            snprintf(g_lichess_status, sizeof g_lichess_status, "connecting");
            msleep(3000);
            continue;
        }
        backoff = 0;
        opened_ms = now_ms();
        snprintf(g_lichess_status, sizeof g_lichess_status, "stream open");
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
                JVal *opp = ch ? j_get(ch, "destUser") : NULL;
                const char *cuser = opp ? j_gets(opp, "name") : NULL;
                if (id) {
                    challenge_queue_remove(id);
                    active_remove(id);
                    LOGI("challenge %s canceled", id);
                    /* our own outgoing challenge (e.g. cancelled by the
                     * opponent's side or by lichess): match it by id so
                     * the main loop can stop waiting for it */
                    if (g_mm_pending.id[0] && strcmp(g_mm_pending.id, id) == 0)
                        ev_push(EV_CHALLENGE_CANCELED, id,
                                cuser ? cuser : "", NULL);
                }
            } else if (strcmp(t ? t : "", "challengeDeclined") == 0) {
                JVal *ch = j_get(j, "challenge");
                JVal *opp = ch ? j_get(ch, "destUser") : NULL;
                const char *id   = ch ? j_gets(ch, "id") : NULL;
                const char *user = opp ? j_gets(opp, "name") : NULL;
                const char *reason = ch ? j_gets(ch, "declineReasonKey") : NULL;
                ev_push(EV_CHALLENGE_DECLINED, id, user ? user : "",
                        reason ? reason : "");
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
            snprintf(g_lichess_status, sizeof g_lichess_status, "auth failed");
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
                         "salmonbot master opens the same account's stream");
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
    LOGI("event stream thread started (master)");
}
static void event_thread_stop(void) {
    if (!atomic_load(&g_ev_running)) return;
    atomic_store(&g_ev_stop, true);
    pthread_join(g_ev_th, NULL);
    atomic_store(&g_ev_running, false);
    LOGI("event stream thread stopped");
}

/* ─────────────────────────────────────────────────────────────────── */
/* game dispatch (master main loop) */

static void dispatch_game_start(const char *id, const char *user, bool is_bot) {
    if (active_find(id) < 0 && user) active_add(id, user, is_bot);
    DEntry *e = disp_find(id);
    if (e) return;   /* duplicate event */

    /* least-loaded authenticated worker first — but only while it is
     * less loaded than the master itself (or when the master does not
     * play at all) */
    char pick[64];
    bool have_worker = false;
    {
        pthread_mutex_lock(&g_netcfg.mtx);
        bool master_plays = g_netcfg.master_plays;
        pthread_mutex_unlock(&g_netcfg.mtx);

        int my_load = game_active_count();
        if (mesh_master_pick_worker(pick, sizeof pick)) {
            WorkerSnap ws[MESH_MAX_WORKERS];
            int nw = mesh_master_snapshot(ws, MESH_MAX_WORKERS);
            int wload = 999;
            for (int i = 0; i < nw; i++)
                if (strcmp(ws[i].id, pick) == 0) wload = ws[i].load;

            if (wload < my_load || !master_plays)
                have_worker = true;
        }
    }

    if (have_worker && mesh_master_assign(id, pick)) {
        disp_add(id, DS_PENDING_REMOTE, pick);
        DEntry *pe = disp_find(id);
        pe->deadline = now_ms() + 4000;
        LOGI("game %s: assigned to worker '%s'", id, pick);
        return;
    }

    int my_load = game_active_count();
    pthread_mutex_lock(&g_netcfg.mtx);
    int max_local = g_netcfg.max_games_per_worker;
    bool master_plays = g_netcfg.master_plays;
    pthread_mutex_unlock(&g_netcfg.mtx);

    if (!master_plays) {
        LOGW("game %s: no worker has room and the master does not play — "
             "ignoring game", id);
        disp_add(id, DS_DONE, "");
        return;
    }
    if (my_load >= max_local) {
        LOGW("game %s: master full (%d games) — ignoring game", id, my_load);
        disp_add(id, DS_DONE, "");
        return;
    }
    if (game_spawn(id)) {
        disp_add(id, DS_LOCAL, "");
        LOGI("game %s: playing locally (master)", id);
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
/* matchmaking rounds (challenge other bots when idle)                  */
/* (state + outcome handlers live above the event stream thread)       */

static void matchmaking_tick(void) {
    MatchmakingCfg *m = &g_cfg.matchmaking;
    long now = now_ms();

    if (!m->allow_matchmaking) { mm_set_status("off"); return; }
    if (g_active_n > 0 && !m->allow_during_games) {
        mm_set_status("%d game%s — paused", g_active_n,
                      g_active_n == 1 ? "" : "s");
        return;
    }
    if (g_chq_n > 0) { mm_set_status("inbound queue"); return; }

    if (g_mm_last_end_ms == 0) g_mm_last_end_ms = now;

    /* a live outgoing challenge: give the opponent lichess's ~20s answer
     * window, then cancel whatever is left and try someone else */
    if (g_mm_pending.id[0]) {
        long age = now - g_mm_pending.created_ms;
        if (age < MM_CHALLENGE_LIFE_MS) {
            mm_set_status("-> %s (%lds)", g_mm_pending.user, age / 1000);
            return;
        }
        char cpath[64];
        snprintf(cpath, sizeof cpath, "/api/challenge/%s/cancel",
                 g_mm_pending.id);
        int cc = lichess_post(cpath, NULL);
        LOGW("matchmaking: %s never answered our challenge %s (%d+%d, %ds "
             "pending) — cancelled (HTTP %d), trying another opponent",
             g_mm_pending.user, g_mm_pending.id, g_mm_pending.base,
             g_mm_pending.inc, (int)(age / 1000), cc);
        g_mm_retry_ms = g_mm_pending.created_ms + MM_MIN_WAIT_MS;
        g_mm_pending.id[0] = 0;
        mm_set_status("expired, next in %lds",
                      (g_mm_retry_ms - now) / 1000);
        /* fall through: the retry gate below decides when to re-fire */
    }

    if (now < g_mm_retry_ms) {
        mm_set_status("next in %lds", (g_mm_retry_ms - now) / 1000);
        return;
    }

    /* upstream semantics: challenge_timeout is the idle time after the
     * last game ended before a new challenge goes out — NOT a delay
     * between consecutive attempts against unresponsive opponents */
    long idle_needed = (long)m->challenge_timeout * 60 * 1000;
    if (now - g_mm_last_end_ms < idle_needed) {
        mm_set_status("idle %ld/%dmin",
                      (now - g_mm_last_end_ms) / 60000, m->challenge_timeout);
        return;
    }

    /* pick a random online bot: GET /api/bot/online?nb=512 — NDJSON,
     * one user object per line (the old /api/bot/users path is not real).
     * The full list can exceed the body buffer (~300KB); http_request
     * then truncates it to its head but still reports the status code. */
    char body[262144];
    int code = lichess_get("/api/bot/online?nb=512", body, sizeof body);
    if (code != 200) {
        /* The old code returned here without scheduling anything, so the
         * idle window stayed open and every main-loop pass (~200ms) hit the
         * endpoint and WARNed — spamming the console.  Back off instead. */
        if (g_mm_fails < 8) g_mm_fails++;
        long backoff_s = 60L << g_mm_fails;
        if (backoff_s > 900) backoff_s = 900;
        g_mm_retry_ms = now + backoff_s * 1000;
        LOGW("matchmaking: /api/bot/online -> HTTP %d (next try in %lds)",
             code, backoff_s);
        mm_set_status("api error");
        return;
    }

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
    if (my_rating <= 0) my_rating = 1500;   /* unknown: don't gate on it */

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
        if (mm_declined_skip(uname, now)) continue;   /* declined us today */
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

        /* keep the response: it carries the challenge id we need to
         * correlate declines / cancellations / the accepting gameStart */
        char rbody[8192];
        int rc = lichess_post_body(path, fields, rbody, sizeof rbody);
        if (rc == 200) {
            const char *cid = NULL;
            JVal *rj = json_parse(rbody);
            if (rj) cid = j_gets(rj, "id");
            if (cid && cid[0]) {
                memset(&g_mm_pending, 0, sizeof g_mm_pending);
                snprintf(g_mm_pending.id, 16, "%s", cid);
                snprintf(g_mm_pending.user, 64, "%s", uname);
                g_mm_pending.rated  = rated;
                g_mm_pending.base   = it;
                g_mm_pending.inc    = ic;
                g_mm_pending.created_ms = now;
                LOGI("matchmaking: challenged %s (%d+%d, %s) — challenge %s "
                     "queued, waiting for acceptance",
                     uname, it, ic, rated ? "rated" : "casual", cid);
                mm_set_status("-> %s", uname);
            } else {
                LOGI("matchmaking: challenged %s (%d+%d, %s) — created, but "
                     "the response carries no challenge id (untracked)",
                     uname, it, ic, rated ? "rated" : "casual");
                mm_set_status("-> %s (untracked)", uname);
            }
            if (rj) json_free(rj);
        } else {
            /* lichess explains rejections in the body, e.g.
             * {"error":"This time control is not supported"} */
            char emsg[160] = "";
            JVal *rj = json_parse(rbody);
            if (rj) {
                const char *e = j_gets(rj, "error");
                if (e) snprintf(emsg, sizeof emsg, "%s", e);
                json_free(rj);
            }
            LOGE("matchmaking: challenge to %s rejected — HTTP %d%s%s "
                 "(check the matchmaking time-control pools)",
                 uname, rc, emsg[0] ? ": " : "", emsg);
            mm_set_status("challenge rejected");
        }
        /* challenge creation is rate-limited: >= 60s between two, also
         * when the round produced nothing or failed */
        if (g_mm_retry_ms < now + MM_MIN_WAIT_MS)
            g_mm_retry_ms = now + MM_MIN_WAIT_MS;
        break;
    }
    if (tries > 10)
        LOGW("matchmaking: no acceptable opponent among %d online bots "
             "(rating filters or block list)", n_bots);
    for (int i = 0; i < n_bots; i++) json_free(bots[i]);
    g_mm_fails = 0;              /* the round succeeded */
    /* no g_last_matchmaking_ms any more: pacing is g_mm_last_end_ms (idle
     * after games) + g_mm_retry_ms (60s between attempts) + g_mm_pending */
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
                    /* p is the perf's sub-object ({"rating":..,"games":..});
                     * j_getn(perfs, p->key) would read the object itself and
                     * always yield 0, so my_rating was 0 on real lichess and
                     * matchmaking's rating-difference filter rejected all
                     * candidates without a word */
                    g_cfg.perf_ratings[n++] = (int)j_getn(p, "rating");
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
        LOGE("lichess rejected the token (HTTP %d) — check the token and its "
             "scopes (needs bot:play)", code);
        return false;
    }
    LOGW("could not fetch profile (HTTP %d)", code);
    return false;
}

/* ─────────────────────────────────────────────────────────────────── */
/* the master loop (bot thread under the GUI) */

static void on_game_done(const char *game_id) {
    DEntry *e = disp_find(game_id);
    if (e && e->st != DS_PENDING_REMOTE) disp_remove(game_id);
    else if (e) e->st = DS_DONE;   /* pending will be cleaned by timeout */
    LOGI("game %s finished locally", game_id);
    /* matchmaking: the idle window before the next challenge starts here */
    g_mm_last_end_ms = now_ms();
}

static void *master_loop(void *arg) {
    (void)arg;
    bool is_bot = false, auth_rejected = false;
    if (g_cfg.token[0]) {
        if (!fetch_my_profile(&is_bot, &auth_rejected)) {
            snprintf(g_lichess_status, sizeof g_lichess_status,
                     auth_rejected ? "token rejected" : "profile failed");
            if (auth_rejected)
                LOGE("master: lichess rejected the token — set one in the "
                     "GUI (Lichess tab) and Save");
        } else if (!is_bot) {
            snprintf(g_lichess_status, sizeof g_lichess_status, "not a BOT");
            LOGE("master: account '%s' is not a BOT account; upgrade it once "
                 "with: salmonbot --upgrade --master", g_my_username);
        }
    } else {
        snprintf(g_lichess_status, sizeof g_lichess_status, "no token");
        LOGW("master: no lichess token configured — the GUI is up; set the "
             "token in the Lichess tab and Save to start playing");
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

    /* leadership = a token + a BOT account */
    bool leader = g_cfg.token[0] && is_bot;
    if (!leader)
        LOGW("master: not opening the event stream (see status above); "
             "workers can still connect and be managed from the GUI");

    /* what matchmaking will offer — so an invalid pool (e.g. ultraBullet
     * limits lichess rejects for bots) is visible before the challenges
     * start failing */
    if (g_cfg.matchmaking.allow_matchmaking) {
        const MatchmakingCfg *m = &g_cfg.matchmaking;
        char pools[128] = "";
        int pl = 0;
        for (int i = 0; i < m->n_initial_time && pl < 120; i++)
            pl += snprintf(pools + pl, sizeof pools - pl, "%s%d",
                           i ? "," : "", m->initial_time[i]);
        char incs[128] = "";
        int il = 0;
        for (int i = 0; i < m->n_increment && il < 120; i++)
            il += snprintf(incs + il, sizeof incs - il, "%s%d",
                           i ? "," : "", m->increment[i]);
        if (!pools[0]) snprintf(pools, sizeof pools, "60 (default)");
        if (!incs[0])  snprintf(incs, sizeof incs, "1 (default)");
        LOGI("matchmaking: on — idle %dmin after a game, mode %s, "
             "time pools %s+%s, filter %s (opponents that decline are "
             "skipped for 24h when the filter is not 'none')",
             m->challenge_timeout, m->challenge_mode, pools, incs,
             m->challenge_filter);
    }

    game_set_done_cb(on_game_done);

    /* rejoin games already running on the account (startup HA) */
    if (leader) scan_ongoing_games();

    long last_checkin = now_ms();
    if (leader)
        snprintf(g_lichess_status, sizeof g_lichess_status, "stream connecting");

    /* main loop */
    for (;;) {
        if (g_stop == 1 || g_stop == 3 || g_gui_cmd_quit) break;
        if (g_stop == 2) {   /* draining: no new games */
            if (game_active_count() == 0) break;
        }

        mesh_master_poll(200);

        /* GUI commands */
        if (g_gui_cmd_broadcast) {
            g_gui_cmd_broadcast = 0;
            mesh_master_broadcast_cfg();
        }

        /* leadership = master with token + bot account */
        if (leader && g_stop != 2) {
            if (!g_leader_active) {
                g_leader_active = true;
                event_thread_start();
            }
        } else if (!leader && g_leader_active) {
            g_leader_active = false;
            event_thread_stop();
        }

        /* mesh inbox (acks / nacks from workers) */
        MeshInbox in[16];
        int nin = mesh_drain_inbox(in, 16);
        for (int i = 0; i < nin; i++) {
            DEntry *e = disp_find(in[i].game);
            if (!e) continue;
            if (in[i].t) {   /* ack */
                e->st = DS_REMOTE;
                e->deadline = 0;
                LOGI("game %s: worker '%s' took it", in[i].game, in[i].node);
            } else {         /* nack: play locally if we have room */
                pthread_mutex_lock(&g_netcfg.mtx);
                bool mp = g_netcfg.master_plays;
                int mx = g_netcfg.max_games_per_worker;
                pthread_mutex_unlock(&g_netcfg.mtx);
                if (mp && game_active_count() < mx && game_spawn(in[i].game)) {
                    e->st = DS_LOCAL;
                    e->node[0] = 0;
                } else {
                    e->st = DS_DONE;
                }
            }
        }

        /* pending remote deadlines */
        for (int i = 0; i < g_disp_n; i++) {
            if (g_disp[i].st == DS_PENDING_REMOTE &&
                g_disp[i].deadline && now_ms() > g_disp[i].deadline) {
                /* worker silent: reassign or play locally */
                char pick[64];
                if (mesh_master_pick_worker(pick, sizeof pick) &&
                    strcmp(pick, g_disp[i].node) != 0 &&
                    mesh_master_assign(g_disp[i].id, pick)) {
                    LOGW("game %s: assign to '%s' timed out — reassigned to '%s'",
                         g_disp[i].id, g_disp[i].node, pick);
                    snprintf(g_disp[i].node, sizeof g_disp[i].node, "%.63s", pick);
                    g_disp[i].deadline = now_ms() + 4000;
                } else {
                    pthread_mutex_lock(&g_netcfg.mtx);
                    bool mp = g_netcfg.master_plays;
                    int mx = g_netcfg.max_games_per_worker;
                    pthread_mutex_unlock(&g_netcfg.mtx);
                    if (mp && game_active_count() < mx &&
                        game_spawn(g_disp[i].id)) {
                        g_disp[i].st = DS_LOCAL;
                        g_disp[i].node[0] = 0;
                        LOGW("game %s: assign timed out — playing locally",
                             g_disp[i].id);
                    } else {
                        g_disp[i].st = DS_DONE;
                    }
                }
            }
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
            if (evs[i].k == EV_GAME_START) {
                /* lichess reuses the challenge id as the game id: the
                 * pending outgoing challenge was accepted */
                if (g_mm_pending.id[0] &&
                    strcmp(g_mm_pending.id, evs[i].id) == 0) {
                    LOGI("matchmaking: %s accepted our challenge — "
                         "game %s starting",
                         g_mm_pending.user, evs[i].id);
                    g_mm_pending.id[0] = 0;
                    g_mm_retry_ms = now_ms() + MM_MIN_WAIT_MS;
                    mm_set_status("accepted by %s", g_mm_pending.user);
                }
                dispatch_game_start(evs[i].id, evs[i].user, false);
            }
            else if (evs[i].k == EV_GAME_FINISH) {
                active_remove(evs[i].id);
                disp_remove(evs[i].id);
                LOGI("game %s finished (event stream)", evs[i].id);
                /* matchmaking: challenge_timeout counts from the last
                 * game end, like upstream lichess-bot */
                g_mm_last_end_ms = now_ms();
            }
            else if (evs[i].k == EV_CHALLENGE_DECLINED)
                mm_on_declined(evs[i].id, evs[i].user, evs[i].reason);
            else if (evs[i].k == EV_CHALLENGE_CANCELED) {
                if (g_mm_pending.id[0] &&
                    strcmp(g_mm_pending.id, evs[i].id) == 0) {
                    LOGW("matchmaking: challenge to %s (id %s) was canceled "
                         "before a game started", g_mm_pending.user,
                         g_mm_pending.id);
                    g_mm_retry_ms = g_mm_pending.created_ms + MM_MIN_WAIT_MS;
                    g_mm_pending.id[0] = 0;
                    mm_set_status("canceled");
                }
            }
        }

        /* accept queued challenges while capacity allows */
        if (g_leader_active && g_stop != 2)
            accept_challenges();

        /* correspondence checkin (leader) */
        if (g_leader_active && g_stop != 2 &&
            now_ms() - last_checkin > (long)g_cfg.correspondence.checkin_period * 1000) {
            scan_ongoing_games();
            last_checkin = now_ms();
        }

        /* matchmaking when idle (leader) */
        if (g_leader_active && g_stop != 2)
            matchmaking_tick();

        game_reap();
    }

    /* shutdown */
    LOGI("master: shutting down...");
    event_thread_stop();
    mesh_master_shutdown();
    game_join_all();
    pg_book_close_all();
    LOGI("bye");
    return NULL;
}

/* ─────────────────────────────────────────────────────────────────── */
/* worker loop */

static void on_mesh_assign(const char *game_id) {
    /* master assigned this game to us */
    pthread_mutex_lock(&g_netcfg.mtx);
    int mx = g_netcfg.max_games_per_worker;
    pthread_mutex_unlock(&g_netcfg.mtx);
    if (mx < 1) mx = g_cfg.salmon.max_games_per_node;

    if (game_is_active(game_id)) {
        mesh_worker_send_ack(game_id, true);     /* we already have it */
        return;
    }
    if (!mesh_worker_authed()) {
        mesh_worker_send_ack(game_id, false);
        return;
    }
    if (game_active_count() >= mx) {
        LOGI("assign %s refused (full: %d/%d)", game_id, game_active_count(), mx);
        mesh_worker_send_ack(game_id, false);
        return;
    }
    if (game_spawn(game_id)) {
        mesh_worker_send_ack(game_id, true);
        LOGI("game %s: taken from master assign", game_id);
    } else {
        mesh_worker_send_ack(game_id, false);
    }
}

static void *worker_loop(void *arg) {
    (void)arg;

    mesh_set_assign_cb(on_mesh_assign);
    snprintf(g_lichess_status, sizeof g_lichess_status, "worker");

    bool profile_fetched = g_my_username[0] != '\0';
    long last_profile_ms = 0;

    for (;;) {
        if (g_stop == 1 || g_stop == 3) break;

        mesh_worker_poll(200);
        mesh_worker_tick();               /* hello retry / heartbeat */

        /* colour detection needs our lichess username; fetch it once the
         * master has pushed a token (retries quietly until it works) */
        if (mesh_worker_authed() && !profile_fetched &&
            now_ms() - last_profile_ms > 30000) {
            last_profile_ms = now_ms();
            bool is_bot = false, rejected = false;
            if (fetch_my_profile(&is_bot, &rejected))
                profile_fetched = true;
        }

        game_reap();
    }

    LOGI("worker: shutting down...");
    mesh_worker_send_bye();
    mesh_worker_shutdown();
    game_join_all();
    pg_book_close_all();
    LOGI("bye");
    return NULL;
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

static void usage(FILE *out) {
    fprintf(out,
"usage: salmonbot --master [--headless] [--listen tcp://0.0.0.0:5555]\n"
"                     [--config config.yml] [--upgrade/-u]\n"
"       run the network master: FLTK console (all current games, engine\n"
"       statistics, network/engine/lichess configuration), lichess event\n"
"       stream, game assignment to workers.  --headless for servers.\n"
"\n"
"       salmonbot --worker [--connect tcp://master:5555] [--node-id NAME]\n"
"                     (--key KEY | --key-file FILE | $SALMONBOT_KEY)\n"
"                     [--engine-path PATH] [--config config.yml]\n"
"       run a worker: connects to the master, authenticates with the\n"
"       network key, receives everything else (token, engine profile,\n"
"       limits) from it, plays the games it is assigned.  A worker with\n"
"       no flag at all is also a worker (--worker is the default).\n"
"\n"
"options:\n"
"  --master            run as the network master (GUI unless --headless)\n"
"  --worker            run as a worker (default when no role is given)\n"
"  --headless          master without the GUI (console log only)\n"
"  --listen ADDR       master ROUTER bind (default tcp://0.0.0.0:5555,\n"
"                      from salmonnet.yml)\n"
"  --connect ADDR      master endpoint for a worker (default\n"
"                      tcp://127.0.0.1:5555, or $SALMONBOT_CONNECT)\n"
"  --node-id NAME      this node's id (default: $SALMONBOT_NODE_ID or the\n"
"                      hostname; workers must be unique)\n"
"  --key KEY           SalmonNet network key (also $SALMONBOT_KEY)\n"
"  --key-file FILE     file containing the network key\n"
"  --engine-path PATH  local engine binary override (workers with a\n"
"                      different engine location than the master)\n"
"  --config FILE, -c   lichess-bot-compatible config.yml\n"
"  --upgrade, -u       upgrade the lichess account to a BOT (once)\n"
"  --check-config, -t  dump the parsed settings and exit\n"
"  --mesh-probe, -p    worker: TCP-probe the master endpoint, exit\n"
"  --help              this text\n");
}

/* derive a default node id from the hostname */
static void default_node_id(char *out, size_t cap, const char *dflt_role) {
    char host[128] = "";
    if (gethostname(host, sizeof host - 1) != 0 || !host[0])
        snprintf(host, sizeof host, "%s", "node");
    /* keep it filesystem/routing friendly: [a-z0-9-] */
    for (char *p = host; *p; p++)
        if (!isalnum((unsigned char)*p) && *p != '-') *p = '-';
    snprintf(out, cap, "%s-%s", host, dflt_role);
}

int main(int argc, char **argv) {
    const char *cfg_path    = "config.yml";
    const char *connect_ep  = NULL;
    const char *node_id_arg = NULL;
    const char *key_arg     = NULL;
    const char *key_file    = NULL;
    const char *listen_arg  = NULL;
    const char *engine_path = NULL;
    bool do_upgrade = false;
    bool do_probe   = false;
    bool do_check   = false;

    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--config") || !strcmp(argv[i], "-c")) && i + 1 < argc)
            cfg_path = argv[++i];
        else if (!strcmp(argv[i], "--master") || !strcmp(argv[i], "-m"))
            g_role = ROLE_MASTER;
        else if (!strcmp(argv[i], "--worker") || !strcmp(argv[i], "-w"))
            g_role = ROLE_WORKER;
        else if (!strcmp(argv[i], "--headless"))
            g_headless = 1;
        else if ((!strcmp(argv[i], "--connect")) && i + 1 < argc)
            connect_ep = argv[++i];
        else if (!strcmp(argv[i], "--node-id") && i + 1 < argc)
            node_id_arg = argv[++i];
        else if (!strcmp(argv[i], "--key") && i + 1 < argc)
            key_arg = argv[++i];
        else if ((!strcmp(argv[i], "--key-file")) && i + 1 < argc)
            key_file = argv[++i];
        else if ((!strcmp(argv[i], "--listen")) && i + 1 < argc)
            listen_arg = argv[++i];
        else if ((!strcmp(argv[i], "--engine-path")) && i + 1 < argc)
            engine_path = argv[++i];
        else if (!strcmp(argv[i], "--upgrade") || !strcmp(argv[i], "-u"))
            do_upgrade = true;
        else if (!strcmp(argv[i], "--mesh-probe") || !strcmp(argv[i], "-p"))
            do_probe = true;
        else if (!strcmp(argv[i], "--check-config") || !strcmp(argv[i], "-t"))
            do_check = true;
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            usage(stdout);
            return 0;
        } else {
            fprintf(stderr, "unknown option '%s' (see --help)\n", argv[i]);
            return 2;
        }
    }

    /* ── shared setup ─────────────────────────────────────────────── */
    char err[256];
    if (!cfg_load(cfg_path, err, sizeof err)) {
        if (g_role == ROLE_MASTER) {
            /* a master must still open its GUI so the user can configure
             * everything from there; workers need nothing local at all */
            LOGW("config: %s — continuing with defaults (set it in the GUI)",
                 err);
        } else {
            /* workers get pushed everything; a local file is optional */
            LOGW("config: %s — expecting the master to push our settings", err);
        }
    }

    netcfg_defaults();
    {
        /* salmonnet.yml lives next to config.yml (master-owned) */
        char netpath[1100];
        const char *slash = strrchr(cfg_path, '/');
        if (slash) {
            int plen = (int)(slash - cfg_path);
            if (plen > (int)sizeof netpath - 20) plen = (int)sizeof netpath - 20;
            snprintf(netpath, sizeof netpath, "%.*s/salmonnet.yml", plen, cfg_path);
        }
        else snprintf(netpath, sizeof netpath, "salmonnet.yml");
        if (!netcfg_load(netpath))
            LOGW("salmonnet: '%s' unreadable — using defaults (GUI rewrites it)", netpath);
        snprintf(g_netcfg.cfg_path, sizeof g_netcfg.cfg_path, "%.511s", netpath);
    }

    /* node id */
    {
        const char *env_node = getenv("SALMONBOT_NODE_ID");
        const char *id = node_id_arg ? node_id_arg
                        : env_node   ? env_node   : NULL;
        if (!id) {
            char auto_id[80];
            default_node_id(auto_id, sizeof auto_id,
                            g_role == ROLE_MASTER ? "master" : "worker");
            snprintf(g_cfg.salmon.node_id, sizeof g_cfg.salmon.node_id,
                     "%.63s", auto_id);
        } else {
            snprintf(g_cfg.salmon.node_id, sizeof g_cfg.salmon.node_id, "%.63s", id);
        }
    }

    if (engine_path)
        snprintf(g_cfg.salmon.engine_path, sizeof g_cfg.salmon.engine_path,
                 "%s", engine_path);

    /* ── master ────────────────────────────────────────────────────── */
    if (g_role == ROLE_MASTER) {
        /* listen endpoint: --listen > salmonnet.yml > default */
        if (listen_arg)
            snprintf(g_netcfg.listen, sizeof g_netcfg.listen, "%s", listen_arg);

        /* generate + persist a network key on first run so an operator
         * can read it from salmonnet.yml even before opening the GUI */
        pthread_mutex_lock(&g_netcfg.mtx);
        bool had_key = g_netcfg.key[0] != '\0';
        pthread_mutex_unlock(&g_netcfg.mtx);
        if (!had_key) {
            netcfg_generate_key(g_netcfg.key, sizeof g_netcfg.key);
            LOGI("salmonnet: generated a new network key (see the GUI's "
                 "Workers tab or salmonnet.yml)");
        }
        netcfg_save(NULL);

        bitboard_init();
        board_init();
        srand((unsigned)time(NULL));

        /* --upgrade: upgrade the lichess account to a BOT, then exit */
        if (do_upgrade) {
            if (!g_cfg.token[0]) {
                fprintf(stderr, "--upgrade needs a token in %s\n", cfg_path);
                return 1;
            }
            bool is_bot = false, rejected = false;
            fetch_my_profile(&is_bot, &rejected);
            if (!is_bot) {
                int code = lichess_post("/api/bot/account/upgrade", NULL);
                LOGI("bot account upgrade -> HTTP %d", code);
            } else {
                LOGI("account is already a BOT");
            }
            return 0;
        }

        /* --check-config: print resolved settings, exit */
        if (do_check) {
            printf("config OK: %s (master '%s')\n",
                   cfg_path, g_cfg.salmon.node_id);
            printf("  url=%s\n", g_cfg.url);
            printf("  engine dir=%s name=%s -> %s\n",
                   g_cfg.engine.dir, g_cfg.engine.name, cfg_engine_path());
            printf("  token=%s\n", g_cfg.token[0] ? "(set)" : "(none)");
            printf("  listen=%s hb=%dms timeout=%dms max/node=%d master_plays=%d\n",
                   g_netcfg.listen, g_netcfg.hb_interval_ms,
                   g_netcfg.worker_timeout_ms, g_netcfg.max_games_per_worker,
                   g_netcfg.master_plays);
            printf("  allowlist: %d worker(s)\n", g_netcfg.n_workers);
            for (int i = 0; i < g_netcfg.n_workers; i++)
                printf("    %s (%s)\n", g_netcfg.workers[i].id,
                       g_netcfg.workers[i].note[0] ? g_netcfg.workers[i].note
                                                   : "no note");
            printf("  network_key=%s\n", g_netcfg.key[0] ? "(set)" : "(none)");
            printf("  challenge concurrency=%d\n", g_cfg.challenge.concurrency);
            {
                const SalmonCfg *s = &g_cfg.salmon;
                printf("  go policy: max_depth=%d max_movetime=%dms "
                       "min_movetime=%dms tc_rules=%d\n",
                       s->go_max_depth, s->go_max_movetime_ms,
                       s->go_min_movetime_ms, s->n_go_tc);
                for (int i = 0; i < GO_SPEED_N; i++)
                    if (s->go_speed[i].depth || s->go_speed[i].movetime_ms)
                        printf("    %s: depth<=%d movetime<=%dms\n",
                               go_speed_names[i], s->go_speed[i].depth,
                               s->go_speed[i].movetime_ms);
                for (int i = 0; i < s->n_go_tc; i++)
                    printf("    base>=%ds inc>=%ds: depth<=%d movetime<=%dms\n",
                           s->go_tc[i].min_base_s, s->go_tc[i].min_inc_s,
                           s->go_tc[i].depth, s->go_tc[i].movetime_ms);
            }
            return 0;
        }

        signal(SIGINT,  on_signal);
        signal(SIGTERM, on_signal);
        signal(SIGPIPE, SIG_IGN);

        LOGI("=== %s %s master '%s' starting (listen %s, api %s, config %s) ===",
             BOT_NAME, BOT_VERSION, g_cfg.salmon.node_id, g_netcfg.listen,
             g_cfg.url, cfg_path);

        if (!mesh_master_init(g_netcfg.listen)) {
            LOGE("mesh init failed — cannot serve workers; aborting");
            return 1;
        }

#ifdef SALMONBOT_HAVE_GUI
        if (!g_headless && gui_init_ok()) {
            pthread_t bot;
            pthread_create(&bot, NULL, master_loop, NULL);
            int rc = gui_run();          /* blocks until the window closes */
            g_gui_cmd_quit = 1;
            pthread_join(bot, NULL);
            return rc;
        }
        if (!g_headless)
            LOGW("GUI unavailable (no display or FLTK not built in) — "
                 "running headless; set --headless to silence this");
        else
            LOGI("master: headless mode (console log only)");
#else
        LOGI("master: built without FLTK — running headless");
#endif
        master_loop(NULL);
        return 0;
    }

    /* ── worker (default) ──────────────────────────────────────────── */
    bitboard_init();
    board_init();
    srand((unsigned)time(NULL));

    /* network key: --key / --key-file / $SALMONBOT_KEY / salmonnet.key */
    char key[129] = "";
    if (key_arg) {
        snprintf(key, sizeof key, "%s", key_arg);
    } else if (getenv("SALMONBOT_KEY")) {
        snprintf(key, sizeof key, "%s", getenv("SALMONBOT_KEY"));
    } else {
        FILE *f = fopen("salmonnet.key", "r");
        if (f) {
            if (fgets(key, (int)sizeof key, f)) str_trim(key);
            fclose(f);
        }
    }
    if (key_file) {
        FILE *f = fopen(key_file, "r");
        if (!f) {
            fprintf(stderr, "cannot open key file '%s'\n", key_file);
            return 1;
        }
        if (!fgets(key, (int)sizeof key, f)) key[0] = '\0';
        str_trim(key);
        fclose(f);
    }
    if (!key[0]) {
        fprintf(stderr,
            "no network key: pass --key KEY / --key-file FILE / "
            "$SALMONBOT_KEY / ./salmonnet.key\n(the key is shown in the "
            "master's GUI, Workers tab)\n");
        return 1;
    }

    const char *connect = connect_ep ? connect_ep : getenv("SALMONBOT_CONNECT");
    if (!connect) connect = "tcp://127.0.0.1:5555";

    /* --mesh-probe: TCP-connect the master endpoint, print a verdict, exit */
    if (do_probe) {
        char desc[512], res[64];
        int st = mesh_probe_endpoint(connect, desc, sizeof desc, res, sizeof res);
        printf("master probe\n");
        printf("  connect: %s\n", connect);
        printf("  resolved: %s\n", res[0] ? res : "(n/a)");
        printf("  result:   %s\n", desc);
        printf("  %s\n", st == 0
               ? "PASS — the master's port answers; if authentication still "
                 "fails, check the network key and node id"
               : "FAIL — fix this before expecting the worker to authenticate");
        return st == 0 ? 0 : 1;
    }

    /* --check-config for a worker prints the local view */
    if (do_check) {
        printf("worker '%s'\n", g_cfg.salmon.node_id);
        printf("  master:  %s\n", connect);
        printf("  engine:  %s\n", cfg_engine_path());
        printf("  key:     %s\n", key[0] ? "(set)" : "(none)");
        return 0;
    }

    signal(SIGINT,  on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    LOGI("=== %s %s worker '%s' starting (master %s, config %s) ===",
         BOT_NAME, BOT_VERSION, g_cfg.salmon.node_id, connect, cfg_path);

    if (!mesh_worker_init(connect, key)) {
        LOGE("cannot dial the master — check --connect; try --mesh-probe");
        return 1;
    }

    worker_loop(NULL);
    return 0;
}
