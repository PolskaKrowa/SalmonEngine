/* mesh.c — ZeroMQ star network: one master ROUTER, many worker DEALERs.
 *
 * Topology: the master binds a ROUTER on salmonnet.yml's `listen`
 * endpoint; every worker's DEALER dials it, carrying its node_id as the
 * routing id.  All traffic is small JSON frames (see bot.h's protocol
 * block).  The master is the only node talking to lichess's event
 * stream; workers only open the game streams assigned to them.
 *
 * Authentication (challenge/response, shared network key K):
 *   worker  -> hello   {id, nonce_w, proof_w = sha256_hex(K|id|nonce_w)}
 *   master  -> welcome {ok, nonce_m, proof_m = sha256_hex(K|id|nonce_m), cfg}
 * Both sides prove possession of K without ever sending it.  A worker
 * whose id is not in the allowlist (when one is configured) or whose
 * proof does not verify is rejected with a reason and never trusted.
 * Heartbeats carry the worker's live per-game stats so the master's GUI
 * can show every game on every machine.
 *
 * All mesh calls happen on the bot's main thread; mesh_master_snapshot()
 * additionally takes the state mutex for the GUI thread.
 */
#define _GNU_SOURCE               /* getaddrinfo, socket, inet_ntop (c11) */
#include "bot.h"
#include "netcfg.h"
#include "sha256.h"
#include "zmqdecl.h"
#include <sys/socket.h>
#include <netdb.h>
#include <fcntl.h>
#include <poll.h>
#include <arpa/inet.h>

/* inbox for ack/nack events (drained by the master main loop) */
static MeshInbox g_inbox[32];
static int       g_inbox_n = 0;

static mesh_assign_cb g_assign_cb = NULL;
void mesh_set_assign_cb(mesh_assign_cb cb) { g_assign_cb = cb; }

int mesh_drain_inbox(MeshInbox *out, int max) {
    int n = 0;
    while (g_inbox_n > 0 && n < max)
        out[n++] = g_inbox[--g_inbox_n];
    return n;
}

static void inbox_push(bool ack, const char *game, const char *node) {
    if (g_inbox_n >= (int)(sizeof g_inbox / sizeof g_inbox[0])) return;
    MeshInbox *m = &g_inbox[g_inbox_n++];
    m->t = ack ? 1 : 0;
    snprintf(m->game, sizeof m->game, "%s", game ? game : "");
    snprintf(m->node, sizeof m->node, "%s", node ? node : "");
}

/* nonce from /dev/urandom (hex); falls back to time|counter */
static void make_nonce(char *out, size_t cap) {
    static const char hex[] = "0123456789abcdef";
    uint8_t rnd[32];
    FILE *f = fopen("/dev/urandom", "rb");
    if (f) {
        if (fread(rnd, 1, 16, f) != 16) {
            fclose(f);
            f = NULL;
        }
    }
    if (f) fclose(f);
    if (!f) {
        static unsigned counter = 0;
        char seed[80];
        snprintf(seed, sizeof seed, "nonce-%lld-%u",
                 (long long)time(NULL), ++counter);
        sha256(seed, strlen(seed), rnd);
    }
    for (size_t i = 0; i + 1 < cap && i / 2 < 16; i++)
        out[i] = hex[i & 1 ? rnd[i / 2] & 0x0f : rnd[i / 2] >> 4];
    out[32 < cap ? 32 : cap - 1] = '\0';
}

static void make_proof(const char *key, const char *id, const char *nonce,
                       char *out, size_t cap) {
    char buf[512];
    snprintf(buf, sizeof buf, "%s|%s|%s", key, id, nonce);
    sha256_hex(buf, out, cap);
}

/* ════════════════════════════════════════════════════════════════════
 * master side
 * ══════════════════════════════════════════════════════════════════ */

static void  *m_ctx    = NULL;
static void  *m_router = NULL;
static WorkerState m_workers[MESH_MAX_WORKERS];
static int    m_workers_n = 0;
static pthread_mutex_t m_workers_mtx = PTHREAD_MUTEX_INITIALIZER;

static WorkerState *mst_find(const char *id) {
    for (int i = 0; i < m_workers_n; i++)
        if (strcmp(m_workers[i].id, id) == 0) return &m_workers[i];
    return NULL;
}

/* slot for a worker we just saw (create or reuse; clears err) */
static WorkerState *mst_slot(const char *id) {
    WorkerState *w = mst_find(id);
    if (w) return w;
    if (m_workers_n >= MESH_MAX_WORKERS) return NULL;
    w = &m_workers[m_workers_n++];
    memset(w, 0, sizeof *w);
    snprintf(w->id, sizeof w->id, "%s", id);
    w->since_ms = now_ms();
    return w;
}

/* send a JSON frame to `id` over the ROUTER (id envelope + payload) */
static bool mst_send(const char *id, const char *payload) {
    if (!m_router) return false;
    if (zmq_send(m_router, id, strlen(id), ZMQ_SNDMORE) < 0) return false;
    if (zmq_send(m_router, payload, strlen(payload), 0) < 0) return false;
    return true;
}

static void mst_reject(WorkerState *w, const char *reason) {
    char j[256];
    snprintf(j, sizeof j, "{\"t\":\"welcome\",\"ok\":false,\"reason\":\"%.150s\"}",
             reason);
    mst_send(w->id, j);
    w->authed = false;
    w->online = false;
    snprintf(w->err, sizeof w->err, "%s", reason);
    LOGW("mesh: worker '%s' rejected: %s", w->id, reason);
}

/* the full welcome (mutual auth + everything the worker needs to run) */
static void mst_welcome(WorkerState *w, const char *key) {
    char nonce[40], proof[70], cfg[65536];
    make_nonce(nonce, sizeof nonce);
    make_proof(key, w->id, nonce, proof, sizeof proof);
    if (cfg_to_json(cfg, sizeof cfg) == 0) {
        mst_reject(w, "master failed to serialise its config bundle");
        return;
    }
    /* cfg is a complete JSON object; embed it directly */
    char j[131072];
    int n = snprintf(j, sizeof j,
        "{\"t\":\"welcome\",\"ok\":true,\"proto\":%d,\"nonce\":\"%s\","
        "\"proof\":\"%s\",\"hb\":%d,\"max\":%d,\"cfg\":%s}",
        MESH_PROTO_VERSION, nonce, proof, g_netcfg.hb_interval_ms,
        g_netcfg.max_games_per_worker, cfg);
    if (n < 0 || (size_t)n >= sizeof j) {
        mst_reject(w, "welcome too large");
        return;
    }
    if (!mst_send(w->id, j)) return;
    w->authed = true;
    w->online = true;
    w->err[0] = '\0';
    w->last_seen_ms = now_ms();
    w->max = g_netcfg.max_games_per_worker;
    LOGI("mesh: worker '%s' authenticated%s", w->id,
         w->allowlisted ? "" : " (open enrolment)");
}

static void mst_handle_hello(WorkerState *w, JVal *j, const char *key) {
    if (!key[0]) {
        mst_reject(w, "master has no network key configured — generate one in the GUI");
        return;
    }
    if ((int)j_getn(j, "proto") != MESH_PROTO_VERSION) {
        mst_reject(w, "protocol version mismatch (restart with the same build)");
        return;
    }
    const char *nonce = j_gets(j, "nonce");
    const char *proof = j_gets(j, "proof");
    if (!nonce || !proof) {
        mst_reject(w, "malformed hello (missing nonce/proof)");
        return;
    }
    /* id check first, so the GUI can show "unknown id" vs "bad key" */
    if (!netcfg_worker_allowed(w->id)) {
        w->allowlisted = false;
        mst_reject(w, "node_id not in the master's worker allowlist");
        return;
    }
    w->allowlisted = true;
    char expect[70];
    make_proof(key, w->id, nonce, expect, sizeof expect);
    if (strcmp(expect, proof) != 0) {
        mst_reject(w, "bad key proof (wrong network key)");
        return;
    }
    /* fresh hello after a restart: drop stale game list */
    if (!w->authed) w->n_games = 0;
    mst_welcome(w, key);
}

/* {"t":"hb","id":..,"load":..,"max":..,"games":[{...}]} */
static void mst_handle_hb(WorkerState *w, JVal *j) {
    if (!w->authed) {
        mst_reject(w, "unknown session — hello again please");
        return;
    }
    w->load = (int)j_getn(j, "load");
    w->max  = (int)j_getn(j, "max");
    w->online = true;
    w->last_seen_ms = now_ms();
    w->msgs++;

    w->n_games = 0;
    JVal *ga = j_get(j, "games");
    if (ga && ga->t == JT_ARR) {
        for (JVal *g = ga->child; g && w->n_games < MESH_MAX_GAMES_PER_WORKER;
             g = g->next) {
            GameStat *s = &w->games[w->n_games++];
            memset(s, 0, sizeof *s);
            snprintf(s->game_id, sizeof s->game_id, "%s",
                     j_gets(g, "g") ? j_gets(g, "g") : "?");
            snprintf(s->opp_name, sizeof s->opp_name, "%s",
                     j_gets(g, "opp") ? j_gets(g, "opp") : "?");
            snprintf(s->perf_name, sizeof s->perf_name, "%s",
                     j_gets(g, "perf") ? j_gets(g, "perf") : "");
            s->color   = (int)j_getn(g, "c");
            s->rated   = j_getb(g, "rated");
            s->is_corr = j_getb(g, "corr");
            s->ply     = (int)j_getn(g, "ply");
            snprintf(s->my_last_move, sizeof s->my_last_move, "%s",
                     j_gets(g, "mv") ? j_gets(g, "mv") : "");
            snprintf(s->opp_last_move, sizeof s->opp_last_move, "%s",
                     j_gets(g, "omv") ? j_gets(g, "omv") : "");
            s->eval_cp = (int)j_getn(g, "ev");
            s->mate_in = (int)j_getn(g, "m");
            s->depth   = (int)j_getn(g, "d");
            s->nodes   = (long)j_getn(g, "n");
            s->nps     = (long)j_getn(g, "nps");
            s->wtime_ms = (long)j_getn(g, "wt");
            s->btime_ms = (long)j_getn(g, "bt");
            snprintf(s->book_source, sizeof s->book_source, "%s",
                     j_gets(g, "src") ? j_gets(g, "src") : "");
            s->started_ms = (long)j_getn(g, "st");
            s->has_stats = j_getb(g, "hs");
        }
    }
}

static void mst_handle_msg(const char *id, const char *payload) {
    JVal *j = json_parse(payload);
    if (!j) { LOGW("mesh: bad json from '%.32s'", id); return; }

    const char *t = j_gets(j, "t");
    if (!t) { json_free(j); return; }

    pthread_mutex_lock(&m_workers_mtx);
    WorkerState *w = mst_slot(id);
    if (!w) {
        pthread_mutex_unlock(&m_workers_mtx);
        json_free(j);
        return;
    }
    if (w->since_ms == 0) w->since_ms = now_ms();

    if (strcmp(t, "hello") == 0) {
        char key[129];
        pthread_mutex_lock(&g_netcfg.mtx);
        snprintf(key, sizeof key, "%s", g_netcfg.key);
        pthread_mutex_unlock(&g_netcfg.mtx);
        mst_handle_hello(w, j, key);
    } else if (strcmp(t, "hb") == 0) {
        mst_handle_hb(w, j);
    } else if (strcmp(t, "ack") == 0 || strcmp(t, "nack") == 0) {
        const char *g = j_gets(j, "g");
        if (g) {
            inbox_push(t[0] == 'a', g, id);
            w->last_seen_ms = now_ms();
            w->online = true;
        }
    } else if (strcmp(t, "bye") == 0) {
        LOGI("mesh: worker '%s' signed off", w->id);
        w->online = false;
        w->authed = false;
        w->load = 0;
        w->n_games = 0;
        snprintf(w->err, sizeof w->err, "signed off");
    } else if (strcmp(t, "kick-ack") == 0) {
        /* worker acknowledging our kick: drop the entry */
        for (int i = 0; i < m_workers_n; i++)
            if (&m_workers[i] == w) {
                memmove(&m_workers[i], &m_workers[i + 1],
                        (size_t)(m_workers_n - i - 1) * sizeof m_workers[0]);
                m_workers_n--;
                break;
            }
    } else {
        LOGW("mesh: unknown message '%s' from '%s'", t, w->id);
    }
    pthread_mutex_unlock(&m_workers_mtx);
    json_free(j);
}

bool mesh_master_init(const char *listen_ep) {
    m_workers_n = 0;
    m_ctx = zmq_ctx_new();
    if (!m_ctx) {
        LOGE("zmq_ctx_new failed");
        return false;
    }
    m_router = zmq_socket(m_ctx, ZMQ_ROUTER);
    if (!m_router) {
        LOGE("zmq_socket(ROUTER) failed: %s", zmq_strerror(zmq_errno()));
        return false;
    }
    int linger = 0;
    zmq_setsockopt(m_router, ZMQ_LINGER, &linger, sizeof linger);
    int hwm = 1000;
    zmq_setsockopt(m_router, ZMQ_SNDHWM, &hwm, sizeof hwm);
    if (zmq_bind(m_router, listen_ep) != 0) {
        LOGE("cannot bind ROUTER on %s (%s) — is the port in use?",
             listen_ep, zmq_strerror(zmq_errno()));
        return false;
    }
    LOGI("mesh: ROUTER bound on %s (waiting for workers)", listen_ep);
    return true;
}

void mesh_master_shutdown(void) {
    if (m_router) {
        /* tell everyone we are going away */
        pthread_mutex_lock(&m_workers_mtx);
        for (int i = 0; i < m_workers_n; i++)
            if (m_workers[i].authed)
                mst_send(m_workers[i].id, "{\"t\":\"bye\"}");
        pthread_mutex_unlock(&m_workers_mtx);
        msleep(100);                       /* let the frames flush */
        zmq_close(m_router);
        m_router = NULL;
    }
    if (m_ctx) { zmq_ctx_destroy(m_ctx); m_ctx = NULL; }
}

void mesh_master_poll(int timeout_ms) {
    if (!m_router) { msleep(timeout_ms); return; }

    /* drain everything already queued, then wait up to timeout */
    for (;;) {
        zmq_pollitem_t it = { .socket = m_router, .fd = 0,
                              .events = ZMQ_POLLIN, .revents = 0 };
        int rc = zmq_poll(&it, 1, timeout_ms);
        if (rc <= 0 || !(it.revents & ZMQ_POLLIN)) return;
        timeout_ms = 0;                    /* next pass: drain without wait */

        char ident[256] = {0}, payload[32768] = {0};
        zmq_recv(m_router, ident, sizeof ident - 1, 0);
        size_t more = 0, morelen = sizeof more;
        zmq_getsockopt(m_router, ZMQ_RCVMORE, &more, &morelen);
        if (!more) continue;
        int r = zmq_recv(m_router, payload, sizeof payload - 1, 0);
        if (r < 0) continue;
        payload[r] = '\0';
        if (!ident[0]) continue;
        mst_handle_msg(ident, payload);
    }
}

bool mesh_master_assign(const char *game_id, const char *node_id) {
    char j[160];
    snprintf(j, sizeof j, "{\"t\":\"assign\",\"g\":\"%.16s\"}", game_id);
    pthread_mutex_lock(&m_workers_mtx);
    WorkerState *w = mst_find(node_id);
    bool ok = w && w->authed && mst_send(node_id, j);
    pthread_mutex_unlock(&m_workers_mtx);
    return ok;
}

void mesh_master_broadcast_cfg(void) {
    char cfg[65536];
    if (cfg_to_json(cfg, sizeof cfg) == 0) return;
    char j[131072];
    snprintf(j, sizeof j, "{\"t\":\"cfg\",\"cfg\":%s}", cfg);

    pthread_mutex_lock(&m_workers_mtx);
    int sent = 0;
    for (int i = 0; i < m_workers_n; i++)
        if (m_workers[i].authed && mst_send(m_workers[i].id, j)) sent++;
    pthread_mutex_unlock(&m_workers_mtx);
    LOGI("mesh: pushed config bundle to %d worker(s)", sent);
}

void mesh_master_kick(const char *node_id, const char *reason) {
    char j[256];
    snprintf(j, sizeof j, "{\"t\":\"kick\",\"reason\":\"%.180s\"}",
             reason ? reason : "kicked by the master");
    pthread_mutex_lock(&m_workers_mtx);
    for (int i = 0; i < m_workers_n; i++) {
        if (strcmp(m_workers[i].id, node_id) == 0) {
            mst_send(node_id, j);
            LOGI("mesh: kicked worker '%s' (%s)", node_id,
                 reason ? reason : "no reason given");
            memmove(&m_workers[i], &m_workers[i + 1],
                    (size_t)(m_workers_n - i - 1) * sizeof m_workers[0]);
            m_workers_n--;
            break;
        }
    }
    pthread_mutex_unlock(&m_workers_mtx);
}

int mesh_master_snapshot(WorkerSnap *out, int max) {
    pthread_mutex_lock(&m_workers_mtx);
    long now = now_ms();
    int n = m_workers_n < max ? m_workers_n : max;
    for (int i = 0; i < n; i++) {
        WorkerState *w = &m_workers[i];
        bool online = w->online &&
                      (now - w->last_seen_ms) < (long)g_netcfg.worker_timeout_ms;
        w->online = online;               /* refresh before copying */
        out[i] = *w;
    }
    pthread_mutex_unlock(&m_workers_mtx);
    return n;
}

int mesh_master_online_workers(void) {
    pthread_mutex_lock(&m_workers_mtx);
    long now = now_ms();
    int n = 0;
    for (int i = 0; i < m_workers_n; i++)
        if (m_workers[i].authed && m_workers[i].online &&
            (now - m_workers[i].last_seen_ms) < (long)g_netcfg.worker_timeout_ms)
            n++;
    pthread_mutex_unlock(&m_workers_mtx);
    return n;
}

/* least-loaded authenticated+alive worker (master calls this from its
 * main loop when deciding where a new game goes) */
bool mesh_master_pick_worker(char *out, size_t cap) {
    pthread_mutex_lock(&m_workers_mtx);
    long now = now_ms();
    bool found = false;
    int  best_load = 0;
    char best[64] = "";
    for (int i = 0; i < m_workers_n; i++) {
        WorkerState *w = &m_workers[i];
        if (!w->authed) continue;
        if ((now - w->last_seen_ms) >= (long)g_netcfg.worker_timeout_ms) continue;
        int load = w->load;
        if (load >= w->max) continue;
        if (!found || load < best_load) {
            found = true;
            best_load = load;
            snprintf(best, sizeof best, "%.63s", w->id);
        }
    }
    pthread_mutex_unlock(&m_workers_mtx);
    if (found) snprintf(out, cap, "%.63s", best);
    return found;
}

/* ════════════════════════════════════════════════════════════════════
 * worker side
 * ══════════════════════════════════════════════════════════════════ */

static void  *w_ctx    = NULL;
static void  *w_dealer = NULL;
static bool   w_authed = false;
static long   w_last_hb_ms = 0;
static long   w_last_seen_master_ms = 0;
static char   w_master_addr[128];
static char   w_key[129];
static char   w_pending_nonce[40];

bool mesh_worker_authed(void) { return w_authed; }

bool mesh_worker_init(const char *connect_ep, const char *key) {
    w_authed = false;
    w_last_hb_ms = 0;
    snprintf(w_master_addr, sizeof w_master_addr, "%s", connect_ep);
    snprintf(w_key, sizeof w_key, "%s", key ? key : "");

    w_ctx = zmq_ctx_new();
    if (!w_ctx) {
        LOGE("zmq_ctx_new failed");
        return false;
    }
    w_dealer = zmq_socket(w_ctx, ZMQ_DEALER);
    if (!w_dealer) {
        LOGE("zmq_socket(DEALER) failed: %s", zmq_strerror(zmq_errno()));
        return false;
    }
    zmq_setsockopt(w_dealer, ZMQ_ROUTING_ID,
                   g_cfg.salmon.node_id, strlen(g_cfg.salmon.node_id));
    int linger = 0;
    zmq_setsockopt(w_dealer, ZMQ_LINGER, &linger, sizeof linger);
    int reconnect_ivl = 2000;
    zmq_setsockopt(w_dealer, ZMQ_RECONNECT_IVL, &reconnect_ivl, sizeof reconnect_ivl);
    if (zmq_connect(w_dealer, connect_ep) != 0) {
        LOGE("DEALER connect to %s failed: %s",
             connect_ep, zmq_strerror(zmq_errno()));
        zmq_close(w_dealer);
        w_dealer = NULL;
        return false;
    }
    /* ZeroMQ connects asynchronously: the first hello/heartbeat confirms
     * the master is actually there. */
    LOGI("mesh: dialing master %s as '%s' (async; hello confirms it)",
         connect_ep, g_cfg.salmon.node_id);
    return true;
}

void mesh_worker_shutdown(void) {
    if (w_dealer) {
        mesh_worker_send_bye();
        msleep(100);
        zmq_close(w_dealer);
        w_dealer = NULL;
    }
    if (w_ctx) { zmq_ctx_destroy(w_ctx); w_ctx = NULL; }
}

static bool w_send(const char *json) {
    if (!w_dealer) return false;
    return zmq_send(w_dealer, json, strlen(json), 0) >= 0;
}

void mesh_worker_send_bye(void) {
    w_send("{\"t\":\"bye\"}");
}

static void w_send_hello(void) {
    make_nonce(w_pending_nonce, sizeof w_pending_nonce);
    char proof[70];
    make_proof(w_key, g_cfg.salmon.node_id, w_pending_nonce, proof, sizeof proof);
    char j[256];
    snprintf(j, sizeof j,
             "{\"t\":\"hello\",\"id\":\"%.48s\",\"nonce\":\"%s\","
             "\"proof\":\"%s\",\"proto\":%d}",
             g_cfg.salmon.node_id, w_pending_nonce, proof, MESH_PROTO_VERSION);
    if (w_send(j)) LOGI("mesh: hello sent to master (authenticating)");
}

void mesh_worker_send_ack(const char *game_id, bool took) {
    char j[160];
    snprintf(j, sizeof j, "{\"t\":\"%s\",\"g\":\"%.16s\"}",
             took ? "ack" : "nack", game_id);
    w_send(j);
}

/* heartbeat with the live per-game stats for the master's GUI */
void mesh_worker_tick(void) {
    if (!w_dealer) return;
    long now = now_ms();
    if (!w_authed) {
        /* authenticate (first) — retry every interval until welcome */
        if (now - w_last_hb_ms < 2000) return;    /* hello backoff */
        w_last_hb_ms = now;
        w_send_hello();
        return;
    }

    int hb_ms = g_netcfg.hb_interval_ms;
    if (hb_ms < 100) hb_ms = 100;
    if (now - w_last_hb_ms < hb_ms) return;
    w_last_hb_ms = now;

    GameStat gs[64];
    int n = game_stats_snapshot(gs, 64);
    if (n > MESH_MAX_GAMES_PER_WORKER) n = MESH_MAX_GAMES_PER_WORKER;

    char j[32768];
    size_t pos = 0;
    int w1 = snprintf(j + pos, sizeof j - pos,
        "{\"t\":\"hb\",\"id\":\"%.48s\",\"load\":%d,\"max\":%d,\"games\":[",
        g_cfg.salmon.node_id, (int)atomic_load(&g_games_active),
        g_cfg.salmon.max_games_per_node);
    if (w1 < 0 || (size_t)w1 >= sizeof j - pos) return;
    pos += (size_t)w1;

    for (int i = 0; i < n && pos + 512 < sizeof j; i++) {
        GameStat *s = &gs[i];
        char opp[2 * 64 + 8] = "";
        json_escape_append(opp, sizeof opp, 0, s->opp_name);
        int w2 = snprintf(j + pos, sizeof j - pos,
            "%s{\"g\":\"%.15s\",\"opp\":\"%s\",\"perf\":\"%.20s\",\"c\":%d,"
            "\"rated\":%s,\"corr\":%s,\"ply\":%d,\"mv\":\"%.10s\","
            "\"omv\":\"%.10s\",\"ev\":%d,\"m\":%d,\"d\":%d,\"n\":%ld,"
            "\"nps\":%ld,\"wt\":%ld,\"bt\":%ld,\"src\":\"%.10s\",\"st\":%ld,"
            "\"hs\":%s}",
            i ? "," : "", s->game_id, opp, s->perf_name, s->color,
            s->rated ? "true" : "false", s->is_corr ? "true" : "false",
            s->ply, s->my_last_move, s->opp_last_move, s->eval_cp, s->mate_in,
            s->depth, s->nodes, s->nps, s->wtime_ms, s->btime_ms,
            s->book_source, s->started_ms, s->has_stats ? "true" : "false");
        if (w2 < 0 || (size_t)w2 >= sizeof j - pos) return;
        pos += (size_t)w2;
    }
    if (pos + 4 < sizeof j) {
        j[pos++] = ']';
        j[pos++] = '}';
        j[pos] = '\0';
    }
    w_send(j);
}

static void w_handle_welcome(JVal *j) {
    bool ok = j_getb(j, "ok");
    if (!ok) {
        const char *reason = j_gets(j, "reason");
        if (w_authed || w_last_seen_master_ms == 0)
            LOGE("mesh: master refused us: %s",
                 reason ? reason : "no reason given");
        w_authed = false;
        return;                            /* tick() will retry hello */
    }

    /* verify the master's proof before trusting its config */
    const char *nonce = j_gets(j, "nonce");
    const char *proof = j_gets(j, "proof");
    if (nonce && proof) {
        char expect[70];
        make_proof(w_key, g_cfg.salmon.node_id, nonce, expect, sizeof expect);
        /* the master proves sha256(key|OUR id|its nonce) — it must know
         * both the key and which worker it is talking to */
        if (strcmp(expect, proof) != 0) {
            LOGE("mesh: master failed authentication (bad proof) — ignoring");
            w_authed = false;
            return;
        }
    } else if (w_key[0]) {
        LOGW("mesh: welcome carried no proof — ignoring");
        return;
    }

    w_authed = true;
    w_last_seen_master_ms = now_ms();

    /* limits + the full config bundle */
    int hb = (int)j_getn(j, "hb");
    if (hb >= 100) {
        pthread_mutex_lock(&g_netcfg.mtx);
        g_netcfg.hb_interval_ms = hb;
        pthread_mutex_unlock(&g_netcfg.mtx);
    }
    int mx = (int)j_getn(j, "max");
    if (mx >= 1) g_cfg.salmon.max_games_per_node = mx;

    JVal *cfg = j_get(j, "cfg");
    if (cfg && cfg->t == JT_OBJ && cfg_apply_jval(cfg))
        LOGI("mesh: config bundle applied (engine '%s' in %s)",
             g_cfg.engine.name, g_cfg.engine.dir);

    LOGI("mesh: authenticated by master (hb every %dms)",
         hb >= 100 ? hb : g_netcfg.hb_interval_ms);
}

static void w_handle_msg(const char *payload) {
    JVal *j = json_parse(payload);
    if (!j) { LOGW("mesh: bad json from master"); return; }
    const char *t = j_gets(j, "t");
    if (!t) { json_free(j); return; }

    if (strcmp(t, "welcome") == 0) {
        w_handle_welcome(j);
    } else if (strcmp(t, "cfg") == 0) {
        JVal *cfg = j_get(j, "cfg");
        if (cfg && cfg->t == JT_OBJ && w_authed) {
            if (cfg_apply_jval(cfg))
                LOGI("mesh: config bundle updated at runtime");
            else
                LOGW("mesh: config bundle rejected (bad fields)");
        }
    } else if (strcmp(t, "assign") == 0) {
        const char *g = j_gets(j, "g");
        if (g && g_assign_cb) g_assign_cb(g);
    } else if (strcmp(t, "kick") == 0) {
        LOGW("mesh: master kicked us: %s",
             j_gets(j, "reason") ? j_gets(j, "reason") : "no reason");
        w_send("{\"t\":\"kick-ack\"}");
        g_stop = 3;                        /* drain & exit worker */
    } else if (strcmp(t, "bye") == 0) {
        LOGI("mesh: master signed off; games continue, no new ones");
        w_authed = false;
    }
    json_free(j);
}

bool mesh_worker_poll(int timeout_ms) {
    if (!w_dealer) { msleep(timeout_ms); return false; }

    bool handled = false;
    for (;;) {
        zmq_pollitem_t it = { .socket = w_dealer, .fd = 0,
                              .events = ZMQ_POLLIN, .revents = 0 };
        int rc = zmq_poll(&it, 1, timeout_ms);
        if (rc <= 0 || !(it.revents & ZMQ_POLLIN)) return handled;
        timeout_ms = 0;                    /* next pass: drain without wait */

        char payload[32768] = {0};
        int r = zmq_recv(w_dealer, payload, sizeof payload - 1, 0);
        if (r < 0) return handled;
        payload[r] = '\0';
        w_handle_msg(payload);
        w_last_seen_master_ms = now_ms();
        handled = true;
    }
}

/* ════════════════════════════════════════════════════════════════════
 * raw TCP probe of an endpoint (deployment diagnostics)
 * ══════════════════════════════════════════════════════════════════ */

static bool parse_tcp_endpoint(const char *ep, char *host, size_t hcap,
                                char *port, size_t pcap) {
    if (strncmp(ep, "tcp://", 6) != 0) return false;
    const char *p = ep + 6;
    const char *colon = strrchr(p, ':');
    if (!colon || (size_t)(colon - p) >= hcap || strlen(colon + 1) >= pcap)
        return false;
    if (*p == '[' && colon > p && colon[-1] == ']') {   /* [v6]:port */
        size_t n = (size_t)(colon - 1 - (p + 1));
        if (n >= hcap) return false;
        memcpy(host, p + 1, n); host[n] = '\0';
    } else {
        size_t n = (size_t)(colon - p);
        memcpy(host, p, n); host[n] = '\0';
    }
    snprintf(port, pcap, "%s", colon + 1);
    return *host && *port;
}

int mesh_probe_endpoint(const char *endpoint, char *desc, size_t cap,
                        char *resolved, size_t rcap) {
    char host[192], port[16];
    if (resolved) resolved[0] = '\0';
    if (!parse_tcp_endpoint(endpoint, host, sizeof host,
                            port, sizeof port)) {
        if (desc) snprintf(desc, cap, "'%s' is not tcp://host:port", endpoint);
        return -1;
    }

    struct addrinfo hints = {0};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *ai = NULL;
    int rc = getaddrinfo(host, port, &hints, &ai);
    if (rc != 0) {
        if (desc) snprintf(desc, cap, "DNS: cannot resolve '%s' (%s)", host,
                           gai_strerror(rc));
        return 3;
    }
    struct addrinfo *a;
    char addrbuf[96] = "?";
    int status = 2;
    for (a = ai; a; a = a->ai_next) {
        void *addr;
        if (a->ai_family == AF_INET)      addr = &((struct sockaddr_in *)a->ai_addr)->sin_addr;
        else                              addr = &((struct sockaddr_in6 *)a->ai_addr)->sin6_addr;
        char pres[64];
        if (!inet_ntop(a->ai_family, addr, pres, sizeof pres)) continue;
        snprintf(addrbuf, sizeof addrbuf, "%s:%s", pres, port);

        int fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (fd < 0) continue;
        fcntl(fd, F_SETFL, O_NONBLOCK);
        connect(fd, a->ai_addr, a->ai_addrlen);
        struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
        int pr = poll(&pfd, 1, 3000);
        if (pr > 0) {
            int soerr = 0; socklen_t l = sizeof soerr;
            getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &l);
            if (soerr == 0) { close(fd); status = 0; break; }
            if (soerr == ECONNREFUSED) status = 1;
        }
        close(fd);
        if (pr == 0) status = 2;      /* timeout: silent drop, likely firewall */
    }
    if (resolved) snprintf(resolved, rcap, "%s", addrbuf);
    freeaddrinfo(ai);

    if (desc) {
        switch (status) {
        case 0:  snprintf(desc, cap, "TCP connect to %s OK", addrbuf); break;
        case 1:  snprintf(desc, cap,
                          "TCP connect to %s REFUSED — the master machine is up "
                          "but nothing listens on that port: is salmonbot "
                          "running there in --master mode?",
                          addrbuf);
                 break;
        case 2:  snprintf(desc, cap,
                          "TCP connect to %s TIMED OUT — packets are dropped "
                          "(firewall/security group/NAT) or the master is "
                          "down", addrbuf);
                 break;
        case 3:  snprintf(desc, cap, "DNS failure for '%s'", host); break;
        default: snprintf(desc, cap, "probe failed (%s)", addrbuf); break;
        }
    }
    return status;
}
