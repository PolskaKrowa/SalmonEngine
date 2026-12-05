/* mesh.c — ZeroMQ ROUTER/DEALER mesh for two-machine game partitioning.
 *
 * Topology: BOTH nodes bind their own ROUTER on mesh_listen AND connect
 * their own DEALER to the peer's ROUTER.  Each node's DEALER carries its
 * routing id (= node_id), so the peer learns who we are from the first
 * message.  Messages are small JSON objects:
 *
 *   {"t":"hb","id":"alpha","load":2,"max":8,"lead":true}   heartbeat (5s)
 *   {"t":"assign","g":"<gameId>"}     leader -> follower: play this game
 *   {"t":"ack","g":"<gameId>"}        follower -> leader: accepted it
 *   {"t":"nack","g":"<gameId>"}       follower -> leader: no capacity
 *   {"t":"bye"}                       clean shutdown notice
 *
 * Leader election: the live node with the lexicographically smallest
 * node_id leads (runs the lichess event stream and dispatches games).
 * If the peer is unseen for peer_timeout_ms, the remaining node takes
 * over; when the leader returns, the higher-id node steps down the
 * moment it sees the heartbeat again.
 *
 * All mesh calls happen on the main thread only.
 */
#include "bot.h"
#include "zmqdecl.h"

MeshState g_mesh;

static void  *z_ctx    = NULL;
static void  *z_router = NULL;
static void  *z_dealer = NULL;

static mesh_assign_cb g_assign_cb = NULL;

/* inbox for ack/nack events (drained by main) */
static MeshInbox g_inbox[16];
static int       g_inbox_n = 0;

bool mesh_peer_available(void) {
    if (!g_cfg.salmon.mesh_peer[0]) return false;
    if (!atomic_load(&g_mesh.peer_knows_us)) return false;
    double age = now_monotonic() - atomic_load(&g_mesh.peer_last_seen);
    return age * 1000.0 < (double)g_cfg.salmon.peer_timeout_ms;
}

bool mesh_i_am_leader(void) {
    if (!g_cfg.salmon.mesh_peer[0]) return true;              /* solo node */
    if (!mesh_peer_available()) return true;           /* peer dead */
    return strcmp(g_cfg.salmon.node_id, g_mesh.peer_id) < 0;  /* lowest id leads */
}

void mesh_set_assign_cb(mesh_assign_cb cb) { g_assign_cb = cb; }

bool mesh_init(void) {
    memset(&g_mesh, 0, sizeof g_mesh);
    atomic_store(&g_mesh.peer_last_seen, 0.0);
    atomic_store(&g_mesh.peer_alive, false);
    atomic_store(&g_mesh.peer_knows_us, false);
    atomic_store(&g_mesh.peer_load, 0);
    atomic_store(&g_mesh.peer_max, 0);

    z_ctx = zmq_ctx_new();
    if (!z_ctx) {
        LOGE("zmq_ctx_new failed");
        return false;
    }

    if (g_cfg.salmon.mesh_listen[0]) {
        z_router = zmq_socket(z_ctx, ZMQ_ROUTER);
        if (!z_router || zmq_bind(z_router, g_cfg.salmon.mesh_listen) != 0) {
            LOGE("cannot bind ROUTER on %s (%s) — peer cannot reach us!",
                 g_cfg.salmon.mesh_listen, zmq_strerror(zmq_errno()));
            if (z_router) { zmq_close(z_router); z_router = NULL; }
        } else {
            LOGI("ROUTER bound on %s", g_cfg.salmon.mesh_listen);
        }
    }

    if (g_cfg.salmon.mesh_peer[0]) {
        z_dealer = zmq_socket(z_ctx, ZMQ_DEALER);
        if (!z_dealer) {
            LOGE("zmq_socket(DEALER) failed: %s", zmq_strerror(zmq_errno()));
            return z_router != NULL;   /* router alone still works */
        }
        zmq_setsockopt(z_dealer, ZMQ_ROUTING_ID,
                       g_cfg.salmon.node_id, strlen(g_cfg.salmon.node_id));
        int linger = 0;
        zmq_setsockopt(z_dealer, ZMQ_LINGER, &linger, sizeof linger);
        int rc = zmq_connect(z_dealer, g_cfg.salmon.mesh_peer);
        if (rc != 0) {
            LOGE("DEALER connect to %s failed: %s",
                 g_cfg.salmon.mesh_peer, zmq_strerror(zmq_errno()));
            zmq_close(z_dealer);
            z_dealer = NULL;
        } else {
            /* ZeroMQ connects asynchronously: this does NOT mean the peer is
             * reachable.  Watch for "mesh: peer '...' is reachable" in the log. */
            LOGI("DEALER dialing peer %s (async; first heartbeat confirms it)",
                 g_cfg.salmon.mesh_peer);
        }
    }
    return true;
}

void mesh_shutdown(void) {
    if (z_dealer) { zmq_close(z_dealer); z_dealer = NULL; }
    if (z_router) { zmq_close(z_router); z_router = NULL; }
    if (z_ctx)    { zmq_ctx_destroy(z_ctx); z_ctx = NULL; }
}

/* dealer -> peer's ROUTER (peer receives [our id][payload]) */
static bool dealer_send_json(const char *json) {
    if (!z_dealer) return false;
    int rc = zmq_send(z_dealer, json, strlen(json), 0);
    if (rc < 0) {
        LOGW("zmq_send failed: %s", zmq_strerror(zmq_errno()));
        return false;
    }
    return true;
}

bool mesh_send_assign(const char *game_id) {
    char j[160];
    snprintf(j, sizeof j, "{\"t\":\"assign\",\"g\":\"%s\"}", game_id);
    return dealer_send_json(j);
}

bool mesh_send_ack(const char *game_id, bool took) {
    char j[160];
    snprintf(j, sizeof j, "{\"t\":\"%s\",\"g\":\"%s\"}",
             took ? "ack" : "nack", game_id);
    return dealer_send_json(j);
}

bool mesh_send_bye(void) {
    return dealer_send_json("{\"t\":\"bye\"}");
}

void mesh_send_hb(void) {
    if (!z_dealer) return;
    char j[256];
    snprintf(j, sizeof j,
             "{\"t\":\"hb\",\"id\":\"%s\",\"load\":%d,\"max\":%d,\"lead\":%s}",
             g_cfg.salmon.node_id,
             atomic_load(&g_games_active),
             g_cfg.salmon.max_games_per_node,
             mesh_i_am_leader() ? "true" : "false");
    dealer_send_json(j);
}

int mesh_drain_inbox(MeshInbox *out, int max) {
    int n = 0;
    while (g_inbox_n > 0 && n < max) {
        out[n++] = g_inbox[--g_inbox_n];
    }
    return n;
}

/* ── message handling ─────────────────────────────────────────────── */

static void handle_msg(const char *payload) {
    JVal *j = json_parse(payload);
    if (!j) { LOGW("mesh: bad json: %.80s", payload); return; }

    const char *t = j_gets(j, "t");
    if (!t) { json_free(j); return; }

    if (strcmp(t, "hb") == 0) {
        const char *id = j_gets(j, "id");
        if (id && *id) {
            if (g_mesh.peer_id[0] && strcmp(g_mesh.peer_id, id) != 0)
                LOGW("mesh: peer id changed %s -> %s", g_mesh.peer_id, id);
            snprintf(g_mesh.peer_id, sizeof g_mesh.peer_id, "%s", id);
        }
        atomic_store(&g_mesh.peer_load, (int)j_getn(j, "load"));
        atomic_store(&g_mesh.peer_max, (int)j_getn(j, "max"));
        atomic_store(&g_mesh.peer_last_seen, now_monotonic());
        atomic_store(&g_mesh.peer_alive, true);
        atomic_store(&g_mesh.peer_knows_us, true);
    } else if (strcmp(t, "assign") == 0) {
        const char *g = j_gets(j, "g");
        if (g && g_assign_cb) g_assign_cb(g);
    } else if (strcmp(t, "ack") == 0 || strcmp(t, "nack") == 0) {
        const char *g = j_gets(j, "g");
        if (g && g_inbox_n < (int)(sizeof g_inbox / sizeof g_inbox[0])) {
            MeshInbox m;
            m.t = (t[1] == 'c');       /* 'a'ck -> 1 ('a' then 'c'); 'n'ack -> 0 */
            snprintf(m.game, sizeof m.game, "%s", g);
            g_inbox[g_inbox_n++] = m;
        }
    } else if (strcmp(t, "bye") == 0) {
        LOGI("mesh: peer signed off");
        atomic_store(&g_mesh.peer_alive, false);
        atomic_store(&g_mesh.peer_knows_us, false);
        atomic_store(&g_mesh.peer_last_seen, 0.0);
    }
    json_free(j);
}

bool mesh_poll(int timeout_ms) {
    if (!z_router && !z_dealer) { msleep(timeout_ms); return false; }

    zmq_pollitem_t items[2];
    int n = 0;
    int ri = -1, di = -1;
    if (z_router) {
        ri = n;
        items[n].socket = z_router; items[n].fd = 0;
        items[n].events = ZMQ_POLLIN; items[n].revents = 0;
        n++;
    }
    if (z_dealer) {
        di = n;
        items[n].socket = z_dealer; items[n].fd = 0;
        items[n].events = ZMQ_POLLIN; items[n].revents = 0;
        n++;
    }

    int rc = zmq_poll(items, n, timeout_ms);
    if (rc <= 0) return false;

    bool handled = false;

    if (ri >= 0 && (items[ri].revents & ZMQ_POLLIN)) {
        char ident[256] = {0}, payload[4096] = {0};
        zmq_recv(z_router, ident, sizeof ident - 1, 0);
        size_t more = 0, morelen = sizeof more;
        zmq_getsockopt(z_router, ZMQ_RCVMORE, &more, &morelen);
        if (more) {
            int r = zmq_recv(z_router, payload, sizeof payload - 1, 0);
            if (r >= 0) {
                payload[r] = '\0';
                handle_msg(payload);
                handled = true;
            }
        }
    }
    if (di >= 0 && (items[di].revents & ZMQ_POLLIN)) {
        char payload[4096] = {0};
        int r = zmq_recv(z_dealer, payload, sizeof payload - 1, 0);
        if (r >= 0) {
            payload[r] = '\0';
            handle_msg(payload);
            handled = true;
        }
    }
    return handled;
}

int mesh_peer_load(void)  { return atomic_load(&g_mesh.peer_load); }
int mesh_peer_max(void)   { return atomic_load(&g_mesh.peer_max); }
