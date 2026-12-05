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
#define _GNU_SOURCE               /* getaddrinfo, socket, inet_ntop (c11) */
#include "bot.h"
#include "zmqdecl.h"
#include <sys/socket.h>
#include <netdb.h>
#include <fcntl.h>
#include <poll.h>
#include <arpa/inet.h>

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
    /* Split-brain fencing: when the expected peer id is configured and we
     * are the "greater" node, we NEVER self-elect — even if the peer is
     * unseen (network split).  Otherwise a split makes both nodes leader,
     * both open the shared account's event stream, and lichess kills the
     * older stream on each reconnect: the open/dropped/open war.  With
     * fencing the lowest node_id always owns the event stream; the mesh
     * being down costs game partitioning, not the account. */
    if (g_cfg.salmon.peer_id[0] &&
        strcmp(g_cfg.salmon.node_id, g_cfg.salmon.peer_id) > 0)
        return false;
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
    if (dealer_send_json(j)) g_mesh.hb_sent++;
}

int mesh_drain_inbox(MeshInbox *out, int max) {
    int n = 0;
    while (g_inbox_n > 0 && n < max) {
        out[n++] = g_inbox[--g_inbox_n];
    }
    return n;
}

/* ── raw TCP probe of mesh_peer (deployment diagnostics) ───────────── */

/* parse "tcp://host:port" (ipv6 [..]:port allowed); out host/port */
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

int mesh_probe_peer(char *desc, size_t cap, char *resolved, size_t rcap) {
    char host[192], port[16];
    if (!g_cfg.salmon.mesh_peer[0]) {
        if (desc) snprintf(desc, cap, "no mesh_peer configured (solo node)");
        return -1;
    }
    if (resolved) resolved[0] = '\0';
    if (!parse_tcp_endpoint(g_cfg.salmon.mesh_peer, host, sizeof host,
                            port, sizeof port)) {
        if (desc) snprintf(desc, cap, "mesh_peer '%s' is not tcp://host:port",
                           g_cfg.salmon.mesh_peer);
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
    char addrbuf[64] = "?";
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
                          "TCP connect to %s REFUSED — the peer machine is up "
                          "but nothing listens on that port: is salmonbot "
                          "running there, and is its mesh_listen port right?",
                          addrbuf);
                 break;
        case 2:  snprintf(desc, cap,
                          "TCP connect to %s TIMED OUT — packets are dropped "
                          "(firewall/security group/NAT) or the peer is down; "
                          "the peer's ROUTER must be reachable from THIS "
                          "machine in both directions", addrbuf);
                 break;
        case 3:  snprintf(desc, cap, "DNS failure for '%s'", host); break;
        default: snprintf(desc, cap, "probe failed (%s)", addrbuf); break;
        }
    }
    return status;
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
            if (strcmp(id, g_cfg.salmon.node_id) == 0)
                LOGE("mesh: received a heartbeat carrying MY OWN node_id '%s' "
                     "— either both machines use the same node_id (make them "
                     "unique per machine) or mesh_peer points back at this "
                     "machine (point it at the OTHER machine's mesh_listen)", id);
            if (g_cfg.salmon.peer_id[0] && strcmp(g_cfg.salmon.peer_id, id) != 0)
                LOGW("mesh: peer announced id '%s' but salmon.peer_id is '%s' "
                     "— one of the two configs is wrong (peer_id should equal "
                     "the other machine's node_id)", id, g_cfg.salmon.peer_id);
            if (g_mesh.peer_id[0] && strcmp(g_mesh.peer_id, id) != 0)
                LOGW("mesh: peer id changed %s -> %s", g_mesh.peer_id, id);
            snprintf(g_mesh.peer_id, sizeof g_mesh.peer_id, "%s", id);
        }
        atomic_store(&g_mesh.peer_load, (int)j_getn(j, "load"));
        atomic_store(&g_mesh.peer_max, (int)j_getn(j, "max"));
        atomic_store(&g_mesh.peer_last_seen, now_monotonic());
        atomic_store(&g_mesh.peer_alive, true);
        atomic_store(&g_mesh.peer_knows_us, true);
        g_mesh.msg_recv++;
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
