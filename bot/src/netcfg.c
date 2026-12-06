/* netcfg.c — SalmonNet network configuration + worker config bundle.
 *
 * Replaces the old `salmon:` section of config.yml: the master's FLTK
 * GUI owns these settings and persists them to salmonnet.yml.  Everything
 * a worker needs is serialised by cfg_to_json() and pushed to it over the
 * mesh after authentication (welcome / cfg messages); cfg_apply_json()
 * is the worker side of that.
 *
 * The salmonnet.yml schema (all optional):
 *
 *   listen: tcp://0.0.0.0:5555     # master ROUTER bind endpoint
 *   network_key: <64 hex chars>    # shared key; generated when absent
 *   heartbeat_ms: 5000            # worker heartbeat period
 *   worker_timeout_ms: 15000      # heartbeat silence = worker dead
 *   max_games_per_worker: 8       # per-worker game cap
 *   master_plays: true            # the master itself also plays games
 *   workers:                      # allowlist (empty/absent = open enrolment)
 *     - id: garage-1
 *       note: the rack in the garage
 *   chessdb_base: ...             # book endpoints + coaching (pushed to
 *   tablebase_base: ...           #   every worker; the GUI's Engine tab
 *   annotate_default: false       #   edits these, hand edits work too)
 */
#include "bot.h"
#include "netcfg.h"
#include "sha256.h"

NetCfg g_netcfg;

/* json.c accessors carry no defaults; the bundle applier wants them */
static double jn(const JVal *obj, const char *key, double dflt) {
    const JVal *v = j_get(obj, key);
    return v ? j_num(v) : dflt;
}
static bool jb(const JVal *obj, const char *key, bool dflt) {
    const JVal *v = j_get(obj, key);
    if (!v) return dflt;
    if (v->t == JT_BOOL) return v->num != 0;
    return dflt;
}

/* ── defaults / load / save ─────────────────────────────────────────── */

static void lock(void)   { pthread_mutex_lock(&g_netcfg.mtx); }
static void unlock(void) { pthread_mutex_unlock(&g_netcfg.mtx); }

void netcfg_defaults(void) {
    pthread_mutex_destroy(&g_netcfg.mtx);
    memset(&g_netcfg, 0, sizeof g_netcfg);
    pthread_mutex_init(&g_netcfg.mtx, NULL);
    snprintf(g_netcfg.listen, sizeof g_netcfg.listen, "%s", "tcp://0.0.0.0:5555");
    g_netcfg.hb_interval_ms   = 5000;
    g_netcfg.worker_timeout_ms = 15000;
    g_netcfg.max_games_per_worker = 8;
    g_netcfg.master_plays    = true;
    g_netcfg.key[0]          = '\0';
    g_netcfg.cfg_path[0]     = '\0';
}

bool netcfg_load(const char *path) {
    lock();
    char listen[128]; int hb = 0, to = 0, mg = 0;
    bool master_plays = g_netcfg.master_plays;
    char key[129]; snprintf(key, sizeof key, "%s", g_netcfg.key);
    snprintf(g_netcfg.cfg_path, sizeof g_netcfg.cfg_path, "%s", path);
    unlock();

    FILE *f = fopen(path, "r");
    if (!f) return true;               /* missing file: keep defaults */
    fclose(f);

    YNode *root = yaml_parse_file(path);
    if (!root || root->t != Y_MAP) {
        if (root) yaml_free(root);
        LOGW("salmonnet: cannot parse '%s' as a YAML mapping — using defaults",
             path);
        return false;
    }

    snprintf(listen, sizeof listen, "%s",
             y_gets(root, "listen") ? y_gets(root, "listen") : "tcp://0.0.0.0:5555");
    hb = (int)y_getn(root, "heartbeat_ms", 5000);
    to = (int)y_getn(root, "worker_timeout_ms", 15000);
    mg = (int)y_getn(root, "max_games_per_worker", 8);
    master_plays = y_getb(root, "master_plays", true);
    const char *k = y_gets(root, "network_key");
    if (k && *k) snprintf(key, sizeof key, "%s", k);

    /* the old `salmon:` keys live here now (the GUI's Engine tab edits
     * these; a headless master can still hand-write them) */
    SalmonCfg *s = &g_cfg.salmon;
    const char *e;
    if ((e = y_gets(root, "chessdb_base")) && *e)
        snprintf(s->chessdb_base, sizeof s->chessdb_base, "%s", e);
    if ((e = y_gets(root, "tablebase_base")) && *e)
        snprintf(s->tablebase_base, sizeof s->tablebase_base, "%s", e);
    if ((e = y_gets(root, "explorer_base")) && *e)
        snprintf(s->explorer_base, sizeof s->explorer_base, "%s", e);
    if ((e = y_gets(root, "cloud_base")) && *e)
        snprintf(s->cloud_base, sizeof s->cloud_base, "%s", e);
    if ((e = y_gets(root, "log_file")))
        snprintf(s->log_file, sizeof s->log_file, "%s", e);
    s->chat_commands_enabled     = y_getb(root, "chat_commands_enabled", s->chat_commands_enabled);
    s->annotate_default          = y_getb(root, "annotate_default", s->annotate_default);
    s->summary_on_finish         = y_getb(root, "summary_on_finish", s->summary_on_finish);
    s->analysis_depth            = (int)y_getn(root, "analysis_depth", s->analysis_depth);
    s->analysis_movetime_ms      = (int)y_getn(root, "analysis_movetime_ms", s->analysis_movetime_ms);
    s->accept_draw_when_losing_cp = (int)y_getn(root, "accept_draw_when_losing_cp",
                                                s->accept_draw_when_losing_cp);

    /* strip trailing '/', add http:// when the scheme is missing: books.c
     * concatenates base + "/cdb.php", so a host-less base would produce
     * "/cdb.php?..." which curl rejects with "No host part in the URL" */
    static const struct { const char *name; char *buf; size_t cap; } bases[] = {
        { "chessdb_base",    g_cfg.salmon.chessdb_base,    sizeof g_cfg.salmon.chessdb_base },
        { "tablebase_base",  g_cfg.salmon.tablebase_base,  sizeof g_cfg.salmon.tablebase_base },
        { "explorer_base",   g_cfg.salmon.explorer_base,   sizeof g_cfg.salmon.explorer_base },
        { "cloud_base",      g_cfg.salmon.cloud_base,      sizeof g_cfg.salmon.cloud_base },
    };
    for (size_t i = 0; i < sizeof bases / sizeof bases[0]; i++) {
        char *b = bases[i].buf;
        size_t l = strlen(b);
        while (l > 0 && b[l - 1] == '/') b[--l] = '\0';
        if (l == 0)
            continue;                    /* keep the compiled-in default */
        if (!strstr(b, "://")) {
            char tmp[192];
            snprintf(tmp, sizeof tmp, "http://%s", b);
            snprintf(b, bases[i].cap, "%s", tmp);
            LOGW("salmonnet: %s has no scheme — repaired to %s", bases[i].name, b);
        }
    }

    lock();
    snprintf(g_netcfg.listen, sizeof g_netcfg.listen, "%s", listen);
    g_netcfg.hb_interval_ms      = hb < 100 ? 100 : hb;
    g_netcfg.worker_timeout_ms   = to < 1000 ? 1000 : to;
    g_netcfg.max_games_per_worker = mg < 1 ? 1 : mg;
    g_netcfg.master_plays        = master_plays;
    snprintf(g_netcfg.key, sizeof g_netcfg.key, "%s", key);

    g_netcfg.n_workers = 0;
    YNode *ws = y_get(root, "workers");
    if (ws && ws->t == Y_SEQ)
        for (YNode *w = ws->child; w && g_netcfg.n_workers < NETCFG_MAX_WORKERS;
             w = w->next) {
            const char *id = y_gets(w, "id");
            if (!id || !*id) continue;
            NetWorker *nw = &g_netcfg.workers[g_netcfg.n_workers++];
            snprintf(nw->id, sizeof nw->id, "%s", id);
            const char *note = y_gets(w, "note");
            snprintf(nw->note, sizeof nw->note, "%s", note ? note : "");
        }
    unlock();

    yaml_free(root);
    LOGI("salmonnet: loaded %s (listen %s, %d allowlisted worker(s), key %s)",
         path, listen, g_netcfg.n_workers,
         key[0] ? "set" : "absent — will be generated on first save");
    return true;
}

bool netcfg_save(const char *path) {
    /* copy first: `path` may alias g_netcfg.cfg_path, and
     * snprintf(dst, "%s", dst) is undefined (see the v2.0.2 bug) */
    char pathbuf[512];
    if (!path || !*path) path = g_netcfg.cfg_path;
    if (!path || !*path) path = "salmonnet.yml";
    snprintf(pathbuf, sizeof pathbuf, "%s", path);
    path = pathbuf;
    lock();
    if (!g_netcfg.key[0]) {
        netcfg_generate_key(g_netcfg.key, sizeof g_netcfg.key);
        LOGI("salmonnet: generated a new network key");
    }
    char key[129], listen[128];
    snprintf(key, sizeof key, "%s", g_netcfg.key);
    snprintf(listen, sizeof listen, "%s", g_netcfg.listen);
    int hb = g_netcfg.hb_interval_ms, to = g_netcfg.worker_timeout_ms;
    int mg = g_netcfg.max_games_per_worker;
    bool mp = g_netcfg.master_plays;
    NetWorker ws[NETCFG_MAX_WORKERS];
    int nws = g_netcfg.n_workers;
    memcpy(ws, g_netcfg.workers, sizeof ws);
    snprintf(g_netcfg.cfg_path, sizeof g_netcfg.cfg_path, "%.511s", path);
    unlock();

    FILE *f = fopen(path, "w");
    if (!f) {
        LOGW("salmonnet: cannot write '%s' (%s)", path, strerror(errno));
        return false;
    }
    fprintf(f,
        "# salmonnet.yml — SalmonNet master network configuration.\n"
        "# Owned by the master's GUI (SalmonNet Console); hand edits are\n"
        "# picked up at startup, GUI edits are written back here.\n\n"
        "listen: \"%s\"            # master ROUTER bind endpoint\n"
        "network_key: %s   # shared key: workers prove it, never send it\n"
        "heartbeat_ms: %d           # worker heartbeat period\n"
        "worker_timeout_ms: %d      # heartbeat silence = worker dead\n"
        "max_games_per_worker: %d  # per-worker game cap\n"
        "master_plays: %s       # the master itself also plays games\n",
        listen, key, hb, to, mg, mp ? "true" : "false");

    const SalmonCfg *s = &g_cfg.salmon;
    fprintf(f,
        "\n# engine book endpoints + coaching (pushed to every worker)\n"
        "chessdb_base: \"%s\"\n"
        "tablebase_base: \"%s\"\n"
        "explorer_base: \"%s\"\n"
        "cloud_base: \"%s\"\n"
        "chat_commands_enabled: %s\n"
        "annotate_default: %s\n"
        "summary_on_finish: %s\n"
        "analysis_depth: %d\n"
        "analysis_movetime_ms: %d\n"
        "accept_draw_when_losing_cp: %d\n",
        s->chessdb_base, s->tablebase_base, s->explorer_base, s->cloud_base,
        s->chat_commands_enabled ? "true" : "false",
        s->annotate_default ? "true" : "false",
        s->summary_on_finish ? "true" : "false",
        s->analysis_depth, s->analysis_movetime_ms, s->accept_draw_when_losing_cp);

    if (nws > 0) {
        fprintf(f, "\n# Authorised workers (empty list would mean open enrolment:\n"
                   "# any node_id with a valid key proof is accepted).\nworkers:\n");
        for (int i = 0; i < nws; i++)
            fprintf(f, "  - id: %s\n    note: %s\n", ws[i].id, ws[i].note);
    } else {
        fprintf(f, "\n# No allowlist configured — open enrolment: any worker\n"
                   "# that proves possession of the network key may join.\n"
                   "# Add workers from the GUI's Workers tab.\n");
    }
    fclose(f);
    return true;
}

/* ── allowlist ops (internal locking; safe from GUI and bot threads) ── */

bool netcfg_worker_allowed(const char *node_id) {
    if (!node_id || !*node_id) return false;
    lock();
    bool allowed = (g_netcfg.n_workers == 0);
    for (int i = 0; !allowed && i < g_netcfg.n_workers; i++)
        if (strcmp(g_netcfg.workers[i].id, node_id) == 0) allowed = true;
    unlock();
    return allowed;
}

const char *netcfg_worker_note(const char *node_id) {
    static _Thread_local char note[80];
    note[0] = '\0';
    lock();
    for (int i = 0; i < g_netcfg.n_workers; i++)
        if (strcmp(g_netcfg.workers[i].id, node_id) == 0) {
            snprintf(note, sizeof note, "%s", g_netcfg.workers[i].note);
            break;
        }
    unlock();
    return note;
}

bool netcfg_worker_add(const char *node_id, const char *note) {
    if (!node_id || !*node_id) return false;
    lock();
    if (g_netcfg.n_workers >= NETCFG_MAX_WORKERS) { unlock(); return false; }
    for (int i = 0; i < g_netcfg.n_workers; i++) {
        if (strcmp(g_netcfg.workers[i].id, node_id) == 0) {
            snprintf(g_netcfg.workers[i].note, sizeof g_netcfg.workers[i].note,
                     "%s", note ? note : "");
            unlock();
            return true;
        }
    }
    NetWorker *w = &g_netcfg.workers[g_netcfg.n_workers++];
    snprintf(w->id, sizeof w->id, "%s", node_id);
    snprintf(w->note, sizeof w->note, "%s", note ? note : "");
    unlock();
    return true;
}

bool netcfg_worker_remove(const char *node_id) {
    lock();
    for (int i = 0; i < g_netcfg.n_workers; i++) {
        if (strcmp(g_netcfg.workers[i].id, node_id) == 0) {
            memmove(&g_netcfg.workers[i], &g_netcfg.workers[i + 1],
                    (size_t)(g_netcfg.n_workers - i - 1) * sizeof g_netcfg.workers[0]);
            g_netcfg.n_workers--;
            unlock();
            return true;
        }
    }
    unlock();
    return false;
}

void netcfg_generate_key(char *out, size_t cap) {
    static const char hex[] = "0123456789abcdef";
    uint8_t rnd[32];
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f || fread(rnd, 1, sizeof rnd, f) != sizeof rnd) {
        /* fallback: time + a stack address mixed through sha256 */
        char seed[96];
        snprintf(seed, sizeof seed, "salmonnet-%lld-%p",
                 (long long)time(NULL), (void *)&rnd);
        sha256(seed, strlen(seed), rnd);
    }
    if (f) fclose(f);
    size_t n = cap > 65 ? 64 : cap - 1;
    for (size_t i = 0; i < n; i++)
        out[i] = hex[(i & 1) ? (rnd[i / 2] & 0x0f) : (rnd[i / 2] >> 4)];
    out[n] = '\0';
}

/* ── worker config bundle (JSON) ───────────────────────────────────────
 * Everything except the worker's own identity/key goes here; the master
 * sends it in `welcome` (full) and `cfg` (patch) messages. */

/* append a JSON-escaped string; returns chars appended (-1 on overflow) */
int json_escape_append(char *dst, size_t cap, size_t pos, const char *s) {
    int n = 0;
    for (const char *p = s ? s : ""; *p; p++) {
        char buf[8];
        buf[0] = *p;                       /* normal char: escapes to itself */
        buf[1] = '\0';
        const char *out = buf;
        int len = 1;
        switch (*p) {
        case '"':  out = "\\\""; len = 2; break;
        case '\\': out = "\\\\"; len = 2; break;
        case '\n': out = "\\n";  len = 2; break;
        case '\r': out = "\\r";  len = 2; break;
        case '\t': out = "\\t";  len = 2; break;
        default:
            if ((unsigned char)*p < 0x20) {
                snprintf(buf, sizeof buf, "\\u%04x", (unsigned char)*p);
                len = 6;
            }
        }
        if (pos + (size_t)len + 1 >= cap) return -1;
        memcpy(dst + pos, out, (size_t)len);
        pos += (size_t)len;
        n += len;
    }
    return n;
}

#define APPEND(...) do { \
    int _n = snprintf(dst + pos, cap - pos, __VA_ARGS__); \
    if (_n < 0 || (size_t)_n >= cap - pos) { goto overflow; } \
    pos += (size_t)_n; \
} while (0)

#define APPEND_ESC(s) do { \
    int _n = json_escape_append(dst, cap, pos, (s)); \
    if (_n < 0) goto overflow; \
    pos += (size_t)_n; \
} while (0)

size_t cfg_to_json(char *dst, size_t cap) {
    const Config *c = &g_cfg;
    const SalmonCfg *s = &c->salmon;
    const EngineCfg *e = &c->engine;
    size_t pos = 0;

    APPEND("{");
    /* token only when set (never wipe a worker's local token with "") */
    if (c->token[0]) {
        APPEND("\"token\":\""); APPEND_ESC(c->token); APPEND("\",");
    }
    APPEND("\"url\":\"");           APPEND_ESC(c->url); APPEND("\",");

    /* engine */
    APPEND("\"engine\":{");
    APPEND("\"dir\":\"");           APPEND_ESC(e->dir); APPEND("\",");
    APPEND("\"name\":\"");          APPEND_ESC(e->name); APPEND("\",");
    APPEND("\"working_dir\":\"");   APPEND_ESC(e->working_dir); APPEND("\",");
    APPEND("\"uci\":[");
    for (int i = 0; i < e->n_uci; i++) {
        if (i) APPEND(",");
        APPEND("[\""); APPEND_ESC(e->uci_key[i]);
        APPEND("\",\""); APPEND_ESC(e->uci_val[i]); APPEND("\"]");
    }
    APPEND("],");
    APPEND("\"go\":{\"nodes\":%d,\"depth\":%d,\"movetime\":%.3f},",
           e->go_commands.nodes, e->go_commands.depth, e->go_commands.movetime);
    APPEND("\"polyglot\":{\"enabled\":%s,\"min_weight\":%.4f,\"selection\":%d,"
           "\"max_depth\":%d,\"normalization\":%d,\"books\":[",
           e->polyglot.enabled ? "true" : "false", e->polyglot.min_weight,
           e->polyglot.selection, e->polyglot.max_depth, e->polyglot.normalization);
    for (int i = 0; i < e->polyglot.n_books; i++) {
        if (i) APPEND(",");
        APPEND("\""); APPEND_ESC(e->polyglot.books[i]); APPEND("\"");
    }
    APPEND("]},");

    /* draw/resign */
    APPEND("\"draw_or_resign\":{"
           "\"resign_enabled\":%s,\"resign_score\":%d,\"resign_moves\":%d,"
           "\"resign_for_egtb_minus_two\":%s,"
           "\"offer_draw_enabled\":%s,\"offer_draw_score\":%d,"
           "\"offer_draw_moves\":%d,\"offer_draw_pieces\":%d,"
           "\"offer_draw_for_egtb_zero\":%s},",
           e->draw_or_resign.resign_enabled ? "true" : "false",
           e->draw_or_resign.resign_score, e->draw_or_resign.resign_moves,
           e->draw_or_resign.resign_for_egtb_minus_two ? "true" : "false",
           e->draw_or_resign.offer_draw_enabled ? "true" : "false",
           e->draw_or_resign.offer_draw_score, e->draw_or_resign.offer_draw_moves,
           e->draw_or_resign.offer_draw_pieces,
           e->draw_or_resign.offer_draw_for_egtb_zero ? "true" : "false");

    /* online books */
    const OnlineMovesCfg *o = &e->online_moves;
    APPEND("\"online_moves\":{"
           "\"max_out_of_book_moves\":%d,\"max_retries\":%d,\"max_depth\":%d,",
           o->max_out_of_book_moves, o->max_retries, o->max_depth);
    APPEND("\"chessdb_book\":{\"enabled\":%s,\"min_time\":%d,\"max_time\":%d,"
           "\"move_quality\":\"%s\",\"min_depth\":%d},",
           o->chessdb_book.enabled ? "true" : "false",
           o->chessdb_book.min_time, o->chessdb_book.max_time,
           o->chessdb_book.move_quality, o->chessdb_book.min_depth);
    APPEND("\"lichess_cloud_analysis\":{\"enabled\":%s,\"min_time\":%d,"
           "\"max_time\":%d,\"move_quality\":\"%s\","
           "\"max_score_difference\":%d,\"min_depth\":%d,\"min_knodes\":%d},",
           o->lichess_cloud_analysis.enabled ? "true" : "false",
           o->lichess_cloud_analysis.min_time, o->lichess_cloud_analysis.max_time,
           o->lichess_cloud_analysis.move_quality,
           o->lichess_cloud_analysis.max_score_difference,
           o->lichess_cloud_analysis.min_depth, o->lichess_cloud_analysis.min_knodes);
    APPEND("\"lichess_opening_explorer\":{\"enabled\":%s,\"min_time\":%d,"
           "\"max_time\":%d,\"source\":\"%s\",\"player_name\":\"%s\","
           "\"sort\":\"%s\",\"min_games\":%d},",
           o->lichess_opening_explorer.enabled ? "true" : "false",
           o->lichess_opening_explorer.min_time, o->lichess_opening_explorer.max_time,
           o->lichess_opening_explorer.source, o->lichess_opening_explorer.player_name,
           o->lichess_opening_explorer.sort, o->lichess_opening_explorer.min_games);
    APPEND("\"online_egtb\":{\"enabled\":%s,\"min_time\":%d,\"max_time\":%d,"
           "\"max_pieces\":%d,\"source\":\"%s\",\"move_quality\":\"%s\"}}",
           o->online_egtb.enabled ? "true" : "false",
           o->online_egtb.min_time, o->online_egtb.max_time,
           o->online_egtb.max_pieces, o->online_egtb.source,
           o->online_egtb.move_quality);
    /* the format above closes online_egtb and online_moves; close the
     * engine object here — everything below is a root member */
    APPEND("},");

    /* timing / lifecycle */
    APPEND("\"timing\":{\"abort_time\":%d,\"fake_think_time\":%s,"
           "\"rate_limiting_delay\":%d,\"move_overhead\":%d,"
           "\"max_takebacks_accepted\":%d},",
           c->abort_time, c->fake_think_time ? "true" : "false",
           c->rate_limiting_delay, c->move_overhead, c->max_takebacks_accepted);

    APPEND("\"correspondence\":{\"move_time\":%d,\"checkin_period\":%d,"
           "\"disconnect_time\":%d},",
           c->correspondence.move_time, c->correspondence.checkin_period,
           c->correspondence.disconnect_time);

    /* greeting */
    APPEND("\"greeting\":{\"hello\":\""); APPEND_ESC(c->greeting.hello);
    APPEND("\",\"goodbye\":\"");          APPEND_ESC(c->greeting.goodbye);
    APPEND("\",\"hello_spectators\":\""); APPEND_ESC(c->greeting.hello_spectators);
    APPEND("\",\"goodbye_spectators\":\"");
    APPEND_ESC(c->greeting.goodbye_spectators); APPEND("\"},");

    /* salmon extras that matter on workers */
    APPEND("\"salmon\":{"
           "\"chessdb_base\":\"%s\",\"tablebase_base\":\"%s\","
           "\"explorer_base\":\"%s\",\"cloud_base\":\"%s\","
           "\"chat_commands_enabled\":%s,\"annotate_default\":%s,"
           "\"analysis_depth\":%d,\"analysis_movetime_ms\":%d,"
           "\"accept_draw_when_losing_cp\":%d,\"summary_on_finish\":%s,"
           "\"max_games_per_node\":%d},",
           s->chessdb_base, s->tablebase_base, s->explorer_base, s->cloud_base,
           s->chat_commands_enabled ? "true" : "false",
           s->annotate_default ? "true" : "false",
           s->analysis_depth, s->analysis_movetime_ms,
           s->accept_draw_when_losing_cp, s->summary_on_finish ? "true" : "false",
           g_netcfg.max_games_per_worker);

    APPEND("\"hb_ms\":%d}", g_netcfg.hb_interval_ms);
    if (pos >= cap) { dst[0] = '\0'; return 0; }
    dst[pos] = '\0';
    return pos + 1;      /* bytes used incl. the terminator */

overflow:
    dst[0] = '\0';
    LOGE("cfg_to_json: bundle exceeded %zu bytes", cap);
    return 0;
}

/* worker side: apply a (possibly partial) bundle — parsed form */
bool cfg_apply_jval(const JVal *jv) {
    if (!jv || jv->t != JT_OBJ) {
        LOGW("cfg bundle: not a JSON object");
        return false;
    }
    const JVal *j = jv;
    Config *c = &g_cfg;
    EngineCfg *e = &c->engine;

    const char *tok = j_gets(j, "token");
    if (tok && *tok)
        snprintf(c->token, sizeof c->token, "%s", tok);
    const char *url = j_gets(j, "url");
    if (url && *url) {
        snprintf(c->url, sizeof c->url, "%s", url);
        size_t ul = strlen(c->url);
        while (ul > 0 && c->url[ul - 1] == '/') c->url[--ul] = '\0';
    }

    JVal *ej = j_get(j, "engine");
    if (ej && ej->t == JT_OBJ) {
        const char *s;
        if ((s = j_gets(ej, "dir")) && *s)
            snprintf(e->dir, sizeof e->dir, "%s", s);
        if ((s = j_gets(ej, "name")) && *s)
            snprintf(e->name, sizeof e->name, "%s", s);
        if ((s = j_gets(ej, "working_dir")))
            snprintf(e->working_dir, sizeof e->working_dir, "%s", s);
        JVal *u = j_get(ej, "uci");
        if (u && u->t == JT_ARR) {
            int n = 0;
            for (JVal *kv = u->child; kv && n < 24; kv = kv->next) {
                if (j_len(kv) != 2) continue;
                const char *k = j_str(kv->child);
                const char *v = j_str(kv->child->next);
                if (!k || !v) continue;
                snprintf(e->uci_key[n], sizeof e->uci_key[n], "%s", k);
                snprintf(e->uci_val[n], sizeof e->uci_val[n], "%s", v);
                n++;
            }
            e->n_uci = n;
        }
        JVal *go = j_get(ej, "go");
        if (go) {
            e->go_commands.nodes  = (int)jn(go, "nodes", e->go_commands.nodes);
            e->go_commands.depth  = (int)jn(go, "depth", e->go_commands.depth);
            e->go_commands.movetime = jn(go, "movetime", e->go_commands.movetime);
        }
        JVal *pg = j_get(ej, "polyglot");
        if (pg) {
            e->polyglot.enabled      = jb(pg, "enabled", e->polyglot.enabled);
            e->polyglot.min_weight   = jn(pg, "min_weight", e->polyglot.min_weight);
            e->polyglot.selection    = (int)jn(pg, "selection", e->polyglot.selection);
            e->polyglot.max_depth    = (int)jn(pg, "max_depth", e->polyglot.max_depth);
            e->polyglot.normalization = (int)jn(pg, "normalization", e->polyglot.normalization);
            JVal *bk = j_get(pg, "books");
            if (bk && bk->t == JT_ARR) {
                int n = 0;
                for (JVal *b = bk->child; b && n < 8; b = b->next)
                    if (j_str(b)) snprintf(e->polyglot.books[n++],
                                           sizeof e->polyglot.books[0], "%s", j_str(b));
                e->polyglot.n_books = n;
            }
        }
        JVal *dr = j_get(ej, "draw_or_resign");
        if (dr) {
            DrawResignCfg *d = &e->draw_or_resign;
            d->resign_enabled      = jb(dr, "resign_enabled", d->resign_enabled);
            d->resign_score        = (int)jn(dr, "resign_score", d->resign_score);
            d->resign_moves        = (int)jn(dr, "resign_moves", d->resign_moves);
            d->resign_for_egtb_minus_two = jb(dr, "resign_for_egtb_minus_two", d->resign_for_egtb_minus_two);
            d->offer_draw_enabled  = jb(dr, "offer_draw_enabled", d->offer_draw_enabled);
            d->offer_draw_score    = (int)jn(dr, "offer_draw_score", d->offer_draw_score);
            d->offer_draw_moves    = (int)jn(dr, "offer_draw_moves", d->offer_draw_moves);
            d->offer_draw_pieces   = (int)jn(dr, "offer_draw_pieces", d->offer_draw_pieces);
            d->offer_draw_for_egtb_zero = jb(dr, "offer_draw_for_egtb_zero", d->offer_draw_for_egtb_zero);
        }
        JVal *om = j_get(ej, "online_moves");
        if (om) {
            e->online_moves.max_out_of_book_moves = (int)jn(om, "max_out_of_book_moves", e->online_moves.max_out_of_book_moves);
            e->online_moves.max_retries    = (int)jn(om, "max_retries", e->online_moves.max_retries);
            e->online_moves.max_depth      = (int)jn(om, "max_depth", e->online_moves.max_depth);
            JVal *x;
            if ((x = j_get(om, "chessdb_book"))) {
                e->online_moves.chessdb_book.enabled = jb(x, "enabled", e->online_moves.chessdb_book.enabled);
                e->online_moves.chessdb_book.min_time = (int)jn(x, "min_time", e->online_moves.chessdb_book.min_time);
                e->online_moves.chessdb_book.max_time = (int)jn(x, "max_time", e->online_moves.chessdb_book.max_time);
                if ((s = j_gets(x, "move_quality")))
                    snprintf(e->online_moves.chessdb_book.move_quality,
                             sizeof e->online_moves.chessdb_book.move_quality, "%s", s);
                e->online_moves.chessdb_book.min_depth = (int)jn(x, "min_depth", e->online_moves.chessdb_book.min_depth);
            }
            if ((x = j_get(om, "lichess_cloud_analysis"))) {
                e->online_moves.lichess_cloud_analysis.enabled = jb(x, "enabled", e->online_moves.lichess_cloud_analysis.enabled);
                e->online_moves.lichess_cloud_analysis.min_time = (int)jn(x, "min_time", e->online_moves.lichess_cloud_analysis.min_time);
                e->online_moves.lichess_cloud_analysis.max_time = (int)jn(x, "max_time", e->online_moves.lichess_cloud_analysis.max_time);
                if ((s = j_gets(x, "move_quality")))
                    snprintf(e->online_moves.lichess_cloud_analysis.move_quality,
                             sizeof e->online_moves.lichess_cloud_analysis.move_quality, "%s", s);
                e->online_moves.lichess_cloud_analysis.max_score_difference = (int)jn(x, "max_score_difference", e->online_moves.lichess_cloud_analysis.max_score_difference);
                e->online_moves.lichess_cloud_analysis.min_depth = (int)jn(x, "min_depth", e->online_moves.lichess_cloud_analysis.min_depth);
                e->online_moves.lichess_cloud_analysis.min_knodes = (int)jn(x, "min_knodes", e->online_moves.lichess_cloud_analysis.min_knodes);
            }
            if ((x = j_get(om, "lichess_opening_explorer"))) {
                e->online_moves.lichess_opening_explorer.enabled = jb(x, "enabled", e->online_moves.lichess_opening_explorer.enabled);
                e->online_moves.lichess_opening_explorer.min_time = (int)jn(x, "min_time", e->online_moves.lichess_opening_explorer.min_time);
                e->online_moves.lichess_opening_explorer.max_time = (int)jn(x, "max_time", e->online_moves.lichess_opening_explorer.max_time);
                if ((s = j_gets(x, "source")))
                    snprintf(e->online_moves.lichess_opening_explorer.source,
                             sizeof e->online_moves.lichess_opening_explorer.source, "%s", s);
                if ((s = j_gets(x, "player_name")))
                    snprintf(e->online_moves.lichess_opening_explorer.player_name,
                             sizeof e->online_moves.lichess_opening_explorer.player_name, "%s", s);
                if ((s = j_gets(x, "sort")))
                    snprintf(e->online_moves.lichess_opening_explorer.sort,
                             sizeof e->online_moves.lichess_opening_explorer.sort, "%s", s);
                e->online_moves.lichess_opening_explorer.min_games = (int)jn(x, "min_games", e->online_moves.lichess_opening_explorer.min_games);
            }
            if ((x = j_get(om, "online_egtb"))) {
                e->online_moves.online_egtb.enabled = jb(x, "enabled", e->online_moves.online_egtb.enabled);
                e->online_moves.online_egtb.min_time = (int)jn(x, "min_time", e->online_moves.online_egtb.min_time);
                e->online_moves.online_egtb.max_time = (int)jn(x, "max_time", e->online_moves.online_egtb.max_time);
                e->online_moves.online_egtb.max_pieces = (int)jn(x, "max_pieces", e->online_moves.online_egtb.max_pieces);
                if ((s = j_gets(x, "source")))
                    snprintf(e->online_moves.online_egtb.source,
                             sizeof e->online_moves.online_egtb.source, "%s", s);
                if ((s = j_gets(x, "move_quality")))
                    snprintf(e->online_moves.online_egtb.move_quality,
                             sizeof e->online_moves.online_egtb.move_quality, "%s", s);
            }
        }
    }

    JVal *tj = j_get(j, "timing");
    if (tj) {
        c->abort_time            = (int)jn(tj, "abort_time", c->abort_time);
        c->fake_think_time       = jb(tj, "fake_think_time", c->fake_think_time);
        c->rate_limiting_delay   = (int)jn(tj, "rate_limiting_delay", c->rate_limiting_delay);
        c->move_overhead         = (int)jn(tj, "move_overhead", c->move_overhead);
        c->max_takebacks_accepted = (int)jn(tj, "max_takebacks_accepted", c->max_takebacks_accepted);
    }
    JVal *cj = j_get(j, "correspondence");
    if (cj) {
        c->correspondence.move_time      = (int)jn(cj, "move_time", c->correspondence.move_time);
        c->correspondence.checkin_period = (int)jn(cj, "checkin_period", c->correspondence.checkin_period);
        c->correspondence.disconnect_time = (int)jn(cj, "disconnect_time", c->correspondence.disconnect_time);
    }
    JVal *gj = j_get(j, "greeting");
    if (gj) {
        const char *s;
        if ((s = j_gets(gj, "hello")))
            snprintf(c->greeting.hello, sizeof c->greeting.hello, "%s", s);
        if ((s = j_gets(gj, "goodbye")))
            snprintf(c->greeting.goodbye, sizeof c->greeting.goodbye, "%s", s);
        if ((s = j_gets(gj, "hello_spectators")))
            snprintf(c->greeting.hello_spectators, sizeof c->greeting.hello_spectators, "%s", s);
        if ((s = j_gets(gj, "goodbye_spectators")))
            snprintf(c->greeting.goodbye_spectators, sizeof c->greeting.goodbye_spectators, "%s", s);
    }
    JVal *sj = j_get(j, "salmon");
    if (sj) {
        SalmonCfg *s2 = &c->salmon;
        const char *s;
        if ((s = j_gets(sj, "chessdb_base")))
            snprintf(s2->chessdb_base, sizeof s2->chessdb_base, "%s", s);
        if ((s = j_gets(sj, "tablebase_base")))
            snprintf(s2->tablebase_base, sizeof s2->tablebase_base, "%s", s);
        if ((s = j_gets(sj, "explorer_base")))
            snprintf(s2->explorer_base, sizeof s2->explorer_base, "%s", s);
        if ((s = j_gets(sj, "cloud_base")))
            snprintf(s2->cloud_base, sizeof s2->cloud_base, "%s", s);
        s2->chat_commands_enabled    = jb(sj, "chat_commands_enabled", s2->chat_commands_enabled);
        s2->annotate_default         = jb(sj, "annotate_default", s2->annotate_default);
        s2->analysis_depth           = (int)jn(sj, "analysis_depth", s2->analysis_depth);
        s2->analysis_movetime_ms     = (int)jn(sj, "analysis_movetime_ms", s2->analysis_movetime_ms);
        s2->accept_draw_when_losing_cp = (int)jn(sj, "accept_draw_when_losing_cp", s2->accept_draw_when_losing_cp);
        s2->summary_on_finish        = jb(sj, "summary_on_finish", s2->summary_on_finish);
        s2->max_games_per_node       = (int)jn(sj, "max_games_per_node", s2->max_games_per_node);
    }
    int hb = (int)jn(j, "hb_ms", 0);
    if (hb >= 100) {
        lock();
        g_netcfg.hb_interval_ms = hb;
        unlock();
    }

    return true;
}

/* worker side: apply a (possibly partial) bundle — text form */
bool cfg_apply_json(const char *json) {
    JVal *j = json_parse(json);
    if (!j) {
        LOGW("cfg bundle: bad json");
        return false;
    }
    bool ok = cfg_apply_jval(j);
    json_free(j);
    return ok;
}
