/*
 * netcfg.h — the master's network configuration (SalmonNet).
 *
 * This is what replaced the old `salmon:` section of config.yml: the
 * distributed-network settings are defined in the master's FLTK GUI and
 * persisted to `salmonnet.yml` (default: next to config.yml).  The file is
 * the master's own — workers never read it; everything they need is pushed
 * to them over the mesh after authentication (see cfg_to_json()).
 *
 * Locking: the GUI thread edits g_netcfg (Add/Remove worker, regenerate
 * key, change settings) while the bot thread reads it (auth checks, GUI
 * snapshot).  Every accessor locks internally — never hold the mutex
 * across a call into another module.
 */
#ifndef SALMONBOT_NETCFG_H
#define SALMONBOT_NETCFG_H

#include <stdbool.h>
#include <stddef.h>
#include <pthread.h>

#define NETCFG_MAX_WORKERS 32

typedef struct {
    char id[64];
    char note[80];
} NetWorker;

typedef struct {
    char listen[128];          /* master ROUTER bind endpoint            */
    char key[129];              /* shared network key (hex); "" = generate */
    int  hb_interval_ms;        /* worker heartbeat period                 */
    int  worker_timeout_ms;     /* heartbeat silence = worker dead          */
    int  max_games_per_worker;  /* per-worker game cap                      */
    bool master_plays;          /* the master itself also plays games       */

    /* authorised worker allowlist.  Empty list = open enrolment: any
     * node_id with a valid key proof is accepted.  Non-empty = only the
     * listed ids may join (the GUI's "Add Worker" fills this in).        */
    int       n_workers;
    NetWorker workers[NETCFG_MAX_WORKERS];

    char cfg_path[512];         /* file this was loaded from / saved to     */
    pthread_mutex_t mtx;
} NetCfg;

extern NetCfg g_netcfg;

void netcfg_defaults(void);
/* Tolerant load: a missing file just applies defaults (the master will
 * create one on first save from the GUI).  Returns false only on a parse
 * error of an existing file. */
bool netcfg_load(const char *path);
/* Persist to path (or cfg_path when NULL).  Generates a key first when
 * none is set.  Returns false on I/O error. */
bool netcfg_save(const char *path);

/* allowlist lookups & edits (lock internally; GUI thread) */
bool netcfg_worker_allowed(const char *node_id);   /* true when open mode */
const char *netcfg_worker_note(const char *node_id);
bool netcfg_worker_add(const char *node_id, const char *note);
bool netcfg_worker_remove(const char *node_id);

/* random 64-hex-character network key from /dev/urandom (falls back to time+pid) */
void netcfg_generate_key(char *out, size_t cap);

/* JSON string escaping used by the mesh heartbeat builder: append `s`
 * (with "/\/control-char escapes) to dst+pos; returns chars appended,
 * -1 on overflow */
int json_escape_append(char *dst, size_t cap, size_t pos, const char *s);

/* forward declaration from bot.h's json.c (keeps the prototype below
 * compatible with the later JVal typedef without prototype scope) */
struct JVal;

/* ── worker config bundle ──────────────────────────────────────────
 * Serialises everything a worker needs to run games (lichess url+token,
 * engine profile, timing, coaching, endpoints, limits) into one JSON
 * object the master sends in `welcome` and `cfg` messages.  The worker
 * side is cfg_apply_json()/cfg_apply_jval() — it only applies what is
 * present, so a partial bundle is a fine way to tweak one setting. */
size_t cfg_to_json(char *out, size_t cap);
bool   cfg_apply_json(const char *json);
bool   cfg_apply_jval(const struct JVal *j);
#endif /* SALMONBOT_NETCFG_H */
