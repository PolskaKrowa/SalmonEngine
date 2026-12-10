/*
 * bot.h — SalmonBot: Lichess gateway for SalmonEngine, distributed over
 * a ZeroMQ star network so many games can run in parallel across many
 * machines.
 *
 * Roles (see main.c):
 *   master  (--master)   — one per network: binds a ROUTER, runs the FLTK
 *                           GUI (SalmonNet Console), opens the lichess event
 *                           stream, filters/accepts challenges and assigns
 *                           each game to the least-loaded authenticated
 *                           worker (or plays it locally).
 *   worker  (--worker,   — any number: connects a DEALER to the master,
 *           default)       authenticates with the shared network key, and
 *                          receives its whole configuration (lichess token,
 *                           engine profile, limits) from the master.
 *
 * The lichess-bot-compatible part of config.yml (token / engine /
 * challenge / ...) is still read, but everything Salmon-specific — the
 * old `salmon:` section — lives in the master's GUI now (saved to
 * salmonnet.yml; see netcfg.h).  Workers need no config at all beyond
 * --connect / --node-id / --key.
 */
#ifndef SALMONBOT_BOT_H
#define SALMONBOT_BOT_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdatomic.h>
#ifdef __cplusplus
/* C11 atomics as seen from the C++ GUI (gui.cxx includes bot.h) */
typedef std::atomic<int>  atomic_int;
#endif
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <poll.h>
#include <ctype.h>
#include <math.h>
#include <strings.h>   /* strcasecmp */

#include "board.h"
#include "movegen.h"
#include "bitboard.h"
#include "types.h"
#include "netcfg.h"

#define BOT_NAME    "SalmonBot"
#define BOT_VERSION "3.0.0"

/* mesh limits */
#define MESH_MAX_WORKERS            32   /* concurrent workers on a master  */
#define MESH_MAX_GAMES_PER_WORKER  16   /* games reported per heartbeat      */
#define MESH_PROTO_VERSION           2   /* hello/welcome protocol version    */

/* roles (main.c; no flag = ROLE_WORKER per the --worker/--master spec) */
#define ROLE_WORKER 0
#define ROLE_MASTER 1
extern int g_role;                  /* ROLE_MASTER or ROLE_WORKER          */
extern int g_headless;              /* master only: run without the GUI     */

/* ── configuration (config.yml, lichess-bot schema) ──────────────── */

typedef struct {
    bool enabled;
    int  min_time, max_time;      /* seconds */
    char move_quality[12];        /* all|good|best */
    int  min_depth;
} ChessdbBookCfg;

typedef struct {
    bool enabled;
    int  min_time, max_time;
    char move_quality[12];         /* good|best */
    int  max_score_difference, min_depth, min_knodes;
} CloudAnalysisCfg;

typedef struct {
    bool enabled;
    int  min_time, max_time;
    char source[16];               /* lichess|masters|player */
    char player_name[64];
    char sort[16];                 /* winrate|games_played */
    int  min_games;
} OpeningExplorerCfg;

typedef struct {
    bool enabled;
    int  min_time, max_time, max_pieces;
    char source[16];               /* lichess|chessdb */
    char move_quality[12];          /* best|suggest */
} OnlineEgtbCfg;

typedef struct {
    int max_out_of_book_moves, max_retries, max_depth;
    ChessdbBookCfg     chessdb_book;
    CloudAnalysisCfg   lichess_cloud_analysis;
    OpeningExplorerCfg lichess_opening_explorer;
    OnlineEgtbCfg      online_egtb;
} OnlineMovesCfg;

typedef struct {
    bool    enabled;
    double  min_weight;
    int     selection;             /* 0 weighted_random 1 uniform_random 2 best_move */
    int     max_depth;
    int     normalization;         /* 0 none 1 sum 2 max */
    int     n_books;
    char    books[8][256];         /* standard-variant book files */
} PolyglotCfg;

typedef struct {
    bool resign_enabled;
    int  resign_score, resign_moves;
    bool resign_for_egtb_minus_two;
    bool offer_draw_enabled;
    int  offer_draw_score, offer_draw_moves, offer_draw_pieces;
    bool offer_draw_for_egtb_zero;
} DrawResignCfg;

typedef struct {
    char dir[512], name[128], working_dir[256], protocol[16];
    bool ponder, silence_stderr;
    PolyglotCfg   polyglot;
    DrawResignCfg draw_or_resign;
    OnlineMovesCfg online_moves;
    int  n_uci;
    char uci_key[24][64];
    char uci_val[24][128];
    struct { int nodes, depth; double movetime; } go_commands;
} EngineCfg;

typedef struct {
    int  concurrency, games_reserved_for_humans;
    char sort_by[8], preference[8];
    bool accept_bot, only_bot, bullet_requires_increment;
    int  max_increment, min_increment, max_base, min_base;
    double max_days, min_days;
    int  min_rating, max_rating, rating_difference;   /* -1 = unset */
    int  max_simultaneous_games_per_user;
    int  recent_bot_challenge_age, max_recent_bot_challenges;
    int  n_variants;      char variants[16][24];
    int  n_time_controls; char time_controls[16][24];
    int  n_modes;         char modes[8][24];
    int  n_block_list;    char block_list[32][64];
    int  n_allow_list;    char allow_list[32][64];
} ChallengeCfg;

typedef struct {
    int  move_time, checkin_period, disconnect_time;   /* seconds */
    bool ponder;
} CorrespondenceCfg;

typedef struct {
    char hello[256], goodbye[128];
    char hello_spectators[256], goodbye_spectators[128];
} GreetingCfg;

typedef struct {
    bool allow_matchmaking, allow_during_games;
    char challenge_variant[24];          /* random = pick from variants */
    int  challenge_timeout;              /* minutes idle */
    int  n_initial_time; int initial_time[8];
    int  n_increment;    int increment[8];
    int  n_days;         int days[8];
    int  opponent_min_rating, opponent_max_rating, opponent_rating_difference;
    char rating_preference[8], challenge_mode[8], challenge_filter[8];
    int  n_block_list; char block_list[64][64];
} MatchmakingCfg;

/* ── go-command policy (SalmonCfg; resolved per move in game.c) ──────
 *
 * Caps what the bot puts on the `go` line it sends the engine.  Three
 * levels, most specific first; per field, the first level that has the
 * field set (> 0) wins, 0 means "inherit the next level down":
 *   1. a time-control rule matching the game's initial clock
 *      (base >= min_base_s AND inc >= min_inc_s; the FIRST matching
 *      rule in the list wins)
 *   2. the per-game-speed override for this game's speed
 *   3. the global caps
 * Nothing set at any level = the legacy behaviour: the clock-aware
 * budget from game.c plus config.yml's engine.go_commands overrides
 * (which remain the lowest-priority level).  Depth caps travel to the
 * engine as `go ... depth N`; the move-time cap only clamps the budget,
 * it never overrides the clock, so the bot cannot flag itself. */
#define GO_SPEED_N  5     /* bullet blitz rapid classical correspondence */
#define GO_TC_RULES 6     /* custom time-control rules                   */

typedef struct {
    int depth;         /* depth cap; 0 = inherit */
    int movetime_ms;   /* per-move time cap; 0 = inherit */
} GoSpeedCfg;

typedef struct {
    int min_base_s;    /* match when initial base >= this; 0 = any */
    int min_inc_s;     /* match when increment >= this; 0 = any    */
    int depth;         /* depth cap; 0 = inherit */
    int movetime_ms;   /* per-move time cap; 0 = inherit */
} GoTcCfg;

extern const char *const go_speed_names[GO_SPEED_N];

typedef struct {
    char node_id[64];               /* --node-id / hostname (was salmon:) */
    int  max_games_per_node;
    int  hb_interval_ms, peer_timeout_ms;
    char engine_path[512];          /* --engine-path local override          */
    char log_file[512];
    /* online-book endpoint overrides (prod defaults in config.c) */
    char chessdb_base[192], tablebase_base[192];
    char explorer_base[192], cloud_base[192];
    bool chat_commands_enabled;
    bool annotate_default;
    int  analysis_depth, analysis_movetime_ms;
    int  accept_draw_when_losing_cp;
    bool summary_on_finish;
    /* go-command policy (Engine tab of the master's GUI) */
    int  go_max_depth;              /* global depth cap; 0 = none */
    int  go_max_movetime_ms;        /* global move-time cap; 0 = none */
    int  go_min_movetime_ms;        /* global move-time floor; 0 = none */
    GoSpeedCfg go_speed[GO_SPEED_N];
    int  n_go_tc;                   /* used entries of go_tc[] */
    GoTcCfg go_tc[GO_TC_RULES];
} SalmonCfg;   /* filled from salmonnet.yml / the GUI / CLI — NOT config.yml */

typedef struct {
    char token[256];
    char url[256];
    EngineCfg engine;
    int  abort_time;                    /* seconds */
    bool fake_think_time;
    int  rate_limiting_delay;          /* ms */
    int  move_overhead;                /* ms */
    int  max_takebacks_accepted;
    bool quit_after_all_games_finish;
    CorrespondenceCfg correspondence;
    ChallengeCfg  challenge;
    GreetingCfg    greeting;
    MatchmakingCfg matchmaking;
    char pgn_directory[256];
    char pgn_file_grouping[16];
    SalmonCfg salmon;

    /* derived at startup */
    char my_username[64], my_user_id[64];
    int  perf_ratings[8];
    char perf_names[8][24];
} Config;

extern Config   g_cfg;
extern volatile sig_atomic_t g_stop;
extern atomic_int g_games_active;   /* games this node is running */
extern char     g_my_username[64];

/* lichess status for the GUI (main.c writes, gui.cxx reads) */
extern char g_lichess_status[64];   /* "stream open" / "no token" ... */
extern bool g_leader_active;        /* event stream running           */
extern char g_matchmaking_status[96];   /* "off" / "-> Bot (12s)" ... */

bool cfg_load(const char *path, char *err, size_t errcap);
/* write the lichess-bot-compatible subset of g_cfg back to a YAML file
 * (the GUI's "Save" writes config.yml + salmonnet.yml) */
bool cfg_save_yaml(const char *path);
int  cfg_perf_rating(const char *perf_name);   /* -1 if unknown */
void cfg_books_init(void);                     /* open polyglot books */
const char *cfg_engine_path(void);             /* engine.dir/name or salmon override */
/* Normalise the four external-service base URLs in g_cfg.salmon:
 * empty -> compiled-in default, missing scheme -> "http://" prefixed,
 * trailing '/' stripped.  Every writer (salmonnet.yml load, pushed cfg
 * bundles, the GUI's Engine tab) funnels through this, so a blank field
 * can never reach the HTTP layer as a path-only URL ("/cdb.php?...")
 * that curl rejects with "No host part in the URL". */
void salmon_fix_bases(void);

/* ── util.c ─────────────────────────────────────────────────────── */

long  now_ms(void);                       /* monotonic ms */
double now_monotonic(void);               /* monotonic seconds */
void  log_line(const char *lvl, const char *fmt, ...);
#define LOGI(...) log_line("INFO ",  __VA_ARGS__)
#define LOGW(...) log_line("WARN ",  __VA_ARGS__)
#define LOGE(...) log_line("ERROR",  __VA_ARGS__)

char *read_file_all(const char *path);
char *str_trim(char *s);
void  msleep(int ms);
int   atobool(const char *v);

/* fork/exec helper: run `argv` with stdout captured to a pipe.
 * Returns pid; *out_fd is the readable end. Child's stdin = /dev/null. */
pid_t spawn_capture(char *const argv[], int *out_fd);

/* Read one \n-terminated line from fd with poll() timeout.
 * Returns: >0 line length (without \n, \r stripped), 0 = timeout, -1 = EOF,
 * -2 = line exceeded carry capacity. */
int   fd_readline(int fd, char *buf, int cap, int timeout_ms,
                  char *carry, int *carry_len, int carry_cap);

/* substitute {me}/{opponent} and strip other {words} (upstream greeting) */
void  greet_substitute(const char *tmpl, const char *me, const char *opponent,
                       char *out, size_t cap);

/* ── log ring (util.c) — drained by the GUI's Log tab ───────────────── */
#define LOG_RING_LINES 512
#define LOG_RING_COLS  220

typedef struct {
    char lines[LOG_RING_LINES][LOG_RING_COLS];   /* "<stamp> LVL msg"     */
    int  head;                   /* next slot to write                     */
    int  count;                  /* total lines ever written (mod wrap)     */
    pthread_mutex_t mtx;
} LogRing;

extern LogRing g_logring;

/* Pull up to `max` ring lines into out[].  `cursor` is the caller's read
 * position (start at 0): returns the new cursor.  Lines are copied without
 * locking beyond the copy itself. */
long  log_ring_drain(long cursor, char out[][LOG_RING_COLS], int max);

/* ── json.c ──────────────────────────────────────────────────────── */

typedef enum { JT_NULL, JT_BOOL, JT_NUM, JT_STR, JT_ARR, JT_OBJ } JType;

typedef struct JVal {
    JType           t;
    char           *key;   /* object member name, else NULL */
    char           *str;   /* JT_STR value */
    double          num;   /* JT_NUM value (and 0/1 for JT_BOOL) */
    struct JVal    *child; /* first element/member */
    struct JVal    *next;  /* next sibling */
} JVal;

JVal *json_parse(const char *text);
void  json_free(JVal *v);
JVal *j_get(const JVal *obj, const char *key);
const char *j_gets(const JVal *obj, const char *key);   /* NULL if absent */
double      j_getn(const JVal *obj, const char *key);   /* 0 if absent */
bool        j_getb(const JVal *obj, const char *key);   /* false if absent */
const char *j_str(const JVal *v);
double      j_num(const JVal *v);
int         j_len(const JVal *arr);

/* ── yaml.c — YAML subset for config.yml ─────────────────────────── */

typedef enum { Y_SCALAR, Y_MAP, Y_SEQ } YType;

typedef struct YNode {
    YType          t;
    char          *key;    /* member name when parent is a map */
    char          *str;   /* scalar text */
    struct YNode *child;  /* first member/element */
    struct YNode *next;
} YNode;

YNode      *yaml_parse_file(const char *path);
YNode      *yaml_parse_text(const char *text);
void        yaml_free(YNode *n);
YNode      *y_get(const YNode *map, const char *key);
const char *y_gets(const YNode *map, const char *key);   /* NULL if absent */
double      y_getn(const YNode *map, const char *key, double dflt);
bool        y_getb(const YNode *map, const char *key, bool dflt);
int         y_len(const YNode *seq_or_map);
double      y_node_num(const YNode *n);                   /* scalar as number */

/* ── http.c (curl CLI subprocess; no dev-header deps) ────────────── */

/* Perform a request.  form_fields: NULL-terminated array of "k=v" strings
 * sent with --data-urlencode (POST).  Returns HTTP status code, or -1 on
 * transport failure.  resp_body (may be NULL) receives the body. */
int  http_request(const char *method, const char *url, const char *token,
                  char *const *form_fields, char *resp_body, size_t resp_cap,
                  int total_timeout_ms);

typedef struct {
    pid_t pid;
    int   fd;
    char  carry[65536];  /* read-ahead buffer for lines */
    int   carry_len;
    int   http_status;    /* HTTP code captured from curl -w at stream end (0=unknown) */
} HttpStream;

HttpStream *http_stream_open(const char *url, const char *token);
/* Returns >0 len, 0 timeout, -1 EOF/death. */
int   http_stream_getline(HttpStream *s, char *buf, int cap, int timeout_ms);
/* HTTP status of the last finished stream transfer (0 = not captured). */
int   http_stream_last_status(const HttpStream *s);
void  http_stream_close(HttpStream *s);

/* lichess conveniences (implemented in http.c on top of http_request) */
int   lichess_post(const char *path, char *const *form_fields);        /* 200 expected */
int   lichess_post_body(const char *path, char *const *form_fields, char *body, size_t cap);
int   lichess_get(const char *path, char *body, size_t cap);
HttpStream *lichess_stream_open(const char *path);
/* GET an arbitrary URL (online books / tablebases) with optional token. */
int   http_get_url(const char *url, const char *token, char *body, size_t cap,
                   int timeout_ms);

/* URL-encode src into dst (cap bytes). */
void  url_encode(const char *src, char *dst, size_t cap);
/* append "?k=v&k2=v2..." with values url-encoded to dst */
void  url_add_params(char *dst, size_t cap, const char *const *pairs);
/* True when url has an http(s) scheme and a non-empty host — i.e. it is
 * worth spawning curl for it.  Path-only URLs ("/cdb.php?...") would be
 * rejected by curl with "No host part in the URL"; callers can use this
 * to tell a malformed URL from a real network failure before dialling. */
bool  http_url_ok(const char *url);

/* ── uci.c — engine subprocess management ───────────────────────── */

typedef struct {
    pid_t pid;
    int   wfd, rfd;
    char  carry[8192];
    int   carry_len;
} Engine;

typedef struct {
    bool  ok;                 /* got a bestmove */
    char  bestmove[8];         /* e2e4 / e7e8q, engine convention */
    int   score;              /* cp, side-to-move POV (negamax) */
    bool  mate;               /* score is a mate score */
    int   mate_in;            /* mate distance (signed like UCI) */
    long  nodes, nps, time_ms;
    int   depth;
} SearchResult;

Engine *engine_spawn(void);                      /* uses g_cfg.engine */
void    engine_destroy(Engine *e);
bool    engine_restart(Engine *e);
bool    engine_alive(Engine *e);
void    engine_send(Engine *e, const char *fmt, ...);
int     engine_readline(Engine *e, char *buf, int cap, int timeout_ms);
/* Run a search; go_params is everything after "go ". Blocking (polls). */
bool    engine_go(Engine *e, const char *go_params, SearchResult *r,
                 int hard_timeout_ms);
void    engine_stop(Engine *e);
bool    engine_uciok(Engine *e);   /* uci/uciok + setoptions + isready */
/* Parse the tokens after "info " — exported for game.c's async drain. */
void    parse_info_static(const char *tokens, SearchResult *r);

/* ── chess.c — UCI/SAN helpers over the engine's board library ───── */

/* Apply one UCI move string (accepts lichess king-to-rook castling too).
 * Returns matched engine Move, NULL_MOVE on failure. */
Move  uci_to_move(Board *b, const char *uci);
/* Reconstruct the engine's canonical UCI text for a matched move. */
void  move_to_uci(Move m, char out[8]);
/* SAN of m in position `before` (board not modified; a copy is used). */
void  move_to_san(const Board *before, Move m, char *out, size_t cap);
/* Apply all space-separated UCI moves onto the board; returns count or -1.
 * `rebuilt` (if non-NULL) receives the engine-convention move list. */
int   apply_uci_moves(Board *b, const char *moves, char *rebuilt, size_t cap);
/* material value by piece type (approx, for sac heuristic) */
int   piece_material(PieceType pt);
/* piece count (for egtb gating) */
int   board_piece_count(const Board *b);
/* FEN writer for online queries */
void  board_to_fen(const Board *b, char *out, size_t cap);

/* ── classify.c — move-quality classifier + playful messages ────── */

typedef enum {
    QC_BRILLIANT, QC_BEST, QC_EXCELLENT, QC_GOOD,
    QC_INACCURACY, QC_MISTAKE, QC_BLUNDER
} QualityClass;

typedef struct {
    int   loss_cp;       /* user-POV centipawn loss (mate-adjusted, clamped) */
    bool  is_best;       /* matched the pre-analysis best move */
    bool  was_losing;    /* user was >=150cp worse before the move */
    bool  is_sac;        /* deliberate material sacrifice, still best */
    bool  allows_mate;   /* the move let a forced mate in (for the engine) */
    int   mate_in;       /* mate distance if allows_mate */
} MoveCtx;

QualityClass classify_move(const MoveCtx *ctx);
/* Fill out (>=256 bytes) with a friendly message about the class. */
void  quality_message(QualityClass q, const MoveCtx *ctx,
                      const char *san, const char *engine_best_san,
                      char *out, size_t cap);
const char *quality_name(QualityClass q);

/* score formatting shared by !eval and the classifier */
void  fmt_score(int score, bool mate, int mate_in, char *out, size_t cap);

/* ── pgkey.c — polyglot .bin opening books ───────────────────────── */

bool     pg_book_open(const char *path);
void     pg_book_close_all(void);
bool     pg_book_move(const Board *b, int selection, double min_weight,
                      int normalization, char *out_uci, size_t cap);
uint64_t pg_zobrist(const Board *b);

/* ── books.c — online moves (chessdb / cloud / explorer / egtb) ────── */

typedef struct Game Game;      /* defined at the end of this header */

typedef struct {
    /* result of the whole external-move chain */
    bool  have;             /* a move was chosen externally */
    char  uci[8];           /* lichess convention (e1g1 castling) */
    int   wdl;              /* -2..2 when egtb produced the move */
    bool  from_egtb;
    bool  offer_draw;       /* draw offer/accept advised */
    bool  resign;           /* resign advised */
    int   source;          /* 0=engine 1=polyglot 2=chessdb 3=cloud
                               4=explorer 5=tablebase */
} BookMove;

/* upstream chain: polyglot -> online egtb -> (out-of-book gate) ->
 * chessdb -> cloud -> explorer.  Mirrors lichess-bot's play_move(). */
void books_decide(Game *g, long my_time_ms, BookMove *bm);
const char *books_source_name(int source);

/* ── mesh.c — ZeroMQ star network: master ROUTER, worker DEALERs ─────
 *
 * Protocol (JSON frames; routing envelope = the worker's node_id):
 *   worker→master {"t":"hello","id":..,"nonce":..,"proof":..,"proto":2}
 *   master→worker {"t":"welcome","ok":true,"nonce":..,"proof":..,"hb":..,
 *                  "max":..,"cfg":{...full worker config bundle...}}
 *   master→worker {"t":"welcome","ok":false,"reason":..}
 *   worker→master {"t":"hb","id":..,"load":..,"max":..,"games":[...]}
 *   master→worker {"t":"assign","g":"<gameId>"}
 *   worker→master {"t":"ack"|"nack","g":"<gameId>"}
 *   master→worker {"t":"cfg","cfg":{...}}   runtime reconfig push
 *   master→worker {"t":"kick","reason":..}
 *   either       {"t":"bye"}
 *
 * proof = sha256_hex(network_key + "|" + node_id + "|" + nonce), so both
 * sides prove possession of the shared key without ever sending it.
 */

/* live per-game engine statistics — filled by each game thread, copied
 * out by the mesh heartbeats and the GUI (see game.c's registry).
 * (kept ahead of the mesh declarations: WorkerState embeds it) */
typedef struct {
    char  game_id[16];
    char  opp_name[64];
    char  perf_name[24];         /* bullet/blitz/... or ""             */
    int   color;                  /* 0 = we are white, 1 = black          */
    bool  rated;
    bool  is_corr;
    int   ply;
    char  my_last_move[12];       /* SAN of our last move, "" none       */
    char  opp_last_move[12];      /* SAN of opponent's last move          */
    int   eval_cp;                /* centipawns, OUR POV, mate-adjusted   */
    int   mate_in;                /* 0 = none, else plies (signed)       */
    int   depth;
    long  nodes, nps;
    long  wtime_ms, btime_ms;     /* lichess-reported clocks              */
    char  book_source[12];        /* engine/polyglot/chessdb/... or ""    */
    long  started_ms;
    bool  has_stats;               /* a search completed at least once     */
} GameStat;

/* what the master remembers about each worker (auth + last snapshot) */
typedef struct {
    char  id[64];               /* node_id (= ZeroMQ routing id)         */
    char  note[80];             /* free-form note from the allowlist     */
    bool  allowlisted;          /* is in the salmonnet.yml allowlist     */
    bool  authed;               /* key proof verified                     */
    bool  online;               /* heartbeat within worker_timeout_ms     */
    int   load, max;            /* last reported games / capacity          */
    long  last_seen_ms;         /* monotonic ms of last heartbeat          */
    long  since_ms;             /* when it first appeared                  */
    char  err[96];              /* last rejection reason ("", or ...)     */
    int   n_games;
    GameStat games[MESH_MAX_GAMES_PER_WORKER];
    long  msgs;                 /* messages received from it              */
} WorkerState;

/* snapshot for the GUI (copy under the mesh mutex) */
typedef WorkerState WorkerSnap;

/* master side */
bool  mesh_master_init(const char *listen_ep);
void  mesh_master_shutdown(void);
void  mesh_master_poll(int timeout_ms);
bool  mesh_master_assign(const char *game_id, const char *node_id);
void  mesh_master_broadcast_cfg(void);      /* push current cfg bundle  */
void  mesh_master_kick(const char *node_id, const char *reason);
int   mesh_master_snapshot(WorkerSnap *out, int max);
int   mesh_master_online_workers(void);     /* authed + alive           */
bool  mesh_master_pick_worker(char *out, size_t cap);   /* least loaded */

/* worker side */
bool  mesh_worker_init(const char *connect_ep, const char *key);
void  mesh_worker_shutdown(void);
bool  mesh_worker_poll(int timeout_ms);
bool  mesh_worker_authed(void);
void  mesh_worker_tick(void);                /* heartbeat when due       */
void  mesh_worker_send_ack(const char *game_id, bool took);
void  mesh_worker_send_bye(void);
/* called from the worker main loop when the master assigned a game */
typedef void (*mesh_assign_cb)(const char *game_id);
void  mesh_set_assign_cb(mesh_assign_cb cb);
/* ack/nack inbox drained by the master loop */
typedef struct { char t; char game[16]; char node[64]; } MeshInbox;
int   mesh_drain_inbox(MeshInbox *out, int max);

/* Raw TCP reachability check of an endpoint (no ZeroMQ involved).
 * Returns: 0 reachable, 1 refused, 2 timeout/no route, 3 DNS failure,
 * 4 probe not applicable (ipc:// etc.), -1 bad address.  `desc` receives a
 * short human-readable result; `resolved` the addrinfo presentation. */
int   mesh_probe_endpoint(const char *endpoint, char *desc, size_t cap,
                          char *resolved, size_t rcap);

/* ── game.c — one thread per game ────────────────────────────────── */

typedef void (*game_done_cb)(const char *game_id);
void  game_set_done_cb(game_done_cb cb);
bool  game_spawn(const char *game_id);          /* spawns + registers thread */
int   game_active_count(void);
bool  game_is_active(const char *id);
void  game_reap(void);      /* join finished threads (calls done_cb) */
void  game_stop_all(void);
void  game_join_all(void);

/* copy up to `max` live games into out; returns the number copied */
int   game_stats_snapshot(GameStat *out, int max);

/* per-game context shared with books.c (defined in game.c) */
struct Game {
    char  game_id[16];
    char  opp_name[64];
    char  my_name[64];
    Color my_color;
    bool  has_clock;
    bool  is_corr;
    bool  rated;
    char  perf_name[24];
    char  speed_name[16];       /* gameFull "speed": bullet..correspondence */
    long  clock_initial_ms, clock_inc_ms;   /* gameFull clock: milliseconds */

    Board board;
    char  initial_fen[96];     /* "startpos" or a real FEN */
    char  moves_uci[4096];     /* engine-convention rebuilt move list */
    int   current_ply;
    int   submitted_plies;     /* our moves already posted to lichess */

    Engine     *eng;
    HttpStream *hs;
    bool       greeted;

    /* chat / coaching */
    bool help_on;
    bool ever_annotated;
    long last_chat_reply_ms;

    /* pre-analysis of the position the opponent is to move in */
    bool pre_valid;
    bool pre_pending;
    int  pre_ply;
    int  pre_score;            /* cp, side-to-move (opponent) POV */
    bool pre_mate;
    int  pre_mate_in;
    char pre_best[8];

    /* stats of our own last search (!nps) */
    bool stats_valid;
    long st_nodes, st_nps, st_time;
    int  st_depth;
    int  st_score;
    bool st_mate; int st_mate_in;

    /* draw/resign rolling history (our POV scores) */
    int  score_hist[24];
    int  score_hist_n;

    /* opponent's last move */
    char  opp_last_san[16];
    char  opp_last_uci[8];
    bool  opp_moved;

    /* counters for the end-of-game summary */
    int   n_brill, n_best, n_excel, n_good, n_inac, n_mist, n_blund;

    /* bookkeeping */
    int  out_of_book_moves;     /* online opening books miss counter */
    int  takebacks_accepted;
    long last_state_ms;         /* last gameState activity */
    long started_ms;
    bool over;
    char final_status[24];

    /* live stats block in the shared registry (game.c), for the GUI and
     * the mesh heartbeats; owned by this game's thread                    */
    GameStat *stat;

    void *ctx;                  /* GameCtx */
};

#endif /* SALMONBOT_BOT_H */
