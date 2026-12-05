/* config.c — loads lichess-bot-compatible config.yml into g_cfg.
 *
 * The schema and defaults mirror lichess-bot-devs/lichess-bot's
 * config.yml.default; SalmonBot-only keys live under `salmon:`.
 * Unknown keys are ignored (logged at debug), exactly like upstream
 * tolerates extra keys in some sections.
 */
#include "bot.h"

Config g_cfg;
char g_my_username[64];

/* helpers ---------------------------------------------------------------- */

static void sset(char *dst, size_t cap, const YNode *n, const char *key,
                 const char *dflt) {
    const char *v = y_gets(n, key);
    if (v) { snprintf(dst, cap, "%s", v); return; }
    /* Callers that pass the field itself as dflt mean "keep the current
     * value" (the compiled-in default).  snprintf(dst, cap, "%s", dst) is
     * undefined and wipes the buffer on glibc — an absent key must leave
     * dst untouched, or every default in an existing section is erased. */
    if (dflt && dflt >= dst && dflt < dst + cap)
        return;
    snprintf(dst, cap, "%s", dflt ? dflt : "");
}

static int iget(const YNode *n, const char *key, int dflt) {
    return (int)y_getn(n, key, dflt);
}

static void load_str_list(const YNode *node, char arr[][24], int max,
                          int *count, size_t itemcap) {
    *count = 0;
    if (!node || node->t != Y_SEQ) return;
    for (YNode *c = node->child; c && *count < max; c = c->next) {
        if (c->t == Y_SCALAR && c->str)
            snprintf(arr[(*count)++], itemcap, "%s", c->str);
    }
}

static void load_block_list(const YNode *n, char arr[][64], int max, int *count) {
    *count = 0;
    if (!n || n->t != Y_SEQ) return;
    for (YNode *c = n->child; c && *count < max; c = c->next)
        if (c->t == Y_SCALAR && c->str)
            snprintf(arr[(*count)++], 64, "%s", c->str);
}

static int sel_to_int(const char *s, int dflt) {
    if (!s) return dflt;
    if (!strcmp(s, "weighted_random")) return 0;
    if (!strcmp(s, "uniform_random"))  return 1;
    if (!strcmp(s, "best_move"))        return 2;
    return dflt;
}

static int norm_to_int(const char *s, int dflt) {
    if (!s) return dflt;
    if (!strcmp(s, "sum")) return 1;
    if (!strcmp(s, "max")) return 2;
    return 0;
}

/* defaults ---------------------------------------------------------------- */

static void defaults(void) {
    memset(&g_cfg, 0, sizeof g_cfg);
    snprintf(g_cfg.url, sizeof g_cfg.url, "%s", "https://lichess.org/");

    EngineCfg *e = &g_cfg.engine;
    snprintf(e->dir, sizeof e->dir, "%s", ".");
    snprintf(e->name, sizeof e->name, "%s", "salmonengine");
    snprintf(e->protocol, sizeof e->protocol, "%s", "uci");
    e->ponder = false;
    e->silence_stderr = false;

    e->polyglot.enabled = false;
    e->polyglot.min_weight = 1;
    e->polyglot.selection = 0;
    e->polyglot.max_depth = 20;
    e->polyglot.normalization = 0;

    DrawResignCfg *d = &e->draw_or_resign;
    d->resign_enabled = false;
    d->resign_score = -1000;
    d->resign_moves = 3;
    d->resign_for_egtb_minus_two = true;
    d->offer_draw_enabled = true;
    d->offer_draw_score = 0;
    d->offer_draw_moves = 10;
    d->offer_draw_for_egtb_zero = true;
    d->offer_draw_pieces = 10;

    OnlineMovesCfg *o = &e->online_moves;
    o->max_out_of_book_moves = 10;
    o->max_retries = 2;
    o->max_depth = 0;                        /* 0 = no limit */
    o->chessdb_book.enabled = false;
    o->chessdb_book.min_time = 20;
    o->chessdb_book.max_time = 10800;
    snprintf(o->chessdb_book.move_quality, sizeof o->chessdb_book.move_quality, "good");
    o->chessdb_book.min_depth = 20;
    o->lichess_cloud_analysis.enabled = false;
    o->lichess_cloud_analysis.min_time = 20;
    o->lichess_cloud_analysis.max_time = 10800;
    snprintf(o->lichess_cloud_analysis.move_quality, sizeof o->lichess_cloud_analysis.move_quality, "best");
    o->lichess_cloud_analysis.max_score_difference = 50;
    o->lichess_cloud_analysis.min_depth = 20;
    o->lichess_cloud_analysis.min_knodes = 0;
    o->lichess_opening_explorer.enabled = false;
    o->lichess_opening_explorer.min_time = 20;
    o->lichess_opening_explorer.max_time = 10800;
    snprintf(o->lichess_opening_explorer.source, sizeof o->lichess_opening_explorer.source, "lichess");
    o->lichess_opening_explorer.player_name[0] = '\0';
    snprintf(o->lichess_opening_explorer.sort, sizeof o->lichess_opening_explorer.sort, "winrate");
    o->lichess_opening_explorer.min_games = 10;
    o->online_egtb.enabled = false;
    o->online_egtb.min_time = 20;
    o->online_egtb.max_time = 10800;
    o->online_egtb.max_pieces = 8;
    snprintf(o->online_egtb.source, sizeof o->online_egtb.source, "lichess");
    snprintf(o->online_egtb.move_quality, sizeof o->online_egtb.move_quality, "best");

    g_cfg.abort_time = 30;
    g_cfg.fake_think_time = false;
    g_cfg.rate_limiting_delay = 0;
    g_cfg.move_overhead = 2000;
    g_cfg.max_takebacks_accepted = 0;
    g_cfg.quit_after_all_games_finish = false;

    g_cfg.correspondence.move_time = 60;
    g_cfg.correspondence.checkin_period = 300;
    g_cfg.correspondence.disconnect_time = 150;
    g_cfg.correspondence.ponder = false;

    ChallengeCfg *c = &g_cfg.challenge;
    c->concurrency = 1;
    c->games_reserved_for_humans = 0;
    snprintf(c->sort_by, sizeof c->sort_by, "best");
    snprintf(c->preference, sizeof c->preference, "none");
    c->accept_bot = true;
    c->only_bot = false;
    c->bullet_requires_increment = false;
    c->max_increment = 20;
    c->min_increment = 0;
    c->max_base = 1800;
    c->min_base = 0;
    c->max_days = 14;
    c->min_days = 1;
    c->min_rating = 0;
    c->max_rating = 4000;
    c->rating_difference = -1;                /* unset */
    c->max_simultaneous_games_per_user = 5;
    c->recent_bot_challenge_age = 60;
    c->max_recent_bot_challenges = 2;
    snprintf(c->variants[0], 24, "standard");       c->n_variants = 1;
    snprintf(c->time_controls[0], 24, "bullet");
    snprintf(c->time_controls[1], 24, "blitz");
    snprintf(c->time_controls[2], 24, "rapid");
    snprintf(c->time_controls[3], 24, "classical"); c->n_time_controls = 4;
    snprintf(c->modes[0], 16, "casual");
    snprintf(c->modes[1], 16, "rated");             c->n_modes = 2;

    GreetingCfg *gr = &g_cfg.greeting;
    snprintf(gr->hello, sizeof gr->hello, "%s",
             "Hi! I'm {me}. Good luck! Type !help for a list of commands I can respond to.");
    snprintf(gr->goodbye, sizeof gr->goodbye, "%s", "Good game!");
    snprintf(gr->hello_spectators, sizeof gr->hello_spectators, "%s",
             "Hi! I'm {me}. Type !help for a list of commands I can respond to.");
    snprintf(gr->goodbye_spectators, sizeof gr->goodbye_spectators, "%s",
             "Thanks for watching!");

    MatchmakingCfg *m = &g_cfg.matchmaking;
    m->allow_matchmaking = false;
    m->allow_during_games = false;
    snprintf(m->challenge_variant, sizeof m->challenge_variant, "random");
    m->challenge_timeout = 30;
    m->n_initial_time = 0;
    m->n_increment = 0;
    m->n_days = 0;
    m->opponent_min_rating = 600;
    m->opponent_max_rating = 4000;
    m->opponent_rating_difference = 300;
    snprintf(m->rating_preference, sizeof m->rating_preference, "none");
    snprintf(m->challenge_mode, sizeof m->challenge_mode, "random");
    snprintf(m->challenge_filter, sizeof m->challenge_filter, "none");

    g_cfg.pgn_directory[0] = '\0';
    snprintf(g_cfg.pgn_file_grouping, sizeof g_cfg.pgn_file_grouping, "game");

    SalmonCfg *s = &g_cfg.salmon;
    snprintf(s->node_id, sizeof s->node_id, "%s", "node-1");
    s->partition = true;
    s->max_games_per_node = 8;
    s->hb_interval_ms = 5000;
    s->peer_timeout_ms = 15000;
    snprintf(s->engine_path, sizeof s->engine_path, "%s", "../build-avx512/src/engine");
    snprintf(s->chessdb_base, sizeof s->chessdb_base, "%s", "https://www.chessdb.cn");
    snprintf(s->tablebase_base, sizeof s->tablebase_base, "%s", "https://tablebase.lichess.ovh");
    snprintf(s->explorer_base, sizeof s->explorer_base, "%s", "https://explorer.lichess.ovh");
    snprintf(s->cloud_base, sizeof s->cloud_base, "%s", "https://lichess.org");
    s->chat_commands_enabled = true;
    s->annotate_default = false;
    s->analysis_depth = 12;
    s->analysis_movetime_ms = 1000;
    s->accept_draw_when_losing_cp = 600;
    s->summary_on_finish = true;
}

/* per-section loaders ----------------------------------------------------- */

static void load_online_moves(OnlineMovesCfg *o, const YNode *n) {
    if (!n) return;
    o->max_out_of_book_moves = iget(n, "max_out_of_book_moves", o->max_out_of_book_moves);
    o->max_retries = iget(n, "max_retries", o->max_retries);
    o->max_depth = iget(n, "max_depth", o->max_depth);

    const YNode *ch = y_get(n, "chessdb_book");
    if (ch) {
        o->chessdb_book.enabled = y_getb(ch, "enabled", o->chessdb_book.enabled);
        o->chessdb_book.min_time = iget(ch, "min_time", o->chessdb_book.min_time);
        o->chessdb_book.max_time = iget(ch, "max_time", o->chessdb_book.max_time);
        sset(o->chessdb_book.move_quality, sizeof o->chessdb_book.move_quality,
             ch, "move_quality", "good");
        o->chessdb_book.min_depth = iget(ch, "min_depth", o->chessdb_book.min_depth);
    }
    const YNode *cl = y_get(n, "lichess_cloud_analysis");
    if (cl) {
        CloudAnalysisCfg *cc = &o->lichess_cloud_analysis;
        cc->enabled = y_getb(cl, "enabled", cc->enabled);
        cc->min_time = iget(cl, "min_time", cc->min_time);
        cc->max_time = iget(cl, "max_time", cc->max_time);
        sset(cc->move_quality, sizeof cc->move_quality, cl, "move_quality", "best");
        cc->max_score_difference = iget(cl, "max_score_difference", cc->max_score_difference);
        cc->min_depth = iget(cl, "min_depth", cc->min_depth);
        cc->min_knodes = iget(cl, "min_knodes", cc->min_knodes);
    }
    const YNode *ex = y_get(n, "lichess_opening_explorer");
    if (ex) {
        OpeningExplorerCfg *ec = &o->lichess_opening_explorer;
        ec->enabled = y_getb(ex, "enabled", ec->enabled);
        ec->min_time = iget(ex, "min_time", ec->min_time);
        ec->max_time = iget(ex, "max_time", ec->max_time);
        sset(ec->source, sizeof ec->source, ex, "source", "lichess");
        sset(ec->player_name, sizeof ec->player_name, ex, "player_name", "");
        sset(ec->sort, sizeof ec->sort, ex, "sort", "winrate");
        ec->min_games = iget(ex, "min_games", ec->min_games);
    }
    const YNode *eg = y_get(n, "online_egtb");
    if (eg) {
        o->online_egtb.enabled = y_getb(eg, "enabled", o->online_egtb.enabled);
        o->online_egtb.min_time = iget(eg, "min_time", o->online_egtb.min_time);
        o->online_egtb.max_time = iget(eg, "max_time", o->online_egtb.max_time);
        o->online_egtb.max_pieces = iget(eg, "max_pieces", o->online_egtb.max_pieces);
        sset(o->online_egtb.source, sizeof o->online_egtb.source, eg, "source", "lichess");
        sset(o->online_egtb.move_quality, sizeof o->online_egtb.move_quality,
             eg, "move_quality", "best");
    }
}

static void load_engine(EngineCfg *e, const YNode *n) {
    if (!n) return;
    sset(e->dir, sizeof e->dir, n, "dir", e->dir);
    sset(e->name, sizeof e->name, n, "name", e->name);
    sset(e->working_dir, sizeof e->working_dir, n, "working_dir", "");
    sset(e->protocol, sizeof e->protocol, n, "protocol", "uci");
    e->ponder = y_getb(n, "ponder", e->ponder);
    e->silence_stderr = y_getb(n, "silence_stderr", e->silence_stderr);

    /* polyglot -------------------------------------------------------------- */
    const YNode *pg = y_get(n, "polyglot");
    if (pg) {
        PolyglotCfg *p = &e->polyglot;
        p->enabled = y_getb(pg, "enabled", p->enabled);
        p->min_weight = y_getn(pg, "min_weight", p->min_weight);
        p->max_depth = iget(pg, "max_depth", p->max_depth);
        const char *sel = y_gets(pg, "selection");
        if (sel) p->selection = sel_to_int(sel, p->selection);
        const char *norm = y_gets(pg, "normalization");
        if (norm) p->normalization = norm_to_int(norm, p->normalization);
        const YNode *bk = y_get(pg, "book");
        if (bk) {
            const YNode *std = y_get(bk, "standard");
            if (std && std->t == Y_SEQ) {
                p->n_books = 0;
                for (YNode *f = std->child; f && p->n_books < 8; f = f->next) {
                    if (f->t == Y_SCALAR && f->str)
                        snprintf(p->books[p->n_books++], 256, "%s", f->str);
                }
            }
        }
    }

    /* draw_or_resign -------------------------------------------------------- */
    const YNode *dr = y_get(n, "draw_or_resign");
    if (dr) {
        DrawResignCfg *v = &e->draw_or_resign;
        v->resign_enabled = y_getb(dr, "resign_enabled", v->resign_enabled);
        v->resign_score = iget(dr, "resign_score", v->resign_score);
        v->resign_moves = iget(dr, "resign_moves", v->resign_moves);
        v->resign_for_egtb_minus_two = y_getb(dr, "resign_for_egtb_minus_two",
                                              v->resign_for_egtb_minus_two);
        v->offer_draw_enabled = y_getb(dr, "offer_draw_enabled", v->offer_draw_enabled);
        v->offer_draw_score = iget(dr, "offer_draw_score", v->offer_draw_score);
        v->offer_draw_moves = iget(dr, "offer_draw_moves", v->offer_draw_moves);
        v->offer_draw_pieces = iget(dr, "offer_draw_pieces", v->offer_draw_pieces);
        v->offer_draw_for_egtb_zero = y_getb(dr, "offer_draw_for_egtb_zero",
                                            v->offer_draw_for_egtb_zero);
    }

    load_online_moves(&e->online_moves, y_get(n, "online_moves"));

    /* uci_options ------------------------------------------------------------ */
    const YNode *uo = y_get(n, "uci_options");
    if (uo && uo->t == Y_MAP) {
        e->n_uci = 0;
        for (YNode *c = uo->child; c && e->n_uci < 24; c = c->next) {
            if (!c->key) continue;
            snprintf(e->uci_key[e->n_uci], 64, "%s", c->key);
            snprintf(e->uci_val[e->n_uci], 128, "%s",
                     (c->t == Y_SCALAR && c->str) ? c->str : "");
            e->n_uci++;
        }
    }
    /* go_commands (also allowed nested under uci_options, like upstream) */
    const YNode *gc = y_get(n, "go_commands");
    if (!gc && uo) gc = y_get(uo, "go_commands");
    if (gc) {
        e->go_commands.nodes = iget(gc, "nodes", 0);
        e->go_commands.depth = iget(gc, "depth", 0);
        e->go_commands.movetime = y_getn(gc, "movetime", 0);
    }
}

static void load_challenge(ChallengeCfg *c, const YNode *n) {
    if (!n) return;
    c->concurrency = iget(n, "concurrency", c->concurrency);
    c->games_reserved_for_humans = iget(n, "games_reserved_for_humans",
                                        c->games_reserved_for_humans);
    sset(c->sort_by, sizeof c->sort_by, n, "sort_by", "best");
    sset(c->preference, sizeof c->preference, n, "preference", "none");
    c->accept_bot = y_getb(n, "accept_bot", c->accept_bot);
    c->only_bot = y_getb(n, "only_bot", c->only_bot);
    c->bullet_requires_increment = y_getb(n, "bullet_requires_increment",
                                          c->bullet_requires_increment);
    c->max_increment = iget(n, "max_increment", c->max_increment);
    c->min_increment = iget(n, "min_increment", c->min_increment);
    c->max_base = iget(n, "max_base", c->max_base);
    c->min_base = iget(n, "min_base", c->min_base);
    c->max_days = y_getn(n, "max_days", c->max_days);
    c->min_days = y_getn(n, "min_days", c->min_days);
    c->min_rating = iget(n, "min_rating", c->min_rating);
    c->max_rating = iget(n, "max_rating", c->max_rating);
    c->rating_difference = iget(n, "rating_difference", -1);
    c->max_simultaneous_games_per_user = iget(n, "max_simultaneous_games_per_user",
                                              c->max_simultaneous_games_per_user);
    c->recent_bot_challenge_age = iget(n, "recent_bot_challenge_age",
                                       c->recent_bot_challenge_age);
    c->max_recent_bot_challenges = iget(n, "max_recent_bot_challenges",
                                        c->max_recent_bot_challenges);
    const YNode *v = y_get(n, "variants");
    if (v && v->t == Y_SEQ) load_str_list(v, c->variants, 16, &c->n_variants, 24);
    const YNode *t = y_get(n, "time_controls");
    if (t && t->t == Y_SEQ) load_str_list(t, c->time_controls, 16, &c->n_time_controls, 24);
    const YNode *md = y_get(n, "modes");
    if (md && md->t == Y_SEQ) load_str_list(md, c->modes, 8, &c->n_modes, 16);
    load_block_list(y_get(n, "block_list"), c->block_list, 32, &c->n_block_list);
    load_block_list(y_get(n, "allow_list"), c->allow_list, 32, &c->n_allow_list);
}

static void load_matchmaking(MatchmakingCfg *m, const YNode *n) {
    if (!n) return;
    m->allow_matchmaking = y_getb(n, "allow_matchmaking", m->allow_matchmaking);
    m->allow_during_games = y_getb(n, "allow_during_games", m->allow_during_games);
    sset(m->challenge_variant, sizeof m->challenge_variant, n,
         "challenge_variant", "random");
    m->challenge_timeout = iget(n, "challenge_timeout", m->challenge_timeout);
    const YNode *it = y_get(n, "challenge_initial_time");
    if (it && it->t == Y_SEQ) {
        m->n_initial_time = 0;
        for (YNode *c = it->child; c && m->n_initial_time < 8; c = c->next)
            if (c->t == Y_SCALAR) m->initial_time[m->n_initial_time++] = (int)y_node_num(c);
    }
    const YNode *inc = y_get(n, "challenge_increment");
    if (inc && inc->t == Y_SEQ) {
        m->n_increment = 0;
        for (YNode *c = inc->child; c && m->n_increment < 8; c = c->next)
            if (c->t == Y_SCALAR) m->increment[m->n_increment++] = (int)y_node_num(c);
    }
    const YNode *dd = y_get(n, "challenge_days");
    if (dd && dd->t == Y_SEQ) {
        m->n_days = 0;
        for (YNode *c = dd->child; c && m->n_days < 8; c = c->next)
            if (c->t == Y_SCALAR) m->days[m->n_days++] = (int)y_node_num(c);
    }
    m->opponent_min_rating = iget(n, "opponent_min_rating", m->opponent_min_rating);
    m->opponent_max_rating = iget(n, "opponent_max_rating", m->opponent_max_rating);
    m->opponent_rating_difference = iget(n, "opponent_rating_difference",
                                          m->opponent_rating_difference);
    sset(m->rating_preference, sizeof m->rating_preference, n,
         "rating_preference", "none");
    sset(m->challenge_mode, sizeof m->challenge_mode, n, "challenge_mode", "random");
    sset(m->challenge_filter, sizeof m->challenge_filter, n, "challenge_filter", "none");
    load_block_list(y_get(n, "block_list"), m->block_list, 64, &m->n_block_list);
}

static void load_salmon(SalmonCfg *s, const YNode *n) {
    if (!n) return;
    sset(s->node_id, sizeof s->node_id, n, "node_id", s->node_id);
    sset(s->peer_id, sizeof s->peer_id, n, "peer_id", s->peer_id);
    sset(s->mesh_listen, sizeof s->mesh_listen, n, "mesh_listen", s->mesh_listen);
    sset(s->mesh_peer, sizeof s->mesh_peer, n, "mesh_peer", s->mesh_peer);
    if (s->mesh_listen[0] == '\0') s->partition = false;
    else s->partition = y_getb(n, "partition", s->partition);
    s->max_games_per_node = iget(n, "max_games_per_node", s->max_games_per_node);
    s->hb_interval_ms = iget(n, "hb_interval_ms", s->hb_interval_ms);
    s->peer_timeout_ms = iget(n, "peer_timeout_ms", s->peer_timeout_ms);
    sset(s->engine_path, sizeof s->engine_path, n, "engine_path", s->engine_path);
    sset(s->log_file, sizeof s->log_file, n, "log_file", "");
    sset(s->chessdb_base, sizeof s->chessdb_base, n, "chessdb_base", s->chessdb_base);
    sset(s->tablebase_base, sizeof s->tablebase_base, n, "tablebase_base", s->tablebase_base);
    sset(s->explorer_base, sizeof s->explorer_base, n, "explorer_base", s->explorer_base);
    sset(s->cloud_base, sizeof s->cloud_base, n, "cloud_base", s->cloud_base);
    sset(s->token_file, sizeof s->token_file, n, "token_file", "");
    s->chat_commands_enabled = y_getb(n, "chat_commands_enabled", s->chat_commands_enabled);
    s->annotate_default = y_getb(n, "annotate_default", s->annotate_default);
    s->analysis_depth = iget(n, "analysis_depth", s->analysis_depth);
    s->analysis_movetime_ms = iget(n, "analysis_movetime_ms", s->analysis_movetime_ms);
    s->accept_draw_when_losing_cp = iget(n, "accept_draw_when_losing_cp",
                                         s->accept_draw_when_losing_cp);
    s->summary_on_finish = y_getb(n, "summary_on_finish", s->summary_on_finish);
}

/* online-book endpoint repair: strip a trailing '/', fall back to the
 * built-in host when explicitly emptied, and add http:// when the scheme
 * is missing.  books.c concatenates base + "/cdb.php" etc., so a
 * host-less base produces "/cdb.php?..." which curl rejects with
 * "No host part in the URL" — this keeps that from ever escaping. */
static void normalize_base(char *base, size_t cap, const char *key,
                            const char *dflt) {
    size_t l = strlen(base);
    while (l > 0 && base[l-1] == '/') base[--l] = '\0';
    if (l == 0) {
        snprintf(base, cap, "%s", dflt);
        LOGW("salmon.%s is empty in config.yml — using default %s", key, dflt);
        return;
    }
    if (!strstr(base, "://")) {
        char tmp[192];
        snprintf(tmp, sizeof tmp, "http://%s", base);
        snprintf(base, cap, "%s", tmp);
        LOGW("salmon.%s has no scheme — repaired to %s", key, base);
    }
}

/* main entry -------------------------------------------------------------- */

bool cfg_load(const char *path, char *err, size_t errcap) {
    defaults();
    YNode *root = yaml_parse_file(path);
    if (!root || root->t != Y_MAP) {
        snprintf(err, errcap, "cannot parse '%s' as a YAML mapping", path);
        if (root) yaml_free(root);
        return false;
    }

    const char *tok = y_gets(root, "token");
    if (tok) snprintf(g_cfg.token, sizeof g_cfg.token, "%s", tok);
    sset(g_cfg.url, sizeof g_cfg.url, root, "url", g_cfg.url);
    /* strip trailing slash from the base URL */
    size_t ul = strlen(g_cfg.url);
    while (ul > 0 && g_cfg.url[ul-1] == '/') g_cfg.url[--ul] = '\0';

    load_engine(&g_cfg.engine, y_get(root, "engine"));

    g_cfg.abort_time = iget(root, "abort_time", g_cfg.abort_time);
    g_cfg.fake_think_time = y_getb(root, "fake_think_time", g_cfg.fake_think_time);
    g_cfg.rate_limiting_delay = iget(root, "rate_limiting_delay", g_cfg.rate_limiting_delay);
    g_cfg.move_overhead = iget(root, "move_overhead", g_cfg.move_overhead);
    g_cfg.max_takebacks_accepted = iget(root, "max_takebacks_accepted",
                                        g_cfg.max_takebacks_accepted);
    g_cfg.quit_after_all_games_finish = y_getb(root, "quit_after_all_games_finish",
                                               g_cfg.quit_after_all_games_finish);
    sset(g_cfg.pgn_directory, sizeof g_cfg.pgn_directory, root, "pgn_directory", "");
    sset(g_cfg.pgn_file_grouping, sizeof g_cfg.pgn_file_grouping, root,
         "pgn_file_grouping", "game");

    const YNode *cc = y_get(root, "correspondence");
    if (cc) {
        g_cfg.correspondence.move_time = iget(cc, "move_time",
                                              g_cfg.correspondence.move_time);
        g_cfg.correspondence.checkin_period = iget(cc, "checkin_period",
                                                    g_cfg.correspondence.checkin_period);
        g_cfg.correspondence.disconnect_time = iget(cc, "disconnect_time",
                                                     g_cfg.correspondence.disconnect_time);
        g_cfg.correspondence.ponder = y_getb(cc, "ponder", g_cfg.correspondence.ponder);
    }

    load_challenge(&g_cfg.challenge, y_get(root, "challenge"));

    const YNode *gr = y_get(root, "greeting");
    if (gr) {
        sset(g_cfg.greeting.hello, sizeof g_cfg.greeting.hello, gr, "hello",
             g_cfg.greeting.hello);
        sset(g_cfg.greeting.goodbye, sizeof g_cfg.greeting.goodbye, gr, "goodbye",
             g_cfg.greeting.goodbye);
        sset(g_cfg.greeting.hello_spectators, sizeof g_cfg.greeting.hello_spectators,
             gr, "hello_spectators", g_cfg.greeting.hello_spectators);
        sset(g_cfg.greeting.goodbye_spectators, sizeof g_cfg.greeting.goodbye_spectators,
             gr, "goodbye_spectators", g_cfg.greeting.goodbye_spectators);
    }

    load_matchmaking(&g_cfg.matchmaking, y_get(root, "matchmaking"));
    load_salmon(&g_cfg.salmon, y_get(root, "salmon"));

    /* repair/derive the online-book endpoints (no-ops when already healthy;
     * defaults() pre-filled them, so this only fires on odd YAML values) */
    {
        SalmonCfg *s = &g_cfg.salmon;
        normalize_base(s->chessdb_base,    sizeof s->chessdb_base,
                       "chessdb_base",    "https://www.chessdb.cn");
        normalize_base(s->tablebase_base, sizeof s->tablebase_base,
                       "tablebase_base",  "https://tablebase.lichess.ovh");
        normalize_base(s->explorer_base,  sizeof s->explorer_base,
                       "explorer_base",   "https://explorer.lichess.ovh");
        normalize_base(s->cloud_base,     sizeof s->cloud_base,
                       "cloud_base",      "https://lichess.org");
    }

    yaml_free(root);

    /* token from file (salmon extension, keeps secrets out of configs) */
    if (!g_cfg.token[0] && g_cfg.salmon.token_file[0]) {
        char *t = read_file_all(g_cfg.salmon.token_file);
        if (t) { str_trim(t); snprintf(g_cfg.token, sizeof g_cfg.token, "%s", t); free(t); }
    }

    if (!g_cfg.token[0]) {
        snprintf(err, errcap, "no token configured (token: ... in config.yml)");
        return false;
    }
    if (g_cfg.salmon.peer_id[0] &&
        strcmp(g_cfg.salmon.peer_id, g_cfg.salmon.node_id) == 0) {
        snprintf(err, errcap,
                 "salmon.peer_id ('%s') must be the OTHER machine's node_id, "
                 "not this one's — fix one of the two configs",
                 g_cfg.salmon.node_id);
        return false;
    }
    if (g_cfg.engine.go_commands.movetime > 0 && g_cfg.engine.go_commands.movetime < 1)
        g_cfg.engine.go_commands.movetime = 1;   /* ms minimum */
    return true;
}

int cfg_perf_rating(const char *perf_name) {
    if (!perf_name) return -1;
    for (int i = 0; i < 8; i++)
        if (g_cfg.perf_names[i][0] && strcasecmp(g_cfg.perf_names[i], perf_name) == 0)
            return g_cfg.perf_ratings[i];
    return -1;
}

void cfg_books_init(void) {
    if (!g_cfg.engine.polyglot.enabled) return;
    for (int i = 0; i < g_cfg.engine.polyglot.n_books; i++)
        pg_book_open(g_cfg.engine.polyglot.books[i]);
}

/* engine binary path: engine.dir/name if executable, else salmon.engine_path */
const char *cfg_engine_path(void) {
    static char path[512];
    snprintf(path, sizeof path, "%.383s/%.127s", g_cfg.engine.dir, g_cfg.engine.name);
    struct stat st;
    if (stat(path, &st) == 0 && (st.st_mode & S_IXUSR) && !S_ISDIR(st.st_mode))
        return path;
    return g_cfg.salmon.engine_path;
}
