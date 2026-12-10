/* books.c — external moves for SalmonBot, mirroring lichess-bot's
 * lib/engine_wrapper.py online-move chain:
 *
 *   polyglot book  ->  online EGTB  ->  (out-of-book gate)  ->
 *   chessdb.cn book  ->  lichess cloud analysis  ->  lichess opening
 *   explorer  ->  engine search
 *
 * chessdb.cn actions (verified against the live API):
 *   query     -> {"status":"ok","move":"e2e4"}            (quality "all")
 *   querybest -> {"status":"ok","move":"e2e4"}            (quality "good")
 *   querypv   -> {"status":"ok","score":S,"depth":D,"pv":["e2e4",...]}
 *   queryall  -> {"status":"ok","moves":[{uci,san,score,rank,note}]}
 *
 * lichess tablebase: GET {base}/standard?fen=...  -> {category, moves:[{uci,
 * category, dtz, dtm...}]}; wdl of the mover = -name_to_wdl[category].
 */
#include "bot.h"
#include <limits.h>

#define BOOK_TIMEOUT_MS 10000

/* ── low-level GET helpers ───────────────────────────────────────── */

/* Last line of defence for the endpoint bases: a value that is empty or
 * has no scheme cannot form a usable URL ("%s/cdb.php" would become the
 * host-less "/cdb.php?..."), so fall back to the compiled-in default.
 * All the config writers (salmonnet.yml load, pushed cfg bundles, the
 * GUI's Engine tab) already normalise through salmon_fix_bases(); this
 * guards the query itself against any writer we missed. */
static const char *book_base(const char *val, const char *dflt) {
    return (val && *val && strstr(val, "://")) ? val : dflt;
}

static JVal *book_get_json(const char *url, const char *token) {
    if (!http_url_ok(url)) {
        /* bad config, not a network hiccup — say so instead of the
         * generic "no response" that points at the network */
        LOGW("online book: bad URL %.160s (no scheme/host — check the "
             "book endpoints on the Engine tab)", url);
        return NULL;
    }
    char body[65536];
    int tries = g_cfg.engine.online_moves.max_retries + 1;
    int code = -1;
    for (int t = 0; t < tries; t++) {
        code = http_get_url(url, token, body, sizeof body, BOOK_TIMEOUT_MS);
        if (code == 200) break;
        if (code == -1) break;   /* malformed URL / spawn failure: no retry */
        msleep(500);
    }
    if (code != 200) {
        if (code == -1)
            LOGW("online book: no response from %.160s (network failure)", url);
        else
            LOGW("online book: HTTP %d from %.160s", code, url);
        return NULL;
    }
    JVal *j = json_parse(body);
    return j;
}

/* chessdb querypv/query/querybest/queryall.  Returns parsed JSON or NULL. */
static JVal *chessdb_action(const char *action, const char *fen) {
    char url[1024];
    const char *pairs[] = { "action", action, "board", fen, "json", "1", NULL };
    snprintf(url, sizeof url, "%s/cdb.php",
             book_base(g_cfg.salmon.chessdb_base, "https://www.chessdb.cn"));
    url_add_params(url, sizeof url, pairs);
    return book_get_json(url, NULL);
}

bool chessdb_query_pv(const char *fen, bool best, char *pv0, int *score,
                      int *depth, bool *ok) {
    (void)best;   /* both best and suggest paths use querypv here */
    JVal *j = chessdb_action("querypv", fen);
    *ok = false;
    if (!j) return false;
    if (j_gets(j, "status") && strcmp(j_gets(j, "status"), "ok") == 0) {
        JVal *pv = j_get(j, "pv");
        if (pv && pv->t == JT_ARR && pv->child &&
            pv->child->t == JT_STR && pv->child->str) {
            snprintf(pv0, 8, "%s", pv->child->str);
            if (score) *score = (int)j_getn(j, "score");
            if (depth) *depth = (int)j_getn(j, "depth");
            *ok = true;
        }
    }
    json_free(j);
    return *ok;
}

/* ── opening-book sources ────────────────────────────────────────── */

/* chessdb opening book: quality best -> querypv (+min_depth),
 * good -> querybest, all -> query */
static bool get_chessdb_move(const char *fen, char *out, size_t cap) {
    const ChessdbBookCfg *c = &g_cfg.engine.online_moves.chessdb_book;
    if (!c->enabled) return false;

    const char *action = !strcmp(c->move_quality, "best") ? "querypv"
                       : !strcmp(c->move_quality, "good") ? "querybest"
                       : "query";
    JVal *j = chessdb_action(action, fen);
    if (!j) return false;
    bool got = false;
    if (j_gets(j, "status") && strcmp(j_gets(j, "status"), "ok") == 0) {
        if (!strcmp(action, "querypv")) {
            int depth = (int)j_getn(j, "depth");
            if (depth >= c->min_depth) {
                JVal *pv = j_get(j, "pv");
                if (pv && pv->t == JT_ARR && pv->child &&
                    pv->child->t == JT_STR && pv->child->str) {
                    snprintf(out, cap, "%s", pv->child->str);
                    got = true;
                }
            }
        } else {
            const char *mv = j_gets(j, "move");
            if (mv && mv[0]) {
                snprintf(out, cap, "%s", mv);
                got = true;
            }
        }
    }
    json_free(j);
    return got;
}

/* lichess cloud analysis: GET {cloud}/api/cloud-eval?fen=..&multiPv=N */
static bool get_cloud_move(const char *fen, bool we_are_white, char *out, size_t cap) {
    const CloudAnalysisCfg *c = &g_cfg.engine.online_moves.lichess_cloud_analysis;
    if (!c->enabled) return false;

    char url[1024];
    char mpv[4];
    snprintf(mpv, sizeof mpv, "%d", strcmp(c->move_quality, "good") == 0 ? 5 : 1);
    const char *pairs[] = { "fen", fen, "multiPv", mpv, "variant", "standard", NULL };
    snprintf(url, sizeof url, "%s/api/cloud-eval",
             book_base(g_cfg.salmon.cloud_base, "https://lichess.org"));
    url_add_params(url, sizeof url, pairs);
    JVal *j = book_get_json(url, g_cfg.token);
    if (!j) return false;

    bool got = false;
    if (!j_get(j, "error")) {
        double depth = j_getn(j, "depth");
        double knodes = j_getn(j, "knodes");
        if (depth >= c->min_depth && knodes >= c->min_knodes) {
            JVal *pvs = j_get(j, "pvs");
            if (pvs && pvs->t == JT_ARR && pvs->child &&
                pvs->child->t == JT_OBJ) {
                if (strcmp(c->move_quality, "good") != 0) {
                    /* best: first pv's first move */
                    const char *mvs = j_gets(pvs->child, "moves");
                    if (mvs && mvs[0]) {
                        sscanf(mvs, "%7s", out);
                        got = out[0] != '\0';
                    }
                } else {
                    /* good: any pv within max_score_difference of the best
                     * (cp is white-POV; filter accordingly) */
                    double best = j_getn(pvs->child, "cp");
                    int n_ok = 0;
                    char cand[8] = "";
                    for (JVal *p = pvs->child; p; p = p->next) {
                        double cp = j_getn(p, "cp");
                        bool ok = we_are_white
                            ? (cp >= best - c->max_score_difference)
                            : (cp <= best + c->max_score_difference);
                        if (ok) {
                            const char *mvs = j_gets(p, "moves");
                            char first[8] = "";
                            if (mvs) sscanf(mvs, "%7s", first);
                            if (first[0]) {
                                n_ok++;
                                if ((rand() % n_ok) == 0)      /* reservoir pick */
                                    snprintf(cand, sizeof cand, "%s", first);
                            }
                        }
                    }
                    if (cand[0]) { snprintf(out, cap, "%s", cand); got = true; }
                }
            }
        }
    }
    json_free(j);
    return got;
}

/* lichess opening explorer: {explorer}/masters|lichess|player */
static bool get_explorer_move(const char *fen, bool we_are_white, char *out, size_t cap) {
    const OpeningExplorerCfg *c = &g_cfg.engine.online_moves.lichess_opening_explorer;
    if (!c->enabled) return false;

    char url[1024];
    const char *src = c->source;
    if (!strcmp(src, "masters")) {
        const char *pairs[] = { "fen", fen, "moves", "100", NULL };
        snprintf(url, sizeof url, "%s/masters",
                 book_base(g_cfg.salmon.explorer_base, "https://explorer.lichess.ovh"));
        url_add_params(url, sizeof url, pairs);
    } else if (!strcmp(src, "player")) {
        char player[96];
        if (c->player_name[0]) snprintf(player, sizeof player, "%s", c->player_name);
        else snprintf(player, sizeof player, "%s", g_cfg.my_username);
        const char *pairs[] = { "player", player, "fen", fen, "moves", "100",
                                "variant", "standard", "recentGames", "0",
                                "color", we_are_white ? "white" : "black", NULL };
        snprintf(url, sizeof url, "%s/player",
                 book_base(g_cfg.salmon.explorer_base, "https://explorer.lichess.ovh"));
        url_add_params(url, sizeof url, pairs);
    } else {   /* "lichess" */
        const char *pairs[] = { "fen", fen, "moves", "100", "variant", "standard",
                                "topGames", "0", "recentGames", "0", NULL };
        snprintf(url, sizeof url, "%s/lichess",
                 book_base(g_cfg.salmon.explorer_base, "https://explorer.lichess.ovh"));
        url_add_params(url, sizeof url, pairs);
    }

    JVal *j = book_get_json(url, g_cfg.token);
    if (!j) return false;
    bool got = false;
    JVal *moves = j_get(j, "moves");
    if (moves && moves->t == JT_ARR) {
        double best_metric = -1e18;
        char best_uci[8] = "";
        for (JVal *m = moves->child; m; m = m->next) {
            double white = j_getn(m, "white");
            double black = j_getn(m, "black");
            double draws = j_getn(m, "draws");
            double games = white + black + draws;
            if (games < c->min_games) continue;
            double winrate = (white + draws * 0.5) / games;
            if (!we_are_white) winrate = 1.0 - winrate;
            double metric = !strcmp(c->sort, "games_played") ? games : winrate;
            double tiebreak = !strcmp(c->sort, "games_played") ? winrate : games;
            if (metric > best_metric ||
                (metric == best_metric && tiebreak > best_metric)) {
                best_metric = metric;
                const char *uci = j_gets(m, "uci");
                if (uci) snprintf(best_uci, sizeof best_uci, "%s", uci);
            }
        }
        if (best_uci[0]) { snprintf(out, cap, "%s", best_uci); got = true; }
    }
    json_free(j);
    return got;
}

/* ── online endgame tablebases ───────────────────────────────────── */

static int lichess_wdl_from_category(const char *cat) {
    if (!cat) return -3;
    if (!strcmp(cat, "loss"))         return -2;
    if (!strcmp(cat, "maybe-loss"))   return -1;
    if (!strcmp(cat, "blessed-loss")) return -1;
    if (!strcmp(cat, "draw"))         return 0;
    if (!strcmp(cat, "cursed-win"))   return 1;
    if (!strcmp(cat, "maybe-win"))    return 1;
    if (!strcmp(cat, "win"))          return 2;
    return -3;
}

static int chessdb_score_to_wdl(int score) {
    if (score < -20000) return -2;
    if (score < 0)      return -1;
    if (score == 0)     return 0;
    if (score <= 20000) return 1;
    return 2;
}

/* returns wdl (-3 if no move), fills out (or list) */
static int get_online_egtb(const char *fen, bool suggest, char *out, size_t cap) {
    const OnlineEgtbCfg *c = &g_cfg.engine.online_moves.online_egtb;

    if (!strcmp(c->source, "chessdb")) {
        if (!suggest) {                  /* best: querypv */
            char pv0[8] = "";
            int score, depth;
            bool ok;
            if (chessdb_query_pv(fen, true, pv0, &score, &depth, &ok) && ok) {
                snprintf(out, cap, "%s", pv0);
                return chessdb_score_to_wdl(score);
            }
            return -3;
        }
        JVal *j = chessdb_action("queryall", fen);   /* suggest: queryall */
        if (!j) return -3;
        int wdl = -3;
        if (j_gets(j, "status") && strcmp(j_gets(j, "status"), "ok") == 0) {
            JVal *mv = j_get(j, "moves");
            if (mv && mv->t == JT_ARR && mv->child) {
                int best = chessdb_score_to_wdl((int)j_getn(mv->child, "score"));
                char cand[64][8];
                int n_ok = 0;
                for (JVal *m = mv->child; m && n_ok < 64; m = m->next) {
                    int sc = chessdb_score_to_wdl((int)j_getn(m, "score"));
                    if (sc == best) {
                        const char *uci = j_gets(m, "uci");
                        if (uci) snprintf(cand[n_ok++], 8, "%s", uci);
                    }
                }
                if (n_ok > 0) {
                    snprintf(out, cap, "%s", cand[rand() % n_ok]);
                    wdl = best;
                }
            }
        }
        json_free(j);
        return wdl;
    }

    /* lichess tablebase */
    char url[1024];
    const char *pairs[] = { "fen", fen, NULL };
    snprintf(url, sizeof url, "%s/standard",
             book_base(g_cfg.salmon.tablebase_base, "https://tablebase.lichess.ovh"));
    url_add_params(url, sizeof url, pairs);
    JVal *j = book_get_json(url, g_cfg.token);
    if (!j) return -3;
    int wdl = -3;
    JVal *moves = j_get(j, "moves");
    if (moves && moves->t == JT_ARR && moves->child) {
        const char *cat0 = j_gets(moves->child, "category");
        int best_wdl = -lichess_wdl_from_category(cat0);
        if (!suggest) {
            const char *uci = j_gets(moves->child, "uci");
            if (uci) {
                snprintf(out, cap, "%s", uci);
                wdl = best_wdl;
            }
        } else {
            char cand[64][8];
            int n_ok = 0;
            for (JVal *m = moves->child; m && n_ok < 64; m = m->next) {
                int w = -lichess_wdl_from_category(j_gets(m, "category"));
                if (w == best_wdl) {
                    const char *uci = j_gets(m, "uci");
                    if (uci) snprintf(cand[n_ok++], 8, "%s", uci);
                }
            }
            if (n_ok > 0) {
                snprintf(out, cap, "%s", cand[rand() % n_ok]);
                wdl = best_wdl;
            }
        }
    }
    json_free(j);
    return wdl;
}

/* ── the whole chain (called from game.c before the engine search) ── */

const char *books_source_name(int source) {
    switch (source) {
        case 1: return "Polyglot opening book";
        case 2: return "chessdb.cn book";
        case 3: return "lichess cloud analysis";
        case 4: return "lichess opening explorer";
        case 5: return "online endgame tablebase";
        default: return "engine search";
    }
}

void books_decide(Game *g, long my_time_ms, BookMove *bm) {
    memset(bm, 0, sizeof *bm);
    bm->wdl = -3;

    char fen[96];
    board_to_fen(&g->board, fen, sizeof fen);
    bool we_are_white = (g->my_color == WHITE);

    /* 1. polyglot book ------------------------------------------------- */
    const PolyglotCfg *pg = &g_cfg.engine.polyglot;
    if (pg->enabled && g->current_ply <= pg->max_depth * 2 - 1) {
        char uci[8] = "";
        if (pg_book_move(&g->board, pg->selection, pg->min_weight,
                         pg->normalization, uci, sizeof uci)) {
            bm->have = true;
            bm->source = 1;
            snprintf(bm->uci, sizeof bm->uci, "%s", uci);
            LOGI("[%s] book move %s (polyglot)", g->game_id, uci);
            return;
        }
    }

    /* 2. online egtb ---------------------------------------------------- */
    const OnlineEgtbCfg *eg = &g_cfg.engine.online_moves.online_egtb;
    if (eg->enabled && g->board.castle == 0 &&
        board_piece_count(&g->board) <= eg->max_pieces &&
        my_time_ms >= (long)eg->min_time * 1000 &&
        g->clock_initial_ms <= (long)eg->max_time * 1000) {
        bool suggest = !strcmp(eg->move_quality, "suggest");
        char uci[8] = "";
        int wdl = get_online_egtb(fen, suggest, uci, sizeof uci);
        if (wdl > -3) {
            bm->have = true;
            bm->from_egtb = true;
            bm->wdl = wdl;
            bm->source = 5;
            snprintf(bm->uci, sizeof bm->uci, "%s", uci);

            const DrawResignCfg *dr = &g_cfg.engine.draw_or_resign;
            if (wdl == 0 && dr->offer_draw_enabled && dr->offer_draw_for_egtb_zero)
                bm->offer_draw = true;
            if (wdl == -2 && dr->resign_enabled && dr->resign_for_egtb_minus_two)
                bm->resign = true;
            LOGI("[%s] egtb move %s (wdl %d)", g->game_id, uci, wdl);
            return;
        }
    }

    /* 3. online opening books (with out-of-book counter) ---------------- */
    OnlineMovesCfg *om = &g_cfg.engine.online_moves;
    bool books_on = om->chessdb_book.enabled ||
                    om->lichess_cloud_analysis.enabled ||
                    om->lichess_opening_explorer.enabled;
    int max_opening_plies = om->max_depth > 0 ? om->max_depth * 2 - 1 : INT_MAX;
    if (g->out_of_book_moves < om->max_out_of_book_moves &&
        g->current_ply <= max_opening_plies) {
        const ChessdbBookCfg *cb = &om->chessdb_book;
        const CloudAnalysisCfg *cl = &om->lichess_cloud_analysis;
        const OpeningExplorerCfg *ex = &om->lichess_opening_explorer;

        if (cb->enabled &&
            my_time_ms >= (long)cb->min_time * 1000 &&
            g->clock_initial_ms <= (long)cb->max_time * 1000) {
            char uci[8] = "";
            if (get_chessdb_move(fen, uci, sizeof uci)) {
                bm->have = true; bm->source = 2;
                snprintf(bm->uci, sizeof bm->uci, "%s", uci);
                LOGI("[%s] book move %s (chessdb)", g->game_id, uci);
                return;
            }
        }
        if (cl->enabled &&
            my_time_ms >= (long)cl->min_time * 1000 &&
            g->clock_initial_ms <= (long)cl->max_time * 1000) {
            char uci[8] = "";
            if (get_cloud_move(fen, we_are_white, uci, sizeof uci)) {
                bm->have = true; bm->source = 3;
                snprintf(bm->uci, sizeof bm->uci, "%s", uci);
                LOGI("[%s] book move %s (lichess cloud analysis)", g->game_id, uci);
                return;
            }
        }
        if (ex->enabled &&
            my_time_ms >= (long)ex->min_time * 1000 &&
            g->clock_initial_ms <= (long)ex->max_time * 1000) {
            char uci[8] = "";
            if (get_explorer_move(fen, we_are_white, uci, sizeof uci)) {
                bm->have = true; bm->source = 4;
                snprintf(bm->uci, sizeof bm->uci, "%s", uci);
                LOGI("[%s] book move %s (lichess opening explorer)", g->game_id, uci);
                return;
            }
        }
        /* all online opening sources missed */
        g->out_of_book_moves++;
        if (books_on && g->out_of_book_moves == om->max_out_of_book_moves)
            LOGI("[%s] will stop using online opening books", g->game_id);
    }
}
