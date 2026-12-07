/* gui.cxx — SalmonNet Console: the master's FLTK interface.
 *
 * The 1990s are alive in here: default FLTK base scheme (grey,
 * engraved boxes, bevelled buttons), monospaced list views with manual
 * column padding, chunky 1-bit XPM icons drawn in the style of the X11
 * stock bitmaps (/usr/include/X11/bitmaps), and not a single rounded
 * corner.  If it works, don't fix it.
 *
 * Threading contract (see main.c):
 *   - this file runs entirely on the GUI (main) thread;
 *   - the bot loop (master_loop) runs in a pthread;
 *   - shared state is g_cfg (edited only on Apply/Save here, read live
 *     by the bot), g_netcfg (mutex-guarded by netcfg.c), the mesh
 *     worker table (mesh_master_snapshot copies under its mutex), the
 *     per-game stats registry (game_stats_snapshot) and the log ring
 *     (log_ring_drain);
 *   - GUI->bot commands are the volatile flags in gui.h plus direct
 *     calls into the thread-safe accessors (mesh_master_kick, ...).
 *
 * Dev hook: SALMONBOT_GUI_SHOT=<file.ppm> renders the window once after
 * SALMONBOT_GUI_SHOT_SECS seconds (default 3), writes a PPM screenshot
 * and exits (used to test the GUI headlessly under Xvfb;
 * SALMONBOT_GUI_TAB=<0..4> picks the initially visible tab).
 */
#include <atomic>   /* C++ atomics: bot.h's <stdatomic.h> needs it first */

extern "C" {
#include "bot.h"
#include "netcfg.h"
#include "gui.h"
}

#ifdef SALMONBOT_HAVE_GUI

#include <FL/Fl.H>
#include <FL/Fl_Window.H>
#include <FL/Fl_Menu_Bar.H>
#include <FL/Fl_Tabs.H>
#include <FL/Fl_Group.H>
#include <FL/Fl_Browser.H>
#include <FL/Fl_Box.H>
#include <FL/Fl_Button.H>
#include <FL/Fl_Return_Button.H>
#include <FL/Fl_Input.H>
#include <FL/Fl_Multiline_Input.H>
#include <FL/Fl_Int_Input.H>
#include <FL/Fl_Float_Input.H>
#include <FL/Fl_Secret_Input.H>
#include <FL/Fl_Check_Button.H>
#include <FL/Fl_Choice.H>
#include <FL/Fl_Output.H>
#include <FL/Fl_Text_Display.H>
#include <FL/Fl_Scroll.H>
#include <FL/fl_draw.H>
#include <FL/fl_ask.H>
#include <FL/x.H>

#include "xpm_icons.h"

/* ─────────────────────────────────────────────────────────────── */
/* tiny helpers */

static const int PAD = 10;

static Fl_Pixmap ico_salmon((char *const *)salmon_xpm);
static Fl_Pixmap ico_knight((char *const *)knight_xpm);
static Fl_Pixmap ico_worker((char *const *)worker_xpm);
static Fl_Pixmap ico_net((char *const *)net_xpm);
static Fl_Pixmap ico_warn((char *const *)warn_xpm);
static Fl_Pixmap ico_key((char *const *)key_xpm);
static Fl_Pixmap ico_chip((char *const *)chip_xpm);
static Fl_Pixmap ico_pawn((char *const *)pawn_xpm);

static Fl_Font MONO = FL_COURIER;

static Fl_Input *mk_input(Fl_Group *g, int x, int y, int w, int h,
                          const char *lbl, const char *val = "") {
    Fl_Input *in = new Fl_Input(x, y + 16, w, h);
    in->labelsize(11);
    in->value(val);
    if (lbl) {
        Fl_Box *b = new Fl_Box(FL_NO_BOX, x, y, w, 16, lbl);
        b->labelsize(11);
        b->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE | FL_ALIGN_TOP);
        b->box(FL_NO_BOX);
    }
    g->add(in);
    return in;
}

static Fl_Int_Input *mk_int(Fl_Group *g, int x, int y, int w, int h,
                            const char *lbl, long val) {
    Fl_Int_Input *in = new Fl_Int_Input(x, y + 16, w, h);
    in->labelsize(11);
    char buf[32];
    snprintf(buf, sizeof buf, "%ld", val);
    in->value(buf);
    if (lbl) {
        Fl_Box *b = new Fl_Box(FL_NO_BOX, x, y, w, 16, lbl);
        b->labelsize(11);
        b->align(FL_ALIGN_LEFT | FL_ALIGN_TOP | FL_ALIGN_INSIDE);
    }
    g->add(in);
    return in;
}

static Fl_Check_Button *mk_check(Fl_Group *g, int x, int y, int w,
                                 const char *lbl, bool on) {
    Fl_Check_Button *b = new Fl_Check_Button(x, y, w, 18, lbl);
    b->labelsize(11);
    b->value(on ? 1 : 0);
    g->add(b);
    return b;
}

static Fl_Button *mk_btn(Fl_Group *g, int x, int y, int w, int h,
                         const char *lbl, Fl_Callback *cb, void *data = 0) {
    Fl_Button *b = new Fl_Button(x, y, w, h, lbl);
    b->callback(cb, data);
    b->labelsize(11);
    g->add(b);
    return b;
}

static long inp_l(Fl_Input *in, long dflt) {
    const char *v = in->value();
    if (!v || !*v) return dflt;
    return strtol(v, NULL, 10);
}
static double inp_d(Fl_Input *in, double dflt) {
    const char *v = in->value();
    if (!v || !*v) return dflt;
    return strtod(v, NULL);
}

/* format a centipawn eval like xboard's: +0.35 / -1.20 / #5 */
static void fmt_eval(char *out, size_t cap, const GameStat *s) {
    if (s->mate_in != 0)
        snprintf(out, cap, "#%+d", s->mate_in);
    else if (s->has_stats)
        snprintf(out, cap, "%+.2f", s->eval_cp / 100.0);
    else
        snprintf(out, cap, "  --  ");
}

static void fmt_nps(char *out, size_t cap, long nps) {
    if (nps >= 100000000)      snprintf(out, cap, "%.1fG", nps / 1e9);
    else if (nps >= 100000)    snprintf(out, cap, "%.1fM", nps / 1e6);
    else if (nps >= 1000)      snprintf(out, cap, "%.0fk", nps / 1e3);
    else                       snprintf(out, cap, "%ld", nps);
}

static void fmt_nodes(char *out, size_t cap, long n) {
    fmt_nps(out, cap, n);      /* same K/M/G ladder */
}

static void fmt_clock(char *out, size_t cap, long ms) {
    if (ms < 0) { snprintf(out, cap, "--:--"); return; }
    long s = ms / 1000;
    snprintf(out, cap, "%ld:%02ld", s / 60, s % 60);
}

/* ─────────────────────────────────────────────────────────────── */
/* EvalBar — the classic xboard-style black/white advantage bar */

class EvalBar : public Fl_Widget {
public:
    EvalBar(int x, int y, int w, int h, const char *lbl = 0)
        : Fl_Widget(x, y, w, h, lbl), eval_cp_(0), valid_(false) {}
    void set(int eval_cp, bool valid) {
        eval_cp_ = eval_cp; valid_ = valid; redraw();
    }
    void draw() {
        int X = x() + 2, Y = y() + 2, W = w() - 4, H = h() - 4;
        fl_draw_box(FL_DOWN_BOX, x(), y(), w(), h(), FL_GRAY);
        if (valid_) {
            /* clamp to +-10 pawns; centipawns -> pixels */
            int cp = eval_cp_;
            if (cp > 1000) cp = 1000;
            if (cp < -1000) cp = -1000;
            int black = W / 2 - (int)((cp / 1000.0) * (W / 2 - 2));
            int white = W - 4 - black;
            if (white > 0) fl_rectf(X, Y, white, H, FL_WHITE);
            if (black > 0) fl_rectf(X + white, Y, black, H, fl_rgb_color(40));
            fl_rect(X, Y, W, H, FL_BLACK);
        } else {
            fl_rectf(X, Y, W, H, fl_lighter(FL_GRAY));
        }
        fl_color(FL_BLACK);
        fl_font(MONO, 11);
        char t[24];
        if (valid_)
            snprintf(t, sizeof t, "%+.2f", eval_cp_ / 100.0);
        else
            snprintf(t, sizeof t, "  eval");
        fl_draw(t, X + W / 2 - 24, Y + H / 2 - 6, 48, 12,
                FL_ALIGN_CENTER);
    }
private:
    int eval_cp_;
    bool valid_;
};

/* LED — a little square status lamp (FL_GREEN/FL_RED, very 1993) */

class Led : public Fl_Box {
public:
    Led(int x, int y) : Fl_Box(x, y, 12, 12) {
        box(FL_FLAT_BOX);
        color(fl_lighter(FL_GRAY));
    }
    void set(Fl_Color c) { color(c); redraw(); }
};

/* ─────────────────────────────────────────────────────────────── */
/* the console */

struct Console {
    Fl_Window *win;
    Fl_Menu_Bar *menu;

    /* status bar */
    Led *led_lichess;
    Fl_Output *out_lichess;
    Led *led_workers;
    Fl_Output *out_workers;
    Fl_Output *out_games;
    Fl_Output *out_nps;
    Fl_Output *out_node;
    Fl_Output *out_mm;

    /* games tab */
    Fl_Browser *games;
    EvalBar *evalbar;
    Fl_Output *d_opp, *d_col, *d_perf, *d_ply, *d_moves, *d_clock;
    Fl_Output *d_depth, *d_nodes, *d_nps, *d_src, *d_worker, *d_id;
    Fl_Box *d_gamebox;

    /* workers tab */
    Fl_Browser *workers;
    Fl_Input *w_listen, *w_hb, *w_to, *w_max;
    Fl_Check_Button *w_master_plays;
    Fl_Output *w_key;
    Fl_Output *w_enroll;
    Fl_Button *w_add, *w_kick, *w_remove, *w_save, *w_regen, *w_copy;

    /* engine tab */
    Fl_Input *e_dir, *e_name, *e_workdir;
    Fl_Input *e_threads, *e_hash;
    Fl_Check_Button *e_ownbook;
    Fl_Check_Button *e_pg_on;
    Fl_Multiline_Input *e_pg_books;
    Fl_Input *e_pg_minw, *e_pg_depth;
    Fl_Choice *e_pg_sel, *e_pg_norm;
    Fl_Check_Button *e_chessdb_on, *e_egtb_on, *e_cloud_on, *e_exp_on;
    Fl_Input *e_chessdb_min, *e_egtb_pieces, *e_chessdb_depth;
    Fl_Input *e_chessdb_base, *e_egtb_base, *e_cloud_base, *e_exp_base;
    Fl_Input *e_chessdb_q, *e_egtb_q, *e_egtb_src;
    Fl_Check_Button *e_resign_on, *e_draw_on;
    Fl_Input *e_resign_score, *e_resign_moves, *e_draw_score, *e_draw_moves,
             *e_draw_pieces;
    Fl_Check_Button *c_chat, *c_annot, *c_summary;
    Fl_Input *c_depth, *c_movetime, *c_drawcp;

    /* engine tab: go command policy */
    Fl_Input *e_go_maxdepth, *e_go_maxmt, *e_go_minmt;
    Fl_Input *e_go_sp_depth[GO_SPEED_N], *e_go_sp_mt[GO_SPEED_N];
    Fl_Input *e_go_tc_base[GO_TC_RULES], *e_go_tc_inc[GO_TC_RULES],
             *e_go_tc_depth[GO_TC_RULES], *e_go_tc_mt[GO_TC_RULES];

    /* lichess tab */
    Fl_Secret_Input *l_token;
    Fl_Input *l_url;
    Fl_Input *l_conc, *l_resv;
    Fl_Check_Button *l_accept_bot, *l_only_bot;
    Fl_Input *l_minbase, *l_maxbase, *l_mininc, *l_maxinc,
             *l_mindays, *l_maxdays;
    Fl_Input *l_variants, *l_tcs, *l_modes;
    Fl_Check_Button *l_mm_on;
    Fl_Input *l_mm_timeout, *l_mm_minr, *l_mm_maxr, *l_mm_diff;
    Fl_Input *l_pgn;

    /* log tab */
    Fl_Text_Buffer *logbuf;
    Fl_Text_Buffer *logstyle;
    Fl_Text_Display *logdisp;

    /* tick state */
    long log_cursor;
    GameStat local_games[64];
    int n_local;

    /* combined live game list (local + workers), refreshed each tick */
    struct Row {
        GameStat stat;
        char node[80];        /* "(master)" or worker id */
    };
    Row rows[64 + 1 + MESH_MAX_WORKERS * MESH_MAX_GAMES_PER_WORKER];
    int nrows;
};

static Console C;

/* text styles for the log */
static Fl_Text_Display::Style_Table_Entry log_styles[] = {
    { FL_BLACK,             FL_COURIER, 11 },   /* 'I' INFO  */
    { fl_rgb_color(160, 100, 0), FL_COURIER, 11 }, /* 'W' WARN */
    { FL_RED,               FL_COURIER, 11 },    /* 'E' ERROR */
    { fl_lighter(FL_GRAY),  FL_COURIER, 11 },    /* 'T' stale */
};

/* ── games tab ─────────────────────────────────────────────────── */

static void rebuild_games() {
    C.nrows = 0;

    /* local (master) games first, then each worker's */
    for (int i = 0; i < C.n_local && C.nrows < (int)(sizeof C.rows / sizeof C.rows[0]); i++) {
        C.rows[C.nrows].stat = C.local_games[i];
        snprintf(C.rows[C.nrows].node, sizeof C.rows[0].node, "(master)");
        C.nrows++;
    }
    WorkerSnap ws[MESH_MAX_WORKERS];
    int nw = mesh_master_snapshot(ws, MESH_MAX_WORKERS);
    for (int w = 0; w < nw; w++) {
        if (!ws[w].online) continue;
        for (int g = 0; g < ws[w].n_games && C.nrows < (int)(sizeof C.rows / sizeof C.rows[0]); g++) {
            C.rows[C.nrows].stat = ws[w].games[g];
            snprintf(C.rows[C.nrows].node, sizeof C.rows[0].node, "%s", ws[w].id);
            C.nrows++;
        }
    }

    /* keep the browser's selection on the same game id */
    char selid[16] = "";
    int sel = C.games->value();
    if (sel >= 1 && sel <= C.games->size()) {
        const char *old = C.games->text(sel);
        if (old) {
            char idbuf[16];
            snprintf(idbuf, sizeof idbuf, "%.15s", old);
            char *sp = strchr(idbuf, ' ');
            if (sp) *sp = '\0';
            snprintf(selid, sizeof selid, "%s", idbuf);
        }
    }

    C.games->clear();
    char line[256];
    for (int i = 0; i < C.nrows; i++) {
        GameStat *s = &C.rows[i].stat;
        char ev[16], nodes[16], nps[16];
        fmt_eval(ev, sizeof ev, s);
        fmt_nodes(nodes, sizeof nodes, s->nodes);
        fmt_nps(nps, sizeof nps, s->nps);
        snprintf(line, sizeof line,
                 "%-14s %-14.14s %-18.18s %c %c %-10.10s %3d %-7s %2d %9s %8s %-8.8s",
                 s->game_id, C.rows[i].node, s->opp_name,
                 s->color ? 'b' : 'w', s->rated ? 'R' : ' ',
                 s->perf_name[0] ? s->perf_name : "-",
                 s->ply, ev, s->depth, nodes, nps,
                 s->book_source[0] ? s->book_source : "engine");
        C.games->add(line);
        C.games->icon(C.games->size(), &ico_knight);
    }
    if (C.nrows == 0) {
        C.games->add("  (no games in progress)");
        C.games->icon(1, &ico_warn);
    }

    /* restore selection by game id */
    if (selid[0]) {
        for (int i = 0; i < C.nrows; i++)
            if (strcmp(C.rows[i].stat.game_id, selid) == 0) {
                C.games->select(i + 1, 1);
                break;
            }
    }
}

static void refresh_game_details() {
    int sel = C.games->value();
    if (sel < 1 || sel > C.nrows) {
        C.evalbar->set(0, false);
        C.d_id->value("");
        C.d_opp->value("");
        C.d_worker->value("");
        C.d_col->value("");
        C.d_perf->value("");
        C.d_ply->value("");
        C.d_moves->value("");
        C.d_clock->value("");
        C.d_depth->value("");
        C.d_nodes->value("");
        C.d_nps->value("");
        C.d_src->value("");
        return;
    }
    GameStat *s = &C.rows[sel - 1].stat;
    C.evalbar->set(s->eval_cp, s->has_stats);
    C.d_id->value(s->game_id);
    C.d_opp->value(s->opp_name);
    C.d_worker->value(C.rows[sel - 1].node);
    C.d_col->value(s->color ? "black" : "white");
    C.d_perf->value(s->perf_name);
    char buf[32];
    snprintf(buf, sizeof buf, "%d", s->ply);        C.d_ply->value(buf);
    snprintf(buf, sizeof buf, "%s / %s", s->my_last_move[0] ? s->my_last_move : "-",
             s->opp_last_move[0] ? s->opp_last_move : "-");
    C.d_moves->value(buf);
    char w[12], b[12];
    fmt_clock(w, sizeof w, s->wtime_ms);
    fmt_clock(b, sizeof b, s->btime_ms);
    snprintf(buf, sizeof buf, "%s / %s", w, b);
    C.d_clock->value(buf);
    snprintf(buf, sizeof buf, "%d", s->depth);       C.d_depth->value(buf);
    char n[20];
    fmt_nodes(n, sizeof n, s->nodes);               C.d_nodes->value(n);
    fmt_nps(n, sizeof n, s->nps);                   C.d_nps->value(n);
    snprintf(buf, sizeof buf, "%s%s", s->book_source[0] ? s->book_source : "engine",
             s->is_corr ? " (corr)" : "");
    C.d_src->value(buf);
}

/* ── workers tab ───────────────────────────────────────────────── */

static void rebuild_workers() {
    WorkerSnap ws[MESH_MAX_WORKERS];
    int nw = mesh_master_snapshot(ws, MESH_MAX_WORKERS);
    long now = now_ms();

    C.workers->clear();
    char line[256];
    int online = 0;
    for (int i = 0; i < nw; i++) {
        const char *state;
        if (ws[i].online && ws[i].authed)      { state = "AUTHENTICATED"; online++; }
        else if (ws[i].online)                 state = "handshaking";
        else if (ws[i].err[0])                  state = ws[i].err;
        else                                    state = "offline";
        char since[16];
        long age_s = (now - ws[i].since_ms) / 1000;
        if (age_s < 0) age_s = 0;
        snprintf(since, sizeof since, "%ldm", age_s / 60);
        snprintf(line, sizeof line,
                 "%-16.16s %-24.24s games %2d/%-2d seen %5lds up %-5s %-16.16s",
                 ws[i].id, state,
                 ws[i].online ? ws[i].load : 0, ws[i].max > 0 ? ws[i].max : 8,
                 ws[i].online ? (now - ws[i].last_seen_ms) / 1000 : -1,
                 since, ws[i].note);
        C.workers->add(line);
        C.workers->icon(C.workers->size(),
                        ws[i].online && ws[i].authed ? &ico_worker : &ico_warn);
    }
    if (nw == 0)
        C.workers->add("  (no workers connected — add one below)");

    char buf[64];
    snprintf(buf, sizeof buf, "workers: %d auth'd / %d seen", online, nw);
    C.out_workers->value(buf);
}

/* enrollment command for a (possibly new) worker id */
static void set_enroll_cmd(const char *node_id) {
    char host[160];
    pthread_mutex_lock(&g_netcfg.mtx);
    char listen[128], key[129];
    snprintf(listen, sizeof listen, "%s", g_netcfg.listen);
    snprintf(key, sizeof key, "%s", g_netcfg.key);
    pthread_mutex_unlock(&g_netcfg.mtx);

    snprintf(host, sizeof host, "%s", listen);
    char *h = strstr(host, "://");
    if (h) h += 3; else h = host;
    char *c = strrchr(h, ':');
    if (c) *c = '\0';
    if (!strcmp(h, "0.0.0.0") || !strcmp(h, "*")) {
        char th[128];
        if (gethostname(th, sizeof th - 1) == 0) snprintf(host, sizeof host, "%s", th);
    }
    char *c2 = strrchr(listen, ':');
    char port[16] = "5555";
    if (c2) snprintf(port, sizeof port, "%s", c2 + 1);

    char cmd[512];
    if (node_id && *node_id)
        snprintf(cmd, sizeof cmd,
                 "./salmonbot --worker --connect tcp://%s:%s --node-id %s --key %s",
                 host, port, node_id, key);
    else
        snprintf(cmd, sizeof cmd,
                 "./salmonbot --worker --connect tcp://%s:%s --node-id <NAME> --key %s",
                 host, port, key);
    C.w_enroll->value(cmd);
}

/* pull the network form back into g_netcfg (thread-safe) and save */
static void save_network(void *) {
    pthread_mutex_lock(&g_netcfg.mtx);
    snprintf(g_netcfg.listen, sizeof g_netcfg.listen, "%s", C.w_listen->value());
    long hb = inp_l(C.w_hb, 5000);
    long to = inp_l(C.w_to, 15000);
    long mg = inp_l(C.w_max, 8);
    g_netcfg.hb_interval_ms = hb < 100 ? 100 : hb;
    g_netcfg.worker_timeout_ms = to < 1000 ? 1000 : to;
    g_netcfg.max_games_per_worker = mg < 1 ? 1 : mg;
    g_netcfg.master_plays = C.w_master_plays->value() != 0;
    pthread_mutex_unlock(&g_netcfg.mtx);
    netcfg_save(NULL);
    set_enroll_cmd(NULL);
    LOGI("gui: network settings saved (listen %s)", C.w_listen->value());
}

static void cb_save_network(Fl_Widget *, void *) { save_network(NULL); }

static void cb_regen_key(Fl_Widget *, void *) {
    char key[129];
    netcfg_generate_key(key, sizeof key);
    pthread_mutex_lock(&g_netcfg.mtx);
    snprintf(g_netcfg.key, sizeof g_netcfg.key, "%s", key);
    pthread_mutex_unlock(&g_netcfg.mtx);
    netcfg_save(NULL);
    C.w_key->value(key);
    set_enroll_cmd(NULL);
    LOGW("gui: new network key generated — existing workers must be "
         "restarted with the new --key");
}

static void cb_copy_enroll(Fl_Widget *, void *) {
    const char *t = C.w_enroll->value();
    if (t && *t) {
        Fl::copy(t, (int)strlen(t), 1);
        LOGI("gui: enrollment command copied to the clipboard");
    }
}

/* Add Worker dialog: modal Fl_Window, chunky and 1995 as they come */
static int dlg_ok_pressed;

static void cb_add_worker(Fl_Widget *, void *) {
    Fl_Window dlg(420, 210, "Add Worker");
    dlg.begin();
    Fl_Box l1(15, 15, 390, 20, "Node id (unique per worker machine):");
    l1.labelsize(11); l1.align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
    Fl_Input id(15, 35, 390, 24);
    id.textfont(MONO);
    Fl_Box l2(15, 70, 390, 20, "Note (optional, shown in the worker list):");
    l2.labelsize(11); l2.align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
    Fl_Input note(15, 90, 390, 24);
    note.textfont(MONO);
    Fl_Box l3(15, 118, 390, 18,
              "The worker must run the command below on its machine.");
    l3.labelsize(10); l3.align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
    Fl_Return_Button ok(215, 150, 90, 26, "Add");
    Fl_Button cancel(315, 150, 90, 26, "Cancel");
    dlg.end();
    dlg.set_modal();

    dlg_ok_pressed = 0;
    ok.callback([](Fl_Widget *, void *d) {
        dlg_ok_pressed = 1;
        ((Fl_Window *)d)->hide();
    }, &dlg);
    cancel.callback([](Fl_Widget *, void *d) { ((Fl_Window *)d)->hide(); }, &dlg);

    dlg.show();
    while (dlg.shown()) Fl::wait();
    if (dlg_ok_pressed && id.value()[0]) {
        netcfg_worker_add(id.value(), note.value());
        netcfg_save(NULL);
        C.w_key->value(g_netcfg.key);
        set_enroll_cmd(id.value());
        LOGI("gui: worker '%s' added to the allowlist — run the enrollment "
             "command on that machine", id.value());
    }
}

static void cb_kick(Fl_Widget *, void *) {
    int sel = C.workers->value();
    if (sel < 1) return;
    /* first token of the row = node id */
    char id[64] = "";
    const char *t = C.workers->text(sel);
    if (t) snprintf(id, sizeof id, "%.63s", t);
    char *sp = strchr(id, ' ');
    if (sp) *sp = '\0';
    if (!id[0]) return;
    mesh_master_kick(id, "kicked from the console");
}

static void cb_remove(Fl_Widget *, void *) {
    int sel = C.workers->value();
    if (sel < 1) return;
    char id[64] = "";
    const char *t = C.workers->text(sel);
    if (t) snprintf(id, sizeof id, "%.63s", t);
    char *sp = strchr(id, ' ');
    if (sp) *sp = '\0';
    if (!id[0]) return;
    netcfg_worker_remove(id);
    netcfg_save(NULL);
    LOGI("gui: worker '%s' removed from the allowlist", id);
}

/* ── engine tab: push every field into g_cfg, then broadcast ───── */

static void engine_form_to_cfg() {
    EngineCfg *e = &g_cfg.engine;

    snprintf(e->dir, sizeof e->dir, "%s", C.e_dir->value());
    snprintf(e->name, sizeof e->name, "%s", C.e_name->value());
    snprintf(e->working_dir, sizeof e->working_dir, "%s", C.e_workdir->value());

    /* Threads / Hash / OwnBook ride the uci_options list */
    {
        const char *keys[3] = { "Threads", "Hash", "OwnBook" };
        const char *vals[3];
        char tbuf[16], hbuf[16];
        long tv = inp_l(C.e_threads, 1);
        long hv = inp_l(C.e_hash, 64);
        if (tv < 1) tv = 1;  if (tv > 64) tv = 64;
        if (hv < 1) hv = 1;   if (hv > 2048) hv = 2048;
        snprintf(tbuf, sizeof tbuf, "%ld", tv);
        snprintf(hbuf, sizeof hbuf, "%ld", hv);
        vals[0] = tbuf;
        vals[1] = hbuf;
        vals[2] = C.e_ownbook->value() ? "true" : "false";
        /* keep other custom options, drop the three we own */
        int n = 0;
        for (int i = 0; i < e->n_uci && n < 24; i++) {
            bool ours = false;
            for (int k = 0; k < 3; k++)
                if (strcasecmp(e->uci_key[i], keys[k]) == 0) ours = true;
            if (!ours) {
                snprintf(e->uci_key[n], sizeof e->uci_key[0], "%s", e->uci_key[i]);
                snprintf(e->uci_val[n], sizeof e->uci_val[0], "%s", e->uci_val[i]);
                n++;
            }
        }
        for (int k = 0; k < 3 && n < 24; k++) {
            snprintf(e->uci_key[n], sizeof e->uci_key[0], "%s", keys[k]);
            snprintf(e->uci_val[n], sizeof e->uci_val[0], "%s", vals[k]);
            n++;
        }
        e->n_uci = n;
    }

    e->polyglot.enabled = C.e_pg_on->value() != 0;
    e->polyglot.min_weight = inp_d(C.e_pg_minw, 1.0);
    if (e->polyglot.min_weight < 0) e->polyglot.min_weight = 1;
    e->polyglot.max_depth = (int)inp_l(C.e_pg_depth, 20);
    e->polyglot.selection = C.e_pg_sel->value();
    e->polyglot.normalization = C.e_pg_norm->value();
    /* book files: one per line */
    {
        e->polyglot.n_books = 0;
        const char *p = C.e_pg_books->value();
        char line[512];
        while (p && *p && e->polyglot.n_books < 8) {
            const char *nl = strchr(p, '\n');
            size_t len = nl ? (size_t)(nl - p) : strlen(p);
            if (len >= sizeof line) len = sizeof line - 1;
            memcpy(line, p, len);
            line[len] = '\0';
            char *tr = line;
            while (*tr == ' ' || *tr == '\t') tr++;
            char *end = tr + strlen(tr);
            while (end > tr && (end[-1] == '\r' || end[-1] == ' ')) end--;
            *end = '\0';
            if (*tr)
                snprintf(e->polyglot.books[e->polyglot.n_books++],
                         sizeof e->polyglot.books[0], "%s", tr);
            if (!nl) break;
            p = nl + 1;
        }
    }

    OnlineMovesCfg *o = &e->online_moves;
    o->chessdb_book.enabled = C.e_chessdb_on->value() != 0;
    o->chessdb_book.min_time = (int)inp_l(C.e_chessdb_min, 20);
    o->chessdb_book.max_time = 10800;
    snprintf(o->chessdb_book.move_quality, sizeof o->chessdb_book.move_quality,
             "%s", C.e_chessdb_q->value());
    o->chessdb_book.min_depth = (int)inp_l(C.e_chessdb_depth, 20);
    o->online_egtb.enabled = C.e_egtb_on->value() != 0;
    o->online_egtb.min_time = 20;
    o->online_egtb.max_time = 10800;
    o->online_egtb.max_pieces = (int)inp_l(C.e_egtb_pieces, 8);
    snprintf(o->online_egtb.source, sizeof o->online_egtb.source, "%s",
             C.e_egtb_src->value());
    snprintf(o->online_egtb.move_quality, sizeof o->online_egtb.move_quality,
             "%s", C.e_egtb_q->value());
    o->lichess_cloud_analysis.enabled = C.e_cloud_on->value() != 0;
    o->lichess_opening_explorer.enabled = C.e_exp_on->value() != 0;
    if (o->lichess_cloud_analysis.enabled)
        LOGW("gui: cloud analysis is deprecated by lichess — enabling anyway");

    DrawResignCfg *d = &e->draw_or_resign;
    d->resign_enabled = C.e_resign_on->value() != 0;
    d->resign_score = (int)inp_l(C.e_resign_score, -1000);
    d->resign_moves = (int)inp_l(C.e_resign_moves, 3);
    d->offer_draw_enabled = C.e_draw_on->value() != 0;
    d->offer_draw_score = (int)inp_l(C.e_draw_score, 0);
    d->offer_draw_moves = (int)inp_l(C.e_draw_moves, 10);
    d->offer_draw_pieces = (int)inp_l(C.e_draw_pieces, 10);

    SalmonCfg *s = &g_cfg.salmon;
    snprintf(s->chessdb_base, sizeof s->chessdb_base, "%s", C.e_chessdb_base->value());
    snprintf(s->tablebase_base, sizeof s->tablebase_base, "%s", C.e_egtb_base->value());
    snprintf(s->explorer_base, sizeof s->explorer_base, "%s", C.e_exp_base->value());
    snprintf(s->cloud_base, sizeof s->cloud_base, "%s", C.e_cloud_base->value());
    /* a blank endpoint field means "use the default", not "" — without
     * this, books.c would build the host-less "/cdb.php?..." and every
     * book query would fail with (URL/network failure) */
    salmon_fix_bases();
    /* show the repaired values (empty -> default, missing scheme -> http://) */
    C.e_chessdb_base->value(g_cfg.salmon.chessdb_base);
    C.e_egtb_base->value(g_cfg.salmon.tablebase_base);
    C.e_exp_base->value(g_cfg.salmon.explorer_base);
    C.e_cloud_base->value(g_cfg.salmon.cloud_base);
    s->chat_commands_enabled = C.c_chat->value() != 0;
    s->annotate_default = C.c_annot->value() != 0;
    s->analysis_depth = (int)inp_l(C.c_depth, 12);
    s->analysis_movetime_ms = (int)inp_l(C.c_movetime, 1000);
    s->accept_draw_when_losing_cp = (int)inp_l(C.c_drawcp, 600);
    s->summary_on_finish = C.c_summary->value() != 0;

    /* go-command policy (negative / empty fields read as 0 = off) */
    {
        long v;
        v = inp_l(C.e_go_maxdepth, 0);
        s->go_max_depth       = v > 0 ? (int)v : 0;
        v = inp_l(C.e_go_maxmt, 0);
        s->go_max_movetime_ms = v > 0 ? (int)v : 0;
        v = inp_l(C.e_go_minmt, 0);
        s->go_min_movetime_ms = v > 0 ? (int)v : 0;
        for (int i = 0; i < GO_SPEED_N; i++) {
            v = inp_l(C.e_go_sp_depth[i], 0);
            s->go_speed[i].depth       = v > 0 ? (int)v : 0;
            v = inp_l(C.e_go_sp_mt[i], 0);
            s->go_speed[i].movetime_ms  = v > 0 ? (int)v : 0;
        }
        int n = 0;
        for (int i = 0; i < GO_TC_RULES; i++) {
            long b = inp_l(C.e_go_tc_base[i], 0);
            long inc = inp_l(C.e_go_tc_inc[i], 0);
            long d = inp_l(C.e_go_tc_depth[i], 0);
            long mt = inp_l(C.e_go_tc_mt[i], 0);
            if (b <= 0 && inc <= 0 && d <= 0 && mt <= 0)
                continue;                    /* empty row = junk */
            GoTcCfg *t = &s->go_tc[n++];
            t->min_base_s  = b   > 0 ? (int)b   : 0;
            t->min_inc_s   = inc > 0 ? (int)inc : 0;
            t->depth       = d   > 0 ? (int)d   : 0;
            t->movetime_ms = mt  > 0 ? (int)mt  : 0;
        }
        s->n_go_tc = n;
    }
}

static void cb_engine_apply(Fl_Widget *, void *) {
    engine_form_to_cfg();
    g_gui_cmd_broadcast = 1;
    LOGI("gui: engine profile updated — pushing to workers");
}

static void cb_engine_save(Fl_Widget *, void *) {
    engine_form_to_cfg();
    if (cfg_save_yaml("config.yml"))
        LOGI("gui: engine profile saved to config.yml");
    netcfg_save(NULL);
    g_gui_cmd_broadcast = 1;
}

/* fill the engine form from g_cfg (startup + after external changes) */
static void engine_form_from_cfg() {
    const EngineCfg *e = &g_cfg.engine;
    C.e_dir->value(e->dir);
    C.e_name->value(e->name);
    C.e_workdir->value(e->working_dir);
    char buf[32];
    const char *threads = "1", *hash = "64";
    bool ownbook = false;
    for (int i = 0; i < e->n_uci; i++) {
        if (!strcasecmp(e->uci_key[i], "Threads")) threads = e->uci_val[i];
        if (!strcasecmp(e->uci_key[i], "Hash"))    hash = e->uci_val[i];
        if (!strcasecmp(e->uci_key[i], "OwnBook"))
            ownbook = !strcasecmp(e->uci_val[i], "true");
    }
    C.e_threads->value(threads);
    C.e_hash->value(hash);
    C.e_ownbook->value(ownbook ? 1 : 0);

    C.e_pg_on->value(e->polyglot.enabled ? 1 : 0);
    snprintf(buf, sizeof buf, "%d", e->polyglot.max_depth);
    C.e_pg_depth->value(buf);
    snprintf(buf, sizeof buf, "%.2f", e->polyglot.min_weight);
    C.e_pg_minw->value(buf);
    C.e_pg_sel->value(e->polyglot.selection);
    C.e_pg_norm->value(e->polyglot.normalization);
    char books[2048];
    books[0] = '\0';
    for (int i = 0; i < e->polyglot.n_books; i++) {
        strncat(books, e->polyglot.books[i], sizeof books - strlen(books) - 2);
        strcat(books, "\n");
    }
    C.e_pg_books->value(books);

    C.e_chessdb_on->value(e->online_moves.chessdb_book.enabled ? 1 : 0);
    snprintf(buf, sizeof buf, "%d", e->online_moves.chessdb_book.min_time);
    C.e_chessdb_min->value(buf);
    snprintf(buf, sizeof buf, "%d", e->online_moves.chessdb_book.min_depth);
    C.e_chessdb_depth->value(buf);
    C.e_chessdb_q->value(e->online_moves.chessdb_book.move_quality);
    C.e_egtb_on->value(e->online_moves.online_egtb.enabled ? 1 : 0);
    snprintf(buf, sizeof buf, "%d", e->online_moves.online_egtb.max_pieces);
    C.e_egtb_pieces->value(buf);
    C.e_egtb_src->value(e->online_moves.online_egtb.source);
    C.e_egtb_q->value(e->online_moves.online_egtb.move_quality);
    C.e_cloud_on->value(e->online_moves.lichess_cloud_analysis.enabled ? 1 : 0);
    C.e_exp_on->value(e->online_moves.lichess_opening_explorer.enabled ? 1 : 0);

    C.e_chessdb_base->value(g_cfg.salmon.chessdb_base);
    C.e_egtb_base->value(g_cfg.salmon.tablebase_base);
    C.e_exp_base->value(g_cfg.salmon.explorer_base);
    C.e_cloud_base->value(g_cfg.salmon.cloud_base);

    const DrawResignCfg *d = &e->draw_or_resign;
    C.e_resign_on->value(d->resign_enabled ? 1 : 0);
    snprintf(buf, sizeof buf, "%d", d->resign_score);   C.e_resign_score->value(buf);
    snprintf(buf, sizeof buf, "%d", d->resign_moves);    C.e_resign_moves->value(buf);
    C.e_draw_on->value(d->offer_draw_enabled ? 1 : 0);
    snprintf(buf, sizeof buf, "%d", d->offer_draw_score); C.e_draw_score->value(buf);
    snprintf(buf, sizeof buf, "%d", d->offer_draw_moves);  C.e_draw_moves->value(buf);
    snprintf(buf, sizeof buf, "%d", d->offer_draw_pieces); C.e_draw_pieces->value(buf);

    C.c_chat->value(g_cfg.salmon.chat_commands_enabled ? 1 : 0);
    C.c_annot->value(g_cfg.salmon.annotate_default ? 1 : 0);
    C.c_summary->value(g_cfg.salmon.summary_on_finish ? 1 : 0);
    snprintf(buf, sizeof buf, "%d", g_cfg.salmon.analysis_depth);
    C.c_depth->value(buf);
    snprintf(buf, sizeof buf, "%d", g_cfg.salmon.analysis_movetime_ms);
    C.c_movetime->value(buf);
    snprintf(buf, sizeof buf, "%d", g_cfg.salmon.accept_draw_when_losing_cp);
    C.c_drawcp->value(buf);

    /* go-command policy */
    const SalmonCfg *gp = &g_cfg.salmon;
    snprintf(buf, sizeof buf, "%d", gp->go_max_depth);       C.e_go_maxdepth->value(buf);
    snprintf(buf, sizeof buf, "%d", gp->go_max_movetime_ms); C.e_go_maxmt->value(buf);
    snprintf(buf, sizeof buf, "%d", gp->go_min_movetime_ms); C.e_go_minmt->value(buf);
    for (int i = 0; i < GO_SPEED_N; i++) {
        snprintf(buf, sizeof buf, "%d", gp->go_speed[i].depth);
        C.e_go_sp_depth[i]->value(buf);
        snprintf(buf, sizeof buf, "%d", gp->go_speed[i].movetime_ms);
        C.e_go_sp_mt[i]->value(buf);
    }
    for (int i = 0; i < GO_TC_RULES; i++) {
        if (i < gp->n_go_tc) {
            snprintf(buf, sizeof buf, "%d", gp->go_tc[i].min_base_s);
            C.e_go_tc_base[i]->value(buf);
            snprintf(buf, sizeof buf, "%d", gp->go_tc[i].min_inc_s);
            C.e_go_tc_inc[i]->value(buf);
            snprintf(buf, sizeof buf, "%d", gp->go_tc[i].depth);
            C.e_go_tc_depth[i]->value(buf);
            snprintf(buf, sizeof buf, "%d", gp->go_tc[i].movetime_ms);
            C.e_go_tc_mt[i]->value(buf);
        } else {
            C.e_go_tc_base[i]->value("0");
            C.e_go_tc_inc[i]->value("0");
            C.e_go_tc_depth[i]->value("0");
            C.e_go_tc_mt[i]->value("0");
        }
    }
}

/* ── lichess tab ───────────────────────────────────────────────── */

static void lichess_form_to_cfg() {
    snprintf(g_cfg.token, sizeof g_cfg.token, "%s", C.l_token->value());
    snprintf(g_cfg.url, sizeof g_cfg.url, "%s", C.l_url->value());
    size_t ul = strlen(g_cfg.url);
    while (ul > 0 && g_cfg.url[ul - 1] == '/') g_cfg.url[--ul] = '\0';

    ChallengeCfg *c = &g_cfg.challenge;
    c->concurrency = (int)inp_l(C.l_conc, 1);
    c->games_reserved_for_humans = (int)inp_l(C.l_resv, 0);
    c->accept_bot = C.l_accept_bot->value() != 0;
    c->only_bot = C.l_only_bot->value() != 0;
    c->min_base = (int)inp_l(C.l_minbase, 0);
    c->max_base = (int)inp_l(C.l_maxbase, 1800);
    c->min_increment = (int)inp_l(C.l_mininc, 0);
    c->max_increment = (int)inp_l(C.l_maxinc, 20);
    c->min_days = inp_l(C.l_mindays, 1);
    c->max_days = inp_l(C.l_maxdays, 14);

    /* comma-separated lists */
    c->n_variants = 0;
    {
        char buf[512];
        snprintf(buf, sizeof buf, "%s", C.l_variants->value());
        for (char *p = strtok(buf, ", "); p && c->n_variants < 16; p = strtok(NULL, ", "))
            snprintf(c->variants[c->n_variants++], 24, "%s", p);
    }
    c->n_time_controls = 0;
    {
        char buf[512];
        snprintf(buf, sizeof buf, "%s", C.l_tcs->value());
        for (char *p = strtok(buf, ", "); p && c->n_time_controls < 16; p = strtok(NULL, ", "))
            snprintf(c->time_controls[c->n_time_controls++], 24, "%s", p);
    }
    c->n_modes = 0;
    {
        char buf[512];
        snprintf(buf, sizeof buf, "%s", C.l_modes->value());
        for (char *p = strtok(buf, ", "); p && c->n_modes < 8; p = strtok(NULL, ", "))
            snprintf(c->modes[c->n_modes++], 24, "%s", p);
    }

    MatchmakingCfg *m = &g_cfg.matchmaking;
    m->allow_matchmaking = C.l_mm_on->value() != 0;
    m->challenge_timeout = (int)inp_l(C.l_mm_timeout, 30);
    m->opponent_min_rating = (int)inp_l(C.l_mm_minr, 600);
    m->opponent_max_rating = (int)inp_l(C.l_mm_maxr, 4000);
    m->opponent_rating_difference = (int)inp_l(C.l_mm_diff, 300);

    snprintf(g_cfg.pgn_directory, sizeof g_cfg.pgn_directory, "%s", C.l_pgn->value());
}

static void cb_lichess_save(Fl_Widget *, void *) {
    lichess_form_to_cfg();
    if (cfg_save_yaml("config.yml"))
        LOGI("gui: lichess settings saved to config.yml — the event stream "
             "picks them up on its next reconnect");
}

static void lichess_form_from_cfg() {
    char buf[64];
    C.l_token->value(g_cfg.token);
    C.l_url->value(g_cfg.url);
    snprintf(buf, sizeof buf, "%d", g_cfg.challenge.concurrency);
    C.l_conc->value(buf);
    snprintf(buf, sizeof buf, "%d", g_cfg.challenge.games_reserved_for_humans);
    C.l_resv->value(buf);
    C.l_accept_bot->value(g_cfg.challenge.accept_bot ? 1 : 0);
    C.l_only_bot->value(g_cfg.challenge.only_bot ? 1 : 0);
    snprintf(buf, sizeof buf, "%d", g_cfg.challenge.min_base);
    C.l_minbase->value(buf);
    snprintf(buf, sizeof buf, "%d", g_cfg.challenge.max_base);
    C.l_maxbase->value(buf);
    snprintf(buf, sizeof buf, "%d", g_cfg.challenge.min_increment);
    C.l_mininc->value(buf);
    snprintf(buf, sizeof buf, "%d", g_cfg.challenge.max_increment);
    C.l_maxinc->value(buf);
    snprintf(buf, sizeof buf, "%d", (int)g_cfg.challenge.min_days);
    C.l_mindays->value(buf);
    snprintf(buf, sizeof buf, "%d", (int)g_cfg.challenge.max_days);
    C.l_maxdays->value(buf);
    char lst[512];
    lst[0] = '\0';
    for (int i = 0; i < g_cfg.challenge.n_variants; i++) {
        if (i) strcat(lst, ",");
        strncat(lst, g_cfg.challenge.variants[i], sizeof lst - strlen(lst) - 2);
    }
    C.l_variants->value(lst);
    lst[0] = '\0';
    for (int i = 0; i < g_cfg.challenge.n_time_controls; i++) {
        if (i) strcat(lst, ",");
        strncat(lst, g_cfg.challenge.time_controls[i], sizeof lst - strlen(lst) - 2);
    }
    C.l_tcs->value(lst);
    lst[0] = '\0';
    for (int i = 0; i < g_cfg.challenge.n_modes; i++) {
        if (i) strcat(lst, ",");
        strncat(lst, g_cfg.challenge.modes[i], sizeof lst - strlen(lst) - 2);
    }
    C.l_modes->value(lst);
    C.l_mm_on->value(g_cfg.matchmaking.allow_matchmaking ? 1 : 0);
    snprintf(buf, sizeof buf, "%d", g_cfg.matchmaking.challenge_timeout);
    C.l_mm_timeout->value(buf);
    snprintf(buf, sizeof buf, "%d", g_cfg.matchmaking.opponent_min_rating);
    C.l_mm_minr->value(buf);
    snprintf(buf, sizeof buf, "%d", g_cfg.matchmaking.opponent_max_rating);
    C.l_mm_maxr->value(buf);
    snprintf(buf, sizeof buf, "%d", g_cfg.matchmaking.opponent_rating_difference);
    C.l_mm_diff->value(buf);
    C.l_pgn->value(g_cfg.pgn_directory);
}

/* ── log tab ───────────────────────────────────────────────────── */

/* text+style must be appended in lock-step: one style char per text char */
static void log_append(const char *line) {
    if (!line || !line[0]) return;
    char lvl = 'I';
    if (strstr(line, "ERROR")) lvl = 'E';
    else if (strstr(line, "WARN")) lvl = 'W';
    int len = (int)strlen(line);
    char *txt = new char[len + 2];
    char *sty = new char[len + 2];
    memcpy(txt, line, len);
    txt[len] = '\n'; txt[len + 1] = '\0';
    memset(sty, lvl, len + 1);
    sty[len + 1] = '\0';
    C.logbuf->append(txt);
    C.logstyle->append(sty);
    delete[] txt;
    delete[] sty;
}

static void drain_log() {
    static char lines[64][LOG_RING_COLS];
    memset(lines, 0, sizeof lines);
    long cur = log_ring_drain(C.log_cursor, lines, 64);
    for (int i = 0; i < 64; i++) {
        if (!lines[i][0]) break;
        log_append(lines[i]);
    }
    C.log_cursor = cur;
    C.logdisp->insert_position(C.logbuf->length());
    C.logdisp->show_insert_position();
}

/* ── menu ──────────────────────────────────────────────────────── */

static void cb_quit(Fl_Widget *, void *) { C.win->hide(); }
static void cb_about(Fl_Widget *, void *) {
    char msg[512];
    snprintf(msg, sizeof msg,
        "%s %s — SalmonNet Console\n\n"
        "The master's console for the SalmonEngine distributed chess\n"
        "network: every current game with live engine statistics,\n"
        "worker enrolment and authentication, the engine profile that\n"
        "is pushed to every worker, and the lichess settings — none of\n"
        "it needs a config.yml `salmon:` section anymore.\n\n"
        "FLTK + ZeroMQ + a lot of grey. Est. 1993.",
        BOT_NAME, BOT_VERSION);
    fl_message("%s", msg);
}

static void cb_menu(Fl_Widget *w, void *v) {
    Fl_Menu_Bar *m = (Fl_Menu_Bar *)w;
    long cmd = (long)(intptr_t)v;
    if (cmd == 1) cb_quit(NULL, NULL);          /* File/Quit */
    else if (cmd == 2) cb_about(NULL, NULL);     /* Help/About */
    else if (cmd == 3) save_network(NULL);       /* File/Save all */
    else if (cmd == 4) cb_add_worker(NULL, NULL); /* Network/Add worker */
    else if (cmd == 5) cb_engine_apply(NULL, NULL); /* Engine/Apply */
    (void)m;
}

/* ── tick: pull snapshots into the widgets ─────────────────────── */

static void tick(void *);

static void schedule_tick() { Fl::add_timeout(0.25, tick, NULL); }

static void tick(void *) {
    C.n_local = game_stats_snapshot(C.local_games, 64);
    rebuild_games();
    refresh_game_details();
    rebuild_workers();

    /* status bar */
    char buf[96];
    snprintf(buf, sizeof buf, "lichess: %s", g_lichess_status);
    C.out_lichess->value(buf);
    C.led_lichess->set(g_leader_active ? FL_GREEN :
                       strstr(g_lichess_status, "token") ? FL_RED : FL_YELLOW);

    int nw_on = mesh_master_online_workers();
    long nps = 0;
    for (int i = 0; i < C.nrows; i++) nps += C.rows[i].stat.nps;
    snprintf(buf, sizeof buf, "workers: %d", nw_on);
    C.out_workers->value(buf);
    C.led_workers->set(nw_on > 0 ? FL_GREEN : fl_lighter(FL_GRAY));
    snprintf(buf, sizeof buf, "games: %d", C.nrows);
    C.out_games->value(buf);
    char n[20];
    fmt_nps(n, sizeof n, nps);
    snprintf(buf, sizeof buf, "nps: %s", n);
    C.out_nps->value(buf);
    char node[40];
    snprintf(node, sizeof node, "%.32s", g_cfg.salmon.node_id);
    snprintf(buf, sizeof buf, "node: %s", node);
    C.out_node->value(buf);
    snprintf(buf, sizeof buf, "mm: %s", g_matchmaking_status);
    C.out_mm->value(buf);

    drain_log();

    /* dev hook: SALMONBOT_GUI_SHOT renders once and exits */
    static int shot_fired = 0;
    const char *shot = getenv("SALMONBOT_GUI_SHOT");
    if (shot && *shot && !shot_fired) {
        static long t0 = 0;
        if (t0 == 0) t0 = now_ms();
        static long shot_delay = 0;
        if (shot_delay == 0) {
            const char *sd = getenv("SALMONBOT_GUI_SHOT_SECS");
            shot_delay = sd && *sd ? atol(sd) * 1000 : 3000;
        }
        if (now_ms() - t0 > shot_delay) {
            shot_fired = 1;
            C.win->make_current();
            Fl::check();                       /* flush */
            uchar *rgb = fl_read_image(NULL, 0, 0,
                                       C.win->w(), C.win->h());
            if (rgb) {
                FILE *f = fopen(shot, "wb");
                if (f) {
                    fprintf(f, "P6\n%d %d\n255\n", C.win->w(), C.win->h());
                    fwrite(rgb, 1, (size_t)C.win->w() * C.win->h() * 3, f);
                    fclose(f);
                    LOGI("gui: screenshot written to %s", shot);
                }
                delete[] rgb;
            }
            C.win->hide();                     /* exits Fl::run */
        }
    }

    schedule_tick();
}

/* ── window construction ───────────────────────────────────────── */

static Fl_Group *tab_games(Fl_Tabs *tabs, int tx, int ty, int W, int H) {
    /* NB: FLTK child coordinates are window-absolute — everything in
     * this tab is positioned relative to (tx, ty) by adding it on. */
    Fl_Group *g = new Fl_Group(tx, ty, W, H, "Games");
    g->labelsize(11);
    g->selection_color(FL_DARK2);

    int bh = H - 170;           /* browser height (details panel = 118 + paddings) */

    Fl_Box *hd = new Fl_Box(FL_NO_BOX, tx + 14, ty + 8, W - 8, 16,
        "GAME            WORKER         OPPONENT            C P PERF         PLY EVAL    DEPTH     NODES      NPS SRC");
    hd->labelfont(MONO);
    hd->labelsize(11);
    hd->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);

    C.games = new Fl_Browser(tx, ty + 26, W, bh);
    C.games->type(FL_HOLD_BROWSER);
    C.games->textfont(MONO);
    C.games->textsize(11);
    C.games->has_scrollbar(Fl_Browser::VERTICAL);

    /* detail panel: eval bar + fields */
    int dy = ty + 26 + bh + PAD;
    C.d_gamebox = new Fl_Box(FL_ENGRAVED_BOX, tx, dy, W, 118,
                             "selected game — engine statistics");
    C.d_gamebox->labelsize(11);
    C.d_gamebox->align(FL_ALIGN_TOP_LEFT);

    C.evalbar = new EvalBar(tx + 10, dy + 20, 260, 26);

    int fx = tx + 290;
    int fw = 140;
    struct FieldDef { Fl_Output **out; const char *lbl; };
    FieldDef fields[] = {
        { &C.d_id, "game" },     { &C.d_worker, "node" },
        { &C.d_opp, "opponent" }, { &C.d_col, "colour" },
    };
    for (int i = 0; i < 4; i++) {
        Fl_Box *l = new Fl_Box(FL_NO_BOX, fx + (i % 4) * (fw + 8), dy + 14, fw, 14,
                               fields[i].lbl);
        l->labelsize(10);
        Fl_Output *o = new Fl_Output(fx + (i % 4) * (fw + 8), dy + 28, fw, 20);
        o->textfont(MONO); o->textsize(11); o->labelsize(10);
        *fields[i].out = o;
    }
    FieldDef fields2[] = {
        { &C.d_perf, "category" }, { &C.d_ply, "ply" },
        { &C.d_moves, "last moves" }, { &C.d_clock, "clocks w/b" },
    };
    for (int i = 0; i < 4; i++) {
        Fl_Box *l = new Fl_Box(FL_NO_BOX, fx + (i % 4) * (fw + 8), dy + 52, fw, 14,
                               fields2[i].lbl);
        l->labelsize(10);
        Fl_Output *o = new Fl_Output(fx + (i % 4) * (fw + 8), dy + 66, fw, 20);
        o->textfont(MONO); o->textsize(11);
        *fields2[i].out = o;
    }
    FieldDef fields3[] = {
        { &C.d_depth, "depth" },  { &C.d_nodes, "nodes" },
        { &C.d_nps, "nps" },     { &C.d_src, "move source" },
    };
    for (int i = 0; i < 4; i++) {
        Fl_Box *l = new Fl_Box(FL_NO_BOX, fx + (i % 4) * (fw + 8), dy + 90, fw, 14,
                               fields3[i].lbl);
        l->labelsize(10);
        Fl_Output *o = new Fl_Output(fx + (i % 4) * (fw + 8), dy + 104, fw, 20);
        o->textfont(MONO); o->textsize(11);
        *fields3[i].out = o;
    }
    /* eval label under the bar */
    Fl_Box *ev = new Fl_Box(FL_NO_BOX, tx + 10, dy + 50, 260, 14,
                            "evaluation (white is ahead to the right)");
    ev->labelsize(10);
    ev->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);

    g->end();
    return g;
}

static Fl_Group *tab_workers(Fl_Tabs *tabs, int tx, int ty, int W, int H) {
    Fl_Group *g = new Fl_Group(tx, ty, W, H, "Workers");
    g->labelsize(11);

    Fl_Box *hd = new Fl_Box(FL_NO_BOX, tx + 14, ty + 8, W - 8, 16,
        "ID               STATE                     LOAD      HB AGE  UP     NOTE");
    hd->labelfont(MONO);
    hd->labelsize(11);
    hd->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);

    C.workers = new Fl_Browser(tx, ty + 26, W - 200, 170);
    C.workers->type(FL_HOLD_BROWSER);
    C.workers->textfont(MONO);
    C.workers->textsize(11);

    /* right button stack */
    int bx = tx + W - 180;
    C.w_add = mk_btn(g, bx, ty + 26, 160, 26, "Add Worker...", cb_add_worker);
    C.w_kick = mk_btn(g, bx, ty + 58, 160, 26, "Kick selected", cb_kick);
    C.w_remove = mk_btn(g, bx, ty + 90, 160, 26, "Remove from list", cb_remove);

    /* network settings */
    int y = ty + 210;
    Fl_Box *nb = new Fl_Box(FL_ENGRAVED_BOX, tx, y, W / 2 - PAD, 150,
                            "network settings (salmonnet.yml)");
    nb->labelsize(11); nb->align(FL_ALIGN_TOP_LEFT);
    C.w_listen = mk_input(g, tx + 12, y + 16, 200, 20, "listen (master ROUTER bind)",
                           g_netcfg.listen);
    C.w_hb = mk_int(g, tx + 230, y + 16, 60, 20, "hb ms",
                    g_netcfg.hb_interval_ms);
    C.w_to = mk_int(g, tx + 305, y + 16, 60, 20, "timeout ms",
                    g_netcfg.worker_timeout_ms);
    C.w_max = mk_int(g, tx + 380, y + 16, 60, 20, "max games",
                     g_netcfg.max_games_per_worker);
    C.w_master_plays = mk_check(g, tx + 12, y + 62, 240,
                                "the master itself also plays games",
                                g_netcfg.master_plays);
    C.w_save = mk_btn(g, tx + 260, y + 58, 120, 26, "Save settings",
                      cb_save_network);
    Fl_Box *hint = new Fl_Box(FL_NO_BOX, tx + 12, y + 84, W / 2 - PAD - 20, 60,
        "Workers dial IN: each one runs\n"
        "  salmonbot --worker --connect <listen> --node-id NAME --key <key>\n"
        "and everything else (token, engine profile, limits) is pushed\n"
        "to it after authentication.");
    hint->labelsize(10);
    hint->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE | FL_ALIGN_TOP);

    /* key + enrollment */
    Fl_Box *kb = new Fl_Box(FL_ENGRAVED_BOX, tx + W / 2 + PAD / 2, y,
                            W / 2 - 2 * PAD, 150, "network key & enrolment");
    kb->labelsize(11); kb->align(FL_ALIGN_TOP_LEFT);
    int kx = tx + W / 2 + PAD / 2 + 12;
    C.w_key = new Fl_Output(kx, y + 24, 260, 20);
    C.w_key->textfont(MONO); C.w_key->textsize(10);
    C.w_key->value(g_netcfg.key);
    C.w_regen = mk_btn(g, kx + 270, y + 22, 120, 24, "Regenerate", cb_regen_key);
    Fl_Box *ke = new Fl_Box(FL_NO_BOX, kx, y + 48, 130, 14, "enrollment command:");
    ke->labelsize(10); ke->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
    C.w_enroll = new Fl_Output(kx, y + 62, 380, 40);
    C.w_enroll->textfont(MONO); C.w_enroll->textsize(10);
    C.w_enroll->align(FL_ALIGN_LEFT | FL_ALIGN_WRAP);
    C.w_copy = mk_btn(g, kx + 270, y + 106, 120, 24, "Copy command",
                      cb_copy_enroll);
    Fl_Box *kh = new Fl_Box(FL_NO_BOX, kx, y + 106, 260, 40,
        "Both sides prove the key with a sha256\n"
        "challenge/response; it never crosses\n"
        "the wire.");
    kh->labelsize(10);
    kh->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE | FL_ALIGN_TOP);

    set_enroll_cmd(NULL);

    g->end();
    return g;
}

static Fl_Group *tab_engine(Fl_Tabs *tabs, int tx, int ty, int W, int H) {
    Fl_Group *outer = new Fl_Group(tx, ty, W, H, "Engine");
    outer->labelsize(11);
    Fl_Scroll *sc = new Fl_Scroll(tx, ty, W, H - 76);
    sc->type(Fl_Scroll::VERTICAL);
    /* geometry rules: a label+field pair = 36px (16 + 20); columns of
     * them use a 40px pitch; group boxes end 12px past their last field */
    Fl_Group *g = new Fl_Group(tx, ty, W, 780);

    int x0 = tx + 10;
    int y = ty + 14;

    /* ── row 0: engine binary + UCI ─────────────────────────────── */
    C.e_dir = mk_input(g, x0, y, 230, 20, "engine directory", g_cfg.engine.dir);
    C.e_name = mk_input(g, x0 + 250, y, 150, 20, "binary name", g_cfg.engine.name);
    C.e_workdir = mk_input(g, x0 + 420, y, 200, 20, "working dir", g_cfg.engine.working_dir);
    C.e_threads = mk_int(g, x0 + 640, y, 50, 20, "Threads", 1);
    C.e_hash = mk_int(g, x0 + 710, y, 60, 20, "Hash MB", 64);
    C.e_ownbook = mk_check(g, x0 + 640, y + 46, 160, "engine's own book", false);

    y += 48;
    Fl_Box *b0 = new Fl_Box(FL_ENGRAVED_BOX, x0, y, 860, 46,
                            "engine binary & UCI (pushed to every worker)");
    b0->labelsize(11); b0->align(FL_ALIGN_TOP_LEFT);

    /* ── go command policy ── resolved by game.c's go_cmd_for():
     * a matching time-control rule beats the per-speed override
     * beats the global caps; 0 anywhere = inherit / off; nothing
     * set = the clock-aware budget + config.yml go_commands ── */
    y += 54;
    Fl_Box *bg = new Fl_Box(FL_ENGRAVED_BOX, x0, y, 860, 256,
                            "go command policy (depth caps & per-move time budget)");
    bg->labelsize(11); bg->align(FL_ALIGN_TOP_LEFT);

    /* left column: global caps + per-speed overrides */
    C.e_go_maxdepth = mk_int(g, x0 + 10, y + 16, 60, 20, "max depth", 0);
    C.e_go_maxmt    = mk_int(g, x0 + 90, y + 16, 90, 20, "max move time ms", 0);
    C.e_go_minmt    = mk_int(g, x0 + 200, y + 16, 90, 20, "min move time ms", 0);
    {
        Fl_Box *h = new Fl_Box(FL_NO_BOX, x0 + 10, y + 58, 440, 26,
            "caps every search; 0 = off. The budget stays clock-aware,\n"
            "so the bot can never flag itself.");
        h->labelsize(10);
        h->align(FL_ALIGN_LEFT | FL_ALIGN_WRAP | FL_ALIGN_INSIDE | FL_ALIGN_TOP);
    }
    {
        Fl_Box *h = new Fl_Box(FL_NO_BOX, x0 + 10, y + 88, 440, 14,
                               "per game speed (0 = inherit the global caps)");
        h->labelsize(10);
        h->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
        Fl_Box *ch = new Fl_Box(FL_NO_BOX, x0 + 100, y + 102, 240, 14,
                                "depth      movetime ms");
        ch->labelfont(MONO); ch->labelsize(10);
        ch->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
    }
    for (int i = 0; i < GO_SPEED_N; i++) {
        int ry = y + 116 + i * 26;
        Fl_Box *l = new Fl_Box(FL_NO_BOX, x0 + 10, ry, 84, 20, "");
        l->copy_label(go_speed_names[i]);
        l->labelsize(10);
        l->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
        C.e_go_sp_depth[i] = new Fl_Int_Input(x0 + 100, ry, 56, 20);
        C.e_go_sp_depth[i]->textfont(MONO); C.e_go_sp_depth[i]->textsize(10);
        C.e_go_sp_depth[i]->value("0");
        g->add(C.e_go_sp_depth[i]);
        C.e_go_sp_mt[i] = new Fl_Int_Input(x0 + 170, ry, 80, 20);
        C.e_go_sp_mt[i]->textfont(MONO); C.e_go_sp_mt[i]->textsize(10);
        C.e_go_sp_mt[i]->value("0");
        g->add(C.e_go_sp_mt[i]);
    }

    /* right column: time-control rules (first match wins) */
    {
        Fl_Box *h = new Fl_Box(FL_NO_BOX, x0 + 470, y + 18, 390, 14,
                               "time-control rules (first match wins)");
        h->labelsize(10);
        h->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
        Fl_Box *ch = new Fl_Box(FL_NO_BOX, x0 + 470, y + 32, 390, 14,
                                "base>=s  inc>=s  depth  move ms");
        ch->labelfont(MONO); ch->labelsize(10);
        ch->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
    }
    for (int i = 0; i < GO_TC_RULES; i++) {
        int ry = y + 46 + i * 26;
        Fl_Int_Input *in[4];
        in[0] = new Fl_Int_Input(x0 + 470, ry, 60, 20);
        in[1] = new Fl_Int_Input(x0 + 540, ry, 60, 20);
        in[2] = new Fl_Int_Input(x0 + 610, ry, 56, 20);
        in[3] = new Fl_Int_Input(x0 + 676, ry, 82, 20);
        C.e_go_tc_base[i]  = in[0];
        C.e_go_tc_inc[i]   = in[1];
        C.e_go_tc_depth[i] = in[2];
        C.e_go_tc_mt[i]    = in[3];
        for (int k = 0; k < 4; k++) {
            in[k]->textfont(MONO); in[k]->textsize(10);
            in[k]->value("0");
            g->add(in[k]);
        }
    }
    {
        Fl_Box *h = new Fl_Box(FL_NO_BOX, x0 + 470, y + 202, 390, 48,
            "matched against the game's initial clock;\n"
            "0 base/inc = matches anything, 0 caps = inherit.\n"
            "(ultraBullet rides the bullet slot; the most\n"
            "specific setting wins per field)");
        h->labelsize(10);
        h->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE | FL_ALIGN_TOP);
    }

    /* ── polyglot ── */
    y += 264;
    Fl_Box *b1 = new Fl_Box(FL_ENGRAVED_BOX, x0, y, 460, 212,
                            "polyglot opening book (.bin, one path per line)");
    b1->labelsize(11); b1->align(FL_ALIGN_TOP_LEFT);
    C.e_pg_on = mk_check(g, x0 + 470, y + 4, 90, "enabled", false);
    C.e_pg_books = new Fl_Multiline_Input(x0 + 10, y + 20, 320, 68);
    C.e_pg_books->textfont(MONO); C.e_pg_books->textsize(10);
    C.e_pg_sel = new Fl_Choice(x0 + 350, y + 40, 110, 20, "selection");
    C.e_pg_sel->add("weighted_random|uniform_random|best_move");
    C.e_pg_sel->textsize(10); C.e_pg_sel->labelsize(10);
    C.e_pg_sel->align(FL_ALIGN_TOP);
    C.e_pg_minw = mk_int(g, x0 + 350, y + 60, 110, 20, "min weight", 1);
    C.e_pg_norm = new Fl_Choice(x0 + 350, y + 120, 110, 20, "normalization");
    C.e_pg_norm->add("none|sum|max");
    C.e_pg_norm->textsize(10); C.e_pg_norm->labelsize(10);
    C.e_pg_norm->align(FL_ALIGN_TOP);
    C.e_pg_depth = mk_int(g, x0 + 350, y + 160, 110, 20, "max depth", 20);

    /* ── online books ───────────────────────────────────────────── */
    y += 220;
    Fl_Box *b2 = new Fl_Box(FL_ENGRAVED_BOX, x0, y, 460, 200,
                            "online books & tablebases");
    b2->labelsize(11); b2->align(FL_ALIGN_TOP_LEFT);
    C.e_chessdb_on = mk_check(g, x0 + 10, y + 18, 130, "chessdb.cn book", false);
    C.e_egtb_on = mk_check(g, x0 + 240, y + 18, 150, "online endgame TB", false);
    C.e_cloud_on = mk_check(g, x0 + 10, y + 58, 150, "lichess cloud (depr.)", false);
    C.e_exp_on = mk_check(g, x0 + 240, y + 58, 160, "opening explorer", false);
    C.e_chessdb_q = mk_input(g, x0 + 10, y + 96, 60, 18, "quality", "good");
    C.e_chessdb_min = mk_int(g, x0 + 90, y + 96, 56, 18, "min time s", 20);
    C.e_chessdb_depth = mk_int(g, x0 + 170, y + 96, 56, 18, "min depth", 20);
    C.e_egtb_pieces = mk_int(g, x0 + 240, y + 96, 56, 18, "max pieces", 8);
    C.e_egtb_q = mk_input(g, x0 + 320, y + 96, 60, 18, "quality", "best");
    C.e_egtb_src = mk_input(g, x0 + 240, y + 140, 124, 18, "source", "lichess");

    Fl_Box *b2b = new Fl_Box(FL_ENGRAVED_BOX, x0 + 470, y, 390, 200,
                             "book endpoints (mirrors welcome)");
    b2b->labelsize(11); b2b->align(FL_ALIGN_TOP_LEFT);
    C.e_chessdb_base = mk_input(g, x0 + 480, y + 20, 360, 18, "chessdb base",
                                g_cfg.salmon.chessdb_base);
    C.e_egtb_base = mk_input(g, x0 + 480, y + 66, 360, 18, "tablebase base",
                             g_cfg.salmon.tablebase_base);
    C.e_exp_base = mk_input(g, x0 + 480, y + 112, 360, 18, "explorer base",
                            g_cfg.salmon.explorer_base);
    C.e_cloud_base = mk_input(g, x0 + 480, y + 158, 360, 18, "cloud base",
                              g_cfg.salmon.cloud_base);

    /* ── draw/resign + coaching ─────────────────────────────────── */
    y += 208;
    Fl_Box *b3 = new Fl_Box(FL_ENGRAVED_BOX, x0, y, 460, 112,
                            "draw / resign policy");
    b3->labelsize(11); b3->align(FL_ALIGN_TOP_LEFT);
    C.e_resign_on = mk_check(g, x0 + 10, y + 16, 100, "resign", false);
    C.e_resign_score = mk_int(g, x0 + 130, y + 16, 80, 20, "score cp", -1000);
    C.e_resign_moves = mk_int(g, x0 + 240, y + 16, 90, 20, "bad moves", 3);
    C.e_draw_on = mk_check(g, x0 + 10, y + 62, 110, "offer draws", true);
    C.e_draw_score = mk_int(g, x0 + 130, y + 62, 80, 20, "score cp", 0);
    C.e_draw_moves = mk_int(g, x0 + 240, y + 62, 90, 20, "drawish moves", 10);
    C.e_draw_pieces = mk_int(g, x0 + 350, y + 62, 90, 20, "max pieces", 10);

    Fl_Box *b4 = new Fl_Box(FL_ENGRAVED_BOX, x0 + 470, y, 390, 112,
                            "coaching (!togglehelp) & chat");
    b4->labelsize(11); b4->align(FL_ALIGN_TOP_LEFT);
    C.c_chat = mk_check(g, x0 + 480, y + 16, 170, "chat commands", true);
    C.c_annot = mk_check(g, x0 + 480, y + 36, 170, "annotate by default", false);
    C.c_summary = mk_check(g, x0 + 480, y + 56, 170, "endgame summary", true);
    C.c_depth = mk_int(g, x0 + 480, y + 74, 60, 20, "depth", 12);
    C.c_movetime = mk_int(g, x0 + 560, y + 74, 70, 20, "ms", 1000);
    C.c_drawcp = mk_int(g, x0 + 650, y + 74, 80, 20, "draws at -cp", 600);

    g->end();
    sc->end();
    outer->end();

    /* bottom buttons live outside the scroll so they stay visible */
    outer->begin();
    int by = ty + H - 34;
    mk_btn(outer, tx + 10, by, 180, 28, "Apply to network", cb_engine_apply);
    mk_btn(outer, tx + 200, by, 180, 28, "Apply & Save", cb_engine_save);
    Fl_Box *hint = new Fl_Box(FL_NO_BOX, tx + 400, by, W - 410, 28,
        "Apply pushes the profile to every worker now (running games keep the "
        "old settings until they finish); Save also writes config.yml.");
    hint->labelsize(10);
    hint->align(FL_ALIGN_LEFT | FL_ALIGN_WRAP | FL_ALIGN_INSIDE);
    outer->end();
    return outer;
}

static Fl_Group *tab_lichess(Fl_Tabs *tabs, int tx, int ty, int W, int H) {
    Fl_Group *g = new Fl_Group(tx, ty, W, H, "Lichess");
    g->labelsize(11);
    int x0 = tx + 10;

    int y = ty + 16;
    Fl_Box *b1 = new Fl_Box(FL_ENGRAVED_BOX, x0, y, 460, 92, "account");
    b1->labelsize(11); b1->align(FL_ALIGN_TOP_LEFT);
    C.l_token = new Fl_Secret_Input(x0 + 10, y + 18, 430, 22);
    ((Fl_Input *)C.l_token)->label("API token (bot:play scope)");
    ((Fl_Input *)C.l_token)->labelsize(10);
    C.l_url = mk_input(g, x0 + 10, y + 54, 430, 20, "url", g_cfg.url);

    Fl_Box *b2 = new Fl_Box(FL_ENGRAVED_BOX, x0 + 470, y, 390, 92, "challenge filter");
    b2->labelsize(11); b2->align(FL_ALIGN_TOP_LEFT);
    C.l_conc = mk_int(g, x0 + 480, y + 16, 70, 20, "concurrency", 2);
    C.l_resv = mk_int(g, x0 + 570, y + 16, 90, 20, "reserved humans", 0);
    C.l_accept_bot = mk_check(g, x0 + 480, y + 58, 110, "accept bots", true);
    C.l_only_bot = mk_check(g, x0 + 600, y + 58, 110, "only bots", false);

    y += 104;
    Fl_Box *b3 = new Fl_Box(FL_ENGRAVED_BOX, x0, y, 460, 96, "time controls");
    b3->labelsize(11); b3->align(FL_ALIGN_TOP_LEFT);
    C.l_minbase = mk_int(g, x0 + 10, y + 18, 100, 20, "min base s", 0);
    C.l_maxbase = mk_int(g, x0 + 130, y + 18, 100, 20, "max base s", 1800);
    C.l_mindays = mk_int(g, x0 + 10, y + 58, 100, 20, "min days", 1);
    C.l_maxdays = mk_int(g, x0 + 130, y + 58, 100, 20, "max days", 14);
    C.l_mininc = mk_input(g, x0 + 260, y + 18, 90, 20, "min inc s", "0");
    C.l_maxinc = mk_input(g, x0 + 370, y + 18, 80, 20, "max inc s", "20");
    C.l_variants = mk_input(g, x0 + 260, y + 58, 190, 20, "variants", "standard");

    Fl_Box *b4 = new Fl_Box(FL_ENGRAVED_BOX, x0 + 470, y, 390, 96, "modes & speeds");
    b4->labelsize(11); b4->align(FL_ALIGN_TOP_LEFT);
    C.l_tcs = mk_input(g, x0 + 480, y + 18, 360, 20, "speeds (csv)",
                       "bullet,blitz,rapid,classical");
    C.l_modes = mk_input(g, x0 + 480, y + 58, 360, 20, "modes (csv)", "casual,rated");

    y += 108;
    Fl_Box *b5 = new Fl_Box(FL_ENGRAVED_BOX, x0, y, 460, 96, "matchmaking");
    b5->labelsize(11); b5->align(FL_ALIGN_TOP_LEFT);
    C.l_mm_on = mk_check(g, x0 + 10, y + 16, 180, "challenge bots when idle", false);
    C.l_mm_timeout = mk_input(g, x0 + 210, y + 16, 60, 20, "idle min", "30");
    C.l_mm_minr = mk_int(g, x0 + 10, y + 58, 80, 20, "min rating", 600);
    C.l_mm_maxr = mk_int(g, x0 + 110, y + 58, 80, 20, "max rating", 4000);
    C.l_mm_diff = mk_input(g, x0 + 210, y + 58, 60, 20, "max diff", "300");

    Fl_Box *b6 = new Fl_Box(FL_ENGRAVED_BOX, x0 + 470, y, 390, 96, "records");
    b6->labelsize(11); b6->align(FL_ALIGN_TOP_LEFT);
    C.l_pgn = mk_input(g, x0 + 480, y + 18, 360, 20, "pgn directory", "");
    Fl_Box *th = new Fl_Box(FL_NO_BOX, x0 + 480, y + 56, 360, 36,
        "finished games are exported\nthere as .pgn files");
    th->labelsize(10); th->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE | FL_ALIGN_TOP);

    int by = ty + H - 34;
    mk_btn(g, x0, by, 200, 28, "Save & activate", cb_lichess_save);
    Fl_Box *hint = new Fl_Box(FL_NO_BOX, x0 + 210, by, W - 220, 28,
        "Writes config.yml; the event stream applies the new token/url on "
        "its next reconnect.");
    hint->labelsize(10);
    hint->align(FL_ALIGN_LEFT | FL_ALIGN_WRAP | FL_ALIGN_INSIDE);

    g->end();
    return g;
}

static Fl_Group *tab_log(Fl_Tabs *tabs, int tx, int ty, int W, int H) {
    Fl_Group *g = new Fl_Group(tx, ty, W, H, "Log");
    g->labelsize(11);
    C.logbuf = new Fl_Text_Buffer();
    C.logstyle = new Fl_Text_Buffer();
    C.logdisp = new Fl_Text_Display(tx, ty, W, H);
    C.logdisp->buffer(C.logbuf);
    C.logdisp->highlight_data(C.logstyle, log_styles, 4, 'I', 0, 0);
    C.logdisp->textfont(MONO);
    C.logdisp->textsize(11);
    C.logdisp->wrap_mode(Fl_Text_Display::WRAP_AT_BOUNDS, 0);
    g->end();
    return g;
}

/* ── public entry points ───────────────────────────────────────── */

int gui_init_ok(void) {
    /* open+close a display to test X reachability */
    fl_open_display();
    return 1;
}

static Fl_Menu_Item menu_items[] = {
    { "&File", 0, 0, 0, FL_SUBMENU },
        { "Save &all settings",  0, cb_menu, (void *)3 },
        { "&Quit",                0, cb_menu, (void *)1, FL_MENU_DIVIDER },
        { 0 },
    { "&Network", 0, 0, 0, FL_SUBMENU },
        { "&Add worker...",       0, cb_menu, (void *)4 },
        { "&Save network settings", 0, cb_menu, (void *)3 },
        { 0 },
    { "&Engine", 0, 0, 0, FL_SUBMENU },
        { "&Apply profile to network", 0, cb_menu, (void *)5 },
        { 0 },
    { "&Help", 0, 0, 0, FL_SUBMENU },
        { "&About", 0, cb_menu, (void *)2 },
        { 0 },
    { 0 }
};

int gui_run(void) {
    const int W = 980, H = 640;

    C.win = new Fl_Window(W, H, "SalmonNet Console — SalmonBot master");
    C.win->begin();

    C.menu = new Fl_Menu_Bar(0, 0, W, 24);
    C.menu->menu(menu_items);
    C.menu->textsize(11);

    /* status strip */
    int sy = 26;
    Fl_Group *status = new Fl_Group(0, sy, W, 30);
    status->box(FL_THIN_UP_BOX);
    C.led_lichess = new Led(10, sy + 9);
    C.out_lichess = new Fl_Output(26, sy + 4, 180, 22);
    C.out_lichess->box(FL_FLAT_BOX); C.out_lichess->textsize(10);
    C.led_workers = new Led(216, sy + 9);
    C.out_workers = new Fl_Output(232, sy + 4, 120, 22);
    C.out_workers->box(FL_FLAT_BOX); C.out_workers->textsize(10);
    C.out_games = new Fl_Output(356, sy + 4, 90, 22);
    C.out_games->box(FL_FLAT_BOX); C.out_games->textsize(10);
    C.out_nps = new Fl_Output(450, sy + 4, 110, 22);
    C.out_nps->box(FL_FLAT_BOX); C.out_nps->textsize(10);
    C.out_node = new Fl_Output(564, sy + 4, 130, 22);
    C.out_node->box(FL_FLAT_BOX); C.out_node->textsize(10);
    /* matchmaking state: off / idle -> next challenge / -> Opponent */
    C.out_mm = new Fl_Output(698, sy + 4, 230, 22);
    C.out_mm->box(FL_FLAT_BOX); C.out_mm->textsize(10);
    C.out_mm->textcolor(fl_darker(FL_BLUE));
    Fl_Box *logo = new Fl_Box(FL_NO_BOX, W - 46, sy + 1, 44, 28, "");
    logo->image(&ico_salmon);
    status->end();

    /* tabs */
    Fl_Tabs *tabs = new Fl_Tabs(PAD, 60, W - 2 * PAD, H - 60 - PAD);
    /* tab groups sit 30px below the tabs' top (the strip) and must stay
     * inside the tabs widget — FLTK draws the strip on top only when the
     * children do not stick out at the bottom */
    int tw = tabs->w() - 2 * PAD;          /* tab content width  */
    int th = tabs->h() - 30 - PAD;         /* tab content height */
    Fl_Group *t_games   = tab_games(tabs,   PAD + PAD, 90, tw, th);
    Fl_Group *t_workers = tab_workers(tabs, PAD + PAD, 90, tw, th);
    Fl_Group *t_engine  = tab_engine(tabs,  PAD + PAD, 90, tw, th);
    Fl_Group *t_lichess = tab_lichess(tabs, PAD + PAD, 90, tw, th);
    Fl_Group *t_log     = tab_log(tabs,     PAD + PAD, 90, tw, th);
    (void)t_games; (void)t_workers; (void)t_engine; (void)t_lichess; (void)t_log;
    tabs->end();
    tabs->value(t_games);       /* open on the games view */
    /* dev hook: SALMONBOT_GUI_TAB=<0..4> opens a specific tab (screenshots) */
    if (const char *t = getenv("SALMONBOT_GUI_TAB")) {
        int idx = atoi(t);
        if (idx >= 0 && idx < tabs->children())
            tabs->value(tabs->child(idx));
    }

    C.win->end();
    C.win->resizable(tabs);
    C.win->show();

    /* fill the editable forms with the live config */
    engine_form_from_cfg();
    lichess_form_from_cfg();

    schedule_tick();
    return Fl::run();
}

#endif /* SALMONBOT_HAVE_GUI */
