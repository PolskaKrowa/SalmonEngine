/* uci.c — SalmonEngine subprocess management over pipes.
 *
 * One Engine per game.  All searches are blocking-with-poll (engine_go),
 * and engine_readline() can be used to drain async output (e.g. when
 * stopping a background pre-analysis).
 */
#include "bot.h"

static bool engine_is_alive(Engine *e) {
    if (e->pid <= 0) return false;
    return kill(e->pid, 0) == 0 || errno != ESRCH;
}

/* send all configured uci_options as setoption lines; OwnBook defaults to
 * false for bot play (online/polyglot books are handled by SalmonBot) */
static void engine_apply_options(Engine *e) {
    const EngineCfg *ec = &g_cfg.engine;
    bool ownbook_seen = false;
    for (int i = 0; i < ec->n_uci; i++) {
        if (!ec->uci_key[i][0] || !ec->uci_val[i][0]) continue;
        engine_send(e, "setoption name %s value %s\n",
                    ec->uci_key[i], ec->uci_val[i]);
        if (!strcasecmp(ec->uci_key[i], "OwnBook")) ownbook_seen = true;
    }
    if (!ownbook_seen)
        engine_send(e, "setoption name OwnBook value false\n");
}

Engine *engine_spawn(void) {
    Engine *e = calloc(1, sizeof *e);
    if (!e) return NULL;

    int outfd[2], infd[2];
    if (pipe(outfd) != 0 || pipe(infd) != 0) {
        free(e);
        return NULL;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(outfd[0]); close(outfd[1]);
        close(infd[0]);  close(infd[1]);
        free(e);
        return NULL;
    }
    if (pid == 0) {
        dup2(infd[0], 0);       /* engine stdin = our write pipe */
        dup2(outfd[1], 1);      /* engine stdout = our read pipe */
        close(infd[0]); close(infd[1]);
        close(outfd[0]); close(outfd[1]);
        signal(SIGPIPE, SIG_DFL);
        if (g_cfg.engine.working_dir[0] && chdir(g_cfg.engine.working_dir) != 0)
            LOGW("engine working_dir '%s' unusable", g_cfg.engine.working_dir);
        execl(cfg_engine_path(), "salmonengine", (char *)NULL);
        _exit(127);
    }
    close(infd[0]);
    close(outfd[1]);
    fcntl(infd[1], F_SETFD, FD_CLOEXEC);
    fcntl(outfd[0], F_SETFD, FD_CLOEXEC);
    e->pid  = pid;
    e->wfd  = infd[1];
    e->rfd  = outfd[0];
    e->carry_len = 0;

    if (!engine_uciok(e)) {
        LOGE("engine handshake failed (%s)", cfg_engine_path());
        engine_destroy(e);
        return NULL;
    }
    return e;
}

bool engine_uciok(Engine *e) {
    engine_send(e, "uci\n");
    char line[512];
    bool ok = false;
    for (long t0 = now_ms(); now_ms() - t0 < 10000;) {
        int n = engine_readline(e, line, sizeof line, 100);
        if (n < 0) return false;
        if (n > 0) {
            if (strncmp(line, "uciok", 5) == 0) { ok = true; break; }
            if (strncmp(line, "id name ", 8) == 0)
                LOGI("engine: %s", line + 8);
        }
    }
    if (!ok) return false;

    engine_apply_options(e);
    engine_send(e, "isready\n");
    for (long t0 = now_ms(); now_ms() - t0 < 10000;) {
        int n = engine_readline(e, line, sizeof line, 100);
        if (n < 0) return false;
        if (n > 0 && strncmp(line, "readyok", 7) == 0) return true;
    }
    return false;
}

bool engine_restart(Engine *e) {
    if (e->pid > 0) {
        kill(e->pid, SIGTERM);
        msleep(30);
        waitpid(e->pid, NULL, 0);
    }
    if (e->wfd >= 0) close(e->wfd);
    if (e->rfd >= 0) close(e->rfd);
    e->wfd = e->rfd = -1;
    e->carry_len = 0;

    Engine *fresh = engine_spawn();
    if (!fresh) return false;
    e->pid = fresh->pid;
    e->wfd = fresh->wfd;
    e->rfd = fresh->rfd;
    e->carry_len = 0;
    memcpy(e->carry, fresh->carry, sizeof e->carry);
    free(fresh);
    return true;
}

void engine_destroy(Engine *e) {
    if (!e) return;
    if (e->pid > 0) {
        engine_send(e, "quit\n");
        msleep(30);
        kill(e->pid, SIGKILL);
        waitpid(e->pid, NULL, 0);
    }
    if (e->wfd >= 0) close(e->wfd);
    if (e->rfd >= 0) close(e->rfd);
    free(e);
}

bool engine_alive(Engine *e) { return e && engine_is_alive(e); }

void engine_send(Engine *e, const char *fmt, ...) {
    if (!e || e->wfd < 0) return;
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    size_t off = 0;
    while (off < (size_t)n) {
        ssize_t w = write(e->wfd, buf + off, (size_t)n - off);
        if (w > 0) off += (size_t)w;
        else if (w < 0 && (errno == EINTR)) continue;
        else break;
    }
}

int engine_readline(Engine *e, char *buf, int cap, int timeout_ms) {
    if (!e || e->rfd < 0) return -1;
    return fd_readline(e->rfd, buf, cap, timeout_ms,
                       e->carry, &e->carry_len, (int)sizeof e->carry);
}

void engine_stop(Engine *e) { engine_send(e, "stop\n"); }

/* Parse an "info ..." UCI line into r.  Exported for game.c's
 * async pre-analysis drain. */
void parse_info_static(const char *line, SearchResult *r) {
    /* tokens: info depth D seldepth X score cp N | score mate N nodes N
     *         nps N time T pv ... */
    const char *p = line;
    while (*p) {
        if (strncmp(p, "score ", 6) == 0) {
            p += 6;
            if (strncmp(p, "cp ", 3) == 0) {
                r->mate = false;
                r->score = atoi(p + 3);
            } else if (strncmp(p, "mate ", 5) == 0) {
                r->mate = true;
                r->mate_in = atoi(p + 5);
            }
        } else if (strncmp(p, "depth ", 6) == 0) {
            r->depth = atoi(p + 6);
        } else if (strncmp(p, "nodes ", 6) == 0) {
            r->nodes = atol(p + 6);
        } else if (strncmp(p, "nps ", 4) == 0) {
            r->nps = atol(p + 4);
        } else if (strncmp(p, "time ", 5) == 0) {
            r->time_ms = atol(p + 5);
        }
        /* skip to next token */
        while (*p && !isspace((unsigned char)*p)) p++;
        while (*p && isspace((unsigned char)*p)) p++;
    }
}

bool engine_go(Engine *e, const char *go_params, SearchResult *r,
               int hard_timeout_ms) {
    memset(r, 0, sizeof *r);
    if (!engine_alive(e)) {
        if (!engine_restart(e))
            return false;
    }

    engine_send(e, "go %s\n", go_params);

    char line[2048];
    long t0 = now_ms();
    long waited = 0;
    bool stopped = false;

    for (;;) {
        if (g_stop) { engine_stop(e); return false; }
        int n = engine_readline(e, line, sizeof line, 100);
        if (n == 0) {
            waited += 100;
            if (waited > hard_timeout_ms && !stopped) {
                /* hard timeout: force a bestmove out */
                engine_stop(e);
                stopped = true;
                waited = 0;              /* grace for the bestmove line */
            } else if (stopped && waited > 8000) {
                return false;             /* engine unresponsive */
            }
            continue;
        }
        if (n < 0) {
            /* engine died mid-search */
            if (engine_restart(e)) {
                engine_send(e, "go %s\n", go_params);
                t0 = now_ms(); waited = 0; stopped = false;
                continue;
            }
            return false;
        }
        if (n > 0) {
            if (strncmp(line, "info ", 5) == 0) {
                parse_info_static(line + 5, r);
            } else if (strncmp(line, "bestmove ", 9) == 0) {
                char bm[16] = {0};
                sscanf(line + 9, "%15s", bm);
                snprintf(r->bestmove, sizeof r->bestmove, "%s", bm);
                r->ok = (bm[0] != '\0') && (strcmp(bm, "(none)") != 0);
                return r->ok;
            }
        }
        if (now_ms() - t0 > hard_timeout_ms && !stopped) {
            engine_stop(e);
            stopped = true;
        }
    }
}
