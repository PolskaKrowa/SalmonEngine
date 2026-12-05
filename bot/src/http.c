/* http.c — HTTP(S) via the curl CLI as a subprocess.
 *
 * Rationale: the sandbox (and plenty of minimal servers) has libcurl's
 * runtime but not its dev headers.  Spawning curl per request keeps the
 * build dependency-free while remaining perfectly robust for the low
 * request rates of a chess bot (a handful of POSTs per game move).
 *
 * Streams (event stream / game streams) use one long-lived `curl -N`
 * child whose stdout we poll() alongside the engine pipe.
 */
#include "bot.h"

void url_encode(const char *src, char *dst, size_t cap) {
    size_t o = 0;
    for (const unsigned char *s = (const unsigned char *)src; *s; s++) {
        unsigned char c = *s;
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            if (o + 1 >= cap) break;
            dst[o++] = (char)c;
        } else {
            if (o + 3 >= cap) break;
            dst[o++] = '%';
            dst[o++] = "0123456789ABCDEF"[c >> 4];
            dst[o++] = "0123456789ABCDEF"[c & 15];
        }
    }
    dst[o] = '\0';
}

/* ── one-shot requests ───────────────────────────────────────────── */

/* curl user agent (stack buffer of caller must outlive fork/exec) */
static const char *user_agent(char *buf, size_t cap) {
    snprintf(buf, cap, "%s/%s user:%s", BOT_NAME, BOT_VERSION,
             (g_my_username[0] ? g_my_username : "unknown"));
    return buf;
}

/* A URL we are willing to hand to curl: needs an http(s) scheme and a
 * non-empty host.  Path-only URLs ("/cdb.php?...") make the curl CLI
 * print "curl: (3) URL rejected: No host part in the URL" straight to
 * the console — so refuse them before spawning a child. */
static bool url_wellformed(const char *url) {
    if (!url) return false;
    const char *h = NULL;
    if (!strncasecmp(url, "http://", 7))       h = url + 7;
    else if (!strncasecmp(url, "https://", 8)) h = url + 8;
    else return false;
    return h[0] && h[0] != '/' && h[0] != '?';
}

int http_request(const char *method, const char *url, const char *token,
                 char *const *form_fields, char *resp_body, size_t resp_cap,
                 int total_timeout_ms) {
    if (!url_wellformed(url)) return -1;      /* caller logs the failure */

    /* argv: curl -s -X METHOD -H auth [--data-urlencode k=v]...
     *       -w '\n__HTTP__%{http_code}' --max-time T URL
     * (-s only, NOT -sS: with -S the curl CLI would write transport
     * errors to stderr, which leaks onto our console; the HTTP code
     * plus the callers' WARN lines give us the same information) */
    int n = 4 + 1;   /* curl -s -X method url */
    if (token && *token) n += 2;
    if (form_fields) {
        for (int i = 0; form_fields[i]; i++) n += 2;
    }
    n += 2 + 2 + 1;  /* -w fmt, --max-time, T, url */

    char tmo[16], urlbuf[1024], ua[96];
    snprintf(tmo, sizeof tmo, "%d", total_timeout_ms / 1000 + 1);
    user_agent(ua, sizeof ua);

    char *argv[64];
    int   ai = 0;
    argv[ai++] = (char *)"curl";
    argv[ai++] = (char *)"-s";
    argv[ai++] = (char *)"-A";
    argv[ai++] = ua;
    argv[ai++] = (char *)"-X";
    argv[ai++] = (char *)method;
    if (token && *token) {
        char authhdr[512];   /* stack: valid across fork() */
        snprintf(authhdr, sizeof authhdr, "Authorization: Bearer %s", token);
        argv[ai++] = "-H";
        argv[ai++] = authhdr;
    }
    if (form_fields) {
        for (int i = 0; form_fields[i]; i++) {
            if (ai >= 58) break;
            argv[ai++] = (char *)"--data-urlencode";
            argv[ai++] = form_fields[i];
        }
    }
    argv[ai++] = (char *)"-w";
    argv[ai++] = (char *)"\n__HTTP__%{http_code}";
    argv[ai++] = (char *)"--max-time";
    argv[ai++] = tmo;
    strncpy(urlbuf, url, sizeof urlbuf - 1);
    argv[ai++] = urlbuf;
    argv[ai] = NULL;
    (void)n;

    int fd;
    pid_t pid = spawn_capture(argv, &fd);
    if (pid < 0) return -1;

    /* Read all output (curl exit closes the pipe). */
    size_t got = 0;
    char   out[262144];
    for (;;) {
        struct pollfd pf = { .fd = fd, .events = POLLIN };
        int rc = poll(&pf, 1, total_timeout_ms + 2000);
        if (rc == 0) { kill(pid, SIGKILL); waitpid(pid, NULL, 0); close(fd); return -1; }
        ssize_t r = read(fd, out + got, sizeof out - got - 1);
        if (r > 0) {
            got += (size_t)r;
            if (got >= sizeof out - 1) break;
        } else if (r == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    close(fd);
    waitpid(pid, NULL, 0);
    out[got] = '\0';

    /* find trailing __HTTP__code line */
    char *mark = (got > 0) ? strrchr(out, '\n') : NULL;
    /* out ends with "\n__HTTP__200" (no trailing newline from -w? curl appends
     * exactly the -w string, so the last line is "__HTTP__200" possibly with
     * a preceding \n).  Locate the marker anywhere at the tail. */
    char *w = NULL;
    for (char *p = out + strlen(out); p > out; p--) {
        if (strncmp(p - 1, "__HTTP__", 8) == 0) { w = p - 1; break; }
    }
    if (!w) return -1;
    int code = atoi(w + 8);
    /* body = everything before the marker, minus its leading newline */
    if (w > out && w[-1] == '\n') w[-1] = '\0'; else w[0] = '\0';
    (void)mark;
    if (resp_body && resp_cap > 0) {
        snprintf(resp_body, resp_cap, "%s", out);
    }
    return code;
}

/* ── long-lived streams ──────────────────────────────────────────── */

HttpStream *http_stream_open(const char *url, const char *token) {
    if (!url_wellformed(url)) {
        LOGW("http: refusing to stream malformed URL '%.80s' (no scheme/host)", url);
        return NULL;
    }
    char authhdr[512], ua[96];   /* stack: valid across fork() */
    snprintf(authhdr, sizeof authhdr, "Authorization: Bearer %s", token ? token : "");
    user_agent(ua, sizeof ua);

    char urlbuf[1024];
    strncpy(urlbuf, url, sizeof urlbuf - 1);
    urlbuf[sizeof urlbuf - 1] = '\0';

    char *argv[16];
    int   ai = 0;
    argv[ai++] = (char *)"curl";
    argv[ai++] = (char *)"-s";
    argv[ai++] = (char *)"-N";               /* no buffering */
    argv[ai++] = (char *)"-A";
    argv[ai++] = ua;
    argv[ai++] = (char *)"--connect-timeout";
    argv[ai++] = (char *)"15";
    argv[ai++] = (char *)"-H";
    argv[ai++] = authhdr;
    /* after the body ends, curl appends "\n<http_code>" as the final line;
     * http_stream_getline() captures it into s->http_status for diagnostics */
    argv[ai++] = (char *)"-w";
    argv[ai++] = (char *)"\n%{http_code}";
    argv[ai++] = urlbuf;
    argv[ai] = NULL;

    HttpStream *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->pid = spawn_capture(argv, &s->fd);
    if (s->pid < 0) { free(s); return NULL; }
    return s;
}

int http_stream_last_status(const HttpStream *s) {
    return s ? s->http_status : 0;
}

int http_stream_getline(HttpStream *s, char *buf, int cap, int timeout_ms) {
    for (;;) {
        if (!s || s->fd < 0) return -1;
        int n = fd_readline(s->fd, buf, cap, timeout_ms,
                            s->carry, &s->carry_len, (int)sizeof s->carry);
        if (n > 0 && n == 3 && buf[0] >= '0' && buf[0] <= '9' &&
                buf[1] >= '0' && buf[1] <= '9' && buf[2] >= '0' && buf[2] <= '9') {
            s->http_status = atoi(buf);   /* curl -w write-out at transfer end */
            continue;
        }
        if (n < 0 && s->carry_len > 0) {
            /* EOF: leftover unterminated bytes = curl's -w write-out
             * ("\n%{http_code}" has no trailing newline). NDJSON bodies
             * always end with \n, so this tail can only be the status. */
            if (s->carry_len == 3 && s->carry[0] >= '0' && s->carry[0] <= '9' &&
                    s->carry[1] >= '0' && s->carry[1] <= '9' &&
                    s->carry[2] >= '0' && s->carry[2] <= '9')
                s->http_status = atoi(s->carry);
            s->carry_len = 0;
        }
        return n;
    }
}

void http_stream_close(HttpStream *s) {
    if (!s) return;
    if (s->pid > 0) {
        kill(s->pid, SIGTERM);
        msleep(20);
        waitpid(s->pid, NULL, 0);
    }
    if (s->fd >= 0) close(s->fd);
    free(s);
}

/* ── lichess conveniences ───────────────────────────────────────── */

static void full_url(const char *path, char *url, size_t cap) {
    /* g_cfg.url has no trailing slash */
    snprintf(url, cap, "%s%s", g_cfg.url, path);
}

int lichess_post(const char *path, char *const *form_fields) {
    char url[1024];
    full_url(path, url, sizeof url);
    int code = http_request("POST", url, g_cfg.token, form_fields, NULL, 0, 30000);
    if (code >= 500 || code == 429) {           /* transient: one retry */
        msleep(1500);
        code = http_request("POST", url, g_cfg.token, form_fields, NULL, 0, 30000);
    }
    return code;
}

int lichess_post_body(const char *path, char *const *form_fields, char *body, size_t cap) {
    char url[1024];
    full_url(path, url, sizeof url);
    int code = http_request("POST", url, g_cfg.token, form_fields, body, cap, 30000);
    if (code >= 500 || code == 429) {
        msleep(1500);
        code = http_request("POST", url, g_cfg.token, form_fields, body, cap, 30000);
    }
    return code;
}

int lichess_get(const char *path, char *body, size_t cap) {
    char url[1024];
    full_url(path, url, sizeof url);
    return http_request("GET", url, g_cfg.token, NULL, body, cap, 30000);
}

/* GET an arbitrary URL (online books / tablebases), optional bearer token. */
int http_get_url(const char *url, const char *token, char *body, size_t cap,
                 int timeout_ms) {
    return http_request("GET", url, token, NULL, body, cap, timeout_ms);
}

/* append "?k=v&..." with values url-encoded */
void url_add_params(char *dst, size_t cap, const char *const *pairs) {
    size_t base = strlen(dst);
    bool first = true;
    for (int i = 0; pairs[i] && pairs[i + 1]; i += 2) {
        char enc[256];
        url_encode(pairs[i + 1], enc, sizeof enc);
        int n = snprintf(dst + base, cap - base, "%s%s=%s",
                         first ? "?" : "&", pairs[i], enc);
        if (n < 0 || (size_t)n >= cap - base) return;
        base += (size_t)n;
        first = false;
    }
}

HttpStream *lichess_stream_open(const char *path) {
    char url[1024];
    full_url(path, url, sizeof url);
    return http_stream_open(url, g_cfg.token);
}
