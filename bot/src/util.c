/* util.c — logging, time, spawn/read helpers. */
#include "bot.h"

volatile sig_atomic_t g_stop = 0;
atomic_int g_games_active = 0;

long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}

double now_monotonic(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

void msleep(int ms) {
    struct timespec ts = { .tv_sec = ms / 1000, .tv_nsec = (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}

static pthread_mutex_t g_log_mtx = PTHREAD_MUTEX_INITIALIZER;

/* ring of recent log lines, drained by the master GUI's Log tab */
LogRing g_logring = {
    .mtx = PTHREAD_MUTEX_INITIALIZER,
};

void log_line(const char *lvl, const char *fmt, ...) {
    char msg[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);

    time_t now = time(NULL);
    struct tm tmv;
    localtime_r(&now, &tmv);
    char stamp[32];
    strftime(stamp, sizeof stamp, "%H:%M:%S", &tmv);

    char line[LOG_RING_COLS];
    snprintf(line, sizeof line, "%.8s %.5s %.180s", stamp, lvl, msg);

    pthread_mutex_lock(&g_log_mtx);
    fprintf(stdout, "%s %s[%s] %s\n", stamp, lvl, g_cfg.salmon.node_id, msg);
    fflush(stdout);
    if (g_cfg.salmon.log_file[0]) {
        FILE *f = fopen(g_cfg.salmon.log_file, "a");
        if (f) {
            fprintf(f, "%s %s[%s] %s\n", stamp, lvl, g_cfg.salmon.node_id, msg);
            fclose(f);
        }
    }
    pthread_mutex_unlock(&g_log_mtx);

    /* ring copy (separate mutex: GUI drains while the bot logs).
     * count is the total lines ever written; slot(L) = L mod LOG_RING_LINES */
    pthread_mutex_lock(&g_logring.mtx);
    snprintf(g_logring.lines[g_logring.head], LOG_RING_COLS, "%s", line);
    g_logring.head = (g_logring.head + 1) % LOG_RING_LINES;
    g_logring.count++;
    pthread_mutex_unlock(&g_logring.mtx);
}

long log_ring_drain(long cursor, char out[][LOG_RING_COLS], int max) {
    pthread_mutex_lock(&g_logring.mtx);
    long total = g_logring.count;
    if (cursor < 0) cursor = 0;
    /* consumer fell more than a ring behind: skip what was overwritten */
    if (cursor < total - LOG_RING_LINES) cursor = total - LOG_RING_LINES;
    long avail = total - cursor;
    if (avail > max) avail = max;
    for (long i = 0; i < avail; i++) {
        long idx = (cursor + i) % LOG_RING_LINES;
        snprintf(out[i], LOG_RING_COLS, "%s", g_logring.lines[idx]);
    }
    pthread_mutex_unlock(&g_logring.mtx);
    return cursor + avail;
}

char *read_file_all(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || sz > 1024 * 1024) { fclose(f); return NULL; }
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';
    return buf;
}

char *str_trim(char *s) {
    if (!s) return s;
    char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;
    char *end = p + strlen(p);
    while (end > p && isspace((unsigned char)end[-1])) end--;
    *end = '\0';
    memmove(s, p, end - p + 1);
    return s;
}

/* fork/exec with stdout piped to us; stdin from /dev/null. */
pid_t spawn_capture(char *const argv[], int *out_fd) {
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]); close(pfd[1]);
        return -1;
    }
    if (pid == 0) {
        /* child */
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) { dup2(devnull, 0); close(devnull); }
        dup2(pfd[1], 1);
        close(pfd[1]);
        close(pfd[0]);
        signal(SIGPIPE, SIG_DFL);
        execvp(argv[0], (char *const *)argv);
        _exit(127);
    }
    /* parent */
    close(pfd[1]);
    fcntl(pfd[0], F_SETFD, FD_CLOEXEC);
    *out_fd = pfd[0];
    return pid;
}

int fd_readline(int fd, char *buf, int cap, int timeout_ms,
                char *carry, int *carry_len, int carry_cap) {
    /* First drain the carry buffer. */
    for (;;) {
        for (int i = 0; i < *carry_len; i++) {
            if (carry[i] == '\n') {
                int len = i;
                if (len > 0 && carry[len - 1] == '\r') len--;
                if (len >= cap) len = cap - 1;
                memcpy(buf, carry, (size_t)len);
                buf[len] = '\0';
                memmove(carry, carry + i + 1, (size_t)(*carry_len - i - 1));
                *carry_len -= i + 1;
                return len;
            }
        }
        if (*carry_len >= carry_cap - 1)
            return -2; /* line too long: treat as fatal */

        struct pollfd pf = { .fd = fd, .events = POLLIN };
        int rc = poll(&pf, 1, timeout_ms);
        if (rc == 0) return 0;
        if (rc < 0) return -1;
        if (pf.revents & (POLLHUP | POLLERR)) {
            /* might still have data buffered; try reading once */
            ssize_t n = read(fd, carry + *carry_len,
                             (size_t)(carry_cap - *carry_len));
            if (n <= 0) return -1;
            *carry_len += (int)n;
            continue;
        }
        if (pf.revents & POLLIN) {
            ssize_t n = read(fd, carry + *carry_len,
                             (size_t)(carry_cap - *carry_len));
            if (n == 0) return -1;      /* EOF */
            if (n < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                return -1;
            }
            *carry_len += (int)n;
        }
    }
}

int atobool(const char *v) {
    if (!v) return 0;
    return (strcasecmp(v, "true") == 0 || strcasecmp(v, "yes") == 0 ||
            strcmp(v, "1") == 0) ? 1 : 0;
}

/* Upstream greeting substitution: {me} and {opponent} are replaced,
 * any other {word} is removed entirely (lichess-bot behaviour). */
void greet_substitute(const char *tmpl, const char *me, const char *opponent,
                       char *out, size_t cap) {
    size_t o = 0;
    for (const char *p = tmpl ? tmpl : ""; *p && o + 1 < cap; ) {
        if (*p == '{') {
            const char *e = strchr(p, '}');
            if (e) {
                size_t len = (size_t)(e - p - 1);
                char word[32] = {0};
                if (len < sizeof word) memcpy(word, p + 1, len);
                const char *rep = NULL;
                if (!strcmp(word, "me")) rep = me;
                else if (!strcmp(word, "opponent")) rep = opponent;
                if (rep) {
                    while (*rep && o + 1 < cap) out[o++] = *rep++;
                }
                p = e + 1;
                continue;
            }
        }
        out[o++] = *p++;
    }
    out[o] = '\0';
}
