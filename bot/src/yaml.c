#define _POSIX_C_SOURCE 200809L
/* yaml.c — a YAML-subset parser sufficient for lichess-bot-style config.yml.
 *
 * Supports: nested block maps, block sequences of scalars or of maps
 * ("- name: X" + continuation lines), flow sequences [a, b, c],
 * quoted/unquoted scalars, comments, blank lines, and ".inf" values.
 * NOT supported (intentionally): anchors, multi-line scalars, flow maps.
 */
#include "bot.h"

typedef struct {
    char *text;      /* line content (trimmed) */
    int   indent;
} YLine;

/* ── tiny node tree ──────────────────────────────────────────────── */

void yaml_free(YNode *n) {
    while (n) {
        YNode *nx = n->next;
        yaml_free(n->child);
        free(n->key);
        free(n->str);
        free(n);
        n = nx;
    }
}

static YNode *y_new(YType t) {
    YNode *n = calloc(1, sizeof *n);
    if (n) n->t = t;
    return n;
}

YNode *y_get(const YNode *map, const char *key) {
    if (!map || map->t != Y_MAP) return NULL;
    for (YNode *c = map->child; c; c = c->next)
        if (c->key && strcmp(c->key, key) == 0) return c;
    return NULL;
}

const char *y_gets(const YNode *map, const char *key) {
    const YNode *c = y_get(map, key);
    return (c && c->t == Y_SCALAR) ? c->str : NULL;
}

double y_getn(const YNode *map, const char *key, double dflt) {
    const char *s = y_gets(map, key);
    if (!s) return dflt;
    if (!strcmp(s, ".inf") || !strcmp(s, "inf") || !strcmp(s, ".Inf")) return INFINITY;
    if (!strcmp(s, "-.inf") || !strcmp(s, "-inf")) return -INFINITY;
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s) return dflt;
    return v;
}

bool y_getb(const YNode *map, const char *key, bool dflt) {
    const char *s = y_gets(map, key);
    if (!s) return dflt;
    if (!strcasecmp(s, "true") || !strcmp(s, "1") || !strcasecmp(s, "yes")) return true;
    if (!strcasecmp(s, "false") || !strcmp(s, "0") || !strcasecmp(s, "no")) return false;
    return dflt;
}

/* numeric value of a scalar node (0 if not numeric) */
double y_node_num(const YNode *n) {
    if (!n || n->t != Y_SCALAR || !n->str) return 0;
    if (!strcmp(n->str, ".inf") || !strcmp(n->str, "inf")) return INFINITY;
    if (!strcmp(n->str, "-.inf") || !strcmp(n->str, "-inf")) return -INFINITY;
    return strtod(n->str, NULL);
}

int y_len(const YNode *n) {
    if (!n || n->t != Y_SEQ) return 0;
    int c = 0;
    for (YNode *k = n->child; k; k = k->next) c++;
    return c;
}

/* ── lexer helpers ───────────────────────────────────────────────── */

static void str_trim_r(char *s) {
    size_t n = strlen(s);
    while (n && (s[n-1] == '\r' || s[n-1] == '\n' || s[n-1] == ' ')) s[--n] = '\0';
}

static void strip_comment(char *s) {
    bool in_sq = false, in_dq = false;
    for (char *p = s; *p; p++) {
        if (*p == '\'' && !in_dq) in_sq = !in_sq;
        else if (*p == '"' && !in_sq) in_dq = !in_dq;
        else if (*p == '#' && !in_sq && !in_dq &&
                 (p == s || isspace((unsigned char)p[-1]))) {
            *p = '\0';
            return;
        }
    }
}

/* strip a matching pair of surrounding quotes */
static void unquote(char *s) {
    size_t n = strlen(s);
    if (n >= 2 && ((s[0] == '"' && s[n-1] == '"') || (s[0] == '\'' && s[n-1] == '\''))) {
        s[n-1] = '\0';
        memmove(s, s + 1, n - 1);
    }
}

/* split "key: value" → key, value; NULL if not a mapping line */
static bool split_map_line(char *line, char **key, char **val) {
    bool in_sq = false, in_dq = false;
    for (char *p = line; *p; p++) {
        if (*p == '\'' && !in_dq) in_sq = !in_sq;
        else if (*p == '"' && !in_sq) in_dq = !in_dq;
        else if (*p == ':' && !in_sq && !in_dq &&
                 (p[1] == '\0' || isspace((unsigned char)p[1]))) {
            *p = '\0';
            *key = line;
            *val = p + 1;
            while (isspace((unsigned char)**val)) (*val)++;
            str_trim(*key);
            str_trim(*val);
            return **key != '\0';
        }
    }
    return false;
}

/* ── parser (recursive over pre-split lines) ─────────────────────── */

typedef struct {
    YLine *lines;
    int    n, i;
} YP;

static YNode *yp_parse_flow_seq(const char *text) {
    /* text like "[a, b, c]" or "[]" */
    YNode *seq = y_new(Y_SEQ);
    if (!seq) return NULL;
    const char *p = strchr(text, '[');
    p = p ? p + 1 : text;
    char buf[512];
    YNode *last = NULL;
    while (*p && *p != ']') {
        const char *e = strchr(p, ',');
        if (!e) e = strchr(p, ']');
        if (!e) e = p + strlen(p);
        size_t n = (size_t)(e - p);
        if (n >= sizeof buf) n = sizeof buf - 1;
        memcpy(buf, p, n);
        buf[n] = '\0';
        str_trim(buf);
        unquote(buf);
        if (buf[0]) {
            YNode *item = y_new(Y_SCALAR);
            if (item) {
                item->str = strdup(buf);
                if (last) last->next = item; else seq->child = item;
                last = item;
            }
        }
        p = (*e == ',') ? e + 1 : e;
        while (*p == ' ') p++;
    }
    return seq;
}

static YNode *yp_parse_node(YP *yp, int min_indent);

static YNode *yp_parse_map(YP *yp, int indent) {
    YNode *map = y_new(Y_MAP);
    YNode *last = NULL;
    while (yp->i < yp->n) {
        YLine *L = &yp->lines[yp->i];
        if (L->indent < indent) break;
        if (L->indent > indent) break;      /* stray deeper line: bail */
        if (L->text[0] == '-') break;      /* not a map line here */

        char *key, *val;
        if (!split_map_line(L->text, &key, &val)) {
            yp->i++;                        /* skip junk line */
            continue;
        }
        yp->i++;
        YNode *node = y_new(Y_SCALAR);
        if (!node) return map;
        node->key = strdup(key);
        if (val[0] == '[') {
            YNode *seq = yp_parse_flow_seq(val);
            if (seq) { free(node); node = seq; node->key = strdup(key); }
        } else if (val[0] == '\0') {
            /* block child: any deeper-indented block */
            if (yp->i < yp->n && yp->lines[yp->i].indent > indent) {
                YNode *child = yp_parse_node(yp, yp->lines[yp->i].indent);
                if (child) { free(node); node = child; node->key = strdup(key); }
            }
            /* else: empty value stays empty scalar */
        } else {
            unquote(val);
            node->str = strdup(val);
        }
        if (last) last->next = node; else map->child = node;
        last = node;
    }
    return map;
}

static YNode *yp_parse_seq(YP *yp, int indent) {
    YNode *seq = y_new(Y_SEQ);
    YNode *last = NULL;
    while (yp->i < yp->n) {
        YLine *L = &yp->lines[yp->i];
        if (L->indent != indent) break;
        if (strncmp(L->text, "- ", 2) != 0 && strcmp(L->text, "-") != 0) break;
        yp->i++;
        const char *payload = L->text + 1;
        while (isspace((unsigned char)*payload)) payload++;

        YNode *item = NULL;
        if (!*payload) {
            if (yp->i < yp->n && yp->lines[yp->i].indent > indent)
                item = yp_parse_node(yp, yp->lines[yp->i].indent);
            if (!item) item = y_new(Y_SCALAR);      /* "-" alone */
        } else {
            /* does the payload look like "key: ..." (map item start)? */
            char tmp[512];
            snprintf(tmp, sizeof tmp, "%s", payload);
            char *k, *v;
            if (split_map_line(tmp, &k, &v)) {
                /* map item whose remaining pairs are on continuation
                 * lines indented deeper than the dash */
                YNode *m = y_new(Y_MAP);
                YNode *mlast = NULL;
                YNode *first = y_new(Y_SCALAR);
                first->key = strdup(k);
                if (v[0] == '[') {
                    YNode *fs = yp_parse_flow_seq(v);
                    if (fs) { free(first); first = fs; first->key = strdup(k); }
                } else if (v[0] == '\0' && yp->i < yp->n &&
                           yp->lines[yp->i].indent > indent) {
                    /* deeper child block belongs to this key */
                    YNode *child = yp_parse_node(yp, yp->lines[yp->i].indent);
                    if (child) { free(first); first = child; first->key = strdup(k); }
                } else {
                    unquote(v);
                    first->str = strdup(v[0] ? v : "");
                }
                m->child = first;
                mlast = first;
                int cont_indent = -1;
                while (yp->i < yp->n) {
                    YLine *C = &yp->lines[yp->i];
                    if (C->indent <= indent) break;
                    if (cont_indent == -1) cont_indent = C->indent;
                    if (C->indent != cont_indent) break;
                    if (C->text[0] == '-') break;
                    char k2[512], *k2p, *v2p;
                    snprintf(k2, sizeof k2, "%s", C->text);
                    if (!split_map_line(k2, &k2p, &v2p)) break;
                    yp->i++;
                    YNode *pair = y_new(Y_SCALAR);
                    pair->key = strdup(k2p);
                    if (v2p[0] == '[') {
                        YNode *fs = yp_parse_flow_seq(v2p);
                        if (fs) { free(pair); pair = fs; pair->key = strdup(k2p); }
                    } else {
                        unquote(v2p);
                        pair->str = strdup(v2p);
                    }
                    if (mlast) mlast->next = pair; else m->child = pair;
                    mlast = pair;
                }
                item = m;
            } else {
                item = y_new(Y_SCALAR);
                if (item) {
                    unquote((char *)payload);
                    item->str = strdup(payload);
                }
            }
        }
        if (item) {
            if (last) last->next = item; else seq->child = item;
            last = item;
        }
    }
    return seq;
}

static YNode *yp_parse_node(YP *yp, int min_indent) {
    if (yp->i >= yp->n) return NULL;
    YLine *L = &yp->lines[yp->i];
    if (L->text[0] == '-')
        return yp_parse_seq(yp, L->indent);
    return yp_parse_map(yp, L->indent);
    (void)min_indent;
}

YNode *yaml_parse_text(const char *text) {
    /* split into lines, compute indents, strip comments */
    int cap = 1024, n = 0;
    YLine *lines = malloc(sizeof(YLine) * (size_t)cap);
    char *copy = strdup(text);
    if (!copy || !lines) { free(copy); free(lines); return NULL; }

    for (char *ln = strtok(copy, "\n"); ln; ln = strtok(NULL, "\n")) {
        str_trim_r(ln);                       /* drop \r */
        strip_comment(ln);
        /* re-trim after comment strip */
        char *s = ln;
        int indent = 0;
        while (s[indent] == ' ') indent++;
        if (s[indent] == '\t') {
            LOGW("yaml: tabs are not allowed for indentation");
            free(lines); free(copy);
            return NULL;
        }
        char *content = s + indent;
        while (*content && isspace((unsigned char)*content)) content++;
        /* right-trim */
        char *e = content + strlen(content);
        while (e > content && isspace((unsigned char)e[-1])) e--;
        *e = '\0';
        if (!*content) continue;              /* blank */
        if (n >= cap) {
            cap *= 2;
            lines = realloc(lines, sizeof(YLine) * (size_t)cap);
            if (!lines) break;
        }
        lines[n].text = strdup(content);
        lines[n].indent = indent;
        n++;
    }
    free(copy);

    YP yp = { lines, n, 0 };
    YNode *root = yp_parse_node(&yp, 0);
    for (int i = 0; i < n; i++) free(lines[i].text);
    free(lines);
    return root;
}

YNode *yaml_parse_file(const char *path) {
    char *text = read_file_all(path);
    if (!text) return NULL;
    YNode *root = yaml_parse_text(text);
    free(text);
    return root;
}
