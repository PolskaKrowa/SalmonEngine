/* json.c — minimal JSON parser for SalmonBot.
 *
 * Recursive-descent DOM parser; small enough to audit in one read:
 *  - objects/arrays/strings (with \uXXXX escapes incl. surrogate pairs),
 *    numbers, booleans, null
 *  - depth-capped at 64 to reject hostile payloads
 *  - no key lookups are case-insensitive; lichess is exact
 */
#include "bot.h"

typedef struct {
    const char *p;
    int         depth;
} JParser;

static JVal *parse_value(JParser *js);

static void skip_ws(JParser *js) {
    while (*js->p && (*js->p == ' ' || *js->p == '\t' || *js->p == '\n' || *js->p == '\r'))
        js->p++;
}

static JVal *jnew(JType t) {
    JVal *v = calloc(1, sizeof *v);
    if (v) v->t = t;
    return v;
}

void json_free(JVal *v) {
    if (!v) return;
    JVal *c = v->child;
    while (c) {
        JVal *nx = c->next;
        json_free(c);
        c = nx;
    }
    free(v->key);
    free(v->str);
    free(v);
}

/* Parse a JSON string literal into a fresh C string. */
static char *parse_string_raw(JParser *js) {
    if (*js->p != '"') return NULL;
    js->p++;
    size_t cap = 64, len = 0;
    char *out = malloc(cap);
    if (!out) return NULL;

#define PUT(ch) do { \
        if (len + 4 >= cap) { cap *= 2; char *n = realloc(out, cap); \
            if (!n) { free(out); return NULL; } out = n; } \
        out[len++] = (char)(ch); \
    } while (0)

    while (*js->p && *js->p != '"') {
        char c = *js->p;
        if ((unsigned char)c < 0x20) { free(out); return NULL; }  /* raw control char */
        if (c == '\\') {
            js->p++;
            char e = *js->p;
            switch (e) {
                case '"':  PUT('"');  js->p++; break;
                case '\\': PUT('\\'); js->p++; break;
                case '/':  PUT('/');  js->p++; break;
                case 'b':  PUT('\b'); js->p++; break;
                case 'f':  PUT('\f'); js->p++; break;
                case 'n':  PUT('\n'); js->p++; break;
                case 'r':  PUT('\r'); js->p++; break;
                case 't':  PUT('\t'); js->p++; break;
                case 'u': {
                    js->p++;
                    if (js->p[0] && js->p[1] && js->p[2] && js->p[3]) {
                        unsigned hi = 0;
                        for (int k = 0; k < 4; k++) {
                            char hc = js->p[k];
                            hi <<= 4;
                            if (hc >= '0' && hc <= '9') hi |= (unsigned)(hc - '0');
                            else if (hc >= 'a' && hc <= 'f') hi |= (unsigned)(hc - 'a' + 10);
                            else if (hc >= 'A' && hc <= 'F') hi |= (unsigned)(hc - 'A' + 10);
                            else { free(out); return NULL; }
                        }
                        js->p += 4;
                        unsigned cp = hi;
                        if (hi >= 0xD800 && hi <= 0xDBFF) {
                            /* surrogate pair */
                            if (js->p[0] == '\\' && js->p[1] == 'u' &&
                                js->p[2] && js->p[3] && js->p[4] && js->p[5]) {
                                unsigned lo = 0;
                                for (int k = 2; k < 6; k++) {
                                    char hc = js->p[k];
                                    lo <<= 4;
                                    if (hc >= '0' && hc <= '9') lo |= (unsigned)(hc - '0');
                                    else if (hc >= 'a' && hc <= 'f') lo |= (unsigned)(hc - 'a' + 10);
                                    else if (hc >= 'A' && hc <= 'F') lo |= (unsigned)(hc - 'A' + 10);
                                    else { free(out); return NULL; }
                                }
                                js->p += 6;
                                cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                            } else cp = 0xFFFD;
                        }
                        /* UTF-8 encode */
                        if (cp < 0x80) PUT(cp);
                        else if (cp < 0x800) { PUT(0xC0 | (cp >> 6)); PUT(0x80 | (cp & 0x3F)); }
                        else if (cp < 0x10000) {
                            PUT(0xE0 | (cp >> 12)); PUT(0x80 | ((cp >> 6) & 0x3F)); PUT(0x80 | (cp & 0x3F));
                        } else {
                            PUT(0xF0 | (cp >> 18)); PUT(0x80 | ((cp >> 12) & 0x3F));
                            PUT(0x80 | ((cp >> 6) & 0x3F)); PUT(0x80 | (cp & 0x3F));
                        }
                    } else { free(out); return NULL; }
                    break;
                }
                default: free(out); return NULL;
            }
        } else {
            PUT(c);
            js->p++;
        }
    }
    if (*js->p != '"') { free(out); return NULL; }
    js->p++;
    out[len] = '\0';
    return out;
#undef PUT
}

static JVal *parse_value(JParser *js) {
    skip_ws(js);
    if (js->depth > 64) return NULL;
    char c = *js->p;
    if (c == '{') {
        js->p++;
        js->depth++;
        JVal *obj = jnew(JT_OBJ);
        if (!obj) return NULL;
        skip_ws(js);
        if (*js->p == '}') { js->p++; js->depth--; return obj; }
        JVal *tail = NULL;
        for (;;) {
            skip_ws(js);
            char *key = parse_string_raw(js);
            if (!key) { json_free(obj); return NULL; }
            skip_ws(js);
            if (*js->p != ':') { free(key); json_free(obj); return NULL; }
            js->p++;
            JVal *val = parse_value(js);
            if (!val) { free(key); json_free(obj); return NULL; }
            val->key = key;
            if (tail) tail->next = val; else obj->child = val;
            tail = val;
            skip_ws(js);
            if (*js->p == ',') { js->p++; continue; }
            if (*js->p == '}') { js->p++; js->depth--; return obj; }
            json_free(obj);
            return NULL;
        }
    }
    if (c == '[') {
        js->p++;
        js->depth++;
        JVal *arr = jnew(JT_ARR);
        if (!arr) return NULL;
        skip_ws(js);
        if (*js->p == ']') { js->p++; js->depth--; return arr; }
        JVal *tail = NULL;
        for (;;) {
            JVal *val = parse_value(js);
            if (!val) { json_free(arr); return NULL; }
            if (tail) tail->next = val; else arr->child = val;
            tail = val;
            skip_ws(js);
            if (*js->p == ',') { js->p++; continue; }
            if (*js->p == ']') { js->p++; js->depth--; return arr; }
            json_free(arr);
            return NULL;
        }
    }
    if (c == '"') {
        char *s = parse_string_raw(js);
        if (!s) return NULL;
        JVal *v = jnew(JT_STR);
        if (!v) { free(s); return NULL; }
        v->str = s;
        return v;
    }
    if (c == 't' && strncmp(js->p, "true", 4) == 0) {
        js->p += 4; JVal *v = jnew(JT_BOOL); if (v) v->num = 1; return v;
    }
    if (c == 'f' && strncmp(js->p, "false", 5) == 0) {
        js->p += 5; JVal *v = jnew(JT_BOOL); return v;
    }
    if (c == 'n' && strncmp(js->p, "null", 4) == 0) {
        js->p += 4; return jnew(JT_NULL);
    }
    /* number */
    if (c == '-' || (c >= '0' && c <= '9')) {
        char *endp = NULL;
        double d = strtod(js->p, &endp);
        if (endp == js->p) return NULL;
        js->p = endp;
        JVal *v = jnew(JT_NUM);
        if (v) v->num = d;
        return v;
    }
    return NULL;
}

JVal *json_parse(const char *text) {
    if (!text) return NULL;
    JParser js = { .p = text, .depth = 0 };
    JVal *v = parse_value(&js);
    if (!v) return NULL;
    skip_ws(&js);
    if (*js.p != '\0') { json_free(v); return NULL; }
    return v;
}

JVal *j_get(const JVal *obj, const char *key) {
    if (!obj || obj->t != JT_OBJ) return NULL;
    for (JVal *c = obj->child; c; c = c->next)
        if (c->key && strcmp(c->key, key) == 0) return c;
    return NULL;
}

const char *j_gets(const JVal *obj, const char *key) {
    JVal *v = j_get(obj, key);
    return (v && v->t == JT_STR) ? v->str : NULL;
}

double j_getn(const JVal *obj, const char *key) {
    JVal *v = j_get(obj, key);
    return (v && (v->t == JT_NUM || v->t == JT_BOOL)) ? v->num : 0;
}

bool j_getb(const JVal *obj, const char *key) {
    JVal *v = j_get(obj, key);
    return v && v->t == JT_BOOL && v->num != 0;
}

const char *j_str(const JVal *v) { return (v && v->t == JT_STR) ? v->str : NULL; }
double      j_num(const JVal *v) { return (v && (v->t == JT_NUM || v->t == JT_BOOL)) ? v->num : 0; }

int j_len(const JVal *arr) {
    if (!arr || arr->t != JT_ARR) return 0;
    int n = 0;
    for (JVal *c = arr->child; c; c = c->next) n++;
    return n;
}
