/* pgkey.c — polyglot .bin opening book reader for SalmonBot.
 *
 * Implements the exact polyglot conventions (zobrist hashing with the
 * published 781-entry random table, big-endian 16-byte entries, king-takes-
 * rook castling encoding) so any standard polyglot book works.
 *
 * Selection semantics mirror python-chess (used by lichess-bot):
 *   weighted_random — weight-proportional choice
 *   uniform_random — uniform choice among entries >= min_weight
 *   best_move      — highest-weight entry >= min_weight
 * with min_weight scaled by the "normalization" setting (none/sum/max).
 */
#include "bot.h"

const uint64_t pg_rand[781] = {
#include "polyglot_table.inc"
};

/* ── zobrist hashing ─────────────────────────────────────────────── */

static uint64_t pg_zobrist_pieces(const Board *b) {
    uint64_t h = 0;
    for (int c = 0; c < 2; c++) {
        for (int pt = 0; pt < 6; pt++) {
            Bitboard bb = b->pieces[c][pt];
            while (bb) {
                int sq = bb_pop(&bb);
                /* python-chess colors are bools (WHITE=1): polyglot index
                 * uses (piece_type-1)*2 + pivot, pivot WHITE=1 — the engine
                 * has WHITE=0, so the colour bit flips */
                h ^= pg_rand[64 * (pt * 2 + !c) + sq];
            }
        }
    }
    return h;
}

static uint64_t pg_zobrist_castling(const Board *b) {
    uint64_t h = 0;
    if (b->castle & CR_WK) h ^= pg_rand[768];
    if (b->castle & CR_WQ) h ^= pg_rand[768 + 1];
    if (b->castle & CR_BK) h ^= pg_rand[768 + 2];
    if (b->castle & CR_BQ) h ^= pg_rand[768 + 3];
    return h;
}

static uint64_t pg_zobrist_ep(const Board *b) {
    if (b->ep_sq == NO_SQ || b->ep_sq >= 64) return 0;
    int file = b->ep_sq & 7;
    /* only if a pawn of the side to move stands next to (and one rank
     * behind) the ep target — polyglot/python-chess convention */
    int rank_behind = (b->side == WHITE) ? (b->ep_sq >> 3) - 1
                                         : (b->ep_sq >> 3) + 1;
    if (rank_behind < 0 || rank_behind > 7) return 0;
    int f0 = file - 1, f1 = file + 1;
    for (int f = f0; f <= f1; f += 2) {   /* the two neighbour files */
        if (f < 0 || f > 7) continue;
        int sq = rank_behind * 8 + f;
        if (b->mailbox[sq] != NO_PIECE &&
            piece_type(b->mailbox[sq]) == PAWN &&
            piece_col(b->mailbox[sq]) == b->side)
            return pg_rand[772 + file];
    }
    return 0;
}

uint64_t pg_zobrist(const Board *b) {
    return pg_zobrist_pieces(b) ^ pg_zobrist_castling(b) ^
           pg_zobrist_ep(b) ^ (b->side == WHITE ? pg_rand[780] : 0);
}

/* ── book files ─────────────────────────────────────────────────── */

#define PG_MAX_BOOKS 8
typedef struct {
    FILE *f;
    long n_entries;
} PgBook;
static PgBook pg_books[PG_MAX_BOOKS];
static int    pg_books_n = 0;

bool pg_book_open(const char *path) {
    if (pg_books_n >= PG_MAX_BOOKS) {
        LOGW("polyglot: too many book files (max %d)", PG_MAX_BOOKS);
        return false;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        LOGW("polyglot: cannot open book '%s'", path);
        return false;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    rewind(f);
    if (sz < 0 || sz % 16 != 0) {
        LOGW("polyglot: '%s' is not a polyglot book (size %ld)", path, sz);
        fclose(f);
        return false;
    }
    pg_books[pg_books_n].f = f;
    pg_books[pg_books_n].n_entries = sz / 16;
    LOGI("polyglot: book '%s' open (%ld entries)", path, sz / 16);
    pg_books_n++;
    return true;
}

void pg_book_close_all(void) {
    for (int i = 0; i < pg_books_n; i++) fclose(pg_books[i].f);
    pg_books_n = 0;
}

static bool pg_read_entry(FILE *f, long idx, uint64_t *key,
                          uint16_t *raw, uint16_t *weight) {
    unsigned char b[16];
    if (fseek(f, idx * 16, SEEK_SET) != 0) return false;
    if (fread(b, 1, 16, f) != 16) return false;
    uint64_t k = 0;
    for (int i = 0; i < 8; i++) k = (k << 8) | b[i];
    *key = k;
    *raw   = (uint16_t)((b[8] << 8) | b[9]);
    *weight = (uint16_t)((b[10] << 8) | b[11]);
    return true;
}

/* decode polyglot raw move to UCI text (king-to-rook castling stays in the
 * lichess form; uci_to_move() accepts it) */
static void pg_raw_to_uci(uint16_t raw, char *out, size_t cap) {
    int to   = raw & 0x3F;
    int from = (raw >> 6) & 0x3F;
    int promo_part = (raw >> 12) & 0x7;
    char promoc = 0;
    switch (promo_part) {           /* polyglot: 1=N,2=B,3=R,4=Q */
        case 1: promoc = 'n'; break;
        case 2: promoc = 'b'; break;
        case 3: promoc = 'r'; break;
        case 4: promoc = 'q'; break;
        default: promoc = 0;
    }
    if (promo_part && from == to) {   /* "piece drop" — not standard */
        out[0] = '\0';
        return;
    }
    snprintf(out, cap, "%c%c%c%c%c",
             "abcdefgh"[from & 7], "12345678"[from >> 3],
             "abcdefgh"[to & 7],   "12345678"[to >> 3],
             promoc);
}

/* collect all legal entries for the position with weight >= min_weight */
typedef struct {
    char   uci[8];
    int    weight;
} PgEntry;
static int pg_find_all(const Board *b, double min_weight, PgEntry *out, int cap) {
    uint64_t key = pg_zobrist(b);
    int n = 0;
    for (int bi = 0; bi < pg_books_n; bi++) {
        long lo = 0, hi = pg_books[bi].n_entries;
        while (lo < hi) {                     /* bisect_key_left */
            long mid = (lo + hi) / 2;
            uint64_t k; uint16_t r, w;
            if (!pg_read_entry(pg_books[bi].f, mid, &k, &r, &w)) break;
            if (k < key) lo = mid + 1; else hi = mid;
        }
        for (long i = lo; i < pg_books[bi].n_entries; i++) {
            uint64_t k; uint16_t raw, w;
            if (!pg_read_entry(pg_books[bi].f, i, &k, &raw, &w)) break;
            if (k != key) break;
            if (w < min_weight) continue;
            char uci[8];
            pg_raw_to_uci(raw, uci, sizeof uci);
            if (!uci[0]) continue;
            if (uci_to_move((Board *)b, uci) == NULL_MOVE) continue;  /* illegal */
            if (n < cap) {
                snprintf(out[n].uci, sizeof out[n].uci, "%s", uci);
                out[n].weight = w;
                n++;
            }
        }
    }
    return n;
}

/* selection: 0=weighted_random 1=uniform_random 2=best_move
 * normalization: 0=none 1=sum 2=max */
bool pg_book_move(const Board *b, int selection, double min_weight,
                  int normalization, char *out_uci, size_t cap) {
    if (pg_books_n == 0) return false;

    /* normalization of min_weight (python-chess upstream semantics) */
    PgEntry all[64];
    int n = pg_find_all(b, 1.0, all, 64);
    if (n == 0) return false;
    double scalar = 100.0;
    if (normalization == 1) {
        double s = 0;
        for (int i = 0; i < n; i++) s += all[i].weight;
        if (s > 0) scalar = s;
    } else if (normalization == 2) {
        double mx = 0;
        for (int i = 0; i < n; i++) if (all[i].weight > mx) mx = all[i].weight;
        if (mx > 0) scalar = mx;
    }
    double mw = min_weight * scalar / 100.0;

    PgEntry sel[64];
    int nsel = pg_find_all(b, mw, sel, 64);
    if (nsel == 0) return false;

    if (selection == 2) {                    /* best_move */
        int best = 0;
        for (int i = 1; i < nsel; i++)
            if (sel[i].weight > sel[best].weight) best = i;
        snprintf(out_uci, cap, "%s", sel[best].uci);
        return true;
    }
    if (selection == 1) {                    /* uniform_random */
        int pick = rand() % nsel;
        snprintf(out_uci, cap, "%s", sel[pick].uci);
        return true;
    }
    /* weighted_random */
    long total = 0;
    for (int i = 0; i < nsel; i++) total += sel[i].weight;
    if (total <= 0) {
        snprintf(out_uci, cap, "%s", sel[0].uci);
        return true;
    }
    long choice = rand() % total;
    long acc = 0;
    for (int i = 0; i < nsel; i++) {
        acc += sel[i].weight;
        if (acc > choice) {
            snprintf(out_uci, cap, "%s", sel[i].uci);
            return true;
        }
    }
    snprintf(out_uci, cap, "%s", sel[nsel - 1].uci);
    return true;
}
