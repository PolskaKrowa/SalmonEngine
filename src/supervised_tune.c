/*
 * supervised_tune.c — Supervised NNUE fine-tuning from a CSV dataset
 *
 * Training objective: pairwise margin ranking loss.
 *
 * For each example (FEN position P, annotated best move m*):
 *   • Apply m*  → position P*  (opponent to move, expected to be losing)
 *   • Sample N_NEG random legal alternatives m₁..mN → P₁..PN
 *   • Evaluate each with the NNUE:
 *       o*  = nnue_raw(P*)       — should be LOW  (opponent is losing)
 *       oᵢ  = nnue_raw(Pᵢ)      — should be HIGH (opponent not losing)
 *   • Loss = (1/N) Σᵢ  max(0,  o* − oᵢ + MARGIN)
 *
 * Gradients:
 *   Let k = number of i where the margin is violated (loss > 0).
 *   ∂L/∂o*  =  k / N              (push o* down)
 *   ∂L/∂oᵢ  = −1/N  if violated  (push oᵢ up)
 *
 * Optimiser: Adam with cosine LR schedule and global grad-norm clipping.
 *
 * ── Engine API assumptions ────────────────────────────────────────────────
 *
 *   This file links against the Salmon engine sources (bitboard.c, board.c,
 *   movegen.c, nnue.c) and OpenBLAS.  It relies on three engine functions
 *   whose signatures are assumed — adjust names in §2 if they differ:
 *
 *     board_from_fen(Board *b, const char *fen)
 *         Initialise *b from the given FEN string.
 *
 *     move_from_uci(const Board *b, const char *uci, Move *out)
 *         Parse a UCI move string (e.g. "e2e4", "e7e8q") into *out.
 *         Returns 1 on success, 0 if the move string is invalid or
 *         illegal in position *b.
 *         NOTE: This function is called by the UCI input handler in uci.c;
 *         it almost certainly exists — check uci.c or board.c for the
 *         exact name and adjust SUP_BOARD_FROM_FEN / SUP_MOVE_FROM_UCI
 *         below if needed.
 *
 * ── Build ─────────────────────────────────────────────────────────────────
 *
 *   Added to Makefile.am under the ENABLE_TUNER conditional:
 *     suptuna target (see patch at the bottom of this file)
 *
 *   Compile with -DSUPERVISED_STANDALONE for the standalone binary.
 *
 * ── CLI ───────────────────────────────────────────────────────────────────
 *
 *   suptuna --csv <path>  [options]
 *     --csv      path     input CSV (fen,best_move columns required)
 *     --ckpt-in  path     load initial weights                [none]
 *     --ckpt-out path     checkpoint output path              [nnue_sup.bin]
 *     --epochs   n        training epochs                     [50]
 *     --batch    n        minibatch size                      [64]
 *     --lr       f        peak Adam learning rate             [1e-3]
 *     --lr-min   f        cosine-schedule floor LR            [1e-5]
 *     --n-neg    n        random alternatives per example     [7]
 *     --margin   f        hinge margin in raw NNUE units      [0.05]
 *     --threads  n        parallel gradient threads           [1]
 *     --seed     n        PRNG seed                           [42]
 *     --log-every n       print progress every n steps       [50]
 */

#include "nnue.h"
#include "bitboard.h"
#include "board.h"
#include "movegen.h"
#include "uci.h"

#include <openblas/cblas.h>
#include <math.h>
#include "compat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif

/* ══════════════════════════════════════════════════════════════════════════
 * §1  Engine API shims
 *     Adjust these names to match your board.h / uci.c signatures.
 * ══════════════════════════════════════════════════════════════════════════ */

/*
 * Name of the FEN-loading function in board.h / board.c.
 */
#define SUP_BOARD_FROM_FEN(b, fen)  board_from_fen((b), (fen))

#define SUP_MOVE_FROM_UCI(b, uci) str_to_move((b), (uci))

/* ══════════════════════════════════════════════════════════════════════════
 * §2  Field limits / defaults
 * ══════════════════════════════════════════════════════════════════════════ */

#define SUP_MAX_CSV_ROWS  100000
#define SUP_FEN_LEN       128
#define SUP_MOVE_LEN      8

#define SUP_ADAM_B1     0.9f
#define SUP_ADAM_B2     0.999f
#define SUP_ADAM_EPS    1e-8f
#define SUP_GRAD_CLIP   1.0f

/* Default hyper-parameters; overridden by CLI args */
static int          g_epochs    = 50;
static int          g_batch     = 64;
static float        g_lr_max    = 1e-3f;
static float        g_lr_min    = 1e-5f;
static int          g_n_neg     = 7;
static float        g_margin    = 0.05f;   /* raw NNUE units ≈ margin*NNUE_OUTPUT_SCALE cp */
static int          g_threads   = 1;
static unsigned int g_seed      = 42u;
static int          g_log_every = 50;
static bool         g_hard_negs = true;   /* hard-negative mining (default ON) */
static float        g_val_frac = 0.05f;  /* held-out validation fraction */
static const char  *g_csv_path  = NULL;
static const char  *g_ckpt_in   = NULL;
static const char  *g_ckpt_out  = "nnue_sup.bin";

/* ══════════════════════════════════════════════════════════════════════════
 * §3  CSV dataset
 * ══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    char fen      [SUP_FEN_LEN];
    char best_move[SUP_MOVE_LEN];
} SupExample;

typedef struct {
    SupExample *rows;
    int         count;
    int         cap;
} SupDataset;

/*
 * Trim leading/trailing whitespace in-place.
 * Returns a pointer to the first non-space character.
 */
static char *sup_trim(char *s) {
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    char *end = s + strlen(s);
    while (end > s && (end[-1] == ' ' || end[-1] == '\t' ||
                       end[-1] == '\r' || end[-1] == '\n'))
        *--end = '\0';
    return s;
}

/*
 * Parse one CSV line into at most max_fields fields.
 * Fields are delimited by commas; quoted fields (double-quoted) are
 * supported so labels containing commas work correctly.
 * Returns the number of fields written into out[].
 */
static int sup_csv_split(char *line, char **out, int max_fields) {
    int n = 0;
    char *p = line;
    while (*p && n < max_fields) {
        if (*p == '"') {
            /* Quoted field: advance past opening quote */
            p++;
            out[n++] = p;
            while (*p && *p != '"') p++;
            if (*p == '"') *p++ = '\0';
        } else {
            out[n++] = p;
            while (*p && *p != ',') p++;
        }
        if (*p == ',') *p++ = '\0';
    }
    return n;
}

/*
 * Load a CSV file into a SupDataset.
 * The first row must be a header containing "fen" and "best_move" columns.
 * Extra columns (e.g. "label") are silently ignored.
 * Returns NULL on fatal error.
 */
static SupDataset *sup_csv_load(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror("sup_csv_load: fopen"); return NULL; }

    SupDataset *ds = malloc(sizeof(SupDataset));
    if (!ds) { fclose(f); return NULL; }
    ds->cap   = 4096;
    ds->count = 0;
    ds->rows  = malloc((size_t)ds->cap * sizeof(SupExample));
    if (!ds->rows) { free(ds); fclose(f); return NULL; }

    char line[512];
    /* ── Parse header row to find column indices ── */
    if (!fgets(line, sizeof line, f)) {
        fprintf(stderr, "sup_csv_load: empty file\n");
        free(ds->rows); free(ds); fclose(f); return NULL;
    }
    char *hdr_fields[16];
    int   n_hdr = sup_csv_split(line, hdr_fields, 16);
    int   col_fen = -1, col_move = -1;
    for (int i = 0; i < n_hdr; i++) {
        char *h = sup_trim(hdr_fields[i]);
        if (strcmp(h, "fen")       == 0) col_fen  = i;
        if (strcmp(h, "best_move") == 0) col_move = i;
    }
    if (col_fen < 0 || col_move < 0) {
        fprintf(stderr,
                "sup_csv_load: header must contain 'fen' and 'best_move' columns\n"
                "  found: ");
        for (int i = 0; i < n_hdr; i++) fprintf(stderr, "'%s' ", hdr_fields[i]);
        fprintf(stderr, "\n");
        free(ds->rows); free(ds); fclose(f); return NULL;
    }

    int row_num = 1;
    while (fgets(line, sizeof line, f)) {
        row_num++;
        /* Grow buffer if needed */
        if (ds->count >= ds->cap) {
            int new_cap = ds->cap * 2;
            if (new_cap > SUP_MAX_CSV_ROWS) new_cap = SUP_MAX_CSV_ROWS;
            if (ds->count >= new_cap) {
                fprintf(stderr,
                        "sup_csv_load: row limit %d reached; truncating\n",
                        SUP_MAX_CSV_ROWS);
                break;
            }
            SupExample *tmp = realloc(ds->rows,
                                      (size_t)new_cap * sizeof(SupExample));
            if (!tmp) {
                fprintf(stderr, "sup_csv_load: realloc failed at row %d\n", row_num);
                break;
            }
            ds->rows = tmp;
            ds->cap  = new_cap;
        }
        /* Split the row */
        char *fields[16];
        int n_f = sup_csv_split(line, fields, 16);
        int max_needed = (col_fen > col_move ? col_fen : col_move) + 1;
        if (n_f < max_needed) {
            fprintf(stderr, "sup_csv_load: row %d has too few fields (%d); skipping\n",
                    row_num, n_f);
            continue;
        }

        SupExample *ex = &ds->rows[ds->count];
        char *fen  = sup_trim(fields[col_fen]);
        char *move = sup_trim(fields[col_move]);

        if (strlen(fen)  == 0) continue;
        if (strlen(move) == 0) continue;

        snprintf(ex->fen,       SUP_FEN_LEN,  "%s", fen);
        snprintf(ex->best_move, SUP_MOVE_LEN, "%s", move);
        ds->count++;
    }

    fclose(f);
    fprintf(stderr, "[CSV] Loaded %d examples from '%s'\n", ds->count, path);
    return ds;
}

static void sup_csv_free(SupDataset *ds) {
    if (ds) { free(ds->rows); free(ds); }
}

/* Fisher-Yates shuffle of the dataset */
static void sup_shuffle(SupDataset *ds, unsigned int *seed) {
    for (int i = ds->count - 1; i > 0; i--) {
        *seed = *seed * 1664525u + 1013904223u;
        int j = (int)((*seed >> 1) % (unsigned int)(i + 1));
        SupExample tmp = ds->rows[i];
        ds->rows[i]    = ds->rows[j];
        ds->rows[j]    = tmp;
    }
}

/* ══════════════════════════════════════════════════════════════════════════
 * §4  Forward pass with cached activations (for backprop)
 *
 *     Copied from tune.c (where it is static).  Only the name is changed
 *     (sup_forward) and the cblas layout comments are preserved verbatim.
 * ══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    float pre_stm[NNUE_L1];
    float pre_opp[NNUE_L1];
    float x[2 * NNUE_L1];      /* SCReLU(pre_stm) ‖ SCReLU(pre_opp) */
    float pre_h1[NNUE_L2];
    float h1    [NNUE_L2];
    float pre_h2[NNUE_L3];
    float h2    [NNUE_L3];
    float out;

    int stm_feats[32];
    int opp_feats[32];
    int n_stm, n_opp;
    int stm;
} SupFwdCache;

static inline float sup_screlu(float x) {
    float c = x < 0.0f ? 0.0f : x > 1.0f ? 1.0f : x;
    return c * c;
}

static inline float sup_dscrelu(float z) {
    return (z > 0.0f && z < 1.0f) ? 2.0f * z : 0.0f;
}

static float sup_forward(const NNUENet *net, const Board *b, SupFwdCache *c) {
    c->stm   = b->side;
    c->n_stm = nnue_get_features(b, c->stm,     c->stm_feats);
    c->n_opp = nnue_get_features(b, c->stm ^ 1, c->opp_feats);

    /* Feature transformer — sparse accumulation. nnue_ft_add_row is the
     * AVX2-vectorised inner loop shared with the engine (nnue.c); the
     * scalar loop it replaces was the largest non-BLAS cost per example. */
    memcpy(c->pre_stm, net->ft_bias, NNUE_L1 * sizeof(float));
    memcpy(c->pre_opp, net->ft_bias, NNUE_L1 * sizeof(float));
    for (int i = 0; i < c->n_stm; i++)
        nnue_ft_add_row(c->pre_stm, net->ft_weight[c->stm_feats[i]]);
    for (int i = 0; i < c->n_opp; i++)
        nnue_ft_add_row(c->pre_opp, net->ft_weight[c->opp_feats[i]]);

    for (int k = 0; k < NNUE_L1; k++) {
        c->x[k]           = sup_screlu(c->pre_stm[k]);
        c->x[NNUE_L1 + k] = sup_screlu(c->pre_opp[k]);
    }

    /* L1: pre_h1 = l1_bias + l1_weight^T · x  (BLAS CblasTrans sgemv) */
    memcpy(c->pre_h1, net->l1_bias, NNUE_L2 * sizeof(float));
    cblas_sgemv(CblasRowMajor, CblasTrans,
                2 * NNUE_L1, NNUE_L2,
                1.0f, (const float *)net->l1_weight, NNUE_L2,
                c->x, 1,
                1.0f, c->pre_h1, 1);
    for (int j = 0; j < NNUE_L2; j++) c->h1[j] = sup_screlu(c->pre_h1[j]);

    /* L2: pre_h2 = l2_bias + l2_weight^T · h1 */
    memcpy(c->pre_h2, net->l2_bias, NNUE_L3 * sizeof(float));
    cblas_sgemv(CblasRowMajor, CblasTrans,
                NNUE_L2, NNUE_L3,
                1.0f, (const float *)net->l2_weight, NNUE_L3,
                c->h1, 1,
                1.0f, c->pre_h2, 1);
    for (int j = 0; j < NNUE_L3; j++) c->h2[j] = sup_screlu(c->pre_h2[j]);

    float out = net->l3_bias;
    for (int j = 0; j < NNUE_L3; j++) out += net->l3_weight[j] * c->h2[j];
    c->out = out;
    return out;
}

/* ══════════════════════════════════════════════════════════════════════════
 * §5  Backward pass  (also copied from tune.c, renamed sup_backward)
 * ══════════════════════════════════════════════════════════════════════════ */

static void sup_backward(const NNUENet *net, const SupFwdCache *c,
                         float dL_d_out, NNUEGrad *grad) {
    /* Output layer */
    grad->l3_bias += dL_d_out;
    for (int j = 0; j < NNUE_L3; j++)
        grad->l3_weight[j] += dL_d_out * c->h2[j];

    /* L2 backward */
    float d_pre_h2[NNUE_L3];
    for (int j = 0; j < NNUE_L3; j++)
        d_pre_h2[j] = dL_d_out * net->l3_weight[j] * sup_dscrelu(c->pre_h2[j]);

    for (int j = 0; j < NNUE_L3; j++) grad->l2_bias[j] += d_pre_h2[j];

    cblas_sger(CblasRowMajor,
               NNUE_L2, NNUE_L3,
               1.0f, c->h1, 1, d_pre_h2, 1,
               (float *)grad->l2_weight, NNUE_L3);

    float d_h1[NNUE_L2];
    memset(d_h1, 0, sizeof d_h1);
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                NNUE_L2, NNUE_L3,
                1.0f, (const float *)net->l2_weight, NNUE_L3,
                d_pre_h2, 1,
                1.0f, d_h1, 1);

    /* L1 backward */
    float d_pre_h1[NNUE_L2];
    for (int j = 0; j < NNUE_L2; j++)
        d_pre_h1[j] = d_h1[j] * sup_dscrelu(c->pre_h1[j]);

    for (int j = 0; j < NNUE_L2; j++) grad->l1_bias[j] += d_pre_h1[j];

    cblas_sger(CblasRowMajor,
               2 * NNUE_L1, NNUE_L2,
               1.0f, c->x, 1, d_pre_h1, 1,
               (float *)grad->l1_weight, NNUE_L2);

    float d_x[2 * NNUE_L1];
    memset(d_x, 0, sizeof d_x);
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                2 * NNUE_L1, NNUE_L2,
                1.0f, (const float *)net->l1_weight, NNUE_L2,
                d_pre_h1, 1,
                1.0f, d_x, 1);

    /* FT — STM accumulator */
    for (int k = 0; k < NNUE_L1; k++) {
        float da = d_x[k] * sup_dscrelu(c->pre_stm[k]);
        grad->ft_bias[k] += da;
        for (int i = 0; i < c->n_stm; i++)
            grad->ft_weight[c->stm_feats[i]][k] += da;
    }

    /* FT — OPP accumulator */
    for (int k = 0; k < NNUE_L1; k++) {
        float da = d_x[NNUE_L1 + k] * sup_dscrelu(c->pre_opp[k]);
        grad->ft_bias[k] += da;
        for (int i = 0; i < c->n_opp; i++)
            grad->ft_weight[c->opp_feats[i]][k] += da;
    }
}

/* ══════════════════════════════════════════════════════════════════════════
 * §6  Gradient utilities  (same logic as tune.c §5, prefixed sup_)
 * ══════════════════════════════════════════════════════════════════════════ */

static inline void sup_grad_zero(NNUEGrad *g)  { memset(g, 0, sizeof *g); }

static void sup_grad_add(NNUEGrad *dst, const NNUEGrad *src) {
    float       *d = (float *)dst;
    const float *s = (const float *)src;
    for (int i = 0; i < NNUE_TOTAL_PARAMS; i++) d[i] += s[i];
}

static void sup_grad_scale(NNUEGrad *g, float scale) {
    float *p = (float *)g;
    for (int i = 0; i < NNUE_TOTAL_PARAMS; i++) p[i] *= scale;
}

static float sup_grad_norm(const NNUEGrad *g) {
    const float *p = (const float *)g;
    double acc = 0.0;
    for (int i = 0; i < NNUE_TOTAL_PARAMS; i++) acc += (double)p[i] * (double)p[i];
    return (float)sqrt(acc);
}

static void sup_grad_clip(NNUEGrad *g, float max_norm) {
    float norm = sup_grad_norm(g);
    if (norm > max_norm) sup_grad_scale(g, max_norm / (norm + 1e-8f));
}

/* ══════════════════════════════════════════════════════════════════════════
 * §7  Adam optimiser
 * ══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    NNUEGrad m;   /* first  moment */
    NNUEGrad v;   /* second moment */
    int      t;   /* step counter  */
} SupAdamState;

static void sup_adam_update(NNUENet *net, const NNUEGrad *grad,
                            SupAdamState *st, float lr) {
    st->t++;
    float bc1 = 1.0f - powf(SUP_ADAM_B1, (float)st->t);
    float bc2 = 1.0f - powf(SUP_ADAM_B2, (float)st->t);

    float       *w  = (float *)net;
    const float *g  = (const float *)grad;
    float       *m  = (float *)&st->m;
    float       *v  = (float *)&st->v;

    for (int i = 0; i < NNUE_TOTAL_PARAMS; i++) {
        m[i] = SUP_ADAM_B1 * m[i] + (1.0f - SUP_ADAM_B1) * g[i];
        v[i] = SUP_ADAM_B2 * v[i] + (1.0f - SUP_ADAM_B2) * g[i] * g[i];
        float m_hat = m[i] / bc1;
        float v_hat = v[i] / bc2;
        w[i] -= lr * m_hat / (sqrtf(v_hat) + SUP_ADAM_EPS);
    }

    /* FT weight clipping: keeps accumulators bounded, matches tune.c §5 */
    float *ft = (float *)net->ft_weight;
    for (int i = 0; i < NNUE_FT_IN * NNUE_L1; i++) {
        if (ft[i] >  2.0f) ft[i] =  2.0f;
        if (ft[i] < -2.0f) ft[i] = -2.0f;
    }
}

/* Cosine LR schedule (matches tune.c) */
static float sup_cosine_lr(float lr_max, float lr_min, int step, int total) {
    if (total <= 1) return lr_max;
    float t = (float)step / (float)(total - 1);
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + cosf((float)M_PI * t));
}

/* ══════════════════════════════════════════════════════════════════════════
 * §8  Per-example gradient computation  (margin ranking loss)
 * ══════════════════════════════════════════════════════════════════════════ */

/*
 * Compute the margin ranking loss and accumulate gradients for one example.
 *
 * b        — position to evaluate (will be mutated then restored)
 * best_move— annotated best move
 * grad     — gradient accumulator (caller initialises and owns)
 * n_neg    — number of random alternative moves to sample
 * margin   — hinge margin (raw NNUE units; e.g. 0.05 ≈ 20 cp if scale=400)
 * rng      — per-thread PRNG state (modified in place)
 *
 * Returns the loss contribution from this example (≥ 0).
 */
/*
 * Compare helper for descending sort of alternative outputs -- the hardest
 * negatives (highest network output) come first.
 */
typedef struct { int idx; float out; } SupAltScore;

static int sup_alt_cmp(const void *a, const void *b) {
    const SupAltScore *x = (const SupAltScore *)a;
    const SupAltScore *y = (const SupAltScore *)b;
    if (x->out > y->out) return -1;
    if (x->out < y->out) return  1;
    return 0;
}

/*
 * Compute the margin ranking loss and accumulate gradients for one example.
 *
 * b         -- position to evaluate (will be mutated then restored)
 * best_move -- annotated best move
 * grad      -- gradient accumulator (caller initialises and owns);
 *              pass NULL to compute the LOSS ONLY (validation)
 * n_neg     -- number of alternative moves to train against
 * margin    -- hinge margin (raw NNUE units; e.g. 0.05 ~ 20 cp if scale=400)
 * rng       -- per-thread PRNG state (modified in place)
 * hard_negs -- true: train against the n_neg alternatives the network currently
 *              rates HIGHEST (hard-negative mining). false: random negatives
 *              (original behaviour).
 *
 * Returns the loss contribution from this example (>= 0).
 *
 * Hard-negative mining: every legal alternative gets a cheap forward pass
 * (no cache, no backprop); the outputs are sorted and only the top-n_neg
 * hardest alternatives get a cached forward + backward pass. Random
 * negatives are mostly trivially-worse moves whose hinge is already
 * satisfied -- they contribute ZERO gradient -- so the old sampler wasted
 * most of its backward passes on non-informative pairs. Hard negatives
 * concentrate the gradient on the pairs the network actually gets wrong,
 * the standard practice for ranking losses. Cost: one extra forward per
 * legal alternative (~1/10 the cost of a forward+backward pair).
 */
static double sup_example_gradient(const NNUENet *net, Board *b,
                                    Move best_move,
                                    NNUEGrad *grad,
                                    int n_neg, float margin,
                                    unsigned int *rng,
                                    bool hard_negs) {
    /* -- Evaluate the best-move resulting position ---------------------- */
    SupFwdCache cache_best;
    make_move(b, best_move);
    float o_best = sup_forward(net, b, &cache_best);
    unmake_move(b);

    /* -- Collect legal alternative moves from the current position ------ */
    MoveList ml;
    gen_moves(b, &ml);

    Move legal_alts[256];
    int  n_legal = 0;
    for (int i = 0; i < ml.count && n_legal < 256; i++) {
        if (ml.moves[i] == best_move) continue;
        if (!is_legal(b, ml.moves[i])) continue;
        legal_alts[n_legal++] = ml.moves[i];
    }
    if (n_legal == 0) {
        /* No alternatives available -- skip this example */
        return 0.0;
    }

    int n_sample = n_neg < n_legal ? n_neg : n_legal;

    /* -- Evaluate ALL alternatives (forward only, caches discarded) ------ */
    SupAltScore *alts    = malloc((size_t)n_legal * sizeof(SupAltScore));
    SupFwdCache *scratch = malloc(sizeof(SupFwdCache));
    if (!alts || !scratch) { free(alts); free(scratch); return 0.0; }

    for (int i = 0; i < n_legal; i++) {
        make_move(b, legal_alts[i]);
        alts[i].idx = i;
        alts[i].out = sup_forward(net, b, scratch);
        unmake_move(b);
    }
    free(scratch);

    /* -- Select the n_sample negatives to train against ----------------- */
    if (hard_negs) {
        /* Hardest first: network output descending, take top-k. */
        qsort(alts, (size_t)n_legal, sizeof(SupAltScore), sup_alt_cmp);
    } else {
        /* Random subset (original behaviour): Fisher-Yates. */
        for (int i = 0; i < n_legal; i++) {
            *rng = *rng * 1664525u + 1013904223u;
            int j = i + (int)((*rng >> 1) % (unsigned)(n_legal - i));
            SupAltScore tmp = alts[i];
            alts[i] = alts[j];
            alts[j] = tmp;
        }
    }

    /* -- Cached forward pass for each SELECTED alternative -------------- */
    SupFwdCache *cache_alts = malloc((size_t)n_sample * sizeof(SupFwdCache));
    if (!cache_alts) { free(alts); return 0.0; }

    for (int i = 0; i < n_sample; i++) {
        make_move(b, legal_alts[alts[i].idx]);
        (void)sup_forward(net, b, &cache_alts[i]);
        unmake_move(b);
    }

    /*
     * L = (1/N) SUM_i max(0,  o* - o_i + margin)
     *
     * We want o* < o_i (best-move result is BAD for the opponent).
     * When o* - o_i + margin > 0, the constraint is violated:
     *   dL/do*  += 1/N   (push o* down)
     *   dL/do_i -= 1/N   (push o_i up)
     */
    double loss       = 0.0;
    int    n_violated = 0;

    for (int i = 0; i < n_sample; i++) {
        float hinge = o_best - alts[i].out + margin;
        if (hinge > 0.0f) {
            loss += (double)hinge;
            n_violated++;
        }
    }
    loss /= (double)n_sample;

    if (grad && n_violated > 0) {
        float dL_best = (float)n_violated / (float)n_sample;
        sup_backward(net, &cache_best, dL_best, grad);

        float dL_alt = -1.0f / (float)n_sample;
        for (int i = 0; i < n_sample; i++) {
            if (o_best - alts[i].out + margin > 0.0f)
                sup_backward(net, &cache_alts[i], dL_alt, grad);
        }
    }

    free(alts);
    free(cache_alts);
    return loss;
}

/* ══════════════════════════════════════════════════════════════════════════
 * §9  Parallel gradient worker
 * ══════════════════════════════════════════════════════════════════════════ */

typedef struct {
    const NNUENet  *net;
    const SupExample *examples;
    int              start, end;
    NNUEGrad        *grad;
    double           partial_loss;
    int              n_processed;   /* Bug 2 fix: track examples that weren't skipped */
    int              n_neg;
    float            margin;
    bool             hard_negs;
    unsigned int     rng;
} SupGradWorker;

static void *sup_grad_worker_fn(void *arg) {
    SupGradWorker *w = (SupGradWorker *)arg;
    double loss = 0.0;
    int    n_processed = 0;
    int    n_skip_fen = 0, n_skip_move = 0, n_skip_legal = 0;
    Board b;

    for (int i = w->start; i < w->end; i++) {
        if (SUP_BOARD_FROM_FEN(&b, w->examples[i].fen) == 0) {
            /* board_from_fen returns non-zero on success in this engine */
            if (++n_skip_fen <= 3)
                fprintf(stderr, "[SKIP][thread] board_from_fen failed: '%s'\n",
                        w->examples[i].fen);
            continue;
        }
        Move best = SUP_MOVE_FROM_UCI(&b, w->examples[i].best_move);
        if (!best) {
            if (++n_skip_move <= 3)
                fprintf(stderr, "[SKIP][thread] str_to_move failed: move='%s' fen='%s'\n",
                        w->examples[i].best_move, w->examples[i].fen);
            continue;
        }
        if (!is_legal(&b, best)) {
            if (++n_skip_legal <= 3)
                fprintf(stderr, "[SKIP][thread] is_legal rejected: move='%s' fen='%s'\n",
                        w->examples[i].best_move, w->examples[i].fen);
            continue;
        }

        n_processed++;
        loss += sup_example_gradient(w->net, &b, best,
                                      w->grad, w->n_neg, w->margin, &w->rng,
                                      w->hard_negs);
    }

    /* Bug 2 fix: report skip counts once per thread if anything was dropped */
    int n_total = w->end - w->start;
    if (n_skip_fen + n_skip_move + n_skip_legal > 0)
        fprintf(stderr,
                "[BATCH][thread] processed=%d/%d  "
                "skip_fen=%d  skip_move=%d  skip_legal=%d\n",
                n_processed, n_total,
                n_skip_fen, n_skip_move, n_skip_legal);

    w->partial_loss  = loss;
    w->n_processed   = n_processed;
    return NULL;
}

/*
 * Accumulate gradients for examples[0..count) in parallel across nthreads.
 * Returns the mean loss over the batch.
 * hard_negs is forwarded to sup_example_gradient.
 */
static double sup_batch_gradient(const NNUENet *net,
                                  const SupExample *examples, int count,
                                  NNUEGrad *grad_out,
                                  int nthreads, int n_neg, float margin,
                                  unsigned int *rng, bool hard_negs) {
    if (count <= 0) return 0.0;
    if (nthreads > count) nthreads = count;
    if (nthreads < 1)     nthreads = 1;

    sup_grad_zero(grad_out);

    if (nthreads == 1) {
        /* Fast path: no thread overhead */
        double loss = 0.0;
        int    n_processed = 0;
        int    n_skip_fen = 0, n_skip_move = 0, n_skip_legal = 0;
        Board b;
        for (int i = 0; i < count; i++) {
            if (SUP_BOARD_FROM_FEN(&b, examples[i].fen) == 0) {
                /* board_from_fen returns non-zero on success in this engine;
                 * flip to == 0 to catch genuine failures. */
                if (++n_skip_fen <= 3)
                    fprintf(stderr,
                            "[SKIP] board_from_fen failed: '%s'\n",
                            examples[i].fen);
                continue;
            }
            Move best = SUP_MOVE_FROM_UCI(&b, examples[i].best_move);
            if (!best) {
                if (++n_skip_move <= 3)
                    fprintf(stderr,
                            "[SKIP] str_to_move failed: move='%s' fen='%s'\n",
                            examples[i].best_move, examples[i].fen);
                continue;
            }
            if (!is_legal(&b, best)) {
                if (++n_skip_legal <= 3)
                    fprintf(stderr,
                            "[SKIP] is_legal rejected: move='%s' fen='%s'\n",
                            examples[i].best_move, examples[i].fen);
                continue;
            }
            n_processed++;
            loss += sup_example_gradient(net, &b, best,
                                          grad_out, n_neg, margin, rng,
                                          hard_negs);
        }
        /* Bug 3 fix: report skip summary and normalise by n_processed, not
         * count, so the loss isn't diluted by silently dropped examples. */
        if (n_skip_fen + n_skip_move + n_skip_legal > 0)
            fprintf(stderr,
                    "[BATCH] processed=%d/%d  "
                    "skip_fen=%d  skip_move=%d  skip_legal=%d\n",
                    n_processed, count,
                    n_skip_fen, n_skip_move, n_skip_legal);
        return n_processed > 0 ? loss / (double)n_processed : 0.0;
    }

    /* Multi-threaded path */
    NNUEGrad     **tgrads  = malloc((size_t)nthreads * sizeof(NNUEGrad *));
    SupGradWorker *ctxs    = malloc((size_t)nthreads * sizeof(SupGradWorker));
    salmon_thread_t *threads = malloc((size_t)nthreads * sizeof(salmon_thread_t));
    bool            *started = calloc((size_t)nthreads, sizeof(bool));
    if (!tgrads || !ctxs || !threads || !started) {
        perror("sup_batch_gradient: malloc"); exit(1);
    }

    int slice = count / nthreads;
    for (int t = 0; t < nthreads; t++) {
        tgrads[t] = calloc(1, sizeof(NNUEGrad));
        if (!tgrads[t]) { perror("calloc"); exit(1); }
        ctxs[t].net          = net;
        ctxs[t].examples     = examples;
        ctxs[t].start        = t * slice;
        ctxs[t].end          = (t == nthreads - 1) ? count : (t + 1) * slice;
        ctxs[t].grad         = tgrads[t];
        ctxs[t].partial_loss = 0.0;
        ctxs[t].n_processed  = 0;
        ctxs[t].n_neg        = n_neg;
        ctxs[t].margin       = margin;
        ctxs[t].hard_negs    = hard_negs;
        /* Give each thread a distinct PRNG stream */
        *rng = *rng * 1664525u + 1013904223u;
        ctxs[t].rng = *rng ^ (unsigned int)(t * 2654435761u);
        if (salmon_thread_create(&threads[t], SALMON_SEARCH_STACK_BYTES,
                                 sup_grad_worker_fn, &ctxs[t]) == 0)
            started[t] = true;
        else
            sup_grad_worker_fn(&ctxs[t]);   /* run this slice on the calling thread */
    }

    double total_loss      = 0.0;
    int    total_processed = 0;
    for (int t = 0; t < nthreads; t++) {
        if (started[t]) salmon_thread_join(&threads[t]);
        sup_grad_add(grad_out, tgrads[t]);
        total_loss      += ctxs[t].partial_loss;
        total_processed += ctxs[t].n_processed;
        free(tgrads[t]);
    }
    free(threads); free(started); free(ctxs); free(tgrads);

    /* Bug 3 fix: normalise by examples that were actually processed */
    return total_processed > 0 ? total_loss / (double)total_processed : 0.0;
}

/* ══════════════════════════════════════════════════════════════════════════
 * §10  Training loop
 * ══════════════════════════════════════════════════════════════════════════ */

/*
 * Run the full supervised fine-tuning procedure.
 *
 * Splits off a validation set (fraction val_frac of the dataset, at least
 * 16 examples if available) BEFORE training; after every epoch the loss
 * on this held-out set is computed and reported as a VAL line, giving a
 * direct overfitting signal the original loop lacked.
 *
 * hard_negs toggles hard-negative mining in sup_example_gradient.
 *
 * Emits machine-readable progress lines to stdout in the format:
 *   PROGRESS step=N epoch=E loss=F lr=F
 *   EPOCH_DONE epoch=E avg_loss=F
 *   VAL epoch=E val_loss=F
 *   DONE total_steps=N final_loss=F
 *
 * These are parsed by supervised_tune.py.
 */
/* Forward declaration — defined after sup_train_loop. */
static double sup_batch_loss(const NNUENet *net,
                              const SupExample *examples, int count,
                              int n_neg, float margin, bool hard_negs,
                              unsigned int *rng);

void sup_train_loop(NNUENet *net, SupDataset *ds,
                    int epochs, int batch_size,
                    float lr_max, float lr_min,
                    int n_neg, float margin,
                    int nthreads, unsigned int seed,
                    int log_every,
                    bool hard_negs, float val_frac) {
    int total_steps = 0;
    double last_loss = 0.0;

    SupAdamState *adam = calloc(1, sizeof(SupAdamState));
    NNUEGrad     *grad = malloc(sizeof(NNUEGrad));
    if (!adam || !grad) { perror("sup_train_loop: alloc"); return; }

    /* ── Validation split ────────────────────────────────────────────
     * Reserve the last floor(count*val_frac) rows as validation and
     * train on the prefix. The one-time shuffle happens after the
     * banner so the printed seed is the caller's seed. */
    int n_val = (int)(ds->count * val_frac);
    if (n_val < 0) n_val = 0;
    if (n_val > 4096) n_val = 4096;
    if (ds->count - n_val < 64) n_val = 0;   /* tiny dataset: skip val */
    int n_train = ds->count - n_val;
    SupExample *train_rows = ds->rows;

    int total_epochs_steps = epochs * ((n_train + batch_size - 1) / batch_size);

    fprintf(stderr,
            "[Supervised] dataset=%d (train=%d val=%d)  epochs=%d  batch=%d  lr=%.1e→%.1e\n"
            "[Supervised] n_neg=%d  margin=%.3f  threads=%d  seed=%u\n"
            "[Supervised] hard-negs=%s  val-frac=%.2f\n",
            ds->count, n_train, n_val, epochs, batch_size,
            (double)lr_max, (double)lr_min,
            n_neg, (double)margin, nthreads, seed,
            hard_negs ? "ON" : "OFF", (double)val_frac);

    /* One-time full shuffle so the held-out tail is random. */
    sup_shuffle(ds, &seed);

    for (int ep = 1; ep <= epochs; ep++) {
        /* Shuffle the TRAIN portion only (rows [0, n_train)). */
        if (n_train > 1) {
            for (int i = n_train - 1; i > 0; i--) {
                seed = seed * 1664525u + 1013904223u;
                int j = (int)((seed >> 1) % (unsigned int)(i + 1));
                SupExample tmp = train_rows[i];
                train_rows[i]  = train_rows[j];
                train_rows[j]  = tmp;
            }
        }

        double epoch_loss = 0.0;
        int    n_batches  = 0;

        float lr = sup_cosine_lr(lr_max, lr_min, ep - 1, epochs);

        int n_steps = (n_train + batch_size - 1) / batch_size;
        for (int s = 0; s < n_steps; s++) {
            int batch_start = s * batch_size;
            int batch_end   = batch_start + batch_size;
            if (batch_end > n_train) batch_end = n_train;
            int cur_batch   = batch_end - batch_start;

            double loss = sup_batch_gradient(net,
                              train_rows + batch_start, cur_batch,
                              grad, nthreads, n_neg, margin, &seed,
                              hard_negs);

            /* Mean gradient, then clip */
            sup_grad_scale(grad, 1.0f / (float)cur_batch);
            sup_grad_clip(grad, SUP_GRAD_CLIP);

            sup_adam_update(net, grad, adam, lr);

            epoch_loss += loss;
            n_batches++;
            total_steps++;

            if (total_steps % log_every == 0) {
                printf("PROGRESS step=%d epoch=%d loss=%.8f lr=%.6e\n",
                       total_steps, ep, loss, (double)lr);
                fflush(stdout);
            }
        }

        double avg = n_batches > 0 ? epoch_loss / n_batches : 0.0;
        last_loss  = avg;
        printf("EPOCH_DONE epoch=%d avg_loss=%.8f\n", ep, avg);
        fflush(stdout);

        fprintf(stderr, "[Supervised] Epoch %3d/%d  avg_loss=%.8f  lr=%.3e\n",
                ep, epochs, avg, (double)lr);

        /* ── Validation loss on the held-out split (no gradients). ──── */
        if (n_val > 0) {
            unsigned int vseed = seed ^ 0x5A5A5A5Au;
            double val_loss = sup_batch_loss(net, ds->rows + n_train, n_val,
                                             n_neg, margin, hard_negs, &vseed);
            printf("VAL epoch=%d val_loss=%.8f\n", ep, val_loss);
            fflush(stdout);
            fprintf(stderr, "[Supervised] Epoch %3d/%d  val_loss=%.8f\n",
                    ep, epochs, val_loss);
        }

        /* Save checkpoint after every epoch */
        if (nnue_save(net, g_ckpt_out) == 0)
            fprintf(stderr, "[Supervised] Checkpoint saved → %s\n", g_ckpt_out);

        (void)total_epochs_steps; /* suppress warning */
    }

    printf("DONE total_steps=%d final_loss=%.8f\n", total_steps, last_loss);
    fflush(stdout);

    free(adam);
    free(grad);
}

/*
 * Loss-only evaluation of examples[0..count) — used for the held-out
 * validation split. No gradients are accumulated (sup_example_gradient
 * takes grad=NULL). Single-threaded: the val set is small (5% of data).
 */
static double sup_batch_loss(const NNUENet *net,
                              const SupExample *examples, int count,
                              int n_neg, float margin, bool hard_negs,
                              unsigned int *rng) {
    if (count <= 0) return 0.0;
    double loss = 0.0;
    int    n_processed = 0;
    Board b;
    for (int i = 0; i < count; i++) {
        if (SUP_BOARD_FROM_FEN(&b, examples[i].fen) == 0) continue;
        Move best = SUP_MOVE_FROM_UCI(&b, examples[i].best_move);
        if (!best || !is_legal(&b, best)) continue;
        n_processed++;
        loss += sup_example_gradient(net, &b, best, NULL,
                                      n_neg, margin, rng, hard_negs);
    }
    return n_processed > 0 ? loss / (double)n_processed : 0.0;
}

/* ══════════════════════════════════════════════════════════════════════════
 * §11  Entry point
 * ══════════════════════════════════════════════════════════════════════════ */

#ifdef SUPERVISED_STANDALONE

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --csv <path> [options]\n\n"
        "Options:\n"
        "  --csv      <path>   input CSV (fen,best_move columns required)\n"
        "  --ckpt-in  <path>   load initial weights from this file\n"
        "  --ckpt-out <path>   save weights here [nnue_sup.bin]\n"
        "  --epochs   <n>      training epochs [50]\n"
        "  --batch    <n>      minibatch size [64]\n"
        "  --lr       <f>      peak Adam LR [1e-3]\n"
        "  --lr-min   <f>      cosine-schedule floor LR [1e-5]\n"
        "  --n-neg    <n>      negatives trained against per example [7]\n"
        "  --margin   <f>      hinge margin in raw NNUE units [0.05]\n"
        "  --threads  <n>      gradient worker threads [1]\n"
        "  --seed     <n>      PRNG seed [42]\n"
        "  --log-every <n>     print progress every n steps [50]\n"
        "  --hard-negs <0|1>   train against the hardest negatives [1]\n"
        "  --val-frac <f>      held-out validation fraction [0.05]\n",
        prog);
}

int main(int argc, char **argv) {
    /* ── Parse CLI ──────────────────────────────────────────────────────── */
    for (int i = 1; i < argc; i++) {
#define NEEDS_ARG \
    if (i + 1 >= argc) { \
        fprintf(stderr, "error: %s requires an argument\n", argv[i]); \
        return 1; \
    }
        if      (!strcmp(argv[i], "--csv"))       { NEEDS_ARG; g_csv_path  = argv[++i]; }
        else if (!strcmp(argv[i], "--ckpt-in"))   { NEEDS_ARG; g_ckpt_in   = argv[++i]; }
        else if (!strcmp(argv[i], "--ckpt-out"))  { NEEDS_ARG; g_ckpt_out  = argv[++i]; }
        else if (!strcmp(argv[i], "--epochs"))    { NEEDS_ARG; g_epochs    = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--batch"))     { NEEDS_ARG; g_batch     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--lr"))        { NEEDS_ARG; g_lr_max    = (float)atof(argv[++i]); }
        else if (!strcmp(argv[i], "--lr-min"))    { NEEDS_ARG; g_lr_min    = (float)atof(argv[++i]); }
        else if (!strcmp(argv[i], "--n-neg"))     { NEEDS_ARG; g_n_neg     = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--margin"))    { NEEDS_ARG; g_margin    = (float)atof(argv[++i]); }
        else if (!strcmp(argv[i], "--threads"))   { NEEDS_ARG; g_threads   = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--seed"))      { NEEDS_ARG; g_seed      = (unsigned)atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--log-every")) { NEEDS_ARG; g_log_every = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--hard-negs"))  { NEEDS_ARG; g_hard_negs = atoi(argv[++i]) != 0; }
        else if (!strcmp(argv[i], "--val-frac"))   { NEEDS_ARG; g_val_frac = (float)atof(argv[++i]); }
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_usage(argv[0]); return 0;
        } else {
            fprintf(stderr, "error: unknown option '%s'\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
#undef NEEDS_ARG
    }

    if (!g_csv_path) {
        fprintf(stderr, "error: --csv is required\n");
        print_usage(argv[0]);
        return 1;
    }

    /* ── Engine initialisation ──────────────────────────────────────────── */
    bitboard_init();
    board_init();

    g_nnue = nnue_alloc();
    if (!g_nnue) {
        fprintf(stderr, "fatal: cannot allocate NNUENet (~%.0f MB)\n",
                (double)sizeof(NNUENet) / (1024.0 * 1024.0));
        return 1;
    }

    if (g_ckpt_in) {
        if (nnue_load(g_nnue, g_ckpt_in) == 0) {
            fprintf(stderr, "[Supervised] Loaded weights from '%s'\n", g_ckpt_in);
        } else {
            fprintf(stderr, "[Supervised] Could not load '%s' — using random init\n",
                    g_ckpt_in);
            nnue_init_random(g_nnue);
        }
    } else {
        fprintf(stderr, "[Supervised] No --ckpt-in; random weight initialisation\n");
        nnue_init_random(g_nnue);
    }

    /* ── Load dataset ───────────────────────────────────────────────────── */
    SupDataset *ds = sup_csv_load(g_csv_path);
    if (!ds || ds->count == 0) {
        fprintf(stderr, "fatal: empty or unreadable CSV '%s'\n", g_csv_path);
        nnue_free(g_nnue);
        return 1;
    }

    fprintf(stderr,
            "\nSalmon NNUE — Supervised Fine-Tuner\n"
            "  Architecture : FT %d→%d  L1→L2 %d→%d  output %d→1\n"
            "  Parameters   : %d\n"
            "  Output scale : %d\n"
            "  Margin (cp)  : ~%.0f\n\n",
            NNUE_FT_IN, NNUE_L1, NNUE_L2, NNUE_L3,
            NNUE_L3, NNUE_TOTAL_PARAMS, NNUE_OUTPUT_SCALE,
            (double)g_margin * NNUE_OUTPUT_SCALE);

    /* ── Train ──────────────────────────────────────────────────────────── */
    sup_train_loop(g_nnue, ds,
                   g_epochs, g_batch,
                   g_lr_max, g_lr_min,
                   g_n_neg, g_margin,
                   g_threads, g_seed,
                   g_log_every,
                   g_hard_negs, g_val_frac);

    sup_csv_free(ds);
    nnue_free(g_nnue);
    g_nnue = NULL;
    return 0;
}

#endif /* SUPERVISED_STANDALONE */