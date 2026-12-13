/*
 * tune.c — NNUE training via self-play reinforcement learning (AlphaZero-style)
 *
 * ════════════════════════════════════════════════════════════════════════
 * MEMORY BUDGET
 * ════════════════════════════════════════════════════════════════════════
 *
 *   NNUENet            ~185 MB
 *   AdamState          ~370 MB  (two NNUEGrad: m + v)
 *   Replay buffer      ~varies  (REPLAY_BUFFER_CAP × sizeof(TunePos))
 *   Per-thread grads   ~185 MB × g_num_threads  (during training)
 *
 *   Reduce g_num_threads or REPLAY_BUFFER_CAP on memory-constrained machines.
 *
 * ════════════════════════════════════════════════════════════════════════
 * ENVIRONMENT VARIABLES
 * ════════════════════════════════════════════════════════════════════════
 *
 *   TUNE_SEED=<n>        reproducible runs: seeds net init, self-play and
 *                        replay sampling (default: wall clock).
 *   TUNE_SPARSE_ADAM=1   update only the feature rows present in each batch.
 *                        Much faster per step, but a different optimiser:
 *                        rows outside the batch stop coasting on momentum.
 *   TUNE_REF_TRAIN=1     use the original dense reference training step.
 *
 *   tuna --selftest-train   checks the training step against the reference.
 *
 * ════════════════════════════════════════════════════════════════════════
 * DISTRIBUTED TRAINING HOOK
 * ════════════════════════════════════════════════════════════════════════
 *
 *   dist_allreduce_gradients() is a no-op.  Replace with MPI_Allreduce,
 *   NCCL AllReduce, or similar before the Adam step.
 *
 *   Example (MPI):
 *     MPI_Allreduce(MPI_IN_PLACE, (float*)g,
 *                   NNUE_TOTAL_PARAMS, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
 */

#include "nnue.h"
#include "bitboard.h"
#include "board.h"
#include "movegen.h"

#include <openblas/cblas.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "compat.h"
#include <time.h>

#ifndef M_PI
#  define M_PI 3.141592653589793238462643383279502884
#endif

/* ── Threading ───────────────────────────────────────────────────────── */
#define MAX_TUNE_THREADS 128
int g_num_threads = 1;

/* Portable, lock-free per-thread LCG PRNG. */
/* Base seed for all tuner randomness: $TUNE_SEED if set (reproducible runs,
 * benchmarks, A/B comparisons), otherwise the wall clock. */
static unsigned int tune_seed_base(void) {
    const char *e = getenv("TUNE_SEED");
    return e ? (unsigned int)strtoul(e, NULL, 10) : (unsigned int)time(NULL);
}

static inline int tune_rand(unsigned int *seed) {
    *seed = *seed * 1664525u + 1013904223u;
    return (int)((*seed >> 1) & 0x7fffffff);
}

/* ════════════════════════════════════════════════════════════════════════
 * Section 1 — Training hyper-parameters
 * ════════════════════════════════════════════════════════════════════════ */

#define ADAM_LR    1e-3f
#define ADAM_B1    0.9f
#define ADAM_B2    0.999f
#define ADAM_EPS   1e-8f

/*
 * Replay buffer capacity.  Acts as AlphaZero's "window of recent games".
 * Older positions are evicted as new ones arrive (ring buffer).
 *
 * Tune to your available RAM:
 *   1 M positions × ~300 B per TunePos  ≈  ~300 MB
 */
#define REPLAY_BUFFER_CAP  1000000

/*
 * WDL mixing coefficient λ ∈ [0, 1]:
 *   target = λ · σ(K · stored_search_score)  +  (1−λ) · game_result
 *
 *   λ = 0.0 → pure game result (classic AlphaZero)
 *   λ = 1.0 → pure search-score target (ignores outcomes entirely)
 *   λ = 0.5 → balanced blend (recommended; matches Lc0 / SF practice)
 *
 * Using the stored search score (not the network's live eval) gives a
 * fixed, lower-variance target that stabilises training.
 */
#define WDL_LAMBDA         0.5f

/*
 * Global L2-norm gradient clipping threshold.
 * Prevents exploding gradients during policy oscillations.
 */
#define GRAD_CLIP_NORM     1.0f

/*
 * Position filter: discard positions with |eval_white_cp| above this
 * threshold.  Extreme evaluations carry little information beyond the
 * game result; keeping them adds noise.
 *   2000 cp ≈ a clean extra queen — clearly decided.
 */
#define FILTER_EVAL_CP     2000

/* Sigmoid scaling constant — must match loss computation. */
static const double g_K = 1.13 / 400.0;

/* ════════════════════════════════════════════════════════════════════════
 * Section 2 — Adam optimiser state
 * ════════════════════════════════════════════════════════════════════════ */

typedef struct {
    NNUEGrad m;   /* first  moment (EMA of gradient)   */
    NNUEGrad v;   /* second moment (EMA of gradient²)  */
    int      t;   /* global step counter — MUST NOT reset between RL iters */
} AdamState;

/* ════════════════════════════════════════════════════════════════════════
 * Section 3 — Forward pass (activations cached for backprop)
 * ════════════════════════════════════════════════════════════════════════ */

/*
 * Naming convention:
 *   pre_*  — pre-activation (before SCReLU)
 *   h*     — post-activation (after SCReLU)
 */
typedef struct {
    float pre_stm[NNUE_L1];
    float pre_opp[NNUE_L1];
    float x[2 * NNUE_L1];    /* SCReLU(pre_stm) ‖ SCReLU(pre_opp) */
    float pre_h1[NNUE_L2];
    float h1    [NNUE_L2];
    float pre_h2[NNUE_L3];
    float h2    [NNUE_L3];
    float out;

    int stm_feats[32];
    int opp_feats[32];
    int n_stm, n_opp;
    int stm;
} NNUEFwdCache;

static inline float screlu_f(float x) {
    float c = x < 0.0f ? 0.0f : x > 1.0f ? 1.0f : x;
    return c * c;
}

/*
 * Derivative of SCReLU w.r.t. the pre-activation z:
 *   d/dz [clamp(z,0,1)²] = 2z   for z ∈ (0, 1), else 0.
 */
static inline float dscrelu(float z) {
    return (z > 0.0f && z < 1.0f) ? 2.0f * z : 0.0f;
}

/*
 * Forward pass storing all intermediate activations for backprop.
 *
 * The feature transformer (sparse) is hand-rolled — there are only ~30
 * active rows per perspective so BLAS overhead would dominate.
 *
 * The dense hidden layers use cblas_sgemv:
 *   Weight layout: net->l1_weight[in_idx][out_idx]  →  (2·L1 × L2) row-major.
 *   We compute:  pre_h = bias + W^T · x
 *   In BLAS terms: CblasTrans sgemv with M=2·L1, N=L2.
 */
static float nnue_forward_train(const NNUENet *net, const Board *b,
                                NNUEFwdCache *c) {
    c->stm = b->side;

    c->n_stm = nnue_get_features(b, c->stm,     c->stm_feats);
    c->n_opp = nnue_get_features(b, c->stm ^ 1, c->opp_feats);

    /* Feature transformer — sparse accumulation.
     * nnue_ft_add_row is AVX2-vectorised (8-wide) — the scalar loop it
     * replaces was the largest non-BLAS cost in this forward pass. */
    memcpy(c->pre_stm, net->ft_bias, NNUE_L1 * sizeof(float));
    memcpy(c->pre_opp, net->ft_bias, NNUE_L1 * sizeof(float));
    for (int i = 0; i < c->n_stm; i++)
        nnue_ft_add_row(c->pre_stm, net->ft_weight[c->stm_feats[i]]);
    for (int i = 0; i < c->n_opp; i++)
        nnue_ft_add_row(c->pre_opp, net->ft_weight[c->opp_feats[i]]);

    /* SCReLU + concatenate → x */
    for (int k = 0; k < NNUE_L1; k++) {
        c->x[k]           = screlu_f(c->pre_stm[k]);
        c->x[NNUE_L1 + k] = screlu_f(c->pre_opp[k]);
    }

    /*
     * Hidden layer 1: pre_h1 = l1_bias + l1_weight^T · x
     *
     * l1_weight is (2·NNUE_L1 × NNUE_L2) row-major (outer dim = input).
     * CblasTrans gives us the matrix-vector product transposed:
     *   y[j] += Σ_k  A[k][j] · x[k]    (j: output, k: input)
     */
    memcpy(c->pre_h1, net->l1_bias, NNUE_L2 * sizeof(float));
    cblas_sgemv(CblasRowMajor, CblasTrans,
                2 * NNUE_L1, NNUE_L2,
                1.0f, (const float *)net->l1_weight, NNUE_L2,
                c->x, 1,
                1.0f, c->pre_h1, 1);
    for (int j = 0; j < NNUE_L2; j++) c->h1[j] = screlu_f(c->pre_h1[j]);

    /* Hidden layer 2: pre_h2 = l2_bias + l2_weight^T · h1 */
    memcpy(c->pre_h2, net->l2_bias, NNUE_L3 * sizeof(float));
    cblas_sgemv(CblasRowMajor, CblasTrans,
                NNUE_L2, NNUE_L3,
                1.0f, (const float *)net->l2_weight, NNUE_L3,
                c->h1, 1,
                1.0f, c->pre_h2, 1);
    for (int j = 0; j < NNUE_L3; j++) c->h2[j] = screlu_f(c->pre_h2[j]);

    /* Output layer: simple dot product (L3 = 32; BLAS overhead not worth it) */
    float out = net->l3_bias;
    for (int j = 0; j < NNUE_L3; j++) out += net->l3_weight[j] * c->h2[j];
    c->out = out;
    return out;
}

/* ════════════════════════════════════════════════════════════════════════
 * Section 4 — Backward pass (BLAS-accelerated dense layers)
 * ════════════════════════════════════════════════════════════════════════ */

/*
 * Accumulates gradients into *grad (does NOT zero it; caller manages zeroing).
 * dL_d_out: ∂L/∂(raw_network_output), STM perspective, sign-adjusted by caller.
 *
 * Weight gradient pattern (cblas_sger outer product):
 *   ∂L/∂W[k][j] = ∂L/∂(pre_h)[j] · input[k]
 *   → sger: A += α · x · y^T  (A is M×N, x length M, y length N)
 *
 * Input gradient pattern (cblas_sgemv no-trans):
 *   ∂L/∂(input[k]) = Σ_j  W[k][j] · ∂L/∂(pre_h)[j]
 *   → sgemv CblasNoTrans: y = A·x  (A is M×N, x length N, y length M)
 */
static void nnue_backward_train(const NNUENet *net, const NNUEFwdCache *c,
                                float dL_d_out, NNUEGrad *grad) {

    /* ── Output layer ─────────────────────────────────────────────────── */
    grad->l3_bias += dL_d_out;
    for (int j = 0; j < NNUE_L3; j++)
        grad->l3_weight[j] += dL_d_out * c->h2[j];

    /* ── Layer 2 backward ────────────────────────────────────────────── */
    /* d(pre_h2[j]) = dL_d_out · l3_weight[j] · dscrelu(pre_h2[j]) */
    float d_pre_h2[NNUE_L3];
    for (int j = 0; j < NNUE_L3; j++)
        d_pre_h2[j] = dL_d_out * net->l3_weight[j] * dscrelu(c->pre_h2[j]);

    /* L2 bias gradient */
    for (int j = 0; j < NNUE_L3; j++) grad->l2_bias[j] += d_pre_h2[j];

    /* L2 weight gradient: grad->l2_weight[k][j] += d_pre_h2[j] · h1[k]
     * = outer product h1 ⊗ d_pre_h2  (sger: A[k][j] += x[k]·y[j]) */
    cblas_sger(CblasRowMajor,
               NNUE_L2, NNUE_L3,
               1.0f, c->h1, 1, d_pre_h2, 1,
               (float *)grad->l2_weight, NNUE_L3);

    /* d_h1[k] = Σ_j  d_pre_h2[j] · l2_weight[k][j]
     * = l2_weight (no-trans) · d_pre_h2  (sgemv CblasNoTrans) */
    float d_h1[NNUE_L2];
    memset(d_h1, 0, sizeof d_h1);
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                NNUE_L2, NNUE_L3,
                1.0f, (const float *)net->l2_weight, NNUE_L3,
                d_pre_h2, 1,
                1.0f, d_h1, 1);

    /* ── Layer 1 backward ────────────────────────────────────────────── */
    float d_pre_h1[NNUE_L2];
    for (int j = 0; j < NNUE_L2; j++)
        d_pre_h1[j] = d_h1[j] * dscrelu(c->pre_h1[j]);

    /* L1 bias gradient */
    for (int j = 0; j < NNUE_L2; j++) grad->l1_bias[j] += d_pre_h1[j];

    /* L1 weight gradient: sger outer product */
    cblas_sger(CblasRowMajor,
               2 * NNUE_L1, NNUE_L2,
               1.0f, c->x, 1, d_pre_h1, 1,
               (float *)grad->l1_weight, NNUE_L2);

    /* d_x[k] = Σ_j  d_pre_h1[j] · l1_weight[k][j]
     * = l1_weight (no-trans) · d_pre_h1 */
    float d_x[2 * NNUE_L1];
    memset(d_x, 0, sizeof d_x);
    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                2 * NNUE_L1, NNUE_L2,
                1.0f, (const float *)net->l1_weight, NNUE_L2,
                d_pre_h1, 1,
                1.0f, d_x, 1);

    /* ── Feature transformer — STM accumulator ────────────────────────── */
    for (int k = 0; k < NNUE_L1; k++) {
        float d_acc_stm = d_x[k] * dscrelu(c->pre_stm[k]);
        grad->ft_bias[k] += d_acc_stm;
        for (int i = 0; i < c->n_stm; i++)
            grad->ft_weight[c->stm_feats[i]][k] += d_acc_stm;
    }

    /* ── Feature transformer — OPP accumulator ────────────────────────── */
    for (int k = 0; k < NNUE_L1; k++) {
        float d_acc_opp = d_x[NNUE_L1 + k] * dscrelu(c->pre_opp[k]);
        grad->ft_bias[k] += d_acc_opp;
        for (int i = 0; i < c->n_opp; i++)
            grad->ft_weight[c->opp_feats[i]][k] += d_acc_opp;
    }
}

/* ════════════════════════════════════════════════════════════════════════
 * Section 5 — Gradient utilities
 * ════════════════════════════════════════════════════════════════════════ */

static inline void zero_grad(NNUEGrad *g) { memset(g, 0, sizeof *g); }

static void add_grad(NNUEGrad *dst, const NNUEGrad *src) {
    float       *d = (float *)dst;
    const float *s = (const float *)src;
    for (int i = 0; i < NNUE_TOTAL_PARAMS; i++) d[i] += s[i];
}

static void scale_grad(NNUEGrad *g, float scale) {
    float *p = (float *)g;
    for (int i = 0; i < NNUE_TOTAL_PARAMS; i++) p[i] *= scale;
}

/*
 * Global L2 norm of the gradient vector.
 * Computed in double to avoid catastrophic cancellation with large flat32 vectors.
 */
static float grad_l2_norm(const NNUEGrad *g) {
    const float *p = (const float *)g;
    double sum = 0.0;
    for (int i = 0; i < NNUE_TOTAL_PARAMS; i++)
        sum += (double)p[i] * (double)p[i];
    return (float)sqrt(sum);
}

/*
 * Clip gradient to a maximum global L2 norm.
 * If the norm exceeds max_norm, all elements are scaled uniformly.
 * This preserves gradient direction while bounding its magnitude.
 */
static void clip_grad(NNUEGrad *g, float max_norm) {
    float norm = grad_l2_norm(g);
    if (norm > max_norm)
        scale_grad(g, max_norm / (norm + 1e-8f));
}

/* ── Adam update ─────────────────────────────────────────────────────── */

static void adam_update_array(float *w, const float *g, float *m, float *v,
                               int n, float lr, float b1, float b2,
                               float eps, float bc1, float bc2) {
    for (int i = 0; i < n; i++) {
        m[i] = b1 * m[i] + (1.0f - b1) * g[i];
        v[i] = b2 * v[i] + (1.0f - b2) * g[i] * g[i];
        float m_hat = m[i] / bc1;
        float v_hat = v[i] / bc2;
        w[i] -= lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

static void adam_update(NNUENet *net, const NNUEGrad *grad, AdamState *state,
                        float lr, float b1, float b2, float eps) {
    state->t++;
    float bc1 = 1.0f - powf(b1, (float)state->t);
    float bc2 = 1.0f - powf(b2, (float)state->t);

#define ADAM(field, n) \
    adam_update_array( \
        (float *)&net->field,     (const float *)&grad->field, \
        (float *)&state->m.field, (float *)&state->v.field,    \
        (n), lr, b1, b2, eps, bc1, bc2)

    ADAM(ft_weight, NNUE_FT_IN * NNUE_L1);
    ADAM(ft_bias,   NNUE_L1);
    ADAM(l1_weight, 2 * NNUE_L1 * NNUE_L2);
    ADAM(l1_bias,   NNUE_L2);
    ADAM(l2_weight, NNUE_L2 * NNUE_L3);
    ADAM(l2_bias,   NNUE_L3);
    ADAM(l3_weight, NNUE_L3);
    ADAM(l3_bias,   1);
#undef ADAM

    /*
     * FT weight clipping: bounds follow common NNUE practice.
     * Prevents accumulators growing unboundedly in early training.
     */
    float *ft = (float *)net->ft_weight;
    for (int i = 0; i < NNUE_FT_IN * NNUE_L1; i++) {
        if (ft[i] >  2.0f) ft[i] =  2.0f;
        if (ft[i] < -2.0f) ft[i] = -2.0f;
    }
}

/*
 * Cosine learning-rate schedule.
 *   iter: 0-indexed (0 .. total_iters-1)
 *   Returns a value in [lr_min, lr_max].
 */
float cosine_lr(float lr_max, float lr_min, int iter, int total_iters) {
    if (total_iters <= 1) return lr_max;
    float t = (float)iter / (float)(total_iters - 1);
    return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + cosf((float)M_PI * t));
}

/* ════════════════════════════════════════════════════════════════════════
 * Section 6 — Multithreaded gradient accumulation
 * ════════════════════════════════════════════════════════════════════════ */

/*
 * TunePos stores the board, the game outcome, AND the search score at the
 * time the position was generated.  The stored score is used as the "eval"
 * component of the WDL-mixed target, giving a stable reference that does
 * not change as the network evolves during training.
 */
typedef struct {
    Board  board;
    double result;    /* game outcome, white-relative: 1.0 / 0.5 / 0.0    */
    int    score_cp;  /* STM evaluation at search depth, in centipawns     */
} TunePos;

typedef struct {
    const NNUENet *net;
    const TunePos *positions;
    int            start;
    int            end;
    NNUEGrad      *grad;
    double         partial_err;
    float          wdl_lambda;
} GradWorkerCtx;

static double g_sigmoid_K = 1.13 / 400.0;

static inline double sigmoid_scaled(double cp) {
    return 1.0 / (1.0 + exp(-g_sigmoid_K * cp));
}

static void *grad_worker_fn(void *arg) {
    GradWorkerCtx *ctx     = (GradWorkerCtx *)arg;
    const TunePos *pos_arr = ctx->positions;
    double         err     = 0.0;
    float          lambda  = ctx->wdl_lambda;

    for (int i = ctx->start; i < ctx->end; i++) {
        const TunePos *pos = &pos_arr[i];

        NNUEFwdCache cache;
        float raw_eval_stm = nnue_forward_train(ctx->net, &pos->board, &cache);

        double eval_stm_scaled = (double)raw_eval_stm * NNUE_OUTPUT_SCALE;
        double eval_white_cp   = (pos->board.side == WHITE)
                                     ?  eval_stm_scaled
                                     : -eval_stm_scaled;

        /* Network's current prediction (white-relative sigmoid) */
        double sigma = sigmoid_scaled(eval_white_cp);

        /*
         * True WDL-mixed target using the STORED search score.
         *
         * Unlike the original code (which mixed with sigma, the network's
         * own live output), we mix with the sigmoid of the search score
         * recorded at self-play time.  This provides a fixed, stable target
         * that is independent of the current network weights.
         *
         * stored_eval_white: the search score in centipawns, white-relative.
         * sigma_stored:      sigmoid(K · stored_eval_white) — fixed per position.
         *
         *   target = λ · sigma_stored  +  (1−λ) · game_result
         *
         * At λ=0.5: half the signal comes from the (fixed) search score that
         * generated the position; half from the actual game outcome.
         */
        double stored_eval_white = (pos->board.side == WHITE)
                                       ?  (double)pos->score_cp
                                       : -(double)pos->score_cp;
        double sigma_stored = sigmoid_scaled(stored_eval_white);
        double target       = (double)lambda * sigma_stored
                            + (1.0 - (double)lambda) * pos->result;

        double d   = sigma - target;
        err       += d * d;

        /* ∂L/∂(eval_white_cp) */
        double dL_d_eval_white = 2.0 * d * sigma * (1.0 - sigma) * g_sigmoid_K;

        /* Chain back through the STM perspective sign and output scale */
        float dL_d_raw_stm = (float)(
            (pos->board.side == WHITE ? dL_d_eval_white : -dL_d_eval_white)
            * NNUE_OUTPUT_SCALE);

        nnue_backward_train(ctx->net, &cache, dL_d_raw_stm, ctx->grad);
    }

    ctx->partial_err = err;
    return NULL;
}

/*
 * ── Distributed training hook ─────────────────────────────────────────
 * No-op in single-machine mode.  Replace with an allreduce for multi-node:
 *   MPI:   MPI_Allreduce(MPI_IN_PLACE, (float*)g, NNUE_TOTAL_PARAMS,
 *                        MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
 *   NCCL:  ncclAllReduce((float*)g, (float*)g, NNUE_TOTAL_PARAMS,
 *                        ncclFloat, ncclSum, comm, stream);
 */
static void dist_allreduce_gradients(NNUEGrad *g) { (void)g; }

/*
 * Compute gradients over positions[0..count) in parallel.
 * Returns mean squared error.  Gradient is the SUM (caller divides by batch).
 */
static double compute_gradients_mt(const NNUENet *net, const TunePos *positions,
                                   int count, NNUEGrad *grad_out,
                                   int nthreads, float wdl_lambda) {
    if (count <= 0) return 0.0;
    if (nthreads > count) nthreads = count;
    if (nthreads < 1)     nthreads = 1;

    NNUEGrad     **tgrads  = malloc((size_t)nthreads * sizeof(NNUEGrad *));
    GradWorkerCtx *ctxs    = malloc((size_t)nthreads * sizeof(GradWorkerCtx));
    salmon_thread_t *threads = malloc((size_t)nthreads * sizeof(salmon_thread_t));
    bool            *started = calloc((size_t)nthreads, sizeof(bool));
    if (!tgrads || !ctxs || !threads || !started) { perror("compute_gradients_mt"); exit(1); }

    int slice = count / nthreads;
    for (int t = 0; t < nthreads; t++) {
        tgrads[t] = calloc(1, sizeof(NNUEGrad));
        if (!tgrads[t]) { perror("calloc grad"); exit(1); }

        ctxs[t].net         = net;
        ctxs[t].positions   = positions;
        ctxs[t].start       = t * slice;
        ctxs[t].end         = (t == nthreads - 1) ? count : (t + 1) * slice;
        ctxs[t].grad        = tgrads[t];
        ctxs[t].partial_err = 0.0;
        ctxs[t].wdl_lambda  = wdl_lambda;

        if (salmon_thread_create(&threads[t], SALMON_SEARCH_STACK_BYTES,
                                 grad_worker_fn, &ctxs[t]) == 0)
            started[t] = true;
        else
            grad_worker_fn(&ctxs[t]);   /* run this slice on the calling thread */
    }

    zero_grad(grad_out);
    double total_err = 0.0;
    for (int t = 0; t < nthreads; t++) {
        if (started[t]) salmon_thread_join(&threads[t]);
        add_grad(grad_out, tgrads[t]);
        total_err += ctxs[t].partial_err;
        free(tgrads[t]);
    }
    free(threads); free(started); free(ctxs); free(tgrads);

    dist_allreduce_gradients(grad_out);

    return total_err / (double)count;
}

/* ════════════════════════════════════════════════════════════════════════
 * Section 6b — Sparse, row-partitioned training step
 *
 * The reference step (compute_gradients_mt + scale/clip + adam_update) works
 * on the whole 46 M-parameter gradient every mini-batch: it allocates and
 * zeroes a 184 MB gradient per thread, sums them, scales, takes an L2 norm,
 * clips, runs Adam over every parameter and clamps every weight.  A batch of
 * 1024 positions only touches a fraction of the 45 056 feature-transformer
 * rows, so almost all of that is wasted memory traffic (it dominated
 * training time by a wide margin).
 *
 * This step keeps the maths and restructures the work:
 *
 *   Phase 1  (parallel over positions)  forward, loss, and backward through
 *            the DENSE layers only.  Produces, per position, the gradient
 *            w.r.t. the two accumulators (d_stm / d_opp) and the active
 *            feature lists; small-layer gradients go to small per-thread
 *            buffers.
 *   Phase 2  (parallel over feature ROWS)  thread t owns rows with
 *            row % T == t and scatter-adds d_stm / d_opp into them with a
 *            vectorised row add.  No two threads ever write the same row, so
 *            there are no atomics and no per-thread 184 MB gradient copies.
 *   Phase 3  clip norm and Adam, only over rows touched by this batch, then
 *            re-zero exactly those rows.
 *
 * Adam on the FT rows is exact by default (untouched rows still decay their
 * moments and drift by momentum, identical to the reference step, just done
 * in parallel with fewer passes).  TUNE_SPARSE_ADAM=1 selects "sparse" Adam:
 * rows not in the batch keep their moments and weights, as in PyTorch's
 * SparseAdam / LazyAdam — far cheaper, but a different (slower-per-step)
 * optimiser.
 * ════════════════════════════════════════════════════════════════════════ */

typedef struct {                       /* every parameter except ft_weight */
    float ft_bias  [NNUE_L1];
    float l1_weight[2 * NNUE_L1][NNUE_L2];
    float l1_bias  [NNUE_L2];
    float l2_weight[NNUE_L2][NNUE_L3];
    float l2_bias  [NNUE_L3];
    float l3_weight[NNUE_L3];
    float l3_bias;
} SmallGrad;

#define SG_FLOATS ((int)(sizeof(SmallGrad) / sizeof(float)))

/* Forward + loss + dL/d(raw STM output) for one position — shared by the
 * reference gradient worker and the sparse step. */
static inline float position_loss_grad(const NNUENet *net, const TunePos *pos,
                                       float lambda, NNUEFwdCache *cache,
                                       double *err_acc) {
    float raw_eval_stm = nnue_forward_train(net, &pos->board, cache);

    double eval_stm_scaled = (double)raw_eval_stm * NNUE_OUTPUT_SCALE;
    double eval_white_cp   = (pos->board.side == WHITE) ?  eval_stm_scaled
                                                        : -eval_stm_scaled;
    double sigma = sigmoid_scaled(eval_white_cp);

    double stored_eval_white = (pos->board.side == WHITE) ?  (double)pos->score_cp
                                                          : -(double)pos->score_cp;
    double sigma_stored = sigmoid_scaled(stored_eval_white);
    double target       = (double)lambda * sigma_stored
                        + (1.0 - (double)lambda) * pos->result;

    double d = sigma - target;
    *err_acc += d * d;

    double dL_d_eval_white = 2.0 * d * sigma * (1.0 - sigma) * g_sigmoid_K;
    return (float)((pos->board.side == WHITE ? dL_d_eval_white : -dL_d_eval_white)
                   * NNUE_OUTPUT_SCALE);
}

/* Backward through the dense layers.  Same maths as nnue_backward_train, but
 * (a) writes into the small gradient and (b) STOPS at the accumulators,
 * returning d(acc) for each side instead of scattering into ft_weight. */
static void nnue_backward_dense(const NNUENet *net, const NNUEFwdCache *c,
                                float dL_d_out, SmallGrad *grad,
                                float *d_acc_stm, float *d_acc_opp) {
    grad->l3_bias += dL_d_out;
    for (int j = 0; j < NNUE_L3; j++)
        grad->l3_weight[j] += dL_d_out * c->h2[j];

    float d_pre_h2[NNUE_L3];
    for (int j = 0; j < NNUE_L3; j++)
        d_pre_h2[j] = dL_d_out * net->l3_weight[j] * dscrelu(c->pre_h2[j]);
    for (int j = 0; j < NNUE_L3; j++) grad->l2_bias[j] += d_pre_h2[j];

    cblas_sger(CblasRowMajor, NNUE_L2, NNUE_L3, 1.0f, c->h1, 1, d_pre_h2, 1,
               (float *)grad->l2_weight, NNUE_L3);

    float d_h1[NNUE_L2];
    memset(d_h1, 0, sizeof d_h1);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, NNUE_L2, NNUE_L3, 1.0f,
                (const float *)net->l2_weight, NNUE_L3, d_pre_h2, 1, 1.0f, d_h1, 1);

    float d_pre_h1[NNUE_L2];
    for (int j = 0; j < NNUE_L2; j++)
        d_pre_h1[j] = d_h1[j] * dscrelu(c->pre_h1[j]);
    for (int j = 0; j < NNUE_L2; j++) grad->l1_bias[j] += d_pre_h1[j];

    cblas_sger(CblasRowMajor, 2 * NNUE_L1, NNUE_L2, 1.0f, c->x, 1, d_pre_h1, 1,
               (float *)grad->l1_weight, NNUE_L2);

    float d_x[2 * NNUE_L1];
    memset(d_x, 0, sizeof d_x);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, 2 * NNUE_L1, NNUE_L2, 1.0f,
                (const float *)net->l1_weight, NNUE_L2, d_pre_h1, 1, 1.0f, d_x, 1);

    for (int k = 0; k < NNUE_L1; k++) {
        d_acc_stm[k] = d_x[k] * dscrelu(c->pre_stm[k]);
        grad->ft_bias[k] += d_acc_stm[k];
    }
    for (int k = 0; k < NNUE_L1; k++) {
        d_acc_opp[k] = d_x[NNUE_L1 + k] * dscrelu(c->pre_opp[k]);
        grad->ft_bias[k] += d_acc_opp[k];
    }
}

/* ── tiny fork/join helper ─────────────────────────────────────────── */
typedef void (*ParFn)(void *ctx, int tid);
typedef struct { ParFn fn; void *ctx; int tid; } ParTask;

static void *par_trampoline(void *a) {
    ParTask *t = (ParTask *)a;
    t->fn(t->ctx, t->tid);
    return NULL;
}

static void par_run(int nt, ParFn fn, void *ctx) {
    if (nt <= 1) { fn(ctx, 0); return; }
    ParTask         tasks[MAX_TUNE_THREADS];
    salmon_thread_t th   [MAX_TUNE_THREADS];
    bool            up   [MAX_TUNE_THREADS] = {false};
    for (int t = 1; t < nt; t++) {
        tasks[t] = (ParTask){ fn, ctx, t };
        up[t] = salmon_thread_create(&th[t], SALMON_SEARCH_STACK_BYTES,
                                     par_trampoline, &tasks[t]) == 0;
    }
    fn(ctx, 0);
    for (int t = 1; t < nt; t++) {
        if (up[t]) salmon_thread_join(&th[t]);
        else       fn(ctx, t);          /* could not spawn: run its share here */
    }
}

/* ── workspace ─────────────────────────────────────────────────────── */
typedef struct {
    int         nt, batch;
    float     (*G)[NNUE_L1];           /* FT gradient rows; zero outside `touched` */
    uint8_t    *seen;                  /* [NNUE_FT_IN] row touched this step       */
    int       **touched;               /* per thread: rows it owns & touched       */
    int        *n_touched;
    SmallGrad **sg;                    /* per thread                               */
    SmallGrad  *sg_total;
    float      *d_stm, *d_opp;         /* [batch][NNUE_L1]                         */
    int        *f_stm, *f_opp;         /* [batch][32]                              */
    int        *n_stm, *n_opp;         /* [batch]                                  */
    double     *err, *nrm;             /* per thread                               */
} TrainWS;

static TrainWS *g_ws = NULL;

static void trainws_free(TrainWS *w) {
    if (!w) return;
    free(w->G); free(w->seen);
    for (int t = 0; t < w->nt; t++) { free(w->touched[t]); free(w->sg[t]); }
    free(w->touched); free(w->n_touched); free(w->sg); free(w->sg_total);
    free(w->d_stm); free(w->d_opp); free(w->f_stm); free(w->f_opp);
    free(w->n_stm); free(w->n_opp); free(w->err); free(w->nrm);
    free(w);
}

static TrainWS *trainws_get(int nt, int batch) {
    if (nt < 1) nt = 1;
    if (nt > MAX_TUNE_THREADS) nt = MAX_TUNE_THREADS;
    if (g_ws && g_ws->nt == nt && g_ws->batch >= batch) return g_ws;
    trainws_free(g_ws);
    TrainWS *w = calloc(1, sizeof *w);
    if (!w) { perror("trainws"); exit(1); }
    w->nt = nt; w->batch = batch;
    /* calloc: pages are only committed when a row is first written. */
    w->G         = calloc((size_t)NNUE_FT_IN, sizeof *w->G);
    w->seen      = calloc(NNUE_FT_IN, 1);
    w->touched   = calloc((size_t)nt, sizeof *w->touched);
    w->n_touched = calloc((size_t)nt, sizeof(int));
    w->sg        = calloc((size_t)nt, sizeof *w->sg);
    w->sg_total  = calloc(1, sizeof(SmallGrad));
    w->d_stm     = malloc((size_t)batch * NNUE_L1 * sizeof(float));
    w->d_opp     = malloc((size_t)batch * NNUE_L1 * sizeof(float));
    w->f_stm     = malloc((size_t)batch * 32 * sizeof(int));
    w->f_opp     = malloc((size_t)batch * 32 * sizeof(int));
    w->n_stm     = malloc((size_t)batch * sizeof(int));
    w->n_opp     = malloc((size_t)batch * sizeof(int));
    w->err       = calloc((size_t)nt, sizeof(double));
    w->nrm       = calloc((size_t)nt, sizeof(double));
    bool ok = w->G && w->seen && w->touched && w->n_touched && w->sg && w->sg_total
           && w->d_stm && w->d_opp && w->f_stm && w->f_opp && w->n_stm && w->n_opp
           && w->err && w->nrm;
    for (int t = 0; ok && t < nt; t++) {
        w->touched[t] = malloc(NNUE_FT_IN * sizeof(int));
        w->sg[t]      = calloc(1, sizeof(SmallGrad));
        ok = w->touched[t] && w->sg[t];
    }
    if (!ok) { fprintf(stderr, "trainws: out of memory\n"); exit(1); }
    g_ws = w;
    return w;
}

/* ── one Adam element (identical arithmetic to adam_update_array) ──── */
static inline void adam_elem(float *w, float g, float *m, float *v,
                             float lr, float b1, float b2, float eps,
                             float bc1, float bc2) {
    float mm = b1 * *m + (1.0f - b1) * g;
    float vv = b2 * *v + (1.0f - b2) * g * g;
    *m = mm; *v = vv;
    float m_hat = mm / bc1;
    float v_hat = vv / bc2;
    *w -= lr * m_hat / (sqrtf(v_hat) + eps);
}

typedef struct {
    TrainWS       *ws;
    NNUENet       *net;
    AdamState     *adam;
    const TunePos **pp;
    int            B;
    float          lambda, lr, inv_b, clip_factor, bc1, bc2;
    bool           dense_adam;
} StepCtx;

/* Phase 1: per-position forward/backward through the dense layers. */
static void step_phase1(void *vc, int tid) {
    StepCtx *c = (StepCtx *)vc;
    TrainWS *w = c->ws;
    int slice = c->B / w->nt;
    int s = tid * slice, e = (tid == w->nt - 1) ? c->B : s + slice;
    double err = 0.0;
    for (int p = s; p < e; p++) {
        NNUEFwdCache cache;
        float dL = position_loss_grad(c->net, c->pp[p], c->lambda, &cache, &err);
        w->n_stm[p] = cache.n_stm;
        w->n_opp[p] = cache.n_opp;
        memcpy(&w->f_stm[(size_t)p * 32], cache.stm_feats, sizeof(int) * (size_t)cache.n_stm);
        memcpy(&w->f_opp[(size_t)p * 32], cache.opp_feats, sizeof(int) * (size_t)cache.n_opp);
        nnue_backward_dense(c->net, &cache, dL, w->sg[tid],
                            &w->d_stm[(size_t)p * NNUE_L1],
                            &w->d_opp[(size_t)p * NNUE_L1]);
    }
    w->err[tid] = err;
}

/* Phase 2: row-owner scatter of d_acc into the FT gradient.
 * Thread `tid` owns the rows with (row % nt == tid); every thread scans the
 * whole batch's feature lists (cheap: B × ~62 ints) and only acts on its own
 * rows, so no two threads ever touch the same row. */
static void step_phase2(void *vc, int tid) {
    StepCtx *c = (StepCtx *)vc;
    TrainWS *w = c->ws;
    const unsigned nt  = (unsigned)w->nt;
    const unsigned me  = (unsigned)tid;
    int  n    = 0;
    int *list = w->touched[tid];

    for (int p = 0; p < c->B; p++) {
        const float *ds = &w->d_stm[(size_t)p * NNUE_L1];
        const float *dp = &w->d_opp[(size_t)p * NNUE_L1];
        const int   *fs = &w->f_stm[(size_t)p * 32];
        const int   *fo = &w->f_opp[(size_t)p * 32];
        for (int i = 0; i < w->n_stm[p]; i++) {
            int f = fs[i];
            if ((unsigned)f % nt != me) continue;
            if (!w->seen[f]) { w->seen[f] = 1; list[n++] = f; }
            nnue_ft_add_row(w->G[f], ds);
        }
        for (int i = 0; i < w->n_opp[p]; i++) {
            int f = fo[i];
            if ((unsigned)f % nt != me) continue;
            if (!w->seen[f]) { w->seen[f] = 1; list[n++] = f; }
            nnue_ft_add_row(w->G[f], dp);
        }
    }
    w->n_touched[tid] = n;
}

/* Phase 3a: partial squared L2 norm (of the 1/B-scaled gradient) over the
 * rows this thread touched. */
static void step_phase3_norm(void *vc, int tid) {
    StepCtx *c = (StepCtx *)vc;
    TrainWS *w = c->ws;
    double sum = 0.0;
    for (int i = 0; i < w->n_touched[tid]; i++) {
        const float *g = w->G[w->touched[tid][i]];
        for (int k = 0; k < NNUE_L1; k++) {
            float v = g[k] * c->inv_b;
            sum += (double)v * (double)v;
        }
    }
    w->nrm[tid] = sum;
}

/* Phase 3b: Adam (+ weight clamp) on FT rows, then re-zero the gradient. */
static void step_phase3_adam(void *vc, int tid) {
    StepCtx *c = (StepCtx *)vc;
    TrainWS *w = c->ws;
    NNUENet *net = c->net;
    AdamState *ad = c->adam;
    const float b1 = ADAM_B1, b2 = ADAM_B2, eps = ADAM_EPS;

    if (!c->dense_adam) {
        for (int i = 0; i < w->n_touched[tid]; i++) {
            int r = w->touched[tid][i];
            float *g = w->G[r], *wt = net->ft_weight[r];
            float *m = ad->m.ft_weight[r], *v = ad->v.ft_weight[r];
            for (int k = 0; k < NNUE_L1; k++) {
                float gk = g[k] * c->inv_b;
                gk *= c->clip_factor;                 /* 1.0f when not clipped */
                adam_elem(&wt[k], gk, &m[k], &v[k], c->lr, b1, b2, eps, c->bc1, c->bc2);
                if (wt[k] >  2.0f) wt[k] =  2.0f;
                if (wt[k] < -2.0f) wt[k] = -2.0f;
                g[k] = 0.0f;
            }
            w->seen[r] = 0;
        }
    } else {
        /* Exact dense Adam: every owned row, with a zero gradient where the
         * row was not touched (moments decay, weights drift by momentum). */
        for (int r = tid; r < NNUE_FT_IN; r += w->nt) {
            float *g = w->G[r], *wt = net->ft_weight[r];
            float *m = ad->m.ft_weight[r], *v = ad->v.ft_weight[r];
            const bool hit = w->seen[r] != 0;
            for (int k = 0; k < NNUE_L1; k++) {
                float gk = hit ? g[k] * c->inv_b * c->clip_factor : 0.0f;
                adam_elem(&wt[k], gk, &m[k], &v[k], c->lr, b1, b2, eps, c->bc1, c->bc2);
                if (wt[k] >  2.0f) wt[k] =  2.0f;
                if (wt[k] < -2.0f) wt[k] = -2.0f;
                g[k] = 0.0f;
            }
            w->seen[r] = 0;
        }
    }
}

/* One optimiser step over pp[0..B).  Returns the mean squared error. */
static double train_step_sparse(NNUENet *net, AdamState *adam,
                                const TunePos **pp, int B, float lr,
                                float lambda, int nthreads, bool dense_adam) {
    if (B <= 0) return 0.0;
    if (nthreads > B) nthreads = B;
    TrainWS *w = trainws_get(nthreads, B);
    const int nt = w->nt;

    StepCtx c = { .ws = w, .net = net, .adam = adam, .pp = pp, .B = B,
                  .lambda = lambda, .lr = lr, .inv_b = 1.0f / (float)B,
                  .clip_factor = 1.0f, .dense_adam = dense_adam };

    par_run(nt, step_phase1, &c);
    par_run(nt, step_phase2, &c);

    /* Reduce the small-layer gradients, clearing the per-thread buffers. */
    float *tot = (float *)w->sg_total;
    memset(tot, 0, sizeof(SmallGrad));
    double err = 0.0;
    for (int t = 0; t < nt; t++) {
        float *src = (float *)w->sg[t];
        for (int i = 0; i < SG_FLOATS; i++) tot[i] += src[i];
        memset(src, 0, sizeof(SmallGrad));
        err += w->err[t];
    }

    /* Global gradient norm of the mean gradient: small layers + touched rows
     * (untouched rows have an exactly-zero gradient, so this is exact). */
    par_run(nt, step_phase3_norm, &c);
    double sq = 0.0;
    for (int i = 0; i < SG_FLOATS; i++) {
        float v = tot[i] * c.inv_b;
        sq += (double)v * (double)v;
    }
    for (int t = 0; t < nt; t++) sq += w->nrm[t];
    float norm = (float)sqrt(sq);
    if (norm > GRAD_CLIP_NORM) c.clip_factor = GRAD_CLIP_NORM / (norm + 1e-8f);

    /* Bias-correction terms, exactly as adam_update(). */
    adam->t++;
    c.bc1 = 1.0f - powf(ADAM_B1, (float)adam->t);
    c.bc2 = 1.0f - powf(ADAM_B2, (float)adam->t);

    par_run(nt, step_phase3_adam, &c);

    /* Small layers: scale (1/B), clip, Adam — they are tiny, so serial. */
    for (int i = 0; i < SG_FLOATS; i++) {
        float g = tot[i] * c.inv_b;
        tot[i] = g * c.clip_factor;
    }
    SmallGrad *sgt = w->sg_total;
#define SADAM(field, count, adamfield) \
    adam_update_array((float *)&net->field, (const float *)&sgt->field, \
                      (float *)&adam->m.adamfield, (float *)&adam->v.adamfield, \
                      (count), lr, ADAM_B1, ADAM_B2, ADAM_EPS, c.bc1, c.bc2)
    SADAM(ft_bias,   NNUE_L1,             ft_bias);
    SADAM(l1_weight, 2 * NNUE_L1 * NNUE_L2, l1_weight);
    SADAM(l1_bias,   NNUE_L2,             l1_bias);
    SADAM(l2_weight, NNUE_L2 * NNUE_L3,   l2_weight);
    SADAM(l2_bias,   NNUE_L3,             l2_bias);
    SADAM(l3_weight, NNUE_L3,             l3_weight);
    SADAM(l3_bias,   1,                   l3_bias);
#undef SADAM

    return err / (double)B;
}


/* ════════════════════════════════════════════════════════════════════════
 * Section 7 — Replay buffer (AlphaZero-style experience window)
 * ════════════════════════════════════════════════════════════════════════ */

typedef struct {
    TunePos     *buf;    /* circular ring                          */
    int          cap;    /* allocated capacity (fixed)             */
    int          count;  /* live positions: 0 .. cap               */
    int          head;   /* next write index                       */
    unsigned int seed;   /* PRNG state for sampling                */
} ReplayBuffer;

ReplayBuffer *replay_create(int cap) {
    ReplayBuffer *rb = malloc(sizeof(ReplayBuffer));
    if (!rb) return NULL;
    rb->buf   = malloc((size_t)cap * sizeof(TunePos));
    if (!rb->buf) { free(rb); return NULL; }
    rb->cap   = cap;
    rb->count = 0;
    rb->head  = 0;
    rb->seed  = tune_seed_base();
    return rb;
}

void replay_free(ReplayBuffer *rb) {
    if (rb) { free(rb->buf); free(rb); }
}

/*
 * Push one position into the buffer.
 * If full, the oldest position is silently evicted (ring behaviour).
 */
void replay_push(ReplayBuffer *rb, const TunePos *pos) {
    rb->buf[rb->head] = *pos;
    rb->head = (rb->head + 1) % rb->cap;
    if (rb->count < rb->cap) rb->count++;
}

/*
 * Sample n positions uniformly at random (with replacement) into out[].
 * Matches AlphaZero's uniform sampling from the experience window.
 */
static void replay_sample(ReplayBuffer *rb, TunePos *out, int n) {
    for (int i = 0; i < n; i++)
        out[i] = rb->buf[(unsigned)tune_rand(&rb->seed) % (unsigned)rb->count];
}

/* Same draws as replay_sample(), but returns pointers instead of copying the
 * (8.6 KB, mostly-unused-undo-history) positions. */
static void replay_sample_ptrs(ReplayBuffer *rb, const TunePos **out, int n) {
    for (int i = 0; i < n; i++)
        out[i] = &rb->buf[(unsigned)tune_rand(&rb->seed) % (unsigned)rb->count];
}

/* ════════════════════════════════════════════════════════════════════════
 * Section 8 — Training loop (AdamState externally owned)
 * ════════════════════════════════════════════════════════════════════════ */

/*
 * Run one epoch of minibatch Adam on the replay buffer.
 *
 * We sample uniformly from the full buffer rather than iterating
 * sequentially.  This breaks temporal correlations between same-game
 * positions and ensures every step sees a balanced mix of old and new data.
 *
 * Returns the mean squared error over the epoch.
 */
static double train_one_epoch(NNUENet *net, ReplayBuffer *rb,
                              int batch_size, float lr, float wdl_lambda,
                              int nthreads, AdamState *adam) {
    if (rb->count < batch_size) return 0.0;

    /* Default: the sparse, row-partitioned step (Section 6b).
     * Adam is exact (identical results to the reference step, just faster)
     * unless TUNE_SPARSE_ADAM=1, which updates only the feature rows present
     * in each batch — much faster, but rows outside the batch no longer
     * coast on momentum, so each step makes somewhat less progress.
     * TUNE_REF_TRAIN=1 selects the original dense reference step. */
#ifdef TUNE_DISTRIBUTED
    /* The distributed tuner exchanges the full gradient (see
     * dist_allreduce_gradients) inside the reference step; the sparse step
     * keeps its gradient distributed across row owners and does not. */
    const bool use_ref = true;
#else
    const bool use_ref = getenv("TUNE_REF_TRAIN") != NULL;
#endif
    if (!use_ref) {
        const bool dense_adam = getenv("TUNE_SPARSE_ADAM") == NULL;
        const TunePos **pp = malloc((size_t)batch_size * sizeof *pp);
        if (!pp) { perror("train_one_epoch: malloc"); exit(1); }
        int steps = rb->count / batch_size;
        if (steps < 1) steps = 1;
        double total_err = 0.0;
        for (int s = 0; s < steps; s++) {
            replay_sample_ptrs(rb, pp, batch_size);
            total_err += train_step_sparse(net, adam, pp, batch_size, lr,
                                           wdl_lambda, nthreads, dense_adam);
        }
        free(pp);
        return total_err / steps;
    }

    NNUEGrad *grad  = malloc(sizeof(NNUEGrad));
    TunePos  *batch = malloc((size_t)batch_size * sizeof(TunePos));
    if (!grad || !batch) { perror("train_one_epoch: malloc"); exit(1); }

    double total_err = 0.0;
    int    n_batches = 0;

    /* Steps per epoch: one pass over the live replay buffer */
    int steps = rb->count / batch_size;
    if (steps < 1) steps = 1;

    for (int s = 0; s < steps; s++) {
        replay_sample(rb, batch, batch_size);

        double err = compute_gradients_mt(net, batch, batch_size, grad,
                                          nthreads, wdl_lambda);

        scale_grad(grad, 1.0f / (float)batch_size);  /* mean gradient    */
        clip_grad(grad, GRAD_CLIP_NORM);              /* L2 norm clipping */

        adam_update(net, grad, adam, lr, ADAM_B1, ADAM_B2, ADAM_EPS);

        total_err += err;
        n_batches++;
    }

    free(grad);
    free(batch);
    return n_batches > 0 ? total_err / n_batches : 0.0;
}

/*
 * Full training run over the replay buffer for up to max_epochs.
 *
 * KEY INVARIANT: adam is owned by the caller (tune_self_play_loop) and
 * must NOT be allocated or freed here.  The moment estimates in adam
 * must persist across all RL iterations; resetting them was the root
 * cause of the quality degradation in the original code.
 */
void train_on_dataset(NNUENet *net, ReplayBuffer *rb,
                             int max_epochs, int batch_size,
                             float lr, float wdl_lambda,
                             int nthreads, AdamState *adam) {
    printf("[Trainer] replay=%d pos, batch=%d, lr=%.2e, λ=%.2f, "
           "threads=%d, Adam step=%d\n",
           rb->count, batch_size, (double)lr, (double)wdl_lambda,
           nthreads, adam->t);
#ifdef TUNE_DISTRIBUTED
    const char *step_mode = "reference (original dense; distributed build)";
#else
    const char *step_mode = getenv("TUNE_REF_TRAIN")   ? "reference (original dense)"
                          : getenv("TUNE_SPARSE_ADAM") ? "sparse-row, SPARSE Adam (touched rows only)"
                                                       : "sparse-row, exact Adam";
#endif
    printf("[Trainer] step: %s\n", step_mode);
    const int64_t train_t0 = salmon_now_ms();

    double prev_err = 1e18;
    for (int ep = 1; ep <= max_epochs; ep++) {
        double mse = train_one_epoch(net, rb, batch_size, lr, wdl_lambda,
                                     nthreads, adam);
        printf("[Trainer] Epoch %3d / %d  MSE = %.8f  (Adam step %d, %.1fs elapsed)\r",
               ep, max_epochs, mse, adam->t,
               (double)(salmon_now_ms() - train_t0) / 1000.0);
        fflush(stdout);

        /* Early stopping: quit if epoch-over-epoch improvement is negligible.
         * 1e-7 is loose enough to survive floating-point noise. */
        if (fabs(prev_err - mse) < 1e-7) break;
        prev_err = mse;
    }
    printf("\n");
}

/* ════════════════════════════════════════════════════════════════════════
 * Section 9 — Self-play data generation
 * ════════════════════════════════════════════════════════════════════════ */

#define INF 30000

/* Plies of quiescence search below the nominal depth in alphabeta_nnue. */
#define TUNE_QS_DEPTH 6

/* Lightweight per-iteration dataset — only lives until positions are pushed
 * into the replay buffer, then freed. */
typedef struct {
    TunePos *positions;
    int      count;
    int      cap;
} PosDataset;

PosDataset *create_dataset(void) {
    PosDataset *ds = malloc(sizeof(PosDataset));
    if (!ds) { perror("create_dataset"); exit(1); }
    ds->cap        = 500000;
    ds->positions  = malloc((size_t)ds->cap * sizeof(TunePos));
    ds->count      = 0;
    if (!ds->positions) {
        /* Each TunePos embeds a whole Board (~8.6 KB), so one dataset is
         * several GB of address space, and every self-play thread has its
         * own.  Fail with a clear message rather than crashing later on a
         * NULL pointer. */
        fprintf(stderr,
                "create_dataset: cannot allocate %.1f GB for %d positions. "
                "Use fewer threads or reduce the dataset capacity.\n",
                (double)ds->cap * (double)sizeof(TunePos) / (1024.0 * 1024.0 * 1024.0),
                ds->cap);
        exit(1);
    }
    return ds;
}

/* Order-independent fingerprint of a dataset (positions + labels), used to
 * check that an optimisation leaves self-play output bit-identical. */
static uint64_t dataset_checksum(const PosDataset *ds) {
    uint64_t sum = 0;
    for (int i = 0; i < ds->count; i++) {
        const TunePos *p = &ds->positions[i];
        uint64_t h = 1469598103934665603ULL;
        h = (h ^ p->board.hash) * 1099511628211ULL;
        h = (h ^ (uint64_t)(uint32_t)p->score_cp) * 1099511628211ULL;
        h = (h ^ (uint64_t)(p->result * 2.0 + 0.5)) * 1099511628211ULL;
        sum += h;
    }
    return sum;
}

void free_dataset(PosDataset *ds) {
    free(ds->positions);
    free(ds);
}

/*
 * Self-play evaluation: uses the thread-local incremental NNUE accumulator
 * stack (maintained by make_move/unmake_move once nnue_acc_reset() has been
 * called) and falls back to a full non-incremental evaluation only when the
 * stack is unavailable or out of sync (e.g. game ply beyond MAX_PLY).
 *
 * The previous code called nnue_eval() — a full ~30-row × 1024-add feature
 * transformer refresh on EVERY node — even though make_move already
 * maintains the incremental accumulator. With the accumulator in use the
 * per-node eval cost drops to the L1 matmul only, roughly halving the cost
 * of self-play data generation.
 */
/* nnue_eval_positional() already falls back to a full refresh by itself
 * when the incremental accumulator is unavailable or out of sync, so its
 * result is used as-is.  (This used to re-evaluate from scratch whenever the
 * result happened to be exactly 0 — which is constantly the case for a
 * freshly randomised net — doubling the cost of every such evaluation.) */
static inline int tune_eval(const Board *b) {
    return nnue_eval_positional(b);
}

/*
 * Make `m` if it is legal; return false (board untouched) otherwise.
 *
 * Legality is decided BEFORE make_move whenever the side to move is not in
 * check, using the pin/checker bitboards computed once per node
 * (see compute_pinned / is_legal_fast).  make_move() also updates the NNUE
 * accumulator (an 8 KB copy plus feature-row adds), so skipping it for
 * illegal moves saves real work.  When in check we keep the original
 * make → test → unmake path, because is_legal_fast() would itself fall back
 * to a make/unmake there and we would pay for the accumulator twice.
 */
typedef struct {
    Bitboard pinned;
    Bitboard checkers;
    Square   ksq;
} NodeLegality;

static inline NodeLegality node_legality(const Board *b) {
    NodeLegality nl;
    nl.ksq      = (Square)bb_lsb(b->pieces[b->side][KING]);
    nl.checkers = compute_checkers(b, nl.ksq, b->occ[2]);
    nl.pinned   = nl.checkers ? 0 : compute_pinned(b, nl.ksq, b->occ[2]);
    return nl;
}

static inline bool tune_try_make(Board *b, Move m, const NodeLegality *nl) {
    if (!nl->checkers) {
        if (!is_legal_fast(b, m, nl->pinned, 0, nl->ksq)) return false;
        make_move(b, m);
        return true;
    }
    make_move(b, m);
    Color mover = b->side ^ 1;
    if (is_square_attacked(b, (Square)bb_lsb(b->pieces[mover][KING]), b->side)) {
        unmake_move(b);
        return false;
    }
    return true;
}

static int qsearch_nnue(Board *b, int alpha, int beta, int depth) {
    int stand_pat = tune_eval(b);
    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;
    if (depth <= 0)        return alpha;

    MoveList ml;
    gen_captures(b, &ml);
    if (ml.count == 0) return alpha;

    NodeLegality nl = node_legality(b);
    for (int i = 0; i < ml.count; i++) {
        Move m = ml.moves[i];
        if (!tune_try_make(b, m, &nl)) continue;
        int score = -qsearch_nnue(b, -beta, -alpha, depth - 1);
        unmake_move(b);
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

/* MVV-LVA ordering score for self-play move ordering. */
static int tune_score_move(const Board *b, Move m) {
    if (MOVE_IS_CAP(m) || MOVE_TYPE(m) == MT_EP) {
        int victim   = (MOVE_TYPE(m) == MT_EP) ? (int)PAWN
                      : (int)piece_type(b->mailbox[MOVE_TO(m)]);
        int attacker = (int)piece_type(b->mailbox[MOVE_FROM(m)]);
        return 100000 + victim * 16 - attacker;
    }
    if (MOVE_IS_PROMO(m)) return 90000;
    return 0;
}

/* Partial selection sort: bring the highest-scored move to position [idx]. */
static Move tune_pick(Move *moves, int *scores, int count, int idx) {
    int best = idx;
    for (int i = idx + 1; i < count; i++)
        if (scores[i] > scores[best]) best = i;
    Move tm = moves[idx]; moves[idx] = moves[best]; moves[best] = tm;
    int  ts = scores[idx]; scores[idx] = scores[best]; scores[best] = ts;
    return moves[idx];
}

static int alphabeta_nnue(Board *b, int depth, int alpha, int beta,
                          Move *best_move) {
    if (depth == 0) return qsearch_nnue(b, alpha, beta, TUNE_QS_DEPTH);

    MoveList ml;
    gen_moves(b, &ml);

    /* MVV-LVA move ordering: captures and promotions are tried first,
     * most-valuable victim before least-valuable attacker. Better move
     * ordering tightens the alpha-beta window faster, so the same depth
     * costs fewer nodes — higher-quality search scores for the WDL
     * training targets at the same self-play budget. (The previous
     * "capture-first" swap only moved SOME capture to the front and left
     * the rest in generation order.) */
    int scores[MAX_MOVES];
    for (int i = 0; i < ml.count; i++)
        scores[i] = tune_score_move(b, ml.moves[i]);

    int  best_score = -INF;
    Move local_best = NULL_MOVE;
    int  legal      = 0;

    NodeLegality nl = node_legality(b);
    for (int i = 0; i < ml.count; i++) {
        Move m = tune_pick(ml.moves, scores, ml.count, i);

        if (!tune_try_make(b, m, &nl)) continue;
        legal++;
        int score = -alphabeta_nnue(b, depth - 1, -beta, -alpha, NULL);
        unmake_move(b);
        if (score > best_score) { best_score = score; local_best = m; }
        if (score > alpha)  alpha = score;
        if (alpha >= beta)  break;
    }

    if (legal == 0) return nl.checkers ? -INF : 0;
    if (best_move) *best_move = local_best;
    return best_score;
}

/*
 * Root search with move sampling for exploration.
 *
 * Searches every LEGAL root move with a full window so each move's exact
 * score is known, then:
 *   • temperature <= 0 : play the best move (classic argmax), or
 *   • temperature  > 0 : sample from softmax(score / temperature).
 *
 * Softmax exploration replaces "always play the argmax" — self-play games
 * used to collapse into near-identical move sequences, which biases the
 * dataset toward a narrow slice of the position space. Sampling near-best
 * moves keeps games strong while generating far more diverse training
 * positions. The stored label is always the BEST root score (the position's
 * evaluation), never the sampled move's score, so target quality is
 * unaffected.
 *
 * Returns the best-move score; sets *chosen to the move to play.
 */
static int root_search_sampled(Board *b, int depth, double temperature,
                                unsigned int *seed, Move *chosen) {
    MoveList ml;
    gen_moves(b, &ml);

    Move moves[MAX_MOVES];
    int  scores[MAX_MOVES];
    int  n = 0;

    int best_score = -INF;
    Move best_move = NULL_MOVE;

    NodeLegality nl = node_legality(b);
    for (int i = 0; i < ml.count; i++) {
        Move m = ml.moves[i];
        if (!tune_try_make(b, m, &nl)) continue;
        int s = -alphabeta_nnue(b, depth - 1, -INF, INF, NULL);
        unmake_move(b);
        moves[n]   = m;
        scores[n]  = s;
        if (s > best_score) { best_score = s; best_move = m; }
        n++;
    }

    if (n == 0) { *chosen = NULL_MOVE; return best_score; }
    if (temperature <= 0.0 || n == 1) {
        *chosen = best_move;
        return best_score;
    }

    /* Softmax over (score - best) / temperature. The numerator is ≤ 0,
     * so exp() never overflows. temperature is in centipawns. */
    double w[MAX_MOVES], tot = 0.0;
    for (int i = 0; i < n; i++) {
        w[i] = exp(((double)scores[i] - best_score) / temperature);
        tot += w[i];
    }
    double r = (double)(tune_rand(seed) % 1000000u) / 999999.0 * tot;
    double cum = 0.0;
    Move pick = best_move;
    for (int i = 0; i < n; i++) {
        cum += w[i];
        if (r <= cum) { pick = moves[i]; break; }
    }
    *chosen = pick;
    return best_score;
}

/*
 * Position quality filter.
 *
 * Returns 1 (keep) or 0 (discard).  We discard:
 *   • Positions in check — the search result is unreliable because the
 *     next move is forced; the eval may reflect forced material loss rather
 *     than positional assessment.
 *   • Positions with |eval_white| > FILTER_EVAL_CP — the game is already
 *     decided; keeping them adds high-variance noise with little signal
 *     beyond the game result.
 */
static int position_is_quiet(const Board *b, int eval_white_cp) {
    if (in_check(b)) return 0;
    if (eval_white_cp >  FILTER_EVAL_CP) return 0;
    if (eval_white_cp < -FILTER_EVAL_CP) return 0;
    return 1;
}

/*
 * Play one self-play game and append qualifying positions to *ds.
 *
 * Changes from the original:
 *   • TunePos now stores score_cp (the search score at that ply) in
 *     addition to the game result, enabling true WDL mixing at training time.
 *   • position_is_quiet() filters positions in check or with extreme evals.
 *   • history_scores[] is allocated alongside history[] to track per-ply evals.
 *   • temperature > 0: root moves are sampled from a softmax over exact
 *     root scores (exploration for dataset diversity).
 *   • nnue_acc_reset() is called at game start so make_move maintains the
 *     thread-local incremental NNUE accumulator during the game/search —
 *     tune_eval() then skips the full feature-transformer refresh.
 */
static void play_game(PosDataset *ds, int search_depth, double temperature,
                      unsigned int *seed) {
#define MAX_GAME_PLY 500
    Board b;
    board_start_pos(&b);

    /* Turn on incremental accumulator maintenance for this game/thread. */
    nnue_acc_reset(&b);

    Board *history        = malloc(MAX_GAME_PLY * sizeof(Board));
    int   *history_scores = malloc(MAX_GAME_PLY * sizeof(int));
    if (!history || !history_scores) {
        free(history); free(history_scores);
        nnue_acc_deactivate();
        return;
    }
    int ply = 0;

    /* Randomise the first 4 half-moves for opening variety.
     * These positions are NOT added to the dataset (opening book noise). */
    for (int i = 0; i < 4; i++) {
        MoveList ml; gen_moves(&b, &ml);
        int legal[256], n = 0;
        for (int j = 0; j < ml.count; j++)
            if (is_legal(&b, ml.moves[j])) legal[n++] = j;
        if (n == 0) goto cleanup;
        make_move(&b, ml.moves[legal[tune_rand(seed) % n]]);
    }

    /* A Board keeps its undo stack in a fixed array of MAX_PLY entries, and
     * the game is played on ONE Board, so every game ply uses up an entry
     * (the 4 random opening plies included).  The search below the current
     * position then needs search_depth + TUNE_QS_DEPTH more.  If that ever
     * exceeds MAX_PLY, make_move() silently clamps the stack index and a
     * later unmake_move() pops the wrong undo record, corrupting the board
     * (pieces land on wrong squares, a king can disappear, and the NNUE
     * feature lookup then indexes far outside the network -> SIGSEGV).
     * Stop the game as a draw before that can happen.  (The NNUE
     * accumulator stack, also MAX_PLY deep and indexed by b.ply, has the
     * same limit.) */
    const int search_reach = search_depth + TUNE_QS_DEPTH + 2;

    double result = 0.5;
    while (ply < MAX_GAME_PLY && b.hist_idx + search_reach < MAX_PLY) {
        Move best  = NULL_MOVE;
        int  score = root_search_sampled(&b, search_depth, temperature,
                                         seed, &best);

        if (best == NULL_MOVE) {
            result = in_check(&b) ? ((b.side == WHITE) ? 0.0 : 1.0) : 0.5;
            break;
        }
        if (b.halfmove >= 100) { result = 0.5; break; }

        /* Record the board and the STM search score BEFORE making the move */
        history[ply]        = b;
        history_scores[ply] = score;   /* centipawns, STM perspective */
        ply++;
        make_move(&b, best);

        /* Adjudication: avoid playing out obvious resignations */
        if (score >  1000) { result = (b.side == WHITE) ? 0.0 : 1.0; break; }
        if (score < -1000) { result = (b.side == WHITE) ? 1.0 : 0.0; break; }
    }

    /* Append filtered positions to dataset (skip random opening: start i=0) */
    for (int i = 0; i < ply && ds->count < ds->cap; i++) {
        int score_stm       = history_scores[i];
        int eval_white_cp   = (history[i].side == WHITE) ? score_stm : -score_stm;

        if (!position_is_quiet(&history[i], eval_white_cp)) continue;

        TunePos *tp   = &ds->positions[ds->count++];
        tp->board     = history[i];
        tp->result    = result;
        tp->score_cp  = score_stm;   /* STM-relative; grad_worker converts */
    }

cleanup:
    free(history);
    free(history_scores);
    /* Stop maintaining the accumulator stack between games (the next
     * play_game re-syncs it with nnue_acc_reset). */
    nnue_acc_deactivate();
#undef MAX_GAME_PLY
}

/* ── Parallel self-play ─────────────────────────────────────────────── */

typedef struct {
    int          num_games;
    int          depth;
    double       temperature;
    unsigned int seed;
    PosDataset  *out_ds;
} SelfPlayCtx;

static void *self_play_thread_fn(void *arg) {
    SelfPlayCtx *ctx = (SelfPlayCtx *)arg;
    ctx->out_ds = create_dataset();
    for (int i = 0; i < ctx->num_games; i++)
        play_game(ctx->out_ds, ctx->depth, ctx->temperature, &ctx->seed);
    return NULL;
}

/* Self-play with softmax-exploration temperature (centipawns).
 * temperature <= 0 → argmax root moves (original behaviour). */
void self_play_worker_t(int num_games, int depth, double temperature,
                        PosDataset *ds) {
    int nt = g_num_threads;
    if (nt < 1) nt = 1;
    if (nt > num_games) nt = num_games;

    printf("[Self-play] %d games at depth %d across %d thread(s) "
           "(temperature %.1f cp)…\n",
           num_games, depth, nt, temperature);
    const int64_t sp_t0 = salmon_now_ms();

    if (nt == 1) {
        unsigned int seed = tune_seed_base();
        for (int i = 0; i < num_games; i++) {
            play_game(ds, depth, temperature, &seed);
            if ((i + 1) % 50 == 0)
                printf("  played %d games (%d positions)\n", i+1, ds->count);
        }
        printf("[Self-play] Done — %d positions in %.1fs  checksum=%016llx\n",
               ds->count, (double)(salmon_now_ms() - sp_t0) / 1000.0,
               (unsigned long long)dataset_checksum(ds));
        return;
    }

    salmon_thread_t threads[MAX_TUNE_THREADS];
    bool            started[MAX_TUNE_THREADS] = {false};
    SelfPlayCtx     ctxs   [MAX_TUNE_THREADS];
    const size_t    stack_bytes = (size_t)32 * 1024 * 1024;

    int base = num_games / nt, extra = num_games % nt;
    for (int t = 0; t < nt; t++) {
        ctxs[t].num_games  = base + (t < extra ? 1 : 0);
        ctxs[t].depth      = depth;
        ctxs[t].temperature = temperature;
        ctxs[t].seed       = (unsigned int)(tune_seed_base() ^ (t * 2654435761u));
        ctxs[t].out_ds     = NULL;
        if (salmon_thread_create(&threads[t], stack_bytes,
                                 self_play_thread_fn, &ctxs[t]) == 0)
            started[t] = true;
        else
            self_play_thread_fn(&ctxs[t]);   /* run this share on the calling thread */
    }

    for (int t = 0; t < nt; t++) {
        if (started[t]) salmon_thread_join(&threads[t]);
        PosDataset *src = ctxs[t].out_ds;
        if (!src) continue;
        int to_copy = src->count;
        if (ds->count + to_copy > ds->cap) to_copy = ds->cap - ds->count;
        if (to_copy > 0) {
            memcpy(ds->positions + ds->count, src->positions,
                   (size_t)to_copy * sizeof(TunePos));
            ds->count += to_copy;
        }
        free_dataset(src);
    }

    printf("[Self-play] Done — %d positions from %d threads in %.1fs  checksum=%016llx\n",
           ds->count, nt, (double)(salmon_now_ms() - sp_t0) / 1000.0,
           (unsigned long long)dataset_checksum(ds));
}

/* Legacy 3-argument interface kept for dist_tune.c — argmax moves. */
void self_play_worker(int num_games, int depth, PosDataset *ds) {
    self_play_worker_t(num_games, depth, 0.0, ds);
}

/* ════════════════════════════════════════════════════════════════════════
 * Section 10 — Main reinforcement-learning loop
 * ════════════════════════════════════════════════════════════════════════ */

/*
 * AlphaZero-style RL loop:
 *
 *   ONCE:  allocate AdamState (persistent for the full run)
 *          allocate ReplayBuffer (REPLAY_BUFFER_CAP positions)
 *          load checkpoint or randomly initialise
 *
 *   for each iteration:
 *     LR = cosine_lr(lr_max, lr_min, iter, total_iters)
 *     1. Self-play  — generate games with the current network
 *     2. Push       — add new positions to the replay buffer
 *     3. Train      — sample uniformly from the buffer, run Adam
 *     4. Checkpoint — save network weights
 *
 * The loop is terminated externally (by iterations count); training
 * does not stop early based on loss (unlike the original).
 */
void tune_self_play_loop(int iterations, int games_per_iter, int search_depth,
                         int num_threads, int batch_size, float lr_max,
                         int train_epochs, double temperature) {
    if (num_threads < 1)                num_threads = 1;
    if (num_threads > MAX_TUNE_THREADS) num_threads = MAX_TUNE_THREADS;
    g_num_threads = num_threads;

    float lr_min = lr_max * 0.01f;

    printf("[Tuner] %d iterations, %d games/iter, depth %d, %d thread(s)\n",
           iterations, games_per_iter, search_depth, g_num_threads);
    printf("[Tuner] Adam: lr %.2e → %.2e (cosine)  batch=%d  epochs/iter=%d\n",
           (double)lr_max, (double)lr_min, batch_size, train_epochs);
    printf("[Tuner] WDL λ=%.2f  grad_clip=%.2f  filter=±%d cp  "
           "replay_cap=%d\n",
           (double)WDL_LAMBDA, (double)GRAD_CLIP_NORM,
           FILTER_EVAL_CP, REPLAY_BUFFER_CAP);
    printf("[Tuner] Self-play exploration temperature: %.1f cp %s\n",
           temperature,
           temperature > 0.0 ? "(softmax root sampling)" : "(argmax)");

    /* Load or randomly initialise the network */
    if (nnue_load(g_nnue, "nnue_checkpoint.bin") != 0) {
        printf("[Tuner] No checkpoint found — random initialisation.\n");
        nnue_init_random(g_nnue);
    }

    /*
     * Persistent AdamState — allocated ONCE for the full training run.
     *
     * ROOT CAUSE FIX: the original code allocated AdamState inside
     * train_on_dataset() and freed it before returning.  Every RL
     * iteration therefore reset m, v, and t to zero, forcing Adam into
     * its high-variance warm-up phase on every cycle.  This caused the
     * quality regression that worsened with training time.
     */
    AdamState *adam = calloc(1, sizeof(AdamState));
    if (!adam) { perror("calloc AdamState (~370 MB)"); return; }
    printf("[Tuner] AdamState allocated (~370 MB).  "
           "Moments will persist across all iterations.\n");

    /*
     * Replay buffer — circular ring of the most recent REPLAY_BUFFER_CAP
     * positions.  Provides data diversity across iterations and prevents
     * the network from catastrophically forgetting earlier learning.
     */
    ReplayBuffer *replay = replay_create(REPLAY_BUFFER_CAP);
    if (!replay) { perror("replay_create"); free(adam); return; }
    printf("[Tuner] Replay buffer allocated (%d slots).\n", REPLAY_BUFFER_CAP);

    for (int iter = 1; iter <= iterations; iter++) {
        printf("\n══════════════════════════════════════════════════════\n");
        printf(" RL Iteration %d / %d   (Adam step %d)\n",
               iter, iterations, adam->t);
        printf("══════════════════════════════════════════════════════\n");

        /* Cosine-scheduled LR for this iteration */
        float lr = cosine_lr(lr_max, lr_min, iter - 1, iterations);
        printf("[Tuner] LR this iteration: %.3e\n", (double)lr);

        /* ── Step 1: Self-play ──────────────────────────────────────── */
        PosDataset *ds = create_dataset();
        self_play_worker_t(games_per_iter, search_depth, temperature, ds);

        if (ds->count == 0) {
            printf("[Tuner] Warning: empty dataset; skipping this iteration.\n");
            free_dataset(ds);
            continue;
        }

        /* ── Step 2: Push new positions into replay buffer ──────────── */
        for (int i = 0; i < ds->count; i++)
            replay_push(replay, &ds->positions[i]);
        free_dataset(ds);

        printf("[Tuner] Replay buffer: %d / %d positions (%.1f%% full)\n",
               replay->count, replay->cap,
               100.0 * replay->count / replay->cap);

        /* ── Step 3: Train from replay buffer ───────────────────────── */
        train_on_dataset(g_nnue, replay, train_epochs, batch_size,
                         lr, WDL_LAMBDA, g_num_threads, adam);

        /* ── Step 4: Checkpoint ─────────────────────────────────────── */
        printf("[Master] Checkpointing (Adam step %d)...\n", adam->t);
        if (nnue_save(g_nnue, "nnue_checkpoint.bin") == 0)
            printf("[Master] Saved to nnue_checkpoint.bin\n");
        else
            fprintf(stderr, "[Master] Checkpoint save failed!\n");
    }

    replay_free(replay);
    free(adam);
    printf("[Tuner] Training complete.\n");
}

/* ════════════════════════════════════════════════════════════════════════
 * Section 11 — Entry point
 * ════════════════════════════════════════════════════════════════════════ */

#ifdef TUNE_STANDALONE
/* ════════════════════════════════════════════════════════════════════════
 * Self-test: new training step vs the original dense reference step.
 *   tuna --selftest-train
 * Starts every variant from the SAME weights and the SAME batches, so any
 * difference is due to the step implementation alone.
 * ════════════════════════════════════════════════════════════════════════ */
static double maxdiff(const float *a, const float *b, size_t n, double *maxrel) {
    double m = 0.0, r = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
        double den = fabs((double)a[i]) + 1e-12;
        if (d / den > r && d > 1e-9) r = d / den;
    }
    if (maxrel) *maxrel = r;
    return m;
}

static void selftest_run(const char *name, NNUENet *work, const NNUENet *init,
                         const TunePos *pos, int npos, int B, int steps, int nt,
                         int variant /*0 ref, 1 dense-adam, 2 sparse*/,
                         double *errs) {
    memcpy(work, init, sizeof(NNUENet));
    AdamState *ad = calloc(1, sizeof(AdamState));
    if (!ad) { perror("selftest"); exit(1); }
    TunePos *batch = malloc((size_t)B * sizeof(TunePos));
    const TunePos **pp = malloc((size_t)B * sizeof *pp);
    NNUEGrad *grad = (variant == 0) ? malloc(sizeof(NNUEGrad)) : NULL;
    int64_t t0 = salmon_now_ms();
    for (int s = 0; s < steps; s++) {
        for (int i = 0; i < B; i++) {          /* deterministic, shared batches */
            int idx = (int)(((unsigned)(s * 7919 + i * 104729 + 13)) % (unsigned)npos);
            pp[i] = &pos[idx];
            batch[i] = pos[idx];
        }
        if (variant == 0) {
            errs[s] = compute_gradients_mt(work, batch, B, grad, nt, WDL_LAMBDA);
            scale_grad(grad, 1.0f / (float)B);
            clip_grad(grad, GRAD_CLIP_NORM);
            adam_update(work, grad, ad, 1e-3f, ADAM_B1, ADAM_B2, ADAM_EPS);
        } else {
            errs[s] = train_step_sparse(work, ad, pp, B, 1e-3f, WDL_LAMBDA, nt,
                                        variant == 1);
        }
    }
    printf("  %-26s %d step(s) in %6.2fs\n", name, steps,
           (double)(salmon_now_ms() - t0) / 1000.0);
    free(grad); free(pp); free(batch); free(ad);
}

/* Mean loss of `net` over a whole position set (same loss as training). */
static double dataset_mse(const NNUENet *net, const TunePos *pos, int n) {
    double err = 0.0;
    for (int i = 0; i < n; i++) {
        NNUEFwdCache cache;
        (void)position_loss_grad(net, &pos[i], WDL_LAMBDA, &cache, &err);
    }
    return err / (double)n;
}

static int selftest_train(void) {
    /* SELFTEST_BATCH / SELFTEST_THREADS / SELFTEST_POS override the defaults
     * (used for timing at realistic batch sizes). */
    const char *eb = getenv("SELFTEST_BATCH"), *et = getenv("SELFTEST_THREADS"),
               *ep = getenv("SELFTEST_POS");
    const int B    = eb ? atoi(eb) : 64;
    const int NT   = et ? atoi(et) : 2;
    const int NPOS = ep ? atoi(ep) : 512;
    printf("[selftest] building %d random positions…\n", NPOS);
    TunePos *pos = malloc((size_t)NPOS * sizeof(TunePos));
    unsigned r = 4242;
    for (int i = 0; i < NPOS; i++) {
        Board b; board_start_pos(&b);
        int plies = 10 + (int)(tune_rand(&r) % 90);
        for (int p = 0; p < plies; p++) {
            MoveList ml; gen_moves(&b, &ml);
            Move L[256]; int n = 0;
            for (int k = 0; k < ml.count; k++) if (is_legal(&b, ml.moves[k])) L[n++] = ml.moves[k];
            if (!n) break;
            make_move(&b, L[tune_rand(&r) % (unsigned)n]);
        }
        pos[i].board    = b;
        pos[i].score_cp = (int)(tune_rand(&r) % 601) - 300;
        pos[i].result   = (double)(tune_rand(&r) % 3) * 0.5;
    }

    NNUENet *init = nnue_alloc(), *work = nnue_alloc(), *ref = nnue_alloc();
    if (!init || !work || !ref) { fprintf(stderr, "selftest: out of memory\n"); return 1; }
    nnue_init_random(init);
    for (int k = 0; k < NNUE_L3; k++) init->l3_weight[k] *= 50.0f;   /* non-trivial gradients */
    init->l3_bias = 0.0f;

    int rc = 0;
    const int stepsets[3] = { 1, 3, 40 };
    const int nsets = getenv("SELFTEST_QUICK") ? 2 : 3;
    for (int si = 0; si < nsets; si++) {
        int steps = stepsets[si];
        double e_ref[64], e_den[64], e_spa[64];
        printf("[selftest] %d step(s), batch %d, %d thread(s)\n", steps, B, NT);
        selftest_run("reference (original)", ref, init, pos, NPOS, B, steps, NT, 0, e_ref);
        if (steps >= 40)
            printf("    training-set MSE: start %.6f   reference %.6f\n",
                   dataset_mse(init, pos, NPOS), dataset_mse(ref, pos, NPOS));

        NNUENet *nets[2] = { work, work };
        const char *names[2] = { "new, exact dense Adam", "new, sparse Adam" };
        double *errs[2] = { e_den, e_spa };
        for (int v = 1; v <= 2; v++) {
            selftest_run(names[v - 1], nets[v - 1], init, pos, NPOS, B, steps, NT, v, errs[v - 1]);
            double rel_ft, rel_sm;
            double d_ft = maxdiff((const float *)ref->ft_weight, (const float *)work->ft_weight,
                                  (size_t)NNUE_FT_IN * NNUE_L1, &rel_ft);
            double d_sm = maxdiff((const float *)ref->ft_bias, (const float *)work->ft_bias,
                                  (size_t)(sizeof(NNUENet) / sizeof(float)) -
                                  (size_t)NNUE_FT_IN * NNUE_L1, &rel_sm);
            double d_err = 0.0;
            for (int s = 0; s < steps; s++) d_err = fmax(d_err, fabs(e_ref[s] - errs[v - 1][s]));
            printf("    vs reference: max|dW| ft=%.3e (rel %.1e)  other layers=%.3e (rel %.1e)  max|d MSE|=%.2e\n",
                   d_ft, rel_ft, d_sm, rel_sm, d_err);
            /* Exact dense Adam must match the reference to float round-off.
             * Sparse Adam matches after step 1 and may differ afterwards. */
            if (steps >= 40)
                printf("    training-set MSE after %d steps: %.6f\n", steps,
                       dataset_mse(work, pos, NPOS));
            double tol = 2e-5;
            bool must_match = (v == 1 && steps < 40) || steps == 1;
            if (must_match && (d_ft > tol || d_sm > tol)) {
                printf("    FAIL: exceeds tolerance %.0e\n", tol);
                rc = 1;
            }
        }
    }
    printf(rc ? "[selftest] FAILED\n" : "[selftest] OK\n");
    nnue_free(init); nnue_free(work); nnue_free(ref); free(pos);
    return rc;
}

int main(int argc, char **argv) {
    bitboard_init();
    board_init();

    if (argc > 1 && strcmp(argv[1], "--selftest-train") == 0)
        return selftest_train();

    g_nnue = nnue_alloc();
    if (!g_nnue) {
        fprintf(stderr, "Fatal: could not allocate NNUENet (~185 MB)\n");
        return 1;
    }

    /* Defaults */
    int   iterations     = 50;
    int   games_per_iter = 1000;
    int   search_depth   = 3;
    int   num_threads    = 12;
    int   batch_size     = 1024;
    float lr             = ADAM_LR;
    /*
     * Reduced default epochs from 1000 → 10.
     *
     * With the replay buffer, we draw diverse samples from up to
     * REPLAY_BUFFER_CAP positions on every epoch.  A single epoch of
     * (replay_count / batch_size) steps already covers the full buffer
     * once, so many epochs per iteration are not only unnecessary but
     * risk overfitting to the current buffer contents.
     * Increase if the buffer fills slowly in the first few iterations.
     */
    int   train_epochs   = 10;
    /* Root-move softmax temperature (centipawns) for self-play exploration.
     * 30 cp ≈ 66% argmax / 34% near-best mix at typical 1-pawn spread.
     * 0 disables sampling and plays pure argmax. */
    double temperature   = 30.0;

    /* Optional positional args: threads games_per_iter iters depth batch epochs lr temperature */
    if (argc > 1) num_threads    = atoi(argv[1]);
    if (argc > 2) games_per_iter = atoi(argv[2]);
    if (argc > 3) iterations     = atoi(argv[3]);
    if (argc > 4) search_depth   = atoi(argv[4]);
    if (argc > 5) batch_size     = atoi(argv[5]);
    if (argc > 6) train_epochs   = atoi(argv[6]);
    if (argc > 7) lr             = (float)atof(argv[7]);
    if (argc > 8) temperature    = atof(argv[8]);

    printf("NNUE Self-Play RL Tuner — AlphaZero-style (HalfKAv2_hm)\n");
    printf("  Architecture: %d → %d → %d → %d → 1  (%d params)\n",
           NNUE_FT_IN, NNUE_L1, NNUE_L2, NNUE_L3, NNUE_TOTAL_PARAMS);
    printf("  Activation: SCReLU  |  Output scale: %d\n", NNUE_OUTPUT_SCALE);
    printf("  iters=%d  games/iter=%d  depth=%d  threads=%d  temperature=%.1f\n",
           iterations, games_per_iter, search_depth, num_threads, temperature);
    printf("  Dense layers via OpenBLAS cblas_sgemv / cblas_sger\n");

    tune_self_play_loop(iterations, games_per_iter, search_depth,
                        num_threads, batch_size, lr, train_epochs,
                        temperature);

    nnue_free(g_nnue);
    g_nnue = NULL;
    return 0;
}
#endif