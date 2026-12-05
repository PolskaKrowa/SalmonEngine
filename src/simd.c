/*
 * simd.c — see simd.h for the design rationale.
 *
 * IMPLEMENTATION NOTES
 * ────────────────────────────────────────────────────────────────────────
 *  Vector kernels exist as compile-time branches selected by SALMON_SIMD
 *  (see simd.h): 2 = AVX-512, 1 = AVX2, 0 = scalar.  They are bit-exact
 *  re-associations of the scalar code (integer addition is associative
 *  and exact; gathers load the same values; the pick-max scan reproduces
 *  the original "first strictly-greater" tie-break) — identical search
 *  trees in every branch, so all strength gain is pure throughput.
 *
 *    simd_pst_accum     — mailbox walk, 16 (8) squares per vpgatherdd into a
 *                        PACKED int16 flat table (MG high half / EG low
 *                        half of each 32-bit lane; black rows pre-negated
 *                        and pre-mirrored) → one gather per block for
 *                        BOTH tapered phases.  Material part stays scalar
 *                        (12 independent POPCNTs read from the
 *                        runtime-tunable EW — also keeps the tuner safe).
 *    simd_pick_max     — two-pass first-max scan: vpmaxsd (max value),
 *                        then vpcmpeqd+tzcnt (first equal index), masked
 *                        tails; reproduces the scalar tie-break exactly.
 *    simd_hist_gather  — butterfly history for a whole move list: move
 *                        words widened to int32, from/to split, one
 *                        vpgatherdd per 8/16 moves.
 *
 *  simd_material_imbalance is deliberately SCALAR in every build: every
 *  SIMD formulation measured slower (see the numbers at its definition
 *  — per-row horizontal reductions dominate a 36-MAC L1-resident chain).
 */

#include "simd.h"
#include "eval.h"
#include "bitboard.h"
#include "board.h"
#include <limits.h>

#if SALMON_SIMD > 0
#  include <immintrin.h>
#endif

/* Scalar fallbacks are always compiled (they are the reference the SIMD
 * branches are validated against); in SIMD builds they are unreferenced,
 * so silence -Wunused-function without dropping them from the object. */
#if defined(__GNUC__)
#  define SIMD_KEEP __attribute__((unused))
#else
#  define SIMD_KEEP
#endif

/* ─────────────────────────────────────────────────────────────────────
 *  Flat lookup tables (built once in simd_init(), read by the vector
 *  branches).  In scalar builds these are never touched (simd_init still
 *  builds them — cheap — so the tables cannot silently rot if someone
 *  later flips a build flag; the scalar branches never read them).
 * ───────────────────────────────────────────────────────────────────── */

/* 13 rows (6 white, 6 black, 1 empty) × 64 squares of PACKED int32:
 *      high 16 bits = MG value, low 16 bits = EG value   (both signed)
 * White row pt, col sq   = (+PST_MG[pt][sq^56], +PST_EG[pt][sq^56])
 * Black row 6+pt, col sq = (−PST_MG[pt][sq],   −PST_EG[pt][sq])
 * Row 12 (empty)         = 0
 *
 * Indexing (FIXED): the PeSTO tables are in visual order (index 0 = a8)
 * while engine squares are a1-first, so WHITE pieces look up sq^56 and
 * BLACK pieces (colour-flip cancels the flip) look up sq directly.
 *
 * Packing BOTH phases into one 32-bit lane halves the gather count:
 * ONE vpgatherdd per 8/16 squares yields both accumulators (the mg/eg
 * halves are unpacked with sign-correct shifts BEFORE summation, so the
 * int16 fields never interact).  Measured ~1.5× vs the two-table version.
 */
static uint32_t FLAT_PST16[13 * 64];

void simd_init(void) {
    for (int c = 0; c < 2; c++) {
        for (int pt = 0; pt < 6; pt++) {
            const int sign = (c == 0) ? 1 : -1;
            const int row  = c * 6 + pt;
            for (int sq = 0; sq < 64; sq++) {
                const int psq = (c == 0) ? (sq ^ 56) : sq;   /* pst_sq() */
                const int mg  = sign * PST_MG[pt][psq];
                const int eg  = sign * PST_EG[pt][psq];
                FLAT_PST16[row * 64 + sq] =
                    ((uint32_t)(uint16_t)(int16_t)mg << 16)
                    |  (uint32_t)(uint16_t)(int16_t)eg;
            }
        }
    }
    /* Row 12 = empty squares: all zeros (table is static → zero-init,
     * but be explicit in case someone makes it tunable one day). */
    for (int sq = 0; sq < 64; sq++)
        FLAT_PST16[12 * 64 + sq] = 0;
}

/* ─────────────────────────────────────────────────────────────────────
 *  Kernel 1: simd_pst_accum — material + piece-square accumulation
 *  (the loop that used to live inside lazy_score() in eval.c).
 * ───────────────────────────────────────────────────────────────────── */

/* pst_sq lives in eval.c as a static inline — it is NOT visible here, so
 * simd.c carries its own copy under a different name (single expression,
 * trivially auditable against the original).
 *
 * PSTV2 (visual-order fix): tables are visual (0 = a8), squares are a1-first
 * — white looks up sq^56, black looks up sq.  Must stay in lockstep with
 * eval.c's pst_sq() and tune.c's walk. */
static inline int pst_sq_inline(Color c, int sq) {
    return (c == WHITE) ? (sq ^ 56) : sq;
}

/* Scalar branch: the original lazy_score loop, verbatim semantics. */
static SIMD_KEEP void pst_accum_scalar(const Board *b, int *mg_out, int *eg_out) {
    int mg = 0, eg = 0;
    for (int c = 0; c < 2; c++) {
        int sign = (c == WHITE) ? 1 : -1;
        for (int pt = 0; pt < 6; pt++) {
            Bitboard bb = b->pieces[c][pt];
            while (bb) {
                int sq  = bb_pop(&bb);
                int psq = pst_sq_inline((Color)c, sq);
                mg += sign * (EW.material_mg[pt] + PST_MG[pt][psq]);
                eg += sign * (EW.material_eg[pt] + PST_EG[pt][psq]);
            }
        }
    }
    *mg_out = mg;
    *eg_out = eg;
}

#if SALMON_SIMD == 2
static void pst_accum_avx512(const Board *b, int *mg_out, int *eg_out) {
    /* Material part — 12 independent popcounts against the RUNTIME-tunable
     * EW weights (the Texel tuner mutates EW between iterations, so this
     * must not be baked into any init-time table).  Twelve scalar POPCNTs
     * pipeline to ~4 cycles; vectorising them buys nothing. */
    int mat_mg = 0, mat_eg = 0;
    for (int c = 0; c < 2; c++) {
        const int sign = (c == WHITE) ? 1 : -1;
        for (int pt = 0; pt < 6; pt++) {
            const int cnt = bb_popcount(b->pieces[c][pt]);
            mat_mg += sign * cnt * EW.material_mg[pt];
            mat_eg += sign * cnt * EW.material_eg[pt];
        }
    }

    /* PST part — walk the mailbox 16 squares at a time; piece code (0..12)
     * * 64 + square is the gather index into the packed sign/mirror-baked
     * flat table (MG in the high half of each lane, EG in the low half).
     * ONE vpgatherdd per block yields both accumulators: 4 gathers total. */
    const __m512i iota = _mm512_setr_epi32(
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i acc_mg = _mm512_setzero_si512();
    __m512i acc_eg = _mm512_setzero_si512();

    for (int base = 0; base < 64; base += 16) {
        __m512i codes = _mm512_loadu_si512((const void *)(b->mailbox + base));
        __m512i sqv   = _mm512_add_epi32(iota, _mm512_set1_epi32(base));
        __m512i idx   = _mm512_or_si512(_mm512_slli_epi32(codes, 6), sqv);
        __m512i packed = _mm512_i32gather_epi32(idx, (const void *)FLAT_PST16, 4);
        /* Unpack the int16 halves with sign-correct shifts BEFORE summing,
         * so the MG and EG fields never bleed into each other. */
        acc_mg = _mm512_add_epi32(acc_mg, _mm512_srai_epi32(packed, 16));
        acc_eg = _mm512_add_epi32(acc_eg,
                    _mm512_srai_epi32(_mm512_slli_epi32(packed, 16), 16));
    }

    *mg_out = mat_mg + _mm512_reduce_add_epi32(acc_mg);
    *eg_out = mat_eg + _mm512_reduce_add_epi32(acc_eg);
}

void simd_pst_accum(const Board *b, int *mg, int *eg) {
    pst_accum_avx512(b, mg, eg);
}

#elif SALMON_SIMD == 1
/* Horizontal sum of 8×int32 lanes. */
static inline int hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/* Horizontal max of 8×int32 lanes (for simd_pick_max's AVX2 pass 1). */
static inline int hmax256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_max_epi32(lo, hi);
    s = _mm_max_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_max_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static void pst_accum_avx2(const Board *b, int *mg_out, int *eg_out) {
    int mat_mg = 0, mat_eg = 0;                     /* material: scalar, see avx512 note */
    for (int c = 0; c < 2; c++) {
        const int sign = (c == WHITE) ? 1 : -1;
        for (int pt = 0; pt < 6; pt++) {
            const int cnt = bb_popcount(b->pieces[c][pt]);
            mat_mg += sign * cnt * EW.material_mg[pt];
            mat_eg += sign * cnt * EW.material_eg[pt];
        }
    }

    const __m256i iota8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i acc_mg = _mm256_setzero_si256();
    __m256i acc_eg = _mm256_setzero_si256();

    for (int base = 0; base < 64; base += 8) {
        __m256i codes = _mm256_loadu_si256((const __m256i *)(b->mailbox + base));
        __m256i sqv   = _mm256_add_epi32(iota8, _mm256_set1_epi32(base));
        __m256i idx   = _mm256_or_si256(_mm256_slli_epi32(codes, 6), sqv);
        __m256i packed = _mm256_i32gather_epi32((const int *)FLAT_PST16, idx, 4);
        acc_mg = _mm256_add_epi32(acc_mg, _mm256_srai_epi32(packed, 16));
        acc_eg = _mm256_add_epi32(acc_eg,
                    _mm256_srai_epi32(_mm256_slli_epi32(packed, 16), 16));
    }

    *mg_out = mat_mg + hsum256_epi32(acc_mg);
    *eg_out = mat_eg + hsum256_epi32(acc_eg);
}

void simd_pst_accum(const Board *b, int *mg, int *eg) {
    pst_accum_avx2(b, mg, eg);
}

#else
void simd_pst_accum(const Board *b, int *mg, int *eg) {
    pst_accum_scalar(b, mg, eg);
}
#endif

/* ─────────────────────────────────────────────────────────────────────
 *  Kernel 2: simd_material_imbalance — SF-11 quadratic polynomial
 *  (the body that used to live in eval.c's material_imbalance()).
 * ───────────────────────────────────────────────────────────────────── */

/*
 * MEASURED GUIDANCE — why there is no AVX branch here:
 *
 *   scalar          ~27 ns/call   (Ice Lake, this repo's benchmark)
 *   AVX2  dual-row  ~40 ns/call
 *   AVX-512 dual-row ~46 ns/call
 *
 * The quadratic form is twelve 6-wide dot products followed by a small
 * weighted sum — 36 well-predicted MACs over two 144-byte L1-resident
 * tables.  Any vector formulation needs a horizontal reduction PER ROW
 * (6 reduce_adds minimum, each a serial 5-6 op tree), which costs more
 * than the scalar MAC chain.  Vectorising made it ~1.5× SLOWER, so the
 * dedicated branches were removed rather than shipped as a regression.
 * (The same measurement discipline applies to the material popcounts in
 * simd_pst_accum: they stay scalar on purpose.)
 */
int simd_material_imbalance(const Board *b) {
    int pc[2][6] = {{0}};
    for (int c = 0; c < 2; c++) {
        pc[c][0] = (bb_popcount(b->pieces[c][BISHOP]) > 1) ? 1 : 0;
        for (int pt = PAWN; pt <= QUEEN; pt++)
            pc[c][pt + 1] = bb_popcount(b->pieces[c][pt]);
    }

    int bonus = 0;
    for (int us = 0; us < 2; us++) {
        int them = us ^ 1;
        int sign = (us == WHITE) ? 1 : -1;
        int b_us = 0;
        for (int pt1 = 0; pt1 <= 5; pt1++) {
            if (!pc[us][pt1]) continue;
            int v = 0;
            for (int pt2 = 0; pt2 <= pt1; pt2++)
                v += QuadOurs[pt1][pt2]   * pc[us][pt2]
                   + QuadTheirs[pt1][pt2] * pc[them][pt2];
            b_us += pc[us][pt1] * v;
        }
        bonus += sign * b_us;
    }
    return bonus / 16;
}

/* ─────────────────────────────────────────────────────────────────────
 *  Kernel 3: simd_pick_max — first-maximum index (pick_move's scan).
 * ───────────────────────────────────────────────────────────────────── */

static SIMD_KEEP inline int pick_max_scalar(const int *scores, int idx, int count) {
    int best = idx;
    for (int i = idx + 1; i < count; i++)
        if (scores[i] > scores[best]) best = i;
    return best;
}

#if SALMON_SIMD == 2
int simd_pick_max(const int *scores, int idx, int count) {
    if (count - idx < 16)
        return pick_max_scalar(scores, idx, count);

    /* Pass 1 — max value over [idx, count). */
    __m512i best = _mm512_set1_epi32(INT_MIN);
    int i = idx;
    for (; i + 16 <= count; i += 16)
        best = _mm512_max_epi32(best, _mm512_loadu_si512((const void *)(scores + i)));
    if (i < count) {                                    /* tail: 1..15 lanes */
        const __mmask16 m = (__mmask16)((1u << (count - i)) - 1u);
        const __m512i v   = _mm512_mask_loadu_epi32(best, m, (const void *)(scores + i));
        best = _mm512_max_epi32(best, v);               /* inactive lanes keep `best` */
    }
    const int mval = _mm512_reduce_max_epi32(best);

    /* Pass 2 — first lane equal to mval (masked tail: garbage/OOB lanes
     * can never match because the compare itself is masked). */
    for (i = idx; i + 16 <= count; i += 16) {
        const __mmask16 m = _mm512_cmpeq_epi32_mask(
            _mm512_loadu_si512((const void *)(scores + i)), _mm512_set1_epi32(mval));
        if (m) return i + __builtin_ctz((unsigned)m);
    }
    if (i < count) {
        const __mmask16 valid = (__mmask16)((1u << (count - i)) - 1u);
        const __m512i v = _mm512_maskz_loadu_epi32(valid, (const void *)(scores + i));
        const __mmask16 m = _mm512_mask_cmpeq_epi32_mask(valid, v, _mm512_set1_epi32(mval));
        if (m) return i + __builtin_ctz((unsigned)m);
    }
    return idx;                                          /* unreachable */
}

#elif SALMON_SIMD == 1
int simd_pick_max(const int *scores, int idx, int count) {
    if (count - idx < 8)
        return pick_max_scalar(scores, idx, count);

    __m256i best = _mm256_set1_epi32(INT_MIN);
    int i = idx;
    for (; i + 8 <= count; i += 8)
        best = _mm256_max_epi32(best, _mm256_loadu_si256((const __m256i *)(scores + i)));

    int mval = hmax256_epi32(best);
    for (; i < count; i++)                              /* tail: < 8 lanes */
        if (scores[i] > mval) mval = scores[i];

    for (i = idx; i + 8 <= count; i += 8) {
        const __m256i eq = _mm256_cmpeq_epi32(
            _mm256_loadu_si256((const __m256i *)(scores + i)), _mm256_set1_epi32(mval));
        const int m = _mm256_movemask_ps(_mm256_castsi256_ps(eq));
        if (m) return i + __builtin_ctz((unsigned)m);
    }
    for (; i < count; i++)
        if (scores[i] == mval) return i;
    return idx;                                          /* unreachable */
}

#else
int simd_pick_max(const int *scores, int idx, int count) {
    return pick_max_scalar(scores, idx, count);
}
#endif

/* ─────────────────────────────────────────────────────────────────────
 *  Kernel 4: simd_hist_gather — butterfly-history lookup for a move list.
 * ───────────────────────────────────────────────────────────────────── */

static SIMD_KEEP inline int hist_of(const Move *moves, int i, const int *hist_flat) {
    const int m = (int)moves[i];
    return hist_flat[((m & 0x3F) << 6) | ((m >> 6) & 0x3F)];
}

#if SALMON_SIMD == 2
void simd_hist_gather(const Move *moves, int n, const int *hist_flat, int *out) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        /* 16 move words → 16 int lanes (sign-extension is harmless: only
         * the low 12 bits are used, and they survive the AND). */
        const __m256i mv = _mm256_loadu_si256((const __m256i *)(moves + i));
        const __m512i m  = _mm512_cvtepi16_epi32(mv);
        const __m512i f  = _mm512_and_si512(m, _mm512_set1_epi32(0x3F));
        const __m512i t  = _mm512_and_si512(_mm512_srli_epi32(m, 6), _mm512_set1_epi32(0x3F));
        const __m512i idx = _mm512_add_epi32(_mm512_slli_epi32(f, 6), t);
        _mm512_storeu_si512((void *)(out + i),
                            _mm512_i32gather_epi32(idx, (const void *)hist_flat, 4));
    }
    for (; i < n; i++)
        out[i] = hist_of(moves, i, hist_flat);
}

#elif SALMON_SIMD == 1
void simd_hist_gather(const Move *moves, int n, const int *hist_flat, int *out) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i mv = _mm_loadu_si128((const __m128i *)(moves + i));
        const __m256i m  = _mm256_cvtepi16_epi32(mv);
        const __m256i f  = _mm256_and_si256(m, _mm256_set1_epi32(0x3F));
        const __m256i t  = _mm256_and_si256(_mm256_srli_epi32(m, 6), _mm256_set1_epi32(0x3F));
        const __m256i idx = _mm256_add_epi32(_mm256_slli_epi32(f, 6), t);
        _mm256_storeu_si256((__m256i *)(out + i),
                            _mm256_i32gather_epi32(hist_flat, idx, 4));
    }
    for (; i < n; i++)
        out[i] = hist_of(moves, i, hist_flat);
}

#else
void simd_hist_gather(const Move *moves, int n, const int *hist_flat, int *out) {
    for (int i = 0; i < n; i++)
        out[i] = hist_of(moves, i, hist_flat);
}
#endif
