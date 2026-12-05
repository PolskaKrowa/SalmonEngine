/*
 * simd.h — Dedicated AVX2 / AVX-512 kernels for the evaluate() and
 *           negamax() hot loops
 *
 * ────────────────────────────────────────────────────────────────────────
 *  Why this exists
 * ────────────────────────────────────────────────────────────────────────
 *  A perf profile of the engine shows the two hottest scalar loops are
 *
 *    1. evaluate()  — the material+piece-square accumulation that seeds
 *                     the lazy-eval guard (a data-dependent walk of the
 *                     12 piece bitboards: one PST load + two adds per
 *                     piece), and the 6×6 material-imbalance quadratic
 *                     form;
 *    2. negamax()  — the move-selection scan (pick_move: a serial
 *                     "find first max" over the score array, run once per
 *                     move ⇒ O(n²) int comparisons per node) and the
 *                     butterfly-history lookup in move scoring (one
 *                     random load per move from a 16 KB table).
 *
 *  None of these auto-vectorise: the loop bounds are data-dependent, the
 *  memory references are runtime-indexed gathers, and the accumulations
 *  mix signs per colour.  This file provides hand-written AVX2 and
 *  AVX-512 versions that the compiler cannot discover on its own.
 *
 * ────────────────────────────────────────────────────────────────────────
 *  Compile-time ISA selection
 * ────────────────────────────────────────────────────────────────────────
 *  The active branch is chosen AT COMPILE TIME, before anything runs:
 *
 *      ./configure --enable-simd=avx512   → -mavx512f -mavx512dq …
 *      ./configure --enable-simd=avx2     → -mavx2
 *      ./configure --enable-simd=scalar    → portable baseline (no ISA)
 *      ./configure                         → keeps -march=native, so the
 *                                            compiler macros decide
 *
 *  The macro chain below implements the selection:
 *
 *      SALMON_SIMD_OVERRIDE_SCALAR  (set only by --enable-simd=scalar)
 *      __AVX512F__                  (defined when the TU is compiled with
 *      __AVX2__                      the corresponding -m flags, either
 *                                     from --enable-simd or -march=native)
 *
 *  It mirrors the existing BMI2 convention in bitboard.c: the *compiler
 *  flags* pick the branch; no CPUID probing happens at runtime.  Build
 *  with --enable-simd=avx2 and the binary requires an AVX2 host; build
 *  scalar and it runs anywhere.
 *
 * ────────────────────────────────────────────────────────────────────────
 *  Bit-exactness contract
 * ────────────────────────────────────────────────────────────────────────
 *  Every kernel computes EXACTLY the same integer result as its scalar
 *  counterpart (integer adds re-associate exactly; gathers load the same
 *  values; pick_max reproduces the "first strictly-greater index" tie-break
 *  of the original scan).  Bit-exactness ⇒ identical search trees ⇒ zero
 *  Elo risk from the change; all strength gain comes from NPS.
 */

#pragma once
#include "board.h"

/* ── Compile-time branch selection ─────────────────────────────────── */
#if defined(SALMON_SIMD_OVERRIDE_SCALAR)
#  define SALMON_SIMD 0            /* forced portable baseline */
#elif defined(__AVX512F__)
#  define SALMON_SIMD 2            /* dedicated AVX-512 branch */
#elif defined(__AVX2__)
#  define SALMON_SIMD 1            /* dedicated AVX2 branch */
#else
#  define SALMON_SIMD 0            /* scalar baseline */
#endif

/* Human-readable name of the active branch (for diagnostics). */
#if SALMON_SIMD == 2
#  define SALMON_SIMD_NAME "avx512"
#elif SALMON_SIMD == 1
#  define SALMON_SIMD_NAME "avx2"
#else
#  define SALMON_SIMD_NAME "scalar"
#endif

/*
 * simd_init() — build the flat lookup tables the vector kernels gather
 * from.  MUST be called once at startup, before any search, AFTER
 * board_init()/eval_weights_init() (it reads the PST and quadratic
 * imbalance tables defined in eval.c).
 *
 * In scalar builds this is a no-op (the scalar branches read the eval.c
 * tables directly), so callers do not need to guard it.
 */
void simd_init(void);

/*
 * simd_pst_accum() — material + piece-square accumulation.
 *
 * Computes, for the given board, EXACTLY what the scalar loop in
 * lazy_score() computed:
 *
 *      mg = Σ_pieces ±(EW.material_mg[pt] + PST_MG[pt][pst_sq(c, sq)])
 *      eg = Σ_pieces ±(EW.material_eg[pt] + PST_EG[pt][pst_sq(c, sq)])
 *
 * (± = + for white pieces, − for black; pst_sq mirrors black vertically.)
 *
 * Vector strategy (AVX-512 branch): the mailbox is scanned 16 squares at
 * a time; each mailbox piece code (0..12, 12 = empty) becomes a gather
 * index into a flat 13×64 PACKED table (int16 MG in the high half and
 * int16 EG in the low half of every 32-bit lane; black rows pre-negated
 * and pre-mirrored) — ONE vpgatherdd per block feeds BOTH accumulators
 * (the halves are unpacked with sign-correct shifts before summing).
 * vs. ~4 scalar loads+adds per piece.  The material part (12 popcounts,
 * read from the runtime-tunable EW at call time) stays scalar: it is
 * twelve independent POPCNTs and does not benefit; keeping it scalar
 * also keeps the Texel tuner (which mutates EW at runtime) correct.
 */
void simd_pst_accum(const Board *b, int *mg, int *eg);

/*
 * simd_material_imbalance() — the SF-11 quadratic imbalance polynomial.
 *
 *      bonus = Σ_c sign(c) · Σ_{pt1} pc[c][pt1] ·
 *              Σ_{pt2≤pt1} (QO[pt1][pt2]·pc[c][pt2]
 *                          + QT[pt1][pt2]·pc[c̄][pt2])      / 16
 *
 * SCALAR IN EVERY BUILD — deliberately.  AVX2/AVX-512 formulations were
 * implemented and benchmarked (dual-row vmulld+reduce per row): both
 * measured ~1.5× SLOWER than the 36-MAC scalar chain (per-row horizontal
 * reductions dominate; the tables are 144 bytes of L1).  Numbers are at
 * the definition in simd.c.  Kept in the SIMD file so the decision and
 * its measurement stay next to the kernels it was made against.
 */
int simd_material_imbalance(const Board *b);

/*
 * simd_pick_max() — index of the FIRST maximum in scores[idx..count).
 *
 * Reproduces bit-exactly the original pick_move scan
 *      best = idx; for (i = idx+1; i < count; i++) if (s[i] > s[best]) best = i;
 * (strictly-greater comparisons ⇒ the earliest of equal maxima wins).
 *
 * Vector strategy: pass 1 computes the max value (vpmaxsd, 8/16 ints per
 * step, masked tail); pass 2 finds the first lane equal to it (vpcmpeqd
 * → mask → tzcnt).  This is the O(n²)→O(n²/16) win in the negamax move
 * loop — the scan runs once per move played.
 */
int simd_pick_max(const int *scores, int idx, int count);

/*
 * simd_hist_gather() — butterfly-history lookup for a whole move list.
 *
 * out[i] = hist[MOVE_FROM(moves[i])][MOVE_TO(moves[i])] — the same value
 * score_move() loaded per move, extracted for up to 16 moves per gather
 * (vpgatherdd over the flattened 4096-entry int table; the move words are
 * widened and split into from/to lanes first).
 *
 * Bit-exact: same loads, same integer values.
 */
void simd_hist_gather(const Move *moves, int n, const int *hist_flat, int *out);
