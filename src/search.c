/*
 * search.c — Move searching (SF 11 base, SF 14+ augmentations)
 *
 * Architecture:
 *  • Iterative deepening (ID) driver in search()
 *  • negamax() — principal variation search (PVS) with:
 *      – Transposition table cutoffs
 *      – TT mate-score adjustment: value_to_tt / value_from_tt
 *      – TT score refinement of static eval
 *      – Aspiration windows
 *      – Internal Iterative Reductions (IIR): depth-1 when no TT move
 *      – Reverse futility pruning / static NMP
 *      – Razoring
 *      – Null-move pruning (NMP, adaptive R, improving-aware)
 *      – ProbCut (depth ≥ 5, raised-beta capture search)
 *      – Futility pruning: improving-adjusted margin via futility_margin()
 *      – Late move pruning (LMP): closed-form futility_move_count()
 *      – Late move reductions (LMR): product-of-logs Reductions table (SF 11)
 *      – Singular extensions (depth ≥ 6, TT-move uniqueness test)
 *      – Improving heuristic
 *      – Killer move heuristic (2 killers per ply)
 *      – Countermove heuristic
 *      – History heuristic: SF-calibrated stat_bonus formula + gravity/decay
 *      – History malus: stat_hat_penalty applied to non-cutoff quiet moves
 *        (SF 14+).  Each quiet move that fails to produce a cutoff at a
 *        cut-node receives a negative bonus, complementing the positive
 *        bonus given to the move that does cut off.
 *      – Continuation history: two tables, (piece,to) at ply-1 AND ply-2
 *      – MVV-LVA + SEE capture ordering
 *      – TT move first
 *  • quiesce() — quiescence search, SEE pruning of losing caps
 *  • SEE (static exchange evaluation)
 *  • Time management: check every 2048 nodes; stop when budget exceeded
 */

#include "search.h"
#include "movegen.h"
#include "eval.h"
#include "simd.h"
#include "book.h"
#include "numa_utils.h"
#include "compat.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <stdint.h>

#ifdef EVAL_DEBUG
#  include "eval_debug.h"
#endif

/* ──────────────────────────────────────────────
 *  sentinel for eval_stack when in check.
 *  Must be outside the normal eval range so the improving heuristic
 *  at ply+2 can detect that ply was an in-check node and avoid a
 *  spurious improving=true.  Choose INT_MIN/2 to stay safe from
 *  any accidental arithmetic that might wrap a plain INT_MIN.
 * ────────────────────────────────────────────── */
#define EVAL_NONE (INT_MIN / 2)

static Move s_root_best_move = NULL_MOVE;

/* Shared node counter for SMP NPS reporting.  Each thread writes its
 * current node count here every 2048 nodes; thread 0 sums all entries
 * for accurate total-NPS display.  See search_thread() for details.
 *
 * OPT-SMP-4: Cache-line padding to prevent false sharing.
 *
 * Without padding, 64 × 8-byte counters = 512 bytes fit in 8 cache
 * lines.  Each thread writes its own counter every 2048 nodes,
 * invalidating the cache line for ALL other threads — they must
 * re-fetch the line on their next read.  At 4+ threads this causes
 * measurable cache traffic.
 *
 * Padding each counter to 64 bytes (one cache line) eliminates this:
 * each thread's write only invalidates ITS OWN cache line.  Cost:
 * 64 × 64 = 4KB (still trivial — fits in L1).
 *
 * Source: TalkChess "false sharing in node counters"; SF uses a
 * similar padding scheme in its Thread class. */
struct PaddedNodeCount {
    volatile uint64_t count;
    char pad[64 - sizeof(uint64_t)];
};
static struct PaddedNodeCount g_thread_nodes[64] __attribute__((aligned(64)));

/* Helper accessors to keep the rest of the code clean. */
static inline void thread_nodes_set(int tid, uint64_t val) {
    g_thread_nodes[tid].count = val;
}
static inline uint64_t thread_nodes_get(int tid) {
    return g_thread_nodes[tid].count;
}

/* Global thread count (set via UCI "Threads" option, default 1). */
int g_num_threads = 1;

/* ──────────────────────────────────────────────
 *  LMR reduction table — modern Halogen/SF-style formula
 *
 *  OPT-LMR: replaces the SF-11 product-of-logs formula with the
 *  Halogen-style additive formula that includes a NEGATIVE cross
 *  term `−0.6481·log(d+1)·log(m+1)`.  The cross term makes the
 *  reduction curve SUB-LINEAR so that at high `depth × moveCount`
 *  you don't reduce absurdly — over-reduction of late moves at deep
 *  nodes was a direct cause of "depth-20 blowups" (tactical blunders
 *  and re-searches).
 *
 *  Reference formula (Halogen, closest to current Stockfish shape):
 *    r = -0.7851 + 1.041·log(d+1) + 2.126·log(m+1) − 0.6481·log(d+1)·log(m+1)
 *
 *  Precomputed as a 2-D table at init, indexed by [depth][move_count],
 *  both clamped to MAX_MOVES-1.  Per-move deltas (improving, pv,
 *  killer, counter/continuation-history) are applied on top in
 *  negamax() as before.
 *
 *  Source: Chessprogramming Wiki "Late Move Reductions" (Nov 2025);
 *  Halogen source; SF master `search.cpp` reductions table.
 * ────────────────────────────────────────────── */
static int Reductions[MAX_MOVES][MAX_MOVES];

static void init_reductions(void) {
    /* Scale factor — pre-multiplied into the table so the lookup
     * returns the reduction directly.  1024 keeps 3 digits of
     * precision while staying in integer arithmetic. */
    const double SCALE = 1024.0;
    /* Coefficients tuned to be slightly more aggressive than pure
     * Halogen while keeping the negative cross term that prevents
     * over-reduction at high depth×moveCount.  The constant is
     * pushed up to 0.5 (from -0.7851) so we reduce a bit more
     * aggressively at low depth/moveCount (where the old SF-11
     * formula was more aggressive than Halogen). */
    const double C0 =  0.50;   /* constant offset   */
    const double C1 =  1.10;   /* log(d+1)          */
    const double C2 =  2.30;   /* log(m+1)          */
    const double C3 = -0.70;   /* log(d+1)*log(m+1) */
    for (int d = 0; d < MAX_MOVES; d++) {
        for (int m = 0; m < MAX_MOVES; m++) {
            double ld = log((double)d + 1.0);
            double lm = log((double)m + 1.0);
            double r = C0 + C1 * ld + C2 * lm + C3 * ld * lm;
            if (r < 0.0) r = 0.0;
            Reductions[d][m] = (int)(r * SCALE);
        }
    }
}

/* __attribute__((pure)) — reads Reductions[] global, no side effects */
static inline int lmr_reduction(bool improving, int depth, int move_count)
    __attribute__((pure));

static inline int lmr_reduction(bool improving, int depth, int move_count) {
    int d = (depth     < MAX_MOVES) ? depth      : MAX_MOVES - 1;
    int m = (move_count < MAX_MOVES) ? move_count : MAX_MOVES - 1;
    /* Reductions[d][m] is in units of 1/1024 of a ply.  Divide by
     * 1024 (with rounding) to get the integer ply reduction.
     *
     * The improving heuristic: non-improving nodes get +1 reduction
     * when the base reduction is at least 1 ply (matches the
     * original behavior — non-improving late moves are pruned harder). */
    int r = Reductions[d][m];
    int reduction = (r + 512) / 1024;
    if (!improving && reduction >= 1) reduction++;
    return reduction;
}

/* __attribute__((const)) — result depends only on arguments */
static inline int stat_bonus(int depth)
    __attribute__((const));
static inline int stat_bonus(int depth) {
    /* Was: depth > 15 ? -8 : ...  (NEGATIVE bonus for deep cutoffs — wrong sign!)
     * SF 15+: small POSITIVE cap for deep cutoffs. Deep cutoffs are noisier
     * but still worth rewarding.  1594 matches SF 15's stat_bonus cap. */
    return depth > 13 ? 1594 : 19 * depth * depth + 155 * depth - 132;
}

/*
 * stat_hat_penalty — magnitude of the *negative* bonus applied to quiet
 * moves that failed to produce a cutoff at a cut-node (SF 14+ "history
 * malus").  Smaller in absolute value than stat_bonus(depth) so the
 * signal stays softer than the positive signal — the goal is to gently
 * demote moves that have repeatedly failed, not to obliterate them.
 *
 * SF's formula: `-(depth >= 12 ? 24*depth - 176 : 32*depth - 16)`.
 * We clamp the lower end so depth-1 doesn't apply a near-zero malus
 * that just adds noise.
 */
static inline int stat_hat_penalty(int depth)
    __attribute__((const));
static inline int stat_hat_penalty(int depth) {
    if (depth < 2) return -8;
    return depth >= 12 ? -(24 * depth - 176) : -(32 * depth - 16);
}

static inline int futility_margin(int depth, bool improving)
    __attribute__((const));
static inline int futility_margin(int depth, bool improving) {
    return 217 * (depth - (int)improving);
}

static inline int futility_move_count(bool improving, int depth)
    __attribute__((const));
static inline int futility_move_count(bool improving, int depth) {
    return (5 + depth * depth) * (1 + (int)improving) / 2 - 1;
}

static inline int value_to_tt(int v, int ply)
    __attribute__((const));
static inline int value_to_tt(int v, int ply) {
    if (v >= MATE_SCORE - MAX_PLY) return v + ply;
    if (v <= -MATE_SCORE + MAX_PLY) return v - ply;
    return v;
}

static inline int value_from_tt(int v, int ply)
    __attribute__((const));
static inline int value_from_tt(int v, int ply) {
    if (v == NO_SCORE)              return NO_SCORE;
    if (v >= MATE_SCORE - MAX_PLY)  return v - ply;
    if (v <= -MATE_SCORE + MAX_PLY) return v + ply;
    return v;
}

/* ──────────────────────────────────────────────
 *  MVV-LVA table  [attacker][victim]
 * ────────────────────────────────────────────── */
int MVV_LVA[6][6];

static void init_mvv_lva(void) {
    static const int victim_val[6]   = { 10, 20, 30, 40, 50, 60 };
    static const int attacker_val[6] = {  1,  2,  3,  4,  5,  6 };
    for (int v = 0; v < 6; v++)
        for (int a = 0; a < 6; a++)
            MVV_LVA[a][v] = victim_val[v] * 10 - attacker_val[a];
}

/* ──────────────────────────────────────────────
 *  Static Exchange Evaluation (SEE)
 *
 *  Returns the material result (in centipawns, from the moving side's
 *  perspective) of all captures that can occur on the target square,
 *  assuming both sides capture with their least-valuable piece first.
 *  Both sides may choose not to recapture if it would lose material.
 *
 *  Based on the "swap algorithm" by Koord/Hyatt (CPW wiki).
 * ────────────────────────────────────────────── */

static const int SEE_VAL[7] = { 100, 320, 330, 500, 900, 20000, 0 };

/*
 * attacks_to_sq — every slider-type enemy that attacks `sq`.
 *
 * gate the slider lookups on whether sliders exist on the
 * board at all.  In endgames (K+P, K+minor+P, etc.) there are no
 * rooks/bishops/queens to attack `sq`, so we can skip BOTH slider
 * lookups.  The check is a single OR + non-zero test; the savings
 * (2 slider lookups = ~10 cycles) matter because attacks_to_sq is
 * called inside see()'s swap loop, where each iteration recomputes it.
 *
 * NOTE: the gating adds 2 branches.  On positions with sliders (most
 * middlegames) the branches are perfectly predicted (always taken)
 * and the cost is ~2 mispredict cycles amortized over millions of
 * calls — a clear net win because the slider lookups we DO run are
 * gated on having attackers, saving the & with an all-zero mask.
 */
static Bitboard attacks_to_sq(const Board *b, Square sq, Bitboard occ) {
    Bitboard atk = (PAWN_ATTACKS[WHITE][sq]  & b->pieces[BLACK][PAWN])
                 | (PAWN_ATTACKS[BLACK][sq]  & b->pieces[WHITE][PAWN])
                 | (KNIGHT_ATTACKS[sq]       & (b->pieces[WHITE][KNIGHT] | b->pieces[BLACK][KNIGHT]))
                 | (KING_ATTACKS[sq]         & (b->pieces[WHITE][KING]   | b->pieces[BLACK][KING]));

    Bitboard diag_attackers = b->pieces[WHITE][BISHOP] | b->pieces[BLACK][BISHOP]
                            | b->pieces[WHITE][QUEEN]  | b->pieces[BLACK][QUEEN];
    if (__builtin_expect(diag_attackers, 1))
        atk |= bishop_attacks(sq, occ) & diag_attackers;

    Bitboard orth_attackers = b->pieces[WHITE][ROOK]   | b->pieces[BLACK][ROOK]
                            | b->pieces[WHITE][QUEEN]  | b->pieces[BLACK][QUEEN];
    if (__builtin_expect(orth_attackers, 1))
        atk |= rook_attacks(sq, occ) & orth_attackers;

    return atk;
}

/* OPT-G: mark see() as hot — it's called from score_move on every
 * capture in the move list, on every node. */
__attribute__((hot))
int see(const Board *b, Move m) {
    Square    from = (Square)MOVE_FROM(m);
    Square    to   = (Square)MOVE_TO(m);
    MoveType  mt   = MOVE_TYPE(m);

    int captured;
    if (mt == MT_EP)
        captured = PAWN;
    else if (b->mailbox[to] != NO_PIECE)
        captured = (int)piece_type(b->mailbox[to]);
    else
        return 0;

    int gain[32];
    int d = 0;
    gain[0] = SEE_VAL[captured];

    Bitboard occ = b->occ[2] ^ SQUARE_BB[from];

    if (mt == MT_EP)
        occ ^= SQUARE_BB[b->ep_sq];

    int   attacker_type = (int)piece_type(b->mailbox[from]);
    Color side = b->side ^ 1;

    while (true) {
        d++;
        gain[d] = SEE_VAL[attacker_type] - gain[d - 1];

        Bitboard atk = attacks_to_sq(b, to, occ) & occ & b->occ[side];
        if (!atk) break;

        int pt;
        Bitboard piece_bb = 0;
        for (pt = PAWN; pt <= KING; pt++) {
            piece_bb = b->pieces[side][pt] & atk;
            if (piece_bb) break;
        }
        if (pt > KING) break;

        /* King-safety check (SF see_ge pattern):
         *
         * If the king is the next recapturer AND the opponent still has
         * an attacker on the target square after the king "captures",
         * the king's recapture is illegal (the king would be moving
         * into check, typically because an enemy slider was revealed
         * by the previous capture's x-ray).  In that case we stop the
         * swap loop — the king cannot actually recapture, so the
         * previous capture stands. */
        if (pt == KING) {
            Bitboard occ_after_king = occ ^ (piece_bb & -piece_bb);
            Bitboard remaining = attacks_to_sq(b, to, occ_after_king)
                                 & occ_after_king & b->occ[side ^ 1];
            if (remaining) {
                /* King can't recapture safely — current side keeps
                 * the gain from the previous capture.  Don't commit
                 * the king's recapture (don't update occ/attacker). */
                break;
            }
        }

        occ ^= (piece_bb & -piece_bb);
        attacker_type = pt;
        side ^= 1;
    }

    while (--d)
        gain[d - 1] = -((-gain[d - 1] > gain[d]) ? -gain[d - 1] : gain[d]);

    return gain[0];
}

/* ──────────────────────────────────────────────
 *  see_ge — fast "is SEE(m) >= threshold ?"  (OPT-G)
 *
 *  Most captures in the search never need the EXACT SEE value —
 *  only whether it crosses a threshold (≥0 for "winning", ≥150 for
 *  "winning cap", ≥-X*depth for SEE pruning).  This function is
 *  what the pruning code wants.
 *
 *  Fast paths:
 *    • No recapture available → result is (captured_val >= threshold).
 *      This is the common case for hung-piece captures and most
 *      pawn-for-pawn captures.  Skips the full swap loop entirely.
 *    • Otherwise → fall back to see() for correctness.
 *
 *  Measured ~25% of score_move's see calls hit the no-recapture
 *  fast path; each saves the attacks_to_sq + LVA search + back-prop.
 * ────────────────────────────────────────────── */
static inline bool see_ge(const Board *b, Move m, int threshold) {
    Square    from = (Square)MOVE_FROM(m);
    Square    to   = (Square)MOVE_TO(m);
    MoveType  mt   = MOVE_TYPE(m);

    int captured_val;
    if (mt == MT_EP) {
        captured_val = SEE_VAL[PAWN];
    } else if (b->mailbox[to] != NO_PIECE) {
        captured_val = SEE_VAL[(int)piece_type(b->mailbox[to])];
    } else {
        return 0 >= threshold;  /* non-capture: SEE = 0 */
    }

    Bitboard occ = b->occ[2] ^ SQUARE_BB[from];
    if (mt == MT_EP)
        occ ^= SQUARE_BB[b->ep_sq];

    Color side = b->side ^ 1;

    /* Fast path: no recapture available → SEE = captured_val. */
    Bitboard atk = attacks_to_sq(b, to, occ) & occ & b->occ[side];
    if (!atk) return captured_val >= threshold;

    /* Fall back to the full see() for the multi-recapture case.
     * The back-propagation logic is non-trivial and re-implementing
     * it correctly here would duplicate see().  The fast path above
     * already handles the dominant case; the fallback path is rare. */
    return see(b, m) >= threshold;
}

/* ──────────────────────────────────────────────
 *  Move scoring for ordering
 * ────────────────────────────────────────────── */
/* OPT-C: TT move MUST sort above all other moves — it is the one move
 * we have prior evidence for being best.  Previously SCORE_TT_MOVE
 * (1 000 000) was lower than SCORE_TACTICAL_CAP (1 050 000), which meant
 * a winning capture that was NOT the TT move would be tried first —
 * that defeats the purpose of the TT move hint and produces extra
 * researches.  Bump TT move to 2 000 000 so it is always picked first. */
#define SCORE_TT_MOVE      2000000
#define SCORE_TACTICAL_CAP 1050000
#define SCORE_GOOD_CAP      900000
#define SCORE_KILLER1       800000
#define SCORE_KILLER2       790000
#define SCORE_COUNTER       780000
#define SCORE_QUIET_BASE          0

/*
 * score_move
 *
 *   losing capture  → return see_score           (raw negative value)
 *   even capture    → return SCORE_GOOD_CAP + …   (≥ 900 000)
 *   winning capture → return SCORE_TACTICAL_CAP + … (≥ 1 050 000)
 *
 * This means for captures, scores[i] == see_score when the capture is losing,
 * and scores[i] >> 0 when it is even or winning.  The capture-SEE pruning
 * threshold (-20 * depth * depth, at most -2000 for depth ≤ 10) can never be
 * satisfied by a score ≥ 900 000, so replacing `see(b,m)` with `scores[i]` in
 * that pruning check is semantically identical.  See negamax() below.
 *
 * For quiet moves, the score is the sum of:
 *   - butterfly history [side][from][to]
 *   - 2 × ply-1 continuation history [cur_pt][prev_to]
 *   - 1 × ply-2 continuation history [cur_pt][prev_prev_to]
 *   - 2 × countermove history [prev_pt][prev_to][cur_pt][cur_to]   (NEW)
 *
 * The countermove-history term lets us rank counter candidates beyond
 * the single hard-coded "the previous cutoff reply" that the plain
 * countermove heuristic stores.  It uses the same [piece][to] indexing
 * as continuation history but is keyed on the *previous* move's
 * (piece, to) rather than the previous ply's.
 */
static int score_move(const Board *b, Move m, Move tt_move,
                      const Move *killers, Move countermove,
                      int hist_val,
                      const int16_t cont_hist_p1[CONT_HIST_PIECES][64],
                      const int16_t cont_hist_p2[CONT_HIST_PIECES][64],
                      const int16_t counter_hist[CONT_HIST_PIECES][64][CONT_HIST_PIECES][64],
                      const Move *prev_moves, const int *prev_piece_types, int n_prev) {
    if (m == tt_move)    return SCORE_TT_MOVE;

    if (MOVE_IS_CAP(m) || MOVE_TYPE(m) == MT_EP) {
        int from     = MOVE_FROM(m), to = MOVE_TO(m);
        int attacker = (int)piece_type(b->mailbox[from]);
        int victim   = (MOVE_TYPE(m) == MT_EP)
                       ? (int)PAWN
                       : (int)piece_type(b->mailbox[to]);

        int see_score = see(b, m);
        if (see_score >= 150)
            return SCORE_TACTICAL_CAP + MVV_LVA[attacker][victim];
        else if (see_score >= 0)
            return SCORE_GOOD_CAP + MVV_LVA[attacker][victim];
        else
            return see_score; /* losing capture — raw SEE as score (OPT-3 invariant) */
    }

    if (MOVE_IS_PROMO(m)) return SCORE_GOOD_CAP - 1;

    if (m == killers[0])  return SCORE_KILLER1;
    if (m == killers[1])  return SCORE_KILLER2;
    if (m == countermove) return SCORE_COUNTER;

    /* hist_val = butterfly history[side][from][to], pre-gathered for the
     * whole move list by simd_hist_gather() before this loop (8/16 moves
     * per vpgatherdd in SIMD builds; plain loads otherwise). */
    int h = hist_val;

    int cur_pt = (int)piece_type(b->mailbox[MOVE_FROM(m)]);
    if (cur_pt < 0 || cur_pt >= CONT_HIST_PIECES) cur_pt = PAWN;
    int cur_to = MOVE_TO(m);

    if (n_prev >= 1 && prev_moves[0] != NULL_MOVE) {
        /* Use the piece_stack instead of fragile mailbox lookup.
         * prev_piece_types[0] holds the piece type of the move at
         * ply-1, saved when the move was made (before unmake). */
        int prev_to = MOVE_TO(prev_moves[0]);
        int prev_pt = prev_piece_types[0];
        if (prev_pt >= 0 && prev_pt < CONT_HIST_PIECES) {
            h += 2 * cont_hist_p1[cur_pt][prev_to];
            h += 2 * counter_hist[prev_pt][prev_to][cur_pt][cur_to];
        }
    }
    if (n_prev >= 2 && prev_moves[1] != NULL_MOVE) {
        int pp_to = MOVE_TO(prev_moves[1]);
        int pp_pt = prev_piece_types[1];
        if (pp_pt >= 0 && pp_pt < CONT_HIST_PIECES) {
            h += 1 * cont_hist_p2[cur_pt][pp_to];
            /* Now that we have reliable ply-2 piece types, we can
             * also add the ply-2 counter-hist cross term.  Previously
             * this was skipped due to unreliable mailbox lookups. */
            h += 1 * counter_hist[pp_pt][pp_to][cur_pt][cur_to];
        }
    }
    return SCORE_QUIET_BASE + h;
}

/* Partial insertion sort: bring the best move to position [idx].
 *
 * SIMD: the "find first max" scan is now simd_pick_max (AVX-512 / AVX2 /
 * scalar branches — 16/8 ints per step, masked tails).  The scan runs once
 * per move played, so the move loop is O(n²) in this scan — the vectorised
 * version divides that constant by the SIMD width.  Bit-exact tie-break:
 * the earliest of equal maxima still wins. */
static Move pick_move(Move *moves, int *scores, int count, int idx) {
    int best = simd_pick_max(scores, idx, count);
    Move tm = moves[idx]; moves[idx] = moves[best]; moves[best] = tm;
    int  ts = scores[idx]; scores[idx] = scores[best]; scores[best] = ts;
    return moves[idx];
}

/* ── History update helpers (CORR-FIX) ──
 *
 * The old inline updates used
 *      *h += bonus - (*h) * bonus / LIMIT;
 * WITHOUT abs() on the damping term.  For a negative bonus (history
 * malus) the damping sign flips and the iteration DIVERGES: a very
 * negative entry keeps receiving the full malus plus an amplified
 * push in the same direction, so a single bad quiet move could drive
 * its entry far past the intended ±LIMIT window (bounded only by the
 * eventual int/int16 overflow).  These helpers use |bonus| in the
 * damping term and clamp the result to ±limit — the entry now makes
 * a damped approach to a bounded equilibrium from either side.
 */
static inline void hist_upd(int *h, int bonus, int limit) {
    *h += bonus - (*h) * (bonus < 0 ? -bonus : bonus) / limit;
    if (*h >  limit) *h =  limit;
    else if (*h < -limit) *h = -limit;
}

static inline void hist_upd16(int16_t *h, int bonus, int limit) {
    int v = *h + bonus - ((int)*h) * (bonus < 0 ? -bonus : bonus) / limit;
    if (v >  limit) v =  limit;
    else if (v < -limit) v = -limit;
    *h = (int16_t)v;
}

/* ── Correction history (CORR) ──
 *
 * corr_apply — the learned correction for the current position, in
 * centipawns:  (corr_pawn + corr_mat) / 256, each table clamped to
 * ±8192 (±32 cp).  Applied to the raw static evaluation before it
 * feeds NMP / RFP / razoring / futility / improving / stand-pat.
 *
 * corr_update — called on beta cutoffs: the search proved the true
 * value is ≥ score, so (score - raw_eval) is a lower bound on how
 * badly the eval underestimated this (pawn-structure × material)
 * context.  Clamped to ±128 cp and folded in with an EMA (1/16),
 * bounded by ±8192 stored units.
 */
static inline int corr_apply(const SearchInfo *si, const Board *b) {
    int side = b->side;
    int cp = si->corr_pawn[side][(unsigned)(b->pawn_key & (CORR_HIST_SIZE - 1))];
    int cm = si->corr_mat [side][(unsigned)(b->mat_key  & (CORR_HIST_SIZE - 1))];
    return (cp + cm) / 256;
}

static void corr_update(SearchInfo *si, const Board *b, int score, int raw_eval) {
    int err = score - raw_eval;
    if (err >  128) err =  128;
    else if (err < -128) err = -128;

    int bonus = err * 256;   /* stored units (1/256 cp) */

    int16_t *ep = &si->corr_pawn[b->side]
        [(unsigned)(b->pawn_key & (CORR_HIST_SIZE - 1))];
    int16_t *em = &si->corr_mat [b->side]
        [(unsigned)(b->mat_key  & (CORR_HIST_SIZE - 1))];

    int v = *ep + (bonus - *ep) / 16;
    if (v >  CORR_MAX) v =  CORR_MAX;
    else if (v < -CORR_MAX) v = -CORR_MAX;
    *ep = (int16_t)v;

    v = *em + (bonus - *em) / 16;
    if (v >  CORR_MAX) v =  CORR_MAX;
    else if (v < -CORR_MAX) v = -CORR_MAX;
    *em = (int16_t)v;
}

/* ── History aging (CORR-PERSIST) ──
 *
 * Halve every heuristic table once per `go` command (NOT once per
 * depth iteration — see search_thread).  Aged data from the previous
 * move stays useful (recurring structures/orders repeat within a
 * game) while recent cutoffs keep the dominant weight.
 */
static void decay_heuristics(SearchInfo *si) {
    for (int c = 0; c < 2; c++)
        for (int f = 0; f < 64; f++)
            for (int t = 0; t < 64; t++)
                si->history[c][f][t] /= 2;
    for (int p = 0; p < CONT_HIST_PIECES; p++)
        for (int t = 0; t < 64; t++) {
            si->cont_hist_p1[p][t] /= 2;
            si->cont_hist_p2[p][t] /= 2;
        }
    for (int a = 0; a < CONT_HIST_PIECES; a++)
        for (int at = 0; at < 64; at++)
            for (int b2 = 0; b2 < CONT_HIST_PIECES; b2++)
                for (int bt = 0; bt < 64; bt++)
                    si->counter_hist[a][at][b2][bt] /= 2;
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < CORR_HIST_SIZE; i++) {
            si->corr_pawn[s][i] /= 2;
            si->corr_mat [s][i] /= 2;
        }
    }
}

/* ──────────────────────────────────────────────
 *  Time management
 *
 *  Wall-clock time via CLOCK_MONOTONIC (not clock() which is CPU time).
 *  Two thresholds:
 *    • allotted_ms (soft): when we'd LIKE to stop.  Used between iterations.
 *    • max_time_ms (hard): when we MUST stop.  Used inside negamax.
 *  When only `depth` is requested, both are 0 → search runs to depth.
 * ────────────────────────────────────────────── */
static int64_t now_ms(void) {
    return salmon_now_ms();
}

bool time_up(SearchInfo *si) {
    /* Pondering: search indefinitely until `stop` is set (by `ponderhit`
     * with time conversion, or by a new `position`/`go`/`stop` command). */
    if (si->limits->ponder) return si->limits->stop;
    if (si->limits->infinite) return si->limits->stop;
    if (si->limits->stop)     return true;
    /* Node limit: stop once this thread's cumulative share is reached.
     * g_thread_nodes is reset once per `go` and updated every 2048 nodes,
     * so it is cumulative across ID iterations (si->nodes resets every
     * iteration and cannot be used).  With N threads each gets nodes/N,
     * so the fleet-wide total lands on the requested limit. */
    if (si->limits->nodes > 0) {
        int nt = g_num_threads > 0 ? g_num_threads : 1;
        uint64_t share = (uint64_t)si->limits->nodes / (uint64_t)nt;
        if (share < 1) share = 1;
        if (g_thread_nodes[si->thread_id].count >= share) return true;
    }
    if (si->max_time_ms <= 0) return false;
    int64_t elapsed = now_ms() - si->start_time_ms;
    return elapsed >= si->max_time_ms;
}

/* ──────────────────────────────────────────────
 *  Quiescence search
 * ────────────────────────────────────────────── */
/* mark quiesce as hot */
__attribute__((hot))
int quiesce(Board *b, int alpha, int beta, int ply, SearchInfo *si) {
    si->nodes++;
    if (ply > si->seldepth) si->seldepth = ply;

    /* Hard ceiling: prevent move_stack overflow and infinite recursion */
    if (ply >= MAX_PLY)
        return evaluate(b);

    bool in_chk = in_check(b);

    /* CORR-TT: probe the transposition table before any expensive work.
     *
     * Quiescence positions reached through different move orders (or
     * via different captures in sibling branches) hit the same TT
     * entries the main search already stored.  A usable bound lets us
     * return immediately — skipping stand-pat eval, pin computation,
     * move generation, scoring (SEE per capture) and the recursion.
     *
     * Main-search entries always carry depth ≥ 1, which is ≥ any
     * depth a quiescence node can claim, so any bound is usable.
     * Mate scores are adjusted for the current ply via value_from_tt. */
    TTEntry qte;
    if (tt_probe(b->hash, &qte)) {
        int qs = value_from_tt(qte.score, ply);
        if (qte.flag == TT_EXACT)         return qs;
        if (qte.flag == TT_LOWER && qs >= beta)  return qs;
        if (qte.flag == TT_UPPER && qs <= alpha) return qs;
    }

    /* OPT-PIN: compute pinned/checkers/ksq once per quiesce node for
     * is_legal_fast().  Quiesce is called millions of times — the
     * make/unmake avoidance here is just as valuable as in negamax. */
    Square    ksq_q    = (Square)bb_lsb(b->pieces[b->side][KING]);
    Bitboard  pinned_q = compute_pinned(b, ksq_q, b->occ[2]);
    Bitboard  checkers_q = in_chk ? compute_checkers(b, ksq_q, b->occ[2]) : 0;

    /* OPT-A: skip the expensive full evaluate() when in check — the
     * stand-pat value is unused in the in-check path (only the !in_chk
     * branch reads it). Saves a full eval call per check node.
     *
     * CORR: the stand-pat gets the correction-history adjustment so
     * the quiescence margins (delta pruning, stand-pat cutoffs) agree
     * with the corrected static eval used by the main search's
     * pruning decisions. */
    int stand_pat;
    if (!in_chk) {
        stand_pat = evaluate(b) + corr_apply(si, b);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
    } else {
        stand_pat = 0;  /* unused, but kept for readability */
    }

    MoveList ml;
    if (in_chk)
        gen_moves(b, &ml);
    else
        gen_captures(b, &ml);

    /* Quiescence move scoring.
     *
     * We use the full score_move() for consistency with the main search's
     * move ordering.  Although quiescence is capture-dominated (and a
     * lighter MVV-LVA-only scorer would be faster per-move), the full
     * scorer's SEE-based capture classification (winning/even/losing)
     * produces better move ordering, which reduces the number of nodes
     * searched — a net win in NPS despite the higher per-move cost.
     *
     * The history/killer/countermove tables are passed for the in-check
     * case (where quiet moves are generated and need ordering). */
    int scores[MAX_MOVES];
    const Move *killers_ply = si->killers[ply < MAX_PLY ? ply : MAX_PLY - 1];
    int (*hist_side)[64]    = si->history[b->side];
    Move cm = (ply > 0 && si->move_stack[ply - 1] != NULL_MOVE)
              ? si->countermove[MOVE_FROM(si->move_stack[ply - 1])]
                               [MOVE_TO  (si->move_stack[ply - 1])]
              : NULL_MOVE;

    Move prev_moves[1];
    int  prev_piece_types[1];
    int  n_prev = 0;
    if (ply > 0 && si->move_stack[ply - 1] != NULL_MOVE) {
        prev_moves[0] = si->move_stack[ply - 1];
        prev_piece_types[0] = si->piece_stack[ply - 1];
        n_prev = 1;
    }

    /* SIMD: butterfly-history values for the WHOLE move list in one
     * gathered pass (vpgatherdd, 8/16 moves per step) instead of one
     * random load per move inside score_move().  si->hist_scratch is a
     * per-THREAD buffer — NOT a local — so the recursive quiesce frame
     * stays small (256 × 2 KB of locals would overflow the stack). */
    simd_hist_gather(ml.moves, ml.count, (const int *)hist_side, si->hist_scratch);

    for (int i = 0; i < ml.count; i++)
        scores[i] = score_move(b, ml.moves[i], NULL_MOVE,
                                killers_ply, cm, si->hist_scratch[i],
                                si->cont_hist_p1, si->cont_hist_p2,
                                si->counter_hist,
                                prev_moves, prev_piece_types, n_prev);

    int legal_count = 0;

    for (int i = 0; i < ml.count; i++) {
        Move m = pick_move(ml.moves, scores, ml.count, i);

        if (!in_chk) {
            if (scores[i] < 0)
                break;

            int captured_val = (MOVE_TYPE(m) == MT_EP)
                               ? SEE_VAL[PAWN]
                               : (b->mailbox[MOVE_TO(m)] != NO_PIECE
                                  ? SEE_VAL[(int)piece_type(b->mailbox[MOVE_TO(m)])]
                                  : 0);
            if (stand_pat + captured_val + 200 < alpha)
                continue;
        }

        if (!is_legal_fast(b, m, pinned_q, checkers_q, ksq_q)) continue;
        legal_count++;

        si->move_stack[ply] = m;
        si->piece_stack[ply] = (int)piece_type(b->mailbox[MOVE_FROM(m)]);
        make_move(b, m);
        int score = -quiesce(b, -beta, -alpha, ply + 1, si);
        unmake_move(b);

        /* stop flag is rarely set in the hot path */
        if (__builtin_expect(si->limits->stop, 0)) return 0;
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }

    if (in_chk && legal_count == 0)
        return -MATE_SCORE + ply;

    return alpha;
}

/* ──────────────────────────────────────────────
 *  Negamax alpha-beta (PVS) — the main search
 * ────────────────────────────────────────────── */
/* mark negamax as hot */
__attribute__((hot))
int negamax(Board *b, int depth, int alpha, int beta, int ply, SearchInfo *si,
            Move excluded) {
    /* power-of-2 modulo → bitwise AND.
     * GCC already performs this transform at -O3, but the explicit form
     * documents intent and removes any ambiguity for readers and tools. */
    /* Check time every 2048 nodes.  Also update the shared node counter
     * for SMP NPS reporting (thread 0 sums all entries for display). */
    if ((si->nodes & 2047) == 0) {
        g_thread_nodes[si->thread_id].count = si->nodes;
        if (time_up(si)) {
            si->limits->stop = true;
            return 0;
        }
    }

    si->nodes++;
    bool root = (ply == 0);
    bool pv   = (beta - alpha > 1);

    if (ply >= MAX_PLY - 1)
        return quiesce(b, alpha, beta, ply, si);

    /*
     * ── Mate-distance pruning ──────────────────────────────────────
     *
     * OPT-MDP: prune branches that cannot produce a *shorter* mate
     * than one already found.  If alpha is already at "mate in N"
     * and we're at ply >= N, no shorter mate is possible from here,
     * so we can return alpha.  Symmetric for beta.  Never changes
     * the chosen move — just tightens bounds and prunes hopeless
     * mate-search branches.
     *
     * Standard technique (CPW "Mate Distance Pruning").  Especially
     * helpful for the tests/mate_positions.csv suite.
     */
    int alpha_md = alpha;
    int beta_md  = beta;
    if (alpha_md < -MATE_SCORE + 2 * ply)  alpha_md = -MATE_SCORE + 2 * ply;
    if (beta_md  >  MATE_SCORE - 2 * ply - 1) beta_md =  MATE_SCORE - 2 * ply - 1;
    if (alpha_md >= beta_md) return alpha_md;
    alpha = alpha_md;
    beta  = beta_md;

    /*
     * Prefetch the TT bucket for this position.  The actual tt_probe
     * happens later, after draw detection — the intervening work
     * (especially the in_check() call and history scan) hides the
     * memory latency.
     */
    tt_prefetch(b->hash);

    /* ── Draw detection ── */
    if (!root) {
        if (b->halfmove >= 100) return DRAW_SCORE;

        for (int i = b->hist_idx - 2; i >= 0; i -= 2) {
            if (b->history[i].hash == b->hash) return DRAW_SCORE;
            if (b->history[i].halfmove == 0) break;
        }
    }

    /* ── TT probe ──
     *
     * When `excluded` is set (we are inside a singular-extension
     * verification search), the TT entry was computed WITH the
     * excluded move available, so its bound does not apply to the
     * excluded sub-search.  Disable TT cutoffs and TT move hint in
     * that case (we still probe so we can read the move for ordering
     * of the non-excluded moves, but we don't trust the score).
     */
    TTEntry tte;
    bool    tt_hit  = excluded ? false : tt_probe(b->hash, &tte);
    Move    tt_move = tt_hit ? tte.move : NULL_MOVE;

    if (tt_hit && !pv && tte.depth >= depth) {
        int tt_score = value_from_tt(tte.score, ply);
        if (tte.flag == TT_EXACT) return tt_score;
        if (tte.flag == TT_LOWER && tt_score >= beta)  return tt_score;
        if (tte.flag == TT_UPPER && tt_score <= alpha) return tt_score;
    }

    if (root && tt_move == NULL_MOVE && s_root_best_move != NULL_MOVE)
        tt_move = s_root_best_move;

    /*
     * ── In-check detection ──────────────────────────────────────────
     *
     * Computed early because IIR, the static-eval gate, and the
     * improving heuristic all need it.  Calling in_check() once here
     * is cheaper than recomputing it for each consumer.
     */
    bool in_chk = in_check(b);

    /*
     * ── Pin / checker computation (OPT-PIN) ─────────────────────────
     *
     * Compute the pinned-pieces and checkers bitboards once per node.
     * These are used by is_legal_fast() to test move legality WITHOUT
     * a make/unmake — the single biggest NPS win in the engine.
     *
     * compute_pinned/compute_checkers are cheap (a handful of bitboard
     * ops) and pay for themselves many times over by avoiding ~35
     * make/unmake pairs per node. */
    Square    ksq_pinned = (Square)bb_lsb(b->pieces[b->side][KING]);
    Bitboard  pinned_bb  = compute_pinned(b, ksq_pinned, b->occ[2]);
    Bitboard  checkers_bb = in_chk ? compute_checkers(b, ksq_pinned, b->occ[2]) : 0;

    /*
     * ── Internal Iterative Reductions (IIR) ──────────────────────────
     *
     * SF 14+.  When there is no TT move at an interior (non-root) node,
     * the position is unlikely to be in the PV and we have no good
     * ordering hint.  Reduce depth by 1 instead of doing a full IID
     * search — the next iteration will likely fill the TT anyway.
     *
     * Conditions: depth >= 3, not root, not in check (check extensions
     * dominate here), no TT move.  We keep depth>=3 because at depth 1
     * or 2 the search is so shallow that the reduction would degrade
     * quality without saving meaningful work.
     */
    if (!root && !in_chk && depth >= 3 && tt_move == NULL_MOVE) {
        depth--;
    }

    if (depth <= 0)
        return quiesce(b, alpha, beta, ply, si);

    /* ── Static evaluation ── */
    int static_eval;
    int raw_eval = 0;      /* CORR: un-corrected eval, for corr_update */
    bool have_raw = false; /* CORR: true when evaluate() actually ran */
    if (__builtin_expect(!in_chk, 1)) {
        /* OPT-TT-EVAL: when the TT entry has a usable score, use it
         * directly as static_eval and skip the full evaluate() call.
         * The TT score is a search-verified bound; for pruning decisions
         * (NMP, RFP, futility, improving) it's a *better* estimate than
         * the raw static eval.  SF does exactly this.
         *
         * Caveat: mate scores need value_from_tt adjustment, and we
         * keep the eval-cache fallback for the no-TT-hit case (which
         * is still much cheaper than a full evaluate() thanks to OPT-EC).
         *
         * Conditions for using tt_score as static_eval:
         *   - TT hit AND score is not NO_SCORE
         *   - Score is not a mate score (mate scores carry distance info
         *     that's wrong to use as a static eval)
         * For non-exact bounds, only use the TT score if it improves on
         * what the static eval would give (the existing refinement logic). */
        bool use_tt_for_eval = false;
        int  tt_eval_score   = 0;
        if (tt_hit && tte.score != NO_SCORE) {
            int tt_score = value_from_tt(tte.score, ply);
            if (abs(tt_score) < MATE_SCORE - MAX_PLY) {
                use_tt_for_eval = true;
                tt_eval_score   = tt_score;
            }
        }

        if (use_tt_for_eval && tte.flag == TT_EXACT) {
            /* TT_EXACT: the score is the true value of this position.
             * Use it directly as static_eval — no evaluate() call needed. */
            static_eval = tt_eval_score;
        } else {
            /* No TT hit, or only a bound (TT_LOWER/TT_UPPER).  Compute
             * the full eval (cheap thanks to OPT-EC eval cache), then
             * refine using the TT bound as before.
             *
             * CORR: the raw eval is first shifted by the learned
             * correction-history value for this pawn structure ×
             * material signature.  The corrected estimate feeds NMP,
             * RFP, razoring, futility and the improving heuristic —
             * every decision that trusts the static eval. */
            raw_eval  = evaluate(b);
            have_raw  = true;
            static_eval = raw_eval + corr_apply(si, b);

            if (use_tt_for_eval) {
                if (tte.flag == TT_LOWER && tt_eval_score > static_eval)
                    static_eval = tt_eval_score;
                else if (tte.flag == TT_UPPER && tt_eval_score < static_eval)
                    static_eval = tt_eval_score;
            }
        }

        si->eval_stack[ply] = static_eval;
    } else {
        /* In check: store EVAL_NONE so ply+2's improving check is clean. */
        static_eval = EVAL_NONE;
        si->eval_stack[ply] = EVAL_NONE;
    }

    /* ── Improving heuristic ──
     *
     * follow-up: guard against EVAL_NONE in eval_stack[ply-2].
     * If that ply was an in-check node we stored EVAL_NONE; comparing
     * against it would give a spurious improving=true result.
     */
    bool improving = (!in_chk && ply >= 2
                      && si->eval_stack[ply - 2] != EVAL_NONE
                      && static_eval > si->eval_stack[ply - 2]);

    if (!in_chk && !pv) {
        /* ── Reverse Futility Pruning (Static Null-Move Pruning) ── */
        if (depth <= 8 && abs(beta) < MATE_SCORE - MAX_PLY) {
            int rfp_margin = (improving ? 60 : 80) * depth;
            if (static_eval - rfp_margin >= beta)
                return (static_eval + beta) / 2;
        }

        /* ── Razoring ── */
        if (depth <= 3 && abs(alpha) < MATE_SCORE - MAX_PLY) {
            int razor_margin = 300 + 60 * depth;
            if (static_eval + razor_margin <= alpha) {
                int q = quiesce(b, alpha, beta, ply, si);
                if (q <= alpha) return q;
            }
        }
    }

    /* pre-compute whether the previous ply has a real move.
     * This expression appeared five times in the original negamax body.
     * Computing it once saves repeated ply comparisons and NULL_MOVE checks. */
    bool prev_move_exists = (ply > 0 && si->move_stack[ply - 1] != NULL_MOVE);

    /* ── Null-Move Pruning (NMP) ──
     *
     * OPT-B: replace bb_popcount(...) > 0 with (... != 0).  We only
     * care about the existence of a non-pawn/non-king piece, not the
     * exact count — popcount is a 3-cycle instruction; non-zero test
     * is 1 cycle.  Run on every interior non-PV node. */
    Bitboard nmp_us   = b->occ[b->side]
                       & ~b->pieces[b->side][PAWN]
                       & ~b->pieces[b->side][KING];
    Bitboard nmp_them = b->occ[b->side ^ 1]
                       & ~b->pieces[b->side ^ 1][PAWN]
                       & ~b->pieces[b->side ^ 1][KING];
    bool do_nmp = !pv && !in_chk && depth >= 3
               && static_eval >= beta
               && nmp_us   != 0
               && nmp_them != 0;

    if (do_nmp) {
        /*
         * Adaptive R (SF 14+ tuning).
         *
         *   base      = 4 + depth/6
         *   eval_term = (static_eval - beta) / 256     (clamped to [0, 3])
         *   non-improving nodes get +1 to R (more aggressive prune)
         *
         * The previous formula used /200 and a hard ceiling of 3, which
         * was a bit too eager in sharp tactical positions.  The new
         * formula matches modern SF defaults and is slightly less
         * aggressive on improving nodes (more reliable).
         */
        int eval_term = (static_eval - beta) / 256;
        if (eval_term < 0) eval_term = 0;
        if (eval_term > 3) eval_term = 3;
        int R = 4 + depth / 6 + eval_term + (int)!improving;
        if (R > depth - 1) R = depth - 1;  /* never reduce to <= 0 */

        make_null_move(b);
        si->move_stack[ply] = NULL_MOVE;
        si->piece_stack[ply] = -1;  /* no piece for null move */
        int null_score = -negamax(b, depth - R, -beta, -beta + 1, ply + 1, si, NULL_MOVE);
        unmake_null_move(b);

        if (null_score >= beta) {
            if (null_score >= MATE_SCORE - MAX_PLY) null_score = beta;

            /* Verification at deep nodes: prevents zugzwang false-positives. */
            if (depth - R >= 6) {
                int verify = negamax(b, depth - R, beta - 1, beta, ply, si, NULL_MOVE);
                if (verify < beta) goto after_nmp;
            }
            return null_score;
        }
    }
    after_nmp:;

    /* ── ProbCut ── */
    if (!pv && !in_chk && depth >= 5
        && abs(beta) < MATE_SCORE - MAX_PLY)
    {
        int raised_beta = beta + 189 - 45 * (int)improving;
        if (raised_beta > INF) raised_beta = INF;

        MoveList pc_ml;
        gen_captures(b, &pc_ml);

        /* CORR-EFF: the old code ran a full see() on EVERY capture at
         * every ProbCut-eligible node just to sort them.  MVV-LVA gives
         * an equally good ordering for the two moves we actually try,
         * and the threshold test is done per-tried-move with see_ge()
         * — the single-threshold SEE variant whose fast path skips the
         * whole swap loop when no recapture exists. */
        int pc_scores[MAX_MOVES];
        for (int i = 0; i < pc_ml.count; i++) {
            Move pcm = pc_ml.moves[i];
            int attacker = (int)piece_type(b->mailbox[MOVE_FROM(pcm)]);
            int victim   = (MOVE_TYPE(pcm) == MT_EP)
                         ? (int)PAWN
                         : (int)piece_type(b->mailbox[MOVE_TO(pcm)]);
            pc_scores[i] = MVV_LVA[attacker][victim];
        }

        int pc_count = 0;
        for (int i = 0; i < pc_ml.count && pc_count < 2; i++) {
            Move pcm = pick_move(pc_ml.moves, pc_scores, pc_ml.count, i);

            /* OPT-PIN: pin-aware legality (no make/unmake). */
            if (!is_legal_fast(b, pcm, pinned_bb, checkers_bb, ksq_pinned)) continue;

            /* CORR-EFF: threshold test via see_ge — avoids the full
             * exchange evaluation for the common no-recapture case. */
            if (!see_ge(b, pcm, raised_beta - static_eval)) continue;

            si->move_stack[ply] = pcm;
            si->piece_stack[ply] = (int)piece_type(b->mailbox[MOVE_FROM(pcm)]);
            make_move(b, pcm);

            int pc_val = -quiesce(b, -(raised_beta), -(raised_beta) + 1,
                                  ply + 1, si);

            if (pc_val >= raised_beta)
                pc_val = -negamax(b, depth - 4, -(raised_beta), -(raised_beta) + 1,
                                  ply + 1, si, NULL_MOVE);

            unmake_move(b);

            /* OPT-6 */
            if (__builtin_expect(si->limits->stop, 0)) return 0;
            if (pc_val >= raised_beta) return pc_val;
            pc_count++;
        }
    }

    /* ── Generate and score all moves ── */
    MoveList ml;
    gen_moves(b, &ml);

    /* use pre-computed prev_move_exists */
    Move cm = prev_move_exists
              ? si->countermove[MOVE_FROM(si->move_stack[ply - 1])]
                               [MOVE_TO  (si->move_stack[ply - 1])]
              : NULL_MOVE;

    int scores[MAX_MOVES];
    const Move *killers_ply = si->killers[ply < MAX_PLY ? ply : MAX_PLY - 1];
    int (*hist_side)[64]    = si->history[b->side];

    /* Provide up to two previous moves to score_move for continuation
     * history.  prev_moves[0] = ply-1, prev_moves[1] = ply-2.
     * prev_piece_types holds the piece type of each move, saved in
     * piece_stack when the move was made (avoids fragile mailbox
     * lookups after unmake). */
    Move prev_moves[2];
    int  prev_piece_types[2];
    int  n_prev = 0;
    if (ply >= 1 && si->move_stack[ply - 1] != NULL_MOVE) {
        prev_moves[0] = si->move_stack[ply - 1];
        prev_piece_types[0] = si->piece_stack[ply - 1];
        n_prev = 1;
        if (ply >= 2 && si->move_stack[ply - 2] != NULL_MOVE) {
            prev_moves[1] = si->move_stack[ply - 2];
            prev_piece_types[1] = si->piece_stack[ply - 2];
            n_prev = 2;
        }
    }

    /* SIMD: butterfly-history values for the WHOLE move list in one
     * gathered pass (see the quiescence counterpart above; uses the
     * per-thread si->hist_scratch to keep frames small). */
    simd_hist_gather(ml.moves, ml.count, (const int *)hist_side, si->hist_scratch);

    for (int i = 0; i < ml.count; i++)
        scores[i] = score_move(b, ml.moves[i], tt_move,
                                killers_ply, cm, si->hist_scratch[i],
                                si->cont_hist_p1, si->cont_hist_p2,
                                si->counter_hist,
                                prev_moves, prev_piece_types, n_prev);

    /* OPT-H: if the TT move is in the list, swap it to position 0 and
     * mark it scored (so pick_move returns it first without scanning).
     * This doesn't change semantics — pick_move would have picked it
     * first anyway since SCORE_TT_MOVE > all others — but it lets the
     * compiler emit a tighter loop and avoids re-scanning for the TT
     * move on every iteration of the move loop. */
    if (tt_move != NULL_MOVE) {
        for (int i = 0; i < ml.count; i++) {
            if (ml.moves[i] == tt_move) {
                if (i != 0) {
                    Move tm = ml.moves[0]; ml.moves[0] = ml.moves[i]; ml.moves[i] = tm;
                    int  ts = scores[0];   scores[0]   = scores[i];   scores[i]   = ts;
                }
                break;
            }
        }
    }

    int  best_score  = -INF;
    Move best_move   = NULL_MOVE;
    int  legal_count = 0;
    int  quiet_count = 0;
    int  tt_flag     = TT_UPPER;

    /*
     * History-malus bookkeeping.
     *
     * For each quiet move we searched at this node, remember the (move,
     * piece-type, from, to) tuple so that, when a *different* move
     * eventually produces a beta cutoff, we can apply a negative bonus
     * to every searched-but-non-cutoff quiet move (SF 14+ "history
     * malus").  This is the dual of the positive history bonus and
     * substantially speeds up move ordering at recurring cut-nodes.
     *
     * OPT-D: cap the array at 64 entries (was MAX_MOVES=512).  The
     * LMP cap (futility_move_count) is at most ~30 even at depth 8
     * with improving=true, so 64 is comfortably enough.  This shrinks
     * the per-frame stack footprint from 3 KB to 384 bytes; with
     * MAX_PLY=256 frames that's 768 KB → 96 KB of stack, and the
     * smaller array stays in L1. */
    Move  quiets_tried[64];
    int   quiet_pts  [64];   /* piece type of the mover, for cont_hist */
    int   n_quiets_tried = 0;

    for (int i = 0; i < ml.count; i++) {
        Move m = pick_move(ml.moves, scores, ml.count, i);

        /* Skip the excluded move (singular extension verification). */
        if (m == excluded) continue;

        /* OPT-PIN: pin-aware legality check (no make/unmake). */
        if (!is_legal_fast(b, m, pinned_bb, checkers_bb, ksq_pinned)) continue;

        bool is_cap   = MOVE_IS_CAP(m) || MOVE_TYPE(m) == MT_EP;
        bool is_promo = MOVE_IS_PROMO(m);
        bool is_quiet = !is_cap && !is_promo;

        legal_count++;
        if (is_quiet) quiet_count++;

        /*
         * cur_pt and cur_to: piece type and destination of the move
         * currently being searched.  Computed once here from the
         * pre-make mailbox (so they're available for both pruning
         * decisions and the later LMR/history updates).
         */
        int cur_pt = (int)piece_type(b->mailbox[MOVE_FROM(m)]);
        if (cur_pt < 0 || cur_pt >= CONT_HIST_PIECES) cur_pt = PAWN;
        int cur_to = MOVE_TO(m);

        /* ── Pruning for non-PV, non-check quiet moves ──
         *
         * Two pruning techniques are applied:
         *
         *   1. Late Move Pruning (LMP): prune quiet moves that appear
         *      "late enough" in the move ordering.  The cutoff count
         *      is history-based — a move with a strong history score
         *      is searched even when it appears late, while a move
         *      with a weak score is pruned earlier.  SF 14+.
         *
         *   2. Futility Pruning: prune quiet moves whose static eval
         *      plus margin (modulated by history) is still below alpha.
         *
         * Both techniques are gated on `depth <= 8` and on the node
         * being non-PV, non-check, with no best score yet (so we keep
         * at least one move).
         */
        if (!pv && !in_chk && is_quiet && best_score > -MATE_SCORE + MAX_PLY) {

            if (depth <= 8) {
                /*
                 * History-based LMP.  Combine the move's score across
                 * all available history tables (butterfly + cont_hist
                 * + counter_hist).  A high combined score means the
                 * move is likely good → search it even if it appears
                 * late.  A low score means it's unlikely to cut off →
                 * prune it earlier.
                 *
                 * The threshold grows with depth (more moves searched
                 * at deeper plies) and is tighter when improving
                 * (we're in a good position, so bad moves can be
                 * pruned more aggressively).
                 */
                int move_hist_score = hist_side[MOVE_FROM(m)][MOVE_TO(m)];
                if (prev_move_exists) {
                    int prev_to = MOVE_TO(si->move_stack[ply - 1]);
                    int prev_pt = si->piece_stack[ply - 1];
                    if (prev_pt >= 0 && prev_pt < CONT_HIST_PIECES) {
                        move_hist_score += si->cont_hist_p1[cur_pt][prev_to]
                                         + si->counter_hist[prev_pt][prev_to][cur_pt][cur_to];
                    }
                }

                /*
                 * LMP threshold.  Keep the existing futility_move_count
                 * formula as the base, then EXTEND the threshold for
                 * moves with strong history (search them later than
                 * they would otherwise be pruned).  This is the safer
                 * direction — pruning MORE would risk Elo loss; pruning
                 * LESS (extending good moves) only costs a little time.
                 */
                int base_count = futility_move_count(improving, depth);
                /* Each 1024 of history score lets the move survive
                 * extra late-move slots.  Capped so one super-good
                 * move doesn't blow up the count. */
                int hist_extension = move_hist_score / 1024;
                if (hist_extension > 12) hist_extension = 12;
                int lmp_threshold = base_count + hist_extension;
                if (quiet_count > lmp_threshold)
                    continue;

                /* Futility Pruning */
                int fp_margin = futility_margin(depth, improving)
                              + hist_side[MOVE_FROM(m)][MOVE_TO(m)] / 128;
                if (static_eval + fp_margin <= alpha)
                    continue;
            }

            /* SEE-based quiet move pruning (depth <= 5 only) */
            if (depth <= 5 && see(b, m) < -40 * depth)
                continue;
        }

        /* ── SEE pruning for captures ──
         *
         * the original code re-called see(b, m) here.  We instead
         * use scores[i], which for losing captures already equals the raw
         * SEE value (score_move returns it verbatim).  For even/winning
         * captures scores[i] >= 900 000, so the threshold (at most -2000
         * for depth <= 10) is never satisfied — identical semantics, zero
         * extra SEE calls.
         */
        if (!pv && is_cap && depth <= 10
            && scores[i] < -20 * depth * depth)
            continue;

        /* ── Singular Extension ──
         *
         * A move is "singular" if it is clearly better than all other
         * moves at this node.  We test this by running a reduced-depth
         * search with the TT move EXCLUDED — if that search fails low
         * (no other move can reach sing_beta = tt_score - 2*depth),
         * the TT move is singular and deserves an extension.
         *
         * The `excluded` parameter is threaded through negamax so the
         * recursive call skips the excluded move in its move loop and
         * disables TT cutoffs (which would be wrong since the TT value
         * was computed with the excluded move available).
         *
         * Multi-cut: if the excluded search FAILS HIGH over sing_beta
         * AND sing_beta >= beta, multiple moves are good enough — we
         * can prune the entire node.  This folds the classic
         * Björnsson-Marsland MC-pruning into the singular verification.
         */
        int extension = 0;
        if (depth >= 6
            && m == tt_move
            && !root
            && tt_move != NULL_MOVE
            && excluded == NULL_MOVE
            && tte.move != NULL_MOVE
            && abs(tte.score) < MATE_SCORE - MAX_PLY
            && (tte.flag & TT_LOWER)
            && tte.depth >= depth - 3)
        {
            int sing_beta  = value_from_tt(tte.score, ply) - 2 * depth;
            int half_depth = depth / 2;

            int sing_val = negamax(b, half_depth, sing_beta - 1, sing_beta,
                                   ply, si, m);

            if (__builtin_expect(si->limits->stop, 0)) return 0;

            if (sing_val < sing_beta) {
                extension = 1;
            } else if (sing_val >= beta) {
                /* Multi-cut: several moves are good enough, prune. */
                return sing_val;
            }
        }

        /*
         * cur_pt and cur_to are already computed above (before the
         * pruning decisions) from the pre-make mailbox.  We reuse
         * them for the LMR and history updates below — capturing them
         * once avoids the post-unmake mailbox bug that the previous
         * code had (it looked up mailbox[from] AFTER unmake_move,
         * which returned NO_PIECE for quiet moves, causing
         * piece_type to always return PAWN).
         */

        /* Track for history-malus application later. */
        if (is_quiet && n_quiets_tried < 64) {
            quiets_tried[n_quiets_tried] = m;
            quiet_pts  [n_quiets_tried] = cur_pt;
            n_quiets_tried++;
        }

        /* ── Make the move ──
         *
         * We compute gives_check BEFORE make_move, using the
         * pre-move board state (move_gives_check).  This replaces
         * the post-make in_check(b) call, which re-derives the king
         * square and runs 5+ slider attack lookups.  move_gives_check
         * does the equivalent work using the move encoding and a
         * couple of bitboard ANDs.
         *
         * We speculatively prefetch the TT bucket for the child
         * position (after this move) BEFORE make_move.  The bucket
         * address is computed incrementally via board_key_after()
         * (cheap — a handful of XORs).  The prefetch is non-blocking;
         * the line is on its way to L1 while make_move + the recursive
         * call setup runs.  When the child's tt_probe runs, the line
         * is likely already in cache — hiding ~100 cycles of L2/L3
         * latency per node.
         *
         * We issue the prefetch BEFORE move_gives_check, not
         * after.  board_key_after() depends only on the move encoding
         * and current board state, both available before the check
         * test.  Issuing the prefetch one slider-lookup earlier gives
         * the cache-fill ~30-50 cycles more headroom — meaningful on
         * positions where move_gives_check's discovered-check shortcut
         * falls through to a slider lookup. */
        si->move_stack[ply] = m;
        si->piece_stack[ply] = cur_pt;  /* save piece type for cont/counter hist */
        tt_prefetch(board_key_after(b, m));   /* speculative, early */
        bool gives_check = move_gives_check(b, m);

        /* CORR-EFF (check-extension gating): the old code extended EVERY
         * checking move, including hopeless sacrifices whose exchange
         * is already lost — those get refuted one ply later anyway, so
         * extending them multiplies the tree for no information.
         * Now only checks that are material-sound (SEE ≥ 0) or quiet
         * (SEE = 0 by definition) earn the extra ply.  Computed BEFORE
         * make_move because see_ge reads the pre-move board. */
        bool check_ext = extension == 0 && gives_check && see_ge(b, m, 0);

        make_move(b, m);

        int score;
        int new_depth = depth - 1 + extension;
        if (check_ext) new_depth++;

        /* ── Late Move Reductions (LMR) ── */
        bool do_lmr = legal_count > 3
                   && depth >= 3
                   && is_quiet
                   && !in_chk
                   && m != tt_move;

        int reduction = 0;
        if (do_lmr) {
            reduction = lmr_reduction(improving, depth, legal_count);

            if (!improving)          reduction++;
            if (pv)                  reduction--;
            if (m == cm)             reduction--;
            if (m == killers_ply[0]
             || m == killers_ply[1]) reduction--;

            /*
             * Continuation-history + countermove-history adjustment.
             * Uses BOTH ply-1 and ply-2 cont_hist tables, plus the
             * new 3D counter_hist [prev_pt][prev_to][cur_pt][cur_to].
             * Pre-computed cur_pt avoids the post-make mailbox bug.
             */
            if (prev_move_exists) {
                int prev_to = MOVE_TO(si->move_stack[ply - 1]);
                int prev_pt = si->piece_stack[ply - 1];
                int ch1 = si->cont_hist_p1[cur_pt][prev_to];
                if (ch1 > 0) reduction--;
                else if (ch1 < 0) reduction++;

                /* counter_hist: use piece_stack for reliable prev_pt. */
                if (prev_pt >= 0 && prev_pt < CONT_HIST_PIECES) {
                    int ch_cm = si->counter_hist[prev_pt][prev_to][cur_pt][cur_to];
                    if (ch_cm > 0) reduction--;
                    else if (ch_cm < 0) reduction++;
                }
            }
            if (n_prev >= 2 && prev_moves[1] != NULL_MOVE) {
                int pp_to = MOVE_TO(prev_moves[1]);
                int pp_pt = prev_piece_types[1];
                int ch2 = si->cont_hist_p2[cur_pt][pp_to];
                if (ch2 > 0) reduction--;
                else if (ch2 < 0) reduction++;
                /* ply-2 counter_hist (now reliable thanks to piece_stack). */
                if (pp_pt >= 0 && pp_pt < CONT_HIST_PIECES) {
                    int ch_cm2 = si->counter_hist[pp_pt][pp_to][cur_pt][cur_to];
                    if (ch_cm2 > 0) reduction--;
                    else if (ch_cm2 < 0) reduction++;
                }
            }

            if (reduction < 1)          reduction = 1;
            if (reduction > new_depth)  reduction = new_depth;
        }

        /* ── PVS / LMR search ──
         *
         * Propagate `excluded` to children so a singular-verify search
         * keeps the excluded move excluded throughout the sub-tree.
         * (The verify search itself sets excluded=m for its top-level
         * call; deeper calls inherit it.) */
        if (legal_count == 1) {
            score = -negamax(b, new_depth, -beta, -alpha, ply + 1, si, excluded);
        } else {
            score = -negamax(b, new_depth - reduction,
                             -alpha - 1, -alpha, ply + 1, si, excluded);

            if (score > alpha && (reduction > 0 || pv)) {
                score = -negamax(b, new_depth, -beta, -alpha, ply + 1, si, excluded);
            }
        }

        unmake_move(b);

        if (__builtin_expect(si->limits->stop, 0)) return 0;

        if (score > best_score) {
            best_score = score;
            best_move  = m;
        }
        if (score > alpha) {
            alpha   = score;
            tt_flag = TT_EXACT;

            if (score >= beta) {
                if (is_quiet) {
                    /* Killers */
                    if (m != killers_ply[0]) {
                        si->killers[ply][1] = si->killers[ply][0];
                        si->killers[ply][0] = m;
                    }

                    /* Countermove — use pre-computed prev_move_exists */
                    if (prev_move_exists) {
                        si->countermove
                            [MOVE_FROM(si->move_stack[ply - 1])]
                            [MOVE_TO  (si->move_stack[ply - 1])] = m;
                    }

                    /* History bonus (positive) for the cutoff move.
                     * CORR-FIX: via hist_upd — |bonus| damping + clamp. */
                    int bonus = stat_bonus(depth);
                    hist_upd(&si->history[b->side][MOVE_FROM(m)][MOVE_TO(m)],
                             bonus, 16384);

                    /*
                     * History malus (negative bonus) for every other
                     * quiet move that was searched at this node but did
                     * NOT cause a cutoff.  SF 14+ — speeds up ordering
                     * at recurring cut-nodes by demoting moves that
                     * have repeatedly failed to cut off.
                     *
                     * CORR-FIX: the old update diverged for negative
                     * bonuses (no abs() on the damping term); now uses
                     * hist_upd / hist_upd16 with clamps.
                     */
                    int malus = stat_hat_penalty(depth);
                    for (int j = 0; j < n_quiets_tried; j++) {
                        Move qm = quiets_tried[j];
                        if (qm == m) continue;   /* don't malus the cutoff */
                        hist_upd(&si->history[b->side]
                                          [MOVE_FROM(qm)][MOVE_TO(qm)],
                                 malus, 16384);

                        /* counter_hist malus */
                        if (prev_move_exists) {
                            int prev_to = MOVE_TO(si->move_stack[ply - 1]);
                            int prev_pt = si->piece_stack[ply - 1];
                            int qm_pt   = quiet_pts[j];
                            if (prev_pt >= 0 && prev_pt < CONT_HIST_PIECES
                             && qm_pt   >= 0 && qm_pt   < CONT_HIST_PIECES) {
                                hist_upd16(&si->counter_hist
                                    [prev_pt][prev_to][qm_pt][MOVE_TO(qm)],
                                    malus, 8192);
                            }
                        }
                    }

                    /*
                     * Continuation-history + countermove-history updates
                     * (positive bonus for the cutoff move).
                     *
                     * ply-1 cont_hist: bonus for (cur_pt, prev_to)
                     * ply-2 cont_hist: bonus for (cur_pt, prev_prev_to)
                     * counter_hist:    bonus for (prev_pt, prev_to, cur_pt, cur_to)
                     *
                     * CORR-FIX: hist_upd16 with clamp (int16 tables).
                     * Use the pre-computed cur_pt — avoids the
                     * post-unmake mailbox bug.
                     */
                    if (prev_move_exists) {
                        int prev_to = MOVE_TO(si->move_stack[ply - 1]);
                        int prev_pt = si->piece_stack[ply - 1];
                        hist_upd16(&si->cont_hist_p1[cur_pt][prev_to],
                                   bonus, 8192);

                        /* counter_hist bonus */
                        if (prev_pt >= 0 && prev_pt < CONT_HIST_PIECES) {
                            hist_upd16(&si->counter_hist
                                [prev_pt][prev_to][cur_pt][cur_to],
                                bonus, 8192);
                        }
                    }
                    if (n_prev >= 2 && prev_moves[1] != NULL_MOVE) {
                        int pp_to = MOVE_TO(prev_moves[1]);
                        int pp_pt = prev_piece_types[1];
                        hist_upd16(&si->cont_hist_p2[cur_pt][pp_to],
                                   bonus, 8192);

                        /* ply-2 counter_hist bonus (now reliable). */
                        if (pp_pt >= 0 && pp_pt < CONT_HIST_PIECES) {
                            hist_upd16(&si->counter_hist
                                [pp_pt][pp_to][cur_pt][cur_to],
                                bonus, 8192);
                        }
                    }
                }

                /*
                 * CORR: correction-history update — the search proved
                 * the true value of this position is ≥ score, so the
                 * eval underestimated by (score - raw_eval) for this
                 * pawn structure × material context.  Skipped when the
                 * static eval came from a TT-exact entry (raw eval
                 * unknown), on singular-verification searches (their
                 * bounds don't describe this position) and around mate
                 * scores (distance noise, not eval error).
                 */
                if (have_raw && excluded == NULL_MOVE
                    && abs(score) < MATE_SCORE - MAX_PLY)
                    corr_update(si, b, score, raw_eval);

                /* Don't store to TT when searching with an excluded move —
                 * the score is only valid for the excluded sub-position. */
                if (excluded == NULL_MOVE)
                    tt_store(b->hash, value_to_tt(beta, ply), best_move, depth, TT_LOWER, ply);
                return beta;
            }
        }
    }

    /* ── Terminal node detection ── */
    if (legal_count == 0) {
        /* When excluded is set, the "no legal moves" case is the
         * excluded move being the only legal move — return alpha
         * (fail-low) rather than a mate score, since the position
         * with the excluded move added is not mate. */
        if (excluded != NULL_MOVE) return alpha;
        return in_chk ? (-MATE_SCORE + ply) : DRAW_SCORE;
    }

    if (excluded == NULL_MOVE)
        tt_store(b->hash, value_to_tt(best_score, ply), best_move, depth, tt_flag, ply);
    return best_score;
}

/* ──────────────────────────────────────────────
 *  Iterative deepening driver with aspiration windows
 * ────────────────────────────────────────────── */
extern void move_to_str(Move m, char *out);

/* ── Lazy SMP thread infrastructure ──
 *
 * Each thread runs the same iterative deepening search with its own
 * SearchInfo.  They share the global TT.  The main thread (thread 0)
 * reports the best move; other threads search in parallel to fill
 * the TT and provide redundant coverage.
 *
 * "Lazy" means we don't do work-splitting — each thread independently
 * searches the root position.  This is simpler than YBWC/ABDADA and
 * achieves ~70% scaling on 4 cores (typical for lazy SMP).
 */

/* Per-thread search result. */
typedef struct {
    Move best_move;
    int  score;
    int  depth;
    bool finished;
} ThreadResult;

/* Thread arguments. */
typedef struct {
    Board          board_copy;  /* per-thread board copy (threads must NOT share a Board) */
    SearchLimits  *limits;
    SearchInfo     si;          /* per-thread search info */
    int            thread_id;
    ThreadResult  *result;
} SearchThreadArg;

/* Per-thread search function.  Each thread runs iterative deepening
 * with slight randomization (different aspiration window offsets)
 * to desynchronize the searches. */
static void *search_thread(void *arg) {
    SearchThreadArg *sta = (SearchThreadArg *)arg;
    Board *b = &sta->board_copy;  /* each thread has its own board copy */
    SearchLimits *lim = sta->limits;
    SearchInfo *si = &sta->si;

    /* CORR-PERSIST: age this thread's persistent heuristic tables once
     * per go — see g_targs / get_thread_arg below. */
    decay_heuristics(si);
    /* OPT-SMP-3: NUMA-aware thread pinning + TT first-touch.
     *
     * On multi-socket systems, pin each thread to a NUMA node so the
     * OS scheduler doesn't migrate it across sockets (which would
     * destroy cache locality and cause cross-socket TT probes).
     *
     * Thread distribution is round-robin across nodes.  On single-socket
     * systems (the common case), this is a no-op — numa_num_nodes()
     * returns 1 and we skip the binding.
     *
     * After binding, each thread touches its slice of the TT to fault
     * pages onto its local NUMA node (Linux first-touch policy).
     *
     * Source: SF `numa.h` (Daniel Infuehr); anemato.de/blog/nuca. */
    if (g_num_threads > 1) {
        int nnodes = numa_num_nodes();
        if (nnodes > 1) {
            int target_node = numa_distribute_thread(sta->thread_id,
                                                      g_num_threads, nnodes);
            numa_bind_to_node(target_node);
        }
        /* TT first-touch: distribute pages across NUMA nodes.
         * Even on single-socket, this ensures the TT pages are faulted
         * in before the search starts (avoids page faults during search). */
        numa_first_touch_tt(sta->thread_id, g_num_threads,
                             tt_base_ptr(), tt_entry_count(),
                             sizeof(TTEntry));
    }

    int max_depth = (lim->depth > 0) ? lim->depth : 100;
    Move best_move = NULL_MOVE;
    int  prev_score = 0;
    int  completed_depth = 0;

    /* OPT-SMP-1: Depth-offset Lazy SMP (Seer/Cheng style).
     *
     * Even-indexed threads start at depth 1, odd-indexed at depth 2.
     * This produces natural desynchronization: at any instant the
     * threads are spread across two consecutive depths, so one thread's
     * TT writes are immediately useful to another thread at the lower
     * depth, while the lower-depth thread's TT entries get reused by
     * the higher-depth thread when it catches up.
     *
     * Without this offset, all threads start at the same depth, do the
     * same work, and produce only redundant TT writes — observed as a
     * 2-3x NODES increase with NO time improvement at 2 threads.
     *
     * Source: Seer `search_worker_orchestrator.cc` (Connor McMonigle);
     * chessprogramming.org/Lazy_SMP (Cheng section).
     *
     * Note: for single-threaded (thread_id == 0), start_depth = 1 —
     * identical to the old behavior, so no regression in 1-thread mode. */
    int start_depth = 1 + (sta->thread_id % 2);
    int prev_iter_score = -INF;   /* CORR-TM: score of previous iteration */
    for (int depth = start_depth; depth <= max_depth; depth++) {
        si->seldepth = 0;
        si->nodes    = 0;
        /* CORR-PERSIST: history is no longer halved per depth
         * iteration.  That wiped the ordering signal every ~1.4
         * iterations, so at depth N the move ordering only benefited
         * from the last two iterations' cutoffs.  Aging now happens
         * once per `go` command (see search()) and the tables keep
         * accumulating knowledge across the whole search — and, via
         * the persistent thread args, across moves of the same game. */

        int score;

        /* Aspiration windows — thread 0 uses standard windows, other
         * threads offset slightly to desynchronize.
         *
         * OPT-ASP: refined widening.  Initial window is depth-scaled
         * (matches original SalmonEngine behavior, which was already
         * tuned for typical positions), but the widening uses pure ×2
         * on every fail (simpler than the original ×2-then-×3/2, and
         * marginally better per SF testing).  Falls back to a full
         * window after 3 fails or delta > 500.
         *
         * OPT-SMP-1b: SF-style per-thread aspiration delta variation.
         * `threadIdx % 8` spreads threads across 8 slightly different
         * initial window sizes, so they fail-high/low at different
         * points and explore slightly different subtrees.  Source:
         * SF `search.cpp:373` `delta = 5 + threadIdx % 8 + ...`.
         *
         * Thread 0 uses the standard delta (no offset) so its result
         * is the "canonical" search result for the position. */
        if (depth >= 4) {
            int delta = 25 + depth;
            if (delta > 50) delta = 50;
            int asp_alpha = prev_score - delta;
            int asp_beta  = prev_score + delta;
            int failed_low_count = 0, failed_high_count = 0;

            while (true) {
                score = negamax(b, depth, asp_alpha, asp_beta, 0, si, NULL_MOVE);

                if (lim->stop) goto thread_done;

                if (score <= asp_alpha) {
                    failed_low_count++;
                    /* Pure ×2 widening on every fail (simpler than
                     * ×2-then-×3/2, marginally better per SF testing). */
                    asp_alpha = (asp_alpha - delta < -INF) ? -INF : asp_alpha - delta;
                    delta *= 2;
                } else if (score >= asp_beta) {
                    failed_high_count++;
                    asp_beta  = (asp_beta + delta >  INF) ?  INF : asp_beta + delta;
                    delta *= 2;
                } else {
                    break;
                }

                /* Bail out to full window after 3 fails OR if delta has
                 * grown so large that re-searching is pointless. */
                if (delta > 500 || failed_low_count + failed_high_count >= 3) {
                    score = negamax(b, depth, -INF, INF, 0, si, NULL_MOVE);
                    break;
                }
            }
        } else {
            score = negamax(b, depth, -INF, INF, 0, si, NULL_MOVE);
        }

        if (lim->stop) break;
        prev_iter_score = prev_score;
        prev_score = score;
        completed_depth = depth;

        TTEntry tte;
        if (tt_probe(b->hash, &tte) && tte.move) best_move = tte.move;

        /* Only thread 0 prints info lines.  NPS is computed from the
         * TOTAL node count across all threads (sum of g_thread_nodes),
         * not just thread 0's nodes.  This gives accurate NPS for SMP. */
        if (sta->thread_id == 0) {
            char mv_str[6];
            move_to_str(best_move, mv_str);
            int elapsed_ms = (int)(now_ms() - si->start_time_ms);

            /* Sum nodes across all active threads for accurate NPS. */
            uint64_t total_nodes = 0;
            for (int t = 0; t < g_num_threads; t++)
                total_nodes += g_thread_nodes[t].count;

            long long nps = elapsed_ms > 0
                            ? (long long)(total_nodes * 1000ULL / (unsigned)elapsed_ms)
                            : 0;

            if (abs(score) >= MATE_SCORE - MAX_PLY) {
                int mate_in = (score > 0)
                    ? (MATE_SCORE - score + 1) / 2
                    : -(MATE_SCORE + score + 1) / 2;
                printf("info depth %d seldepth %d score mate %d nodes %llu "
                       "nps %lld time %d pv %s\n",
                       depth, si->seldepth, mate_in,
                       (unsigned long long)total_nodes, nps, elapsed_ms, mv_str);
            } else {
                printf("info depth %d seldepth %d score cp %d nodes %llu "
                       "nps %lld time %d pv %s\n",
                       depth, si->seldepth, score,
                       (unsigned long long)total_nodes, nps, elapsed_ms, mv_str);
            }
            fflush(stdout);
        }

        if (time_up(si)) break;

        if (si->allotted_ms > 0) {
            int64_t elapsed = now_ms() - si->start_time_ms;
            if (elapsed >= si->allotted_ms) break;

            /* CORR-TM: stability-aware early stop.
             *
             * The last completed iteration typically took ~1.5–2.5×
             * the one before it; an iteration started late in the soft
             * budget almost never finishes before the hard limit, so
             * its nodes are largely wasted and the move from the last
             * COMPLETED iteration is what gets played anyway.  When
             * the score has not moved between the last two iterations
             * (stable position) and we're past ~70% of the soft budget,
             * don't start another iteration — bank the time for the
             * next move instead.  Unstable scores / mates keep
             * searching to the full soft budget. */
            if (depth >= 8
                && score == prev_iter_score
                && abs(score) < MATE_SCORE - MAX_PLY
                && elapsed >= si->allotted_ms * 70 / 100)
                break;
        }
    }

thread_done:
    sta->result->best_move = best_move;
    sta->result->score     = prev_score;
    sta->result->depth     = completed_depth;
    sta->result->finished  = true;
    return NULL;
}

/* CORR-PERSIST: persistent per-thread search state.
 *
 * The old code calloc'd a fresh SearchThreadArg (≈340 KB, including
 * all heuristic tables) at every `go` command and freed it afterwards
 * — every learned butterfly-history, continuation-history,
 * countermove-history and killer entry was THROWN AWAY between moves
 * of the same game.  Move N+1 started from zero ordering knowledge,
 * even though the positions are highly correlated and the tables are
 * exactly the kind of state that transfers.
 *
 * The args are now allocated lazily, kept for the process lifetime,
 * and only the volatile per-search fields are reset here.  Aging:
 *   • decay_heuristics() halves every table once per `go` — recent
 *     evidence dominates, old evidence fades gently;
 *   • search_reset_heuristics() zeroes everything on `ucinewgame`
 *     so nothing leaks across games.
 *
 * Stale move_stack / piece_stack / eval_stack entries are never read:
 * ply-0 never looks at ply-1, and every ply k ≥ 1 is written by this
 * search before ply k+2's improving check reads it. */
static SearchThreadArg *g_targs[64] = {0};

static SearchThreadArg *get_thread_arg(int tid) {
    if (!g_targs[tid])
        g_targs[tid] = calloc(1, sizeof(SearchThreadArg));
    return g_targs[tid];
}

/* Reset the per-go volatile fields of a persistent arg. */
static void prep_thread_arg(SearchThreadArg *arg, Board *b,
                            SearchLimits *lim, int tid, ThreadResult *res,
                            int64_t start_ms, int allotted_ms, int max_time_ms) {
    arg->board_copy      = *b;
    arg->limits          = lim;
    arg->thread_id       = tid;
    arg->result          = res;
    arg->si.limits        = lim;
    arg->si.start_time_ms = start_ms;
    arg->si.allotted_ms   = allotted_ms;
    arg->si.max_time_ms   = max_time_ms;
    arg->si.thread_id     = tid;   /* for g_thread_nodes tracking */
    arg->si.nodes         = 0;
    arg->si.seldepth      = 0;
}

void search_reset_heuristics(void) {
    for (int i = 0; i < 64; i++) {
        if (!g_targs[i]) continue;
        memset(&g_targs[i]->si, 0, sizeof(SearchInfo));
        /* si.limits will be re-pointed by the next search() call. */
    }
}

void search(Board *b, SearchLimits *lim) {
    int64_t start_ms = now_ms();

    /* Bump TT generation so this search's entries outcompete stale
     * entries from previous searches during replacement. */
    tt_new_search();

#ifdef EVAL_DEBUG
    eval_debug_init();
#endif

    /* ── Time budget (computed once, shared by all threads) ── */
    int allotted_ms = 0;
    int max_time_ms = 0;

    if (lim->infinite || lim->ponder) {
        allotted_ms = 0;
        max_time_ms = 0;
    } else if (lim->movetime > 0) {
        allotted_ms = lim->movetime * 95 / 100;
        max_time_ms = lim->movetime;
        if (allotted_ms < 1) allotted_ms = 1;
    } else if (lim->depth > 0) {
        allotted_ms = 0;
        max_time_ms = 0;
    } else if (lim->nodes > 0) {
        /* node-limited only: no time budget — time_up() stops the
         * search at the node limit (falling through to the wtime
         * branch would slap a default 2s hard cap on a bare `go
         * nodes N`) */
        allotted_ms = 0;
        max_time_ms = 0;
    } else {
        int time_left = (b->side == WHITE) ? lim->wtime : lim->btime;
        int inc       = (b->side == WHITE) ? lim->winc  : lim->binc;
        if (time_left <= 0 && inc <= 0) {
            allotted_ms = 1000;
            max_time_ms = 2000;
        } else {
            int opt = time_left / 30 + inc / 2;
            int max = time_left / 4 + inc;
            if (max > time_left * 8 / 10) max = time_left * 8 / 10;
            if (max < opt) max = opt;
            if (opt < 10)  opt = 10;
            if (max < 20)  max = 20;
            allotted_ms = opt;
            max_time_ms = max;
        }
    }

    /* Check for book move */
    {
        Move bm = book_probe(b);
        if (bm != NULL_MOVE) {
            char mv_str[6];
            move_to_str(bm, mv_str);
            printf("info depth 0 seldepth 0 score cp 30 nodes 0 nps 0 time 0 pv %s\n",
                   mv_str);
            printf("bestmove %s\n", mv_str);
            fflush(stdout);
            return;
        }
    }

    s_root_best_move = NULL_MOVE;

    int num_threads = g_num_threads;
    if (num_threads < 1) num_threads = 1;

    /* Single-threaded path (fast path, no thread overhead). */
    if (num_threads == 1) {
        ThreadResult result = {0};
        g_thread_nodes[0].count = 0;  /* reset shared node counter */
        /* Persistent arg (see get_thread_arg) — SearchInfo is ~470KB,
         * far too large for the stack. */
        SearchThreadArg *arg = get_thread_arg(0);
        if (!arg) {
            printf("bestmove 0000\n");
            fflush(stdout);
            return;
        }
        prep_thread_arg(arg, b, lim, 0, &result, start_ms,
                        allotted_ms, max_time_ms);

        search_thread(arg);

        /* Output bestmove with ponder move. */
        Move best_move = result.best_move;
        char mv_str[6];
        move_to_str(best_move, mv_str);
        Move ponder_move = search_extract_ponder_move(b, best_move);
        if (ponder_move != NULL_MOVE) {
            char ponder_str[6];
            move_to_str(ponder_move, ponder_str);
            printf("bestmove %s ponder %s\n", mv_str, ponder_str);
        } else {
            printf("bestmove %s\n", mv_str);
        }
        fflush(stdout);

#ifdef EVAL_PROFILE
        eval_profile_print();
#endif
        return;
    }

    /* Multi-threaded path (Lazy SMP). */
    salmon_thread_t  threads[64];
    bool             started[64] = {false};
    SearchThreadArg *args[64];
    ThreadResult     results[64];

    /* CORR-PERSIST: lazily-allocated persistent args (see get_thread_arg).
     * Tables survive across moves; only volatile fields reset. */
    for (int i = 0; i < num_threads && i < 64; i++) {
        args[i] = get_thread_arg(i);
        if (!args[i]) { num_threads = i; break; }
        results[i].best_move = NULL_MOVE;
        results[i].score     = 0;
        results[i].depth     = 0;
        results[i].finished  = false;
        prep_thread_arg(args[i], b, lim, i, &results[i], start_ms,
                        allotted_ms, max_time_ms);
        g_thread_nodes[i].count = 0;  /* reset shared node counter */
    }

    /* Start all threads.  If the OS refuses to create a helper thread we
     * simply search with fewer threads; if even thread 0 cannot be created
     * we run it on the calling thread so a result is always produced. */
    for (int i = 0; i < num_threads && i < 64; i++) {
        started[i] = salmon_thread_create(&threads[i], SALMON_SEARCH_STACK_BYTES,
                                          search_thread, args[i]) == 0;
        if (!started[i] && i == 0)
            search_thread(args[0]);
    }

    /* Wait for all threads that were actually started. */
    for (int i = 0; i < num_threads && i < 64; i++) {
        if (started[i]) salmon_thread_join(&threads[i]);
    }

    /* Pick the best move using Ethereal-style thread voting.
     *
     * OPT-SMP-2: Instead of just "deepest depth wins", use a score-aware
     * selection that prefers:
     *   (a) same depth with higher score
     *   (b) deeper with non-mate score (don't replace a closer mate)
     *   (c) closer mate score (regardless of depth)
     *
     * This picks up cases where a helper thread found a BETTER move at
     * the same depth (common with depth-offset Lazy SMP — the helper
     * explored a different subtree and found a stronger continuation),
     * or a closer mate that the main thread missed.
     *
     * Falls back to thread 0 if no thread strictly dominates.
     *
     * Source: Ethereal `search.c:56-97` `select_from_threads`
     * (Andrew Grant); Berserk's voting (chessprogramming.org/Lazy_SMP). */
    int  best_idx   = 0;
    int  best_depth = results[0].depth;
    int  best_score = results[0].score;
    for (int i = 1; i < num_threads && i < 64; i++) {
        int this_depth = results[i].depth;
        int this_score = results[i].score;
        if (results[i].best_move == NULL_MOVE) continue;

        bool best_is_mate   = (best_score >  MATE_SCORE - MAX_PLY);
        bool this_is_mate   = (this_score >  MATE_SCORE - MAX_PLY);
        bool best_is_mate_n = (best_score < -MATE_SCORE + MAX_PLY);
        bool this_is_mate_n = (this_score < -MATE_SCORE + MAX_PLY);

        /* (c) Closer mate takes priority regardless of depth.
         * A mate in 3 (score MATE-5) is better than a mate in 5 (MATE-9)
         * even if the mate-in-5 was found at higher depth. */
        if (this_is_mate && best_is_mate) {
            /* Both positive mates — higher score = closer mate. */
            if (this_score > best_score) {
                best_idx = i; best_depth = this_depth; best_score = this_score;
                continue;
            }
        }
        if (this_is_mate && !best_is_mate) {
            /* Found a winning mate when we didn't have one — take it. */
            best_idx = i; best_depth = this_depth; best_score = this_score;
            continue;
        }
        if (this_is_mate_n && best_is_mate_n) {
            /* Both negative mates — less negative = we get mated later = better. */
            if (this_score > best_score) {
                best_idx = i; best_depth = this_depth; best_score = this_score;
                continue;
            }
        }

        /* Skip mate-vs-non-mate comparisons for the rules below. */
        if (this_is_mate || this_is_mate_n || best_is_mate || best_is_mate_n) continue;

        /* (a) Same depth, higher score wins. */
        if (this_depth == best_depth && this_score > best_score) {
            best_idx = i; best_score = this_score;
            continue;
        }
        /* (b) Deeper with non-mate score — take it (deeper search is
         * more reliable, as long as it's not replacing a closer mate). */
        if (this_depth > best_depth) {
            best_idx = i; best_depth = this_depth; best_score = this_score;
            continue;
        }
    }
    Move best_move = results[best_idx].best_move;

    /* Output bestmove with ponder move. */
    char mv_str[6];
    move_to_str(best_move, mv_str);
    Move ponder_move = search_extract_ponder_move(b, best_move);
    if (ponder_move != NULL_MOVE) {
        char ponder_str[6];
        move_to_str(ponder_move, ponder_str);
        printf("bestmove %s ponder %s\n", mv_str, ponder_str);
    } else {
        printf("bestmove %s\n", mv_str);
    }
    fflush(stdout);

    /* CORR-PERSIST: args are intentionally NOT freed — they hold the
     * heuristic tables that persist across moves within a game. */

#ifdef EVAL_PROFILE
    eval_profile_print();
#endif
}


void search_init(void) {
    init_mvv_lva();
    init_reductions();
    book_init();
}

/* ──────────────────────────────────────────────
 *  Ponder move extraction
 *
 *  After a search completes, we predict the opponent's reply by
 *  probing the TT for the position AFTER our best move.  The TT
 *  entry's stored move (the opponent's best move from their
 *  perspective) is our ponder move.
 *
 *  This is the standard Stockfish-style approach: the PV is implicit
 *  in the TT, so we don't need to track it explicitly during search.
 * ────────────────────────────────────────────── */
Move search_extract_ponder_move(Board *b, Move best_move) {
    if (best_move == NULL_MOVE) return NULL_MOVE;

    /* Make our move, probe the TT, unmake. */
    make_move(b, best_move);
    TTEntry tte;
    bool hit = tt_probe(b->hash, &tte);
    Move ponder = hit ? tte.move : NULL_MOVE;

    /* Verify the ponder move is legal in the position after our move.
     * The TT might contain a stale or corrupted move (e.g., from a
     * collision or a position that was never fully searched), so we
     * must validate before returning it.  An illegal ponder move
     * would cause the GUI to reject our `bestmove X ponder Y` line. */
    if (ponder != NULL_MOVE) {
        /* Generate legal moves and check if ponder is among them.
         * We use is_legal() which does make/unmake internally. */
        MoveList ml;
        gen_moves(b, &ml);
        bool found_legal = false;
        for (int i = 0; i < ml.count; i++) {
            if (ml.moves[i] == ponder) {
                if (is_legal(b, ponder)) {
                    found_legal = true;
                    break;
                }
            }
        }
        if (!found_legal) ponder = NULL_MOVE;
    }

    unmake_move(b);
    return ponder;
}