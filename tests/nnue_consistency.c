/*
 * nnue_consistency.c — incremental accumulator vs full-refresh consistency
 * harness for the SalmonEngine NNUEval branch.
 *
 * WHAT IT CHECKS
 * ──────────────
 *   1. Incremental evaluation (nnue_eval_positional, backed by the
 *      make_move-maintained accumulator stack) agrees with a from-scratch
 *      evaluation (nnue_eval) on every position of long random games,
 *      including captures, promotions, en-passant and castling.  The two
 *      differ only by floating-point summation order, so agreement is
 *      asserted within a small centipawn tolerance.
 *   2. Games driven past MAX_PLY (256) plies still evaluate correctly —
 *      this is the regression test for the out-of-bounds read that used
 *      to occur in nnue_eval_positional when b->ply exceeded the
 *      accumulator stack (long UCI games: game plies + search plies).
 *
 * HOW TO BUILD & RUN (no autotools needed)
 * ────────────────────────────────────────
 *   gcc -O2 -march=native -I../include -I.. \
 *       nnue_consistency.c ../src/bitboard.c ../src/board.c \
 *       ../src/movegen.c ../src/nnue.c -lm -o nnue_consistency
 *   ./nnue_consistency [n_games] [seed]
 *
 *   (add -fsanitize=address to prove the pre-fix version traps)
 *
 * Weights are loaded from nnue.bin in the CWD when present; otherwise the
 * network is randomly initialised — the consistency property does not
 * depend on which weights are used.
 */

#include "bitboard.h"
#include "board.h"
#include "movegen.h"
#include "nnue.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static unsigned int g_rng_state = 0x1234abcdu;
static unsigned int rnd(void) {
    g_rng_state = g_rng_state * 1664525u + 1013904223u;
    return g_rng_state >> 1;
}

#define TOL_CP 2   /* incremental vs refresh agreement tolerance (centipawns) */

int main(int argc, char **argv) {
    int n_games = (argc > 1) ? atoi(argv[1]) : 40;
    if (argc > 2) g_rng_state = (unsigned int)strtoul(argv[2], NULL, 0);

    bitboard_init();
    board_init();

    g_nnue = nnue_alloc();
    if (!g_nnue) { fprintf(stderr, "alloc failed\n"); return 1; }
    if (nnue_load(g_nnue, "nnue.bin") != 0) {
        printf("no nnue.bin — using random weights\n");
        nnue_init_random(g_nnue);
    }

    long  n_checks = 0, n_unmake_checks = 0;
    int   n_over_ply = 0;          /* positions evaluated with ply > MAX_PLY */
    long  n_big_diff = 0;          /* |inc - ref| > TOL_CP */
    int   max_diff = 0;

    for (int g = 0; g < n_games; g++) {
        Board b;
        board_start_pos(&b);

        /* Activate incremental maintenance for this game. */
        nnue_acc_reset(&b);

        int n_over_this_game = 0;
        for (int ply = 0; ply < 460; ply++) {
            MoveList ml;
            gen_moves(&b, &ml);

            /* Collect legal moves. */
            Move legal[256];
            int  n = 0;
            for (int i = 0; i < ml.count && n < 256; i++)
                if (is_legal(&b, ml.moves[i])) legal[n++] = ml.moves[i];
            if (n == 0) break;   /* mate / stalemate — next game */

            /* Random-move self-play: long games with rich capture content. */
            make_move(&b, legal[rnd() % (unsigned)n]);

            /* ── Check 1: incremental eval vs full refresh ─────────── */
            int v_inc = nnue_eval_positional(&b);
            int v_ref = nnue_eval(g_nnue, &b);
            int diff = v_inc - v_ref;
            if (diff < 0) diff = -diff;
            if (diff > max_diff) max_diff = diff;
            if (diff > TOL_CP) {
                n_big_diff++;
                if (n_big_diff <= 5)
                    fprintf(stderr,
                            "[MISMATCH] game=%d ply=%d inc=%d ref=%d (diff=%d)\n",
                            g, ply, v_inc, v_ref, diff);
            }
            n_checks++;

            if (b.ply > MAX_PLY) { n_over_ply++; n_over_this_game++; }

            /* ── Check 2: unmake restores eval exactly ──────────────── */
            if (ply > 4 && (ply & 7) == 0) {
                MoveList ml2;
                gen_moves(&b, &ml2);
                int n2 = 0;
                for (int i = 0; i < ml2.count && n2 < 256; i++)
                    if (is_legal(&b, ml2.moves[i])) n2++;
                if (n2 > 0) {
                    int before = nnue_eval_positional(&b);
                    Move m2 = ml2.moves[rnd() % (unsigned)ml2.count];
                    if (is_legal(&b, m2)) {
                        make_move(&b, m2);
                        unmake_move(&b);
                        int after = nnue_eval_positional(&b);
                        if (before != after) {
                            n_big_diff++;
                            fprintf(stderr,
                                    "[UNMAKE-MISMATCH] game=%d ply=%d before=%d after=%d\n",
                                    g, ply, before, after);
                        }
                        n_unmake_checks++;
                    }
                }
            }

            if (b.halfmove >= 100) break;   /* 50-move rule draw */
        }
        nnue_acc_deactivate();
        (void)n_over_this_game;
    }

    printf("checks=%ld  unmake_checks=%ld  evals_past_MAX_PLY=%d\n",
           n_checks, n_unmake_checks, n_over_ply);
    printf("max|inc-ref|=%d cp  mismatches(>%d cp)=%ld\n",
           max_diff, TOL_CP, n_big_diff);

    nnue_free(g_nnue);
    g_nnue = NULL;

    if (n_big_diff != 0) {
        printf("FAIL: incremental accumulator diverged from full refresh\n");
        return 1;
    }
    printf("PASS: incremental NNUE evaluation is consistent with full refresh\n");
    return 0;
}
