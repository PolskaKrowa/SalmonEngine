/*
 * movegen.c — Pseudo-legal move generation
 *
 * All generated moves are pseudo-legal (they may leave the king in check).
 * The search calls is_legal() before executing a move, or filters after
 * make_move by testing in_check().
 *
 * Generation order (roughly MVV-LVA friendly for captures):
 *   1. Pawn moves (pushes, double-pushes, promotions, en-passant)
 *   2. Knight moves
 *   3. Bishop moves
 *   4. Rook moves
 *   5. Queen moves
 *   6. King moves (including castling)
 */

#include "movegen.h"
#include "board.h"
#include <string.h>

/* ──────────────────────────────────────────────
 *  MoveList helpers
 * ────────────────────────────────────────────── */
static inline void add_move(MoveList *ml, Move m) {
    ml->moves[ml->count++] = m;
}

static inline void add_promo_moves(MoveList *ml, Square from, Square to, bool capture) {
    MoveType base = capture ? MT_N_PROMO_CAP : MT_N_PROMO;
    add_move(ml, MAKE_MOVE(from, to, base));           /* knight */
    add_move(ml, MAKE_MOVE(from, to, base + 1));       /* bishop */
    add_move(ml, MAKE_MOVE(from, to, base + 2));       /* rook   */
    add_move(ml, MAKE_MOVE(from, to, base + 3));       /* queen  */
}

/* ──────────────────────────────────────────────
 *  Pawn moves
 * ────────────────────────────────────────────── */
static void gen_pawn_moves(const Board *b, MoveList *ml, bool captures_only) {
    Color us   = b->side;
    Color them = us ^ 1;

    Bitboard pawns   = b->pieces[us][PAWN];
    Bitboard empty   = ~b->occ[2];
    Bitboard enemies = b->occ[them];

    Bitboard start_rank = (us == WHITE) ? RANK_BB[1] : RANK_BB[6];
    int push_dir   = (us == WHITE) ?  8 : -8;
    int dpush_dir  = (us == WHITE) ? 16 : -16;

    if (!captures_only) {
        /* Single pushes */
        Bitboard single = (us == WHITE) ? (pawns << 8) : (pawns >> 8);
        single &= empty;

        /* Promotions from single push */
        Bitboard promo = single & ((us == WHITE) ? RANK_BB[7] : RANK_BB[0]);
        Bitboard normal = single & ~promo;

        while (normal) {
            int to = bb_pop(&normal);
            add_move(ml, MAKE_MOVE((Square)(to - push_dir), (Square)to, MT_QUIET));
        }
        while (promo) {
            int to = bb_pop(&promo);
            add_promo_moves(ml, (Square)(to - push_dir), (Square)to, false);
        }

        /* Double pushes (only from start rank) */
        Bitboard dpush_pawns = pawns & start_rank;
        Bitboard dpush1 = (us == WHITE) ? (dpush_pawns << 8) : (dpush_pawns >> 8);
        dpush1 &= empty;
        Bitboard dpush2 = (us == WHITE) ? (dpush1 << 8) : (dpush1 >> 8);
        dpush2 &= empty;
        while (dpush2) {
            int to = bb_pop(&dpush2);
            add_move(ml, MAKE_MOVE((Square)(to - dpush_dir), (Square)to, MT_DPUSH));
        }
    }

    /* ── Captures (including promotion-captures and en-passant) ──
     *
     * Set-wise generation: the two attack directions are computed with a
     * single shift each over the whole pawn set, then intersected with the
     * enemy occupancy. This replaces the old per-pawn loop (bb_pop per
     * pawn + two PAWN_ATTACKS table lookups per pawn) with two shifts and
     * a handful of ANDs for the entire army.
     *
     *   White:  east (+9) guarded by ~FILE_H,  west (+7) guarded by ~FILE_A
     *   Black:  east (−7) guarded by ~FILE_H,  west (−9) guarded by ~FILE_A
     *
     * "from" is recovered from "to" with the matching per-direction delta.
     */
    {
        Bitboard promo_rank = (us == WHITE) ? RANK_BB[7] : RANK_BB[0];
        int east_delta = (us == WHITE) ? 9 : -7;  /* from + delta = to */
        int west_delta = (us == WHITE) ? 7 : -9;

        Bitboard cap_e, cap_w;
        if (us == WHITE) {
            cap_e = (pawns & ~FILE_BB[7]) << 9;   /* toward file H */
            cap_w = (pawns & ~FILE_BB[0]) << 7;    /* toward file A */
        } else {
            cap_e = (pawns & ~FILE_BB[7]) >> 7;    /* toward file H */
            cap_w = (pawns & ~FILE_BB[0]) >> 9;    /* toward file A */
        }
        cap_e &= enemies;
        cap_w &= enemies;

        /* Split each direction into normal captures and promotion captures */
        {
            Bitboard promo_e = cap_e & promo_rank, norm_e = cap_e & ~promo_rank;
            Bitboard promo_w = cap_w & promo_rank, norm_w = cap_w & ~promo_rank;

            while (norm_e) {
                int to = bb_pop(&norm_e);
                add_move(ml, MAKE_MOVE((Square)(to - east_delta), (Square)to, MT_CAPTURE));
            }
            while (norm_w) {
                int to = bb_pop(&norm_w);
                add_move(ml, MAKE_MOVE((Square)(to - west_delta), (Square)to, MT_CAPTURE));
            }
            while (promo_e) {
                int to = bb_pop(&promo_e);
                add_promo_moves(ml, (Square)(to - east_delta), (Square)to, true);
            }
            while (promo_w) {
                int to = bb_pop(&promo_w);
                add_promo_moves(ml, (Square)(to - west_delta), (Square)to, true);
            }
        }

        /* En-passant, set-wise: PAWN_ATTACKS[them][ep_sq] is exactly the set
         * of squares from which a pawn of ours attacks the EP target, so
         * intersecting with our pawns yields all EP capturers directly. */
        if (b->ep_sq != NO_SQ) {
            Bitboard ep_from = PAWN_ATTACKS[them][b->ep_sq] & pawns;
            while (ep_from) {
                int from = bb_pop(&ep_from);
                add_move(ml, MAKE_MOVE((Square)from, (Square)b->ep_sq, MT_EP));
            }
        }
    }
}

/* ──────────────────────────────────────────────
 *  Generic piece move generator
 * ────────────────────────────────────────────── */
static void gen_piece_moves(const Board *b, MoveList *ml,
                             PieceType pt, Bitboard targets) {
    Color us = b->side;
    Bitboard pieces = b->pieces[us][pt];
    while (pieces) {
        int from = bb_pop(&pieces);
        Bitboard atk;
        switch (pt) {
            case KNIGHT: atk = KNIGHT_ATTACKS[from]; break;
            case BISHOP: atk = bishop_attacks((Square)from, b->occ[2]); break;
            case ROOK:   atk = rook_attacks  ((Square)from, b->occ[2]); break;
            case QUEEN:  atk = queen_attacks  ((Square)from, b->occ[2]); break;
            case KING:   atk = KING_ATTACKS[from]; break;
            default:     atk = 0; break;
        }
        atk &= targets;
        while (atk) {
            int to = bb_pop(&atk);
            MoveType mt = (b->mailbox[to] != NO_PIECE) ? MT_CAPTURE : MT_QUIET;
            add_move(ml, MAKE_MOVE((Square)from, (Square)to, mt));
        }
    }
}

/* ──────────────────────────────────────────────
 *  Castling
 * ────────────────────────────────────────────── */
static void gen_castling(const Board *b, MoveList *ml) {
    Color us = b->side;
    Bitboard occ = b->occ[2];

    if (us == WHITE) {
        /* King-side */
        if ((b->castle & CR_WK) &&
            !(occ & (SQUARE_BB[F1] | SQUARE_BB[G1])) &&
            !is_square_attacked(b, E1, BLACK) &&
            !is_square_attacked(b, F1, BLACK) &&
            !is_square_attacked(b, G1, BLACK)) {
            add_move(ml, MAKE_MOVE(E1, G1, MT_KCASTLE));
        }
        /* Queen-side */
        if ((b->castle & CR_WQ) &&
            !(occ & (SQUARE_BB[D1] | SQUARE_BB[C1] | SQUARE_BB[B1])) &&
            !is_square_attacked(b, E1, BLACK) &&
            !is_square_attacked(b, D1, BLACK) &&
            !is_square_attacked(b, C1, BLACK)) {
            add_move(ml, MAKE_MOVE(E1, C1, MT_QCASTLE));
        }
    } else {
        if ((b->castle & CR_BK) &&
            !(occ & (SQUARE_BB[F8] | SQUARE_BB[G8])) &&
            !is_square_attacked(b, E8, WHITE) &&
            !is_square_attacked(b, F8, WHITE) &&
            !is_square_attacked(b, G8, WHITE)) {
            add_move(ml, MAKE_MOVE(E8, G8, MT_KCASTLE));
        }
        if ((b->castle & CR_BQ) &&
            !(occ & (SQUARE_BB[D8] | SQUARE_BB[C8] | SQUARE_BB[B8])) &&
            !is_square_attacked(b, E8, WHITE) &&
            !is_square_attacked(b, D8, WHITE) &&
            !is_square_attacked(b, C8, WHITE)) {
            add_move(ml, MAKE_MOVE(E8, C8, MT_QCASTLE));
        }
    }
}

/* ──────────────────────────────────────────────
 *  Public interfaces
 * ────────────────────────────────────────────── */
void gen_moves(const Board *b, MoveList *ml) {
    ml->count = 0;
    Color us = b->side;
    Bitboard targets = ~b->occ[us]; /* can't capture own pieces */

    gen_pawn_moves(b, ml, false);
    gen_piece_moves(b, ml, KNIGHT, targets);
    gen_piece_moves(b, ml, BISHOP, targets);
    gen_piece_moves(b, ml, ROOK,   targets);
    gen_piece_moves(b, ml, QUEEN,  targets);
    gen_piece_moves(b, ml, KING,   targets);
    gen_castling(b, ml);
}

void gen_captures(const Board *b, MoveList *ml) {
    ml->count = 0;
    Color us   = b->side;
    Color them = us ^ 1;
    Bitboard targets = b->occ[them]; /* captures only */

    gen_pawn_moves(b, ml, true);
    gen_piece_moves(b, ml, KNIGHT, targets);
    gen_piece_moves(b, ml, BISHOP, targets);
    gen_piece_moves(b, ml, ROOK,   targets);
    gen_piece_moves(b, ml, QUEEN,  targets);
    gen_piece_moves(b, ml, KING,   targets);
    /* No castling in captures */
}

bool is_legal(Board *b, Move m) {
    make_move(b, m);
    Color mover = b->side ^ 1; /* the side that just moved */
    int king_sq = bb_lsb(b->pieces[mover][KING]);
    bool legal = !is_square_attacked(b, (Square)king_sq, b->side);
    unmake_move(b);
    return legal;
}
