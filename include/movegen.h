#pragma once
#include "types.h"
#include "board.h"

/*
 * Generate all pseudo-legal moves for the side to move.
 * The caller must filter illegal moves (those that leave the king in check)
 * before executing them.
 */
void gen_moves(const Board *b, MoveList *ml);

/*
 * Generate only captures (+ queen promotions) — used in quiescence search.
 */
void gen_captures(const Board *b, MoveList *ml);

/*
 * Validate legality: returns true if the move leaves the king safe.
 */
bool is_legal(Board *b, Move m);

/*
 * Pin-aware legality (ported from main).
 *
 * compute_pinned / compute_checkers describe the side to move's king
 * safety once per node; is_legal_fast() then tests each pseudo-legal move
 * WITHOUT a make/unmake in the common (not-in-check, non-EP) cases, and
 * falls back to is_legal() otherwise.  For code that maintains an NNUE
 * accumulator inside make_move this also avoids a pointless accumulator
 * update for every illegal move.
 */
bool is_legal_fast(Board *b, Move m, Bitboard pinned, Bitboard checkers,
                   Square ksq);
Bitboard compute_pinned(const Board *b, Square ksq, Bitboard occ);
Bitboard compute_checkers(const Board *b, Square ksq, Bitboard occ);
