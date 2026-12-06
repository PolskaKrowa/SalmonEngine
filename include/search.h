/*
 * search.h — Search types and interface
 *
 * Refactored:
 *  • cont_hist now has two tables (ply-1 and ply-2) for stronger move ordering.
 *  • score_from_tt removed; replaced by value_from_tt / value_to_tt in search.c
 */

#pragma once
#include "board.h"
#include "tt.h"
#include <time.h>
#include <stdbool.h>
#include <stdint.h>

/* ── Score constants ── */
#define INF          32000
#define MATE_SCORE   31000
#define DRAW_SCORE       0
#define NO_SCORE    -32001

/* ── Search limits (UCI) ── */
typedef struct {
    int      wtime, btime, winc, binc;
    int      movetime;
    int      depth;
    long long nodes;    /* node limit; 0 = unlimited */
    bool     infinite;
    bool     ponder;     /* true if we're pondering (search opponent's predicted move) */
    bool     stop;
} SearchLimits;

/* ── Lazy SMP thread count ──
 *
 * Number of search threads.  Set via the UCI "Threads" option.
 * Default is 1 (single-threaded, backward-compatible). */
extern int g_num_threads;

/*
 * Continuation-history tables.
 *
 * Indexed by [piece_type][to_square], where `piece_type` covers the six
 * piece types PAWN..KING.  Slot 0 (PAWN) is rarely used but kept for
 * indexing simplicity — indexing by `piece_type` directly avoids a
 * subtract that would otherwise be needed everywhere.
 *
 * cont_hist_p1 is updated/read using the *previous* ply's (piece, to).
 * cont_hist_p2 is updated/read using the *ply-2*  (piece, to).
 *
 * Both tables are int16_t (~32 KB total) and use SF-style saturating
 * arithmetic via the stat_bonus / stat_hat_penalty helpers in search.c.
 * Compared to the previous 7*64 int table this halves the memory
 * footprint and lets the second continuation history ride for free.
 */
#define CONT_HIST_PIECES 6
#define CONT_HIST_MAX    16384

/*
 * Countermove history: [piece_type][to_square] → best counter-move score.
 *
 * The plain countermove heuristic stores a single best reply for each
 * (piece, to) pair.  The 3D countermove history additionally stores a
 * SCORE for every potential counter, indexed by the counter's own
 * (piece, to).  This gives the move ordering a much richer signal:
 * instead of "this move was the previous cutoff reply", it's "this
 * move has historically been good in this context".
 *
 * Total size: 6 * 64 * 6 * 64 * 2 bytes = 294,912 bytes (~288 KB).
 * The access pattern is regular enough that L1/L2 hit rates stay high.
 *
 * We use int16_t to keep the table compact.  Saturating arithmetic in
 * the update prevents overflow — same formula as the butterfly history.
 */
static const int COUNTER_HIST_MAX = 16384;  /* |score| clamp before store */

/* ── Correction history (pawn / material) ──
 *
 * CORR: two small tables that learn a per-context correction to the
 * static evaluation.  Indexed by the side to move and a hash of the
 * pawn structure (pawn_key) or the count-based material signature
 * (mat_key) — both maintained incrementally in board.h/board.c.
 *
 * Idea: the hand-written eval systematically mis-evaluates certain
 * pawn structures and material configurations (e.g. it overrates an
 * isolated-pawn penalty in closed positions).  Whenever a search
 * fail-highs at such a node we know the *true* value exceeded the
 * static eval by (score - raw_eval) — that observed error is folded
 * into the table with an EMA, and subsequent nodes with the same
 * signature get their static eval (used for NMP/RFP/futility/
 * improving/stand-pat) corrected before the pruning decisions.
 *
 * Scale: entries are stored in 1/256-centipawn units (int16, clamped
 * to ±8192 → ±32cp per table).  Two tables → at most ±64cp of total
 * correction to the static eval.
 *
 * Size: 2 × 16384 entries × 2 tables × 2 bytes = 128 KB per thread.
 * Cleared on `ucinewgame`, halved at the start of every `go`. */
#define CORR_HIST_SIZE   16384   /* power of two — index is key & mask */
#define CORR_MAX         8192    /* clamp on stored value: ±8192/256 = ±32 cp */

/* ── Per-search state ── */
typedef struct {
    SearchLimits *limits;
    long          start_time_ms;   /* wall-clock start, milliseconds */
    int           allotted_ms;     /* optimum time — soft limit */
    int           max_time_ms;     /* hard limit (>= allotted_ms) */

    uint64_t      nodes;
    int           seldepth;
    int           thread_id;       /* 0 for main thread; >0 for SMP helpers */

    /* Heuristic tables */
    int  history   [2][64][64];        /* butterfly history [side][from][to]  */
    int16_t cont_hist_p1 [CONT_HIST_PIECES][64]; /* ply-1 continuation history */
    int16_t cont_hist_p2 [CONT_HIST_PIECES][64]; /* ply-2 continuation history */
    /*
     * counter_hist: [prev_piece][prev_to][cur_piece][cur_to].
     * Replaces the single-move countermove table for *scoring*.
     * The plain `countermove[from][to]` table stays for the killer-style
     * exact-match bonus, but counter_hist provides the per-move *score*
     * that lets us rank multiple counter candidates.
     */
    int16_t counter_hist [CONT_HIST_PIECES][64][CONT_HIST_PIECES][64];
    Move killers   [MAX_PLY][2];
    Move countermove[64][64];

    /* CORR: correction-history tables [side][bucket]. */
    int16_t corr_pawn[2][CORR_HIST_SIZE];
    int16_t corr_mat [2][CORR_HIST_SIZE];

    /* Per-ply stacks */
    int  eval_stack[MAX_PLY];
    Move move_stack[MAX_PLY];
    int  piece_stack[MAX_PLY];  /* piece type of the mover at each ply */

    /*
     * SIMD scratch: butterfly-history values for the current node's move
     * list, gathered in one pass by simd_hist_gather() before the
     * score_move() loop.  Per-THREAD (not per-frame!) on purpose: the
     * values are consumed by the scoring loop before any recursion
     * happens (score_move is a leaf), so one buffer per SearchInfo
     * serves every ply — keeping the ~2 KB OFF the recursive stack
     * frames (256 × 2 KB would overflow; see the OPT-D note above on
     * why per-frame move arrays must stay small).
     */
    int  hist_scratch[MAX_MOVES];
} SearchInfo;

/* ── Public API ── */
void search_init (void);
void search      (Board *b, SearchLimits *lim);
bool time_up     (SearchInfo *si);
int  see         (const Board *b, Move m);
int  negamax     (Board *b, int depth, int alpha, int beta,
                  int ply, SearchInfo *si, Move excluded);
int  quiesce     (Board *b, int alpha, int beta,
                  int ply, SearchInfo *si);

/* CORR: zero every persistent heuristic table of every lazily-allocated
 * search thread (history, continuation, countermove, correction,
 * killers).  Called by the UCI layer on `ucinewgame` so data learned
 * during a previous game never leaks into a new one. */
void search_reset_heuristics(void);

/* ── Pondering support ──
 *
 * After a `go ponder` search completes, the engine outputs
 * `bestmove X ponder Y` where Y is the predicted opponent reply.
 * The GUI then sends `ponderhit` (if the opponent played Y) or a
 * new `position`/`go` (if they didn't).
 *
 * `search_extract_ponder_move` returns the predicted opponent reply
 * by probing the TT for the position after `best_move` was played.
 * Returns NULL_MOVE if no ponder move is available.
 */
Move search_extract_ponder_move(Board *b, Move best_move);
