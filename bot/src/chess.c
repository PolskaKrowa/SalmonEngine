/* chess.c — UCI/SAN helpers built on salmonengine's board/movegen code.
 *
 * Lichess streams moves in UCI *king-to-rook* castling notation (e1h1),
 * while salmonengine speaks standard UCI castling (e1g1).  uci_to_move()
 * accepts both; apply_uci_moves() rebuilds the engine-convention list.
 */
#include "bot.h"

int piece_material(PieceType pt) {
    switch (pt) {
        case PAWN:   return 100;
        case KNIGHT: return 320;
        case BISHOP: return 330;
        case ROOK:   return 500;
        case QUEEN:  return 900;
        default:     return 0;
    }
}

int board_piece_count(const Board *b) {
    return bb_popcount(b->occ[2]);
}

/* FEN writer (for online book/tablebase queries). */
void board_to_fen(const Board *b, char *out, size_t cap) {
    char *o = out;
    size_t left = cap;
    static const char PL[] = "PNBRQK";
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            int sq = r * 8 + f;
            Piece p = b->mailbox[sq];
            if (p == NO_PIECE) { empty++; continue; }
            if (empty) { *o++ = (char)('0' + empty); empty = 0; }
            char c = PL[piece_type(p)];
            if (piece_col(p) == BLACK) c = (char)tolower((unsigned char)c);
            *o++ = c;
        }
        if (empty) *o++ = (char)('0' + empty);
        if (r) *o++ = '/';
    }
    *o++ = ' ';
    *o++ = b->side == WHITE ? 'w' : 'b';
    *o++ = ' ';
    char cr[5] = "";
    if (b->castle & CR_WK) strcat(cr, "K");
    if (b->castle & CR_WQ) strcat(cr, "Q");
    if (b->castle & CR_BK) strcat(cr, "k");
    if (b->castle & CR_BQ) strcat(cr, "q");
    if (!cr[0]) strcat(cr, "-");
    snprintf(o, left - (size_t)(o - out), "%s ", cr);
    o += strlen(o);
    if (b->ep_sq >= 0 && b->ep_sq < 64)
        snprintf(o, left - (size_t)(o - out), "%c%c ",
                 "abcdefgh"[b->ep_sq & 7], "12345678"[b->ep_sq >> 3]);
    else
        snprintf(o, left - (size_t)(o - out), "- ");
    o += strlen(o);
    snprintf(o, left - (size_t)(o - out), "%d %d", b->halfmove, b->fullmove);
}

void move_to_uci(Move m, char out[8]) {
    if (m == 0) { snprintf(out, 8, "0000"); return; }
    int from = MOVE_FROM(m), to = MOVE_TO(m);
    if (MOVE_IS_PROMO(m)) {
        static const char pc[] = "nbrq";
        snprintf(out, 8, "%c%c%c%c%c",
                 "abcdefgh"[from & 7], "12345678"[from >> 3],
                 "abcdefgh"[to & 7],   "12345678"[to >> 3],
                 pc[MOVE_PROMO_PT(m) - KNIGHT]);
    } else {
        snprintf(out, 8, "%c%c%c%c",
                 "abcdefgh"[from & 7], "12345678"[from >> 3],
                 "abcdefgh"[to & 7],   "12345678"[to >> 3]);
    }
}

static Move find_move(Board *b, int from, int to, int promo_pt) {
    MoveList ml;
    gen_moves(b, &ml);
    for (int i = 0; i < ml.count; i++) {
        Move m = ml.moves[i];
        if ((int)MOVE_FROM(m) != from || (int)MOVE_TO(m) != to) continue;
        if (promo_pt >= 0) {
            if (!MOVE_IS_PROMO(m) || (int)MOVE_PROMO_PT(m) != promo_pt) continue;
        } else {
            if (MOVE_IS_PROMO(m)) continue;
        }
        return m;
    }
    return NULL_MOVE;
}

Move uci_to_move(Board *b, const char *uci) {
    if (!uci || strlen(uci) < 4) return NULL_MOVE;
    int ff = uci[0] - 'a', fr = uci[1] - '1';
    int tf = uci[2] - 'a', tr = uci[3] - '1';
    if (ff < 0 || ff > 7 || fr < 0 || fr > 7 || tf < 0 || tf > 7 || tr < 0 || tr > 7)
        return NULL_MOVE;
    int from = fr * 8 + ff, to = tr * 8 + tf;

    int promo_pt = -1;
    if (uci[4]) {
        switch (tolower((unsigned char)uci[4])) {
            case 'n': promo_pt = KNIGHT; break;
            case 'b': promo_pt = BISHOP; break;
            case 'r': promo_pt = ROOK;   break;
            case 'q': promo_pt = QUEEN;  break;
            default:  return NULL_MOVE;
        }
    }

    Move m = find_move(b, from, to, promo_pt);
    if (m != NULL_MOVE) return m;

    /* lichess castling: king-to-rook (e1h1).  Map to the engine's
     * king-two-squares encoding when the direct match failed. */
    if (promo_pt < 0) {
        static const int kings[2] = { 4, 60 };       /* e1, e8 */
        static const int rooksq[2][2] = { {7, 0}, {63, 56} }; /* {h1,a1},{h8,a8} */
        for (int c = 0; c < 2; c++) {
            if (from != kings[c]) continue;
            for (int k = 0; k < 2; k++) {
                if (to != rooksq[c][k]) continue;
                int king_to = (k == 0) ? kings[c] + 2 : kings[c] - 2;
                Move cm = find_move(b, from, king_to, -1);
                if (cm != NULL_MOVE && MOVE_TYPE(cm) >= MT_KCASTLE)
                    return cm;
            }
        }
    }
    return NULL_MOVE;
}

/* SAN — needs the position BEFORE the move. */
void move_to_san(const Board *before, Move m, char *out, size_t cap) {
    if (m == NULL_MOVE) { snprintf(out, cap, "0000"); return; }
    out[0] = '\0';

    Board tmp = *before;
    MoveType mt = MOVE_TYPE(m);
    int from = MOVE_FROM(m), to = MOVE_TO(m);

    if (mt == MT_KCASTLE || mt == MT_QCASTLE) {
        snprintf(out, cap, "%s", mt == MT_KCASTLE ? "O-O" : "O-O-O");
    } else {
        Piece pc = before->mailbox[from];
        PieceType pt = piece_type(pc);
        bool capture = (before->mailbox[to] != NO_PIECE) || mt == MT_EP;

        char body[16] = "";
        int n = 0;
        if (pt != PAWN) {
            static const char PL[] = "PNBRQK";
            body[n++] = PL[pt];
        }
        /* disambiguation */
        if (pt != PAWN && pt != KING) {
            MoveList ml;
            gen_moves(before, &ml);
            bool same_file = false, same_rank = false, ambiguous = false;
            for (int i = 0; i < ml.count; i++) {
                Move om = ml.moves[i];
                if (om == m) continue;
                if ((int)MOVE_TO(om) != to) continue;
                if (before->mailbox[MOVE_FROM(om)] != pc) continue;
                if (MOVE_IS_PROMO(om)) continue;
                ambiguous = true;
                if ((MOVE_FROM(om) & 7) == (from & 7)) same_file = true;
                if ((int)(MOVE_FROM(om) >> 3) == (from >> 3)) same_rank = true;
            }
            if (ambiguous) {
                if (!same_file) body[n++] = "abcdefgh"[from & 7];
                else if (!same_rank) body[n++] = "12345678"[from >> 3];
                else { body[n++] = "abcdefgh"[from & 7]; body[n++] = "12345678"[from >> 3]; }
            }
        }
        if (capture) {
            if (pt == PAWN) body[n++] = "abcdefgh"[from & 7];
            body[n++] = 'x';
        }
        body[n++] = "abcdefgh"[to & 7];
        body[n++] = "12345678"[to >> 3];
        body[n] = '\0';
        if (MOVE_IS_PROMO(m)) {
            static const char PL[] = "PNBRQK";
            char ps[3] = { '=', PL[MOVE_PROMO_PT(m)], 0 };
            strcat(body, ps);
        }
        snprintf(out, cap, "%s", body);
    }

    /* check / mate suffix */
    Color us = before->side;
    Color them = us ^ 1;
    make_move(&tmp, m);
    int king_sq = bb_lsb(tmp.pieces[them][KING]);
    if (is_square_attacked(&tmp, (Square)king_sq, us)) {
        MoveList ml;
        gen_moves(&tmp, &ml);
        strcat(out, ml.count == 0 ? "#" : "+");
    }
    (void)mt;
}

int apply_uci_moves(Board *b, const char *moves, char *rebuilt, size_t cap) {
    if (rebuilt) rebuilt[0] = '\0';
    if (!moves || !*moves) return 0;
    char tok[16];
    int count = 0;
    const char *p = moves;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        int i = 0;
        while (*p && *p != ' ' && i < 15) tok[i++] = *p++;
        tok[i] = '\0';
        Move m = uci_to_move(b, tok);
        if (m == NULL_MOVE) return -1;
        make_move(b, m);
        char uci[8];
        move_to_uci(m, uci);
        if (rebuilt && cap > strlen(rebuilt) + 8) {
            if (count) strcat(rebuilt, " ");
            strcat(rebuilt, uci);
        }
        count++;
    }
    return count;
}
