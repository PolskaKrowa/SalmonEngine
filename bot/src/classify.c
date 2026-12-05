/* classify.c — move-quality classifier with playful coach messages.
 *
 * Classification model (simple & explainable):
 *   loss_cp = eval(before, user POV) - eval(after, user POV)
 *   ("after" comes from the engine's own search for its reply — no extra
 *    search cost beyond the pre-analysis of the position before the move.)
 *
 *   BRILLIANT  : played the engine's pre-analysis best move AND either
 *                it sacrifices material (while staying best) or the player
 *                was losing and found the saving move.
 *   BEST       : matched the engine's best move.
 *   EXCELLENT  : lost <= 20 cp.      GOOD   : lost <= 90 cp.
 *   INACCURACY : lost <= 200 cp.     MISTAKE: lost <= 450 cp.
 *   BLUNDER    : worse — or allowed a forced mate.
 */
#include "bot.h"

QualityClass classify_move(const MoveCtx *ctx) {
    if (ctx->is_best && (ctx->is_sac || ctx->was_losing))
        return QC_BRILLIANT;
    if (ctx->is_best)
        return QC_BEST;
    if (ctx->allows_mate)
        return QC_BLUNDER;
    if (ctx->loss_cp <= 20)  return QC_EXCELLENT;
    if (ctx->loss_cp <= 90)   return QC_GOOD;
    if (ctx->loss_cp <= 200)  return QC_INACCURACY;
    if (ctx->loss_cp <= 450)  return QC_MISTAKE;
    return QC_BLUNDER;
}

const char *quality_name(QualityClass q) {
    switch (q) {
        case QC_BRILLIANT:  return "brilliant";
        case QC_BEST:       return "best";
        case QC_EXCELLENT:  return "excellent";
        case QC_GOOD:       return "good";
        case QC_INACCURACY: return "inaccuracy";
        case QC_MISTAKE:    return "mistake";
        case QC_BLUNDER:   default: return "blunder";
    }
}

void fmt_score(int score, bool mate, int mate_in, char *out, size_t cap) {
    if (mate)
        snprintf(out, cap, "mate in %d", mate_in > 0 ? mate_in : -mate_in);
    else
        snprintf(out, cap, "%+.2f", score / 100.0);
}

/* ── message banks (playful tone, rotating) ───────────────────────
 * Format args by class:
 *   BRILLIANT / BEST               : (san)
 *   EXCELLENT / GOOD               : (san, loss_cp)
 *   INACCURACY / MISTAKE / BLUNDER : (san, loss_cp, engine_best)
 */

typedef struct {
    const char *head;
    int         nargs;
    const char *variants[6];
} MsgBank;

static const MsgBank BANKS[] = {
    [QC_BRILLIANT] = { "Brilliant!!", 1, {
        "%s — the engine's #1 pick in a spot that looked scary. Superb!",
        "%s! You found exactly what the engine wanted when it mattered!",
        "%s — the engine applauds. Frankly, so do I.",
        "That's the move! %s — engine-best under real pressure.",
        "Wow — %s! Engine-best in a position that bites.",
        "%s — a true gem, the engine's first choice all the way.",
    }},
    [QC_BEST] = { "Best move.", 1, {
        "%s is exactly the engine's top choice!",
        "%s — the engine's move, to the letter. Keep it up!",
        "Top move! %s matches the engine's best exactly.",
        "%s — you read the engine's mind there.",
        "Flawless: %s is the engine's first choice too.",
        "Textbook: %s, engine-best. Nothing to improve.",
    }},
    [QC_EXCELLENT] = { "Excellent.", 2, {
        "%s cost you barely %dcp. Nearly perfect!",
        "%s is excellent — just %dcp off the top line.",
        "Very strong: %s, only %dcp behind the engine's pick.",
        "Near-perfect: %s gave away just %dcp.",
        "Sharply played — %s, %dcp off the mark.",
        "Great stuff: %s lost only %dcp.",
    }},
    [QC_GOOD] = { "Good.", 2, {
        "Solid — %s kept you on track (%dcp down, no drama).",
        "Good move: %s. %dcp slipped, but nothing serious.",
        "%s is fine — a good %dcp-off move in a live position.",
        "Reasonable: %s, %dcp behind the best. Keep going.",
        "Decent choice — %s, %dcp. The engine nods approvingly.",
        "%s — workmanlike, %dcp loose.",
    }},
    [QC_INACCURACY] = { "Inaccuracy.", 3, {
        "A tiny slip — %s (%dcp). The engine liked %s a hair more.",
        "Slightly imprecise: %s, %dcp back. %s was the tidy pick.",
        "Meh — %s is an inaccuracy (%dcp). %s keeps things cleaner.",
        "Small wobble: %s gave up %dcp; %s was tighter.",
        "%s — a little loose there (%dcp). Engine's line: %s.",
        "Inaccuracy alert: %s, %dcp down (engine wanted %s).",
    }},
    [QC_MISTAKE] = { "Mistake!", 3, {
        "Careful — %s was a mistake (%dcp). The engine preferred %s.",
        "Hmm, %s let %dcp slip away... %s keeps things tidy.",
        "That one hurt a bit: %s, %dcp down. Engine's pick: %s.",
        "%s — mistake territory (%dcp). %s was the safe path.",
        "Oof — %s lost %dcp. The engine wanted %s.",
        "Mistake-ish: %s (%dcp). Engine line: %s.",
    }},
    [QC_BLUNDER] = { "Blunder!!", 3, {
        "Ouch! %s dropped %dcp — the engine liked %s. Shake it off, plenty of fight left!",
        "That one stung! %s let %dcp escape... %s was the engine's choice. Deep breath, the game goes on.",
        "A fearless move! The engine's verdict on %s: blunder (%dcp). It preferred %s. Bold though!",
        "Whoops — %s, %dcp gone with the wind. The engine wanted %s.",
        "Blunder alert: %s handed over %dcp. Engine's choice was %s. No panic — regroup!",
        "%s — that's %dcp the engine will happily collect. It suggested %s.",
    }},
};

static const char *MATE_MSGS[] = {
    "Ouch — %s allowed mate in %d! The engine is licking its chops...",
    "Careful, %s lets a forced mate in %d in. The engine smells blood!",
    "%s opened the door to mate in %d. Brace yourself — I'm coming!",
    "Watch out: after %s there's mate in %d for me. Nothing personal!",
};

static unsigned g_rng_state = 12345;
static unsigned rng_next(void) {
    g_rng_state = g_rng_state * 1103515245u + 12345u;
    return (g_rng_state >> 16) & 0x7FFF;
}

void quality_message(QualityClass q, const MoveCtx *ctx,
                      const char *san, const char *engine_best_san,
                      char *out, size_t cap) {
    /* mate-flavoured blunder */
    if (q == QC_BLUNDER && ctx->allows_mate) {
        const char *tmpl = MATE_MSGS[rng_next() % (sizeof MATE_MSGS / sizeof *MATE_MSGS)];
        char body[512];
        snprintf(body, sizeof body, tmpl, san, ctx->mate_in);
        snprintf(out, cap, "Blunder!! %s", body);
        return;
    }

    const MsgBank *b = &BANKS[q];
    const char *tmpl = b->variants[rng_next() % 6];
    const char *best = (engine_best_san && *engine_best_san)
                        ? engine_best_san : "a quieter move";

    char body[600];
    switch (b->nargs) {
        case 1: snprintf(body, sizeof body, tmpl, san); break;
        case 2: snprintf(body, sizeof body, tmpl, san, ctx->loss_cp); break;
        default: snprintf(body, sizeof body, tmpl, san, ctx->loss_cp, best); break;
    }
    snprintf(out, cap, "%s %s", b->head, body);
}
