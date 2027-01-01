#include "syzygy.h"
#include "bitboard.h"
#include "movegen.h"
#include "fathom/tbprobe.h"
#include <stddef.h>
#include <string.h>

static int g_tb_max_pieces = 0;

void syzygy_init(const char *path) {
    if (!path || !*path || strcmp(path, "<empty>") == 0) {
        syzygy_free();
        return;
    }
    if (tb_init(path)) {
        g_tb_max_pieces = (int)TB_LARGEST;
    } else {
        g_tb_max_pieces = 0;
    }
}

void syzygy_free(void) {
    tb_free();
    g_tb_max_pieces = 0;
}

int syzygy_max_pieces(void) {
    return g_tb_max_pieces;
}

bool syzygy_probe_wdl(const Position *pos, int *wdl) {
    if (g_tb_max_pieces == 0) return false;
    if (pos->st->castling_rights != 0) return false;

    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    if (popcount(occ) > g_tb_max_pieces) return false;

    unsigned ep = (pos->st->ep_square != SQ_NONE) ? (unsigned)pos->st->ep_square : 0;
    unsigned res = tb_probe_wdl(
        pos->by_color[WHITE],
        pos->by_color[BLACK],
        pos->by_type[KING],
        pos->by_type[QUEEN],
        pos->by_type[ROOK],
        pos->by_type[BISHOP],
        pos->by_type[KNIGHT],
        pos->by_type[PAWN],
        0,
        0,
        ep,
        pos->side_to_move == WHITE
    );

    if (res == TB_RESULT_FAILED) return false;
    if (res == TB_WIN) *wdl = 2;
    else if (res == TB_CURSED_WIN) *wdl = 1;
    else if (res == TB_DRAW) *wdl = 0;
    else if (res == TB_BLESSED_LOSS) *wdl = -1;
    else if (res == TB_LOSS) *wdl = -2;
    else return false;
    return true;
}

bool syzygy_probe_dtz(const Position *pos, Move *best_move, int *wdl) {
    if (g_tb_max_pieces == 0) return false;
    if (pos->st->castling_rights != 0) return false;

    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    if (popcount(occ) > g_tb_max_pieces) return false;

    unsigned ep = (pos->st->ep_square != SQ_NONE) ? (unsigned)pos->st->ep_square : 0;
    unsigned res = tb_probe_root(
        pos->by_color[WHITE],
        pos->by_color[BLACK],
        pos->by_type[KING],
        pos->by_type[QUEEN],
        pos->by_type[ROOK],
        pos->by_type[BISHOP],
        pos->by_type[KNIGHT],
        pos->by_type[PAWN],
        (unsigned)pos->st->halfmove_clock,
        0,
        ep,
        pos->side_to_move == WHITE,
        NULL
    );

    if (res == TB_RESULT_FAILED || res == TB_RESULT_CHECKMATE || res == TB_RESULT_STALEMATE)
        return false;

    unsigned tb_wdl = TB_GET_WDL(res);
    if (tb_wdl == TB_WIN) *wdl = 2;
    else if (tb_wdl == TB_CURSED_WIN) *wdl = 1;
    else if (tb_wdl == TB_DRAW) *wdl = 0;
    else if (tb_wdl == TB_BLESSED_LOSS) *wdl = -1;
    else if (tb_wdl == TB_LOSS) *wdl = -2;
    else return false;

    Square from = (Square)TB_GET_FROM(res);
    Square to   = (Square)TB_GET_TO(res);
    unsigned promo = TB_GET_PROMOTES(res);

    MoveList list;
    movegen_legal(pos, &list);
    for (int i = 0; i < list.count; i++) {
        Move m = list.moves[i];
        if (move_from(m) != from || move_to(m) != to) continue;
        if (move_type(m) == MOVE_PROMO) {
            PieceType want = (promo == TB_PROMOTES_QUEEN)  ? QUEEN  :
                             (promo == TB_PROMOTES_ROOK)   ? ROOK   :
                             (promo == TB_PROMOTES_BISHOP) ? BISHOP :
                             (promo == TB_PROMOTES_KNIGHT) ? KNIGHT : NO_PIECE_TYPE;
            if (move_promo_type(m) == want) {
                *best_move = m;
                return true;
            }
        } else if (promo == TB_PROMOTES_NONE) {
            *best_move = m;
            return true;
        }
    }
    return false;
}
