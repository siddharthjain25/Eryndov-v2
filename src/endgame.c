#include "endgame.h"
#include "bitboard.h"

bool endgame_evaluate(const Position *pos, int32_t *score) {
    uint64_t pawns = pos->by_type[PAWN];
    uint64_t rooks = pos->by_type[ROOK];
    uint64_t queens = pos->by_type[QUEEN];
    uint64_t knights = pos->by_type[KNIGHT];
    uint64_t bishops = pos->by_type[BISHOP];

    if (pawns | rooks | queens) return false;

    int wn = popcount(knights & pos->by_color[WHITE]);
    int bn = popcount(knights & pos->by_color[BLACK]);
    int wb = popcount(bishops & pos->by_color[WHITE]);
    int bb = popcount(bishops & pos->by_color[BLACK]);

    /* Insufficient material draws: KvK, KNvK, KBvK, KNNvK */
    if (wn + wb <= 1 && bn + bb <= 1) {
        if (wn + wb + bn + bb <= 1) {
            *score = 0;
            return true;
        }
    }
    if ((wn == 2 && wb == 0 && bn + bb == 0) || (bn == 2 && bb == 0 && wn + wb == 0)) {
        *score = 0;
        return true;
    }

    return false;
}
