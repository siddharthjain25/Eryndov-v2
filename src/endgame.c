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

static inline bool is_light_sq(Square s) {
    return ((sq_file(s) + sq_rank(s)) & 1) != 0;
}

int endgame_scale_factor(const Position *pos, int32_t score) {
    if (score == 0) return 64;

    Color strong = (score > 0) ? pos->side_to_move : (Color)(pos->side_to_move ^ 1);
    uint64_t strong_pawns = pos->by_type[PAWN] & pos->by_color[strong];

    /* Opposite-colored bishops endgame without heavy pieces or knights */
    if (!(pos->by_type[QUEEN] | pos->by_type[ROOK] | pos->by_type[KNIGHT])) {
        uint64_t wb = pos->by_type[BISHOP] & pos->by_color[WHITE];
        uint64_t bb = pos->by_type[BISHOP] & pos->by_color[BLACK];
        if (wb && bb && !more_than_one(wb) && !more_than_one(bb)) {
            if (is_light_sq(lsb(wb)) != is_light_sq(lsb(bb))) {
                int wp = popcount(pos->by_type[PAWN] & pos->by_color[WHITE]);
                int bp = popcount(pos->by_type[PAWN] & pos->by_color[BLACK]);
                int diff = wp > bp ? wp - bp : bp - wp;
                return (diff <= 2) ? 32 : 44;
            }
        }
    }

    /* Stronger side has no pawns: drawish if material lead is at most a minor piece */
    if (!strong_pawns) {
        Color weak = (Color)(strong ^ 1);
        int sm = 3 * popcount((pos->by_type[KNIGHT] | pos->by_type[BISHOP]) & pos->by_color[strong])
               + 5 * popcount(pos->by_type[ROOK] & pos->by_color[strong])
               + 9 * popcount(pos->by_type[QUEEN] & pos->by_color[strong]);
        int wm = 3 * popcount((pos->by_type[KNIGHT] | pos->by_type[BISHOP]) & pos->by_color[weak])
               + 5 * popcount(pos->by_type[ROOK] & pos->by_color[weak])
               + 9 * popcount(pos->by_type[QUEEN] & pos->by_color[weak]);
        if (sm - wm <= 3) return 24;
    }

    return 64;
}
