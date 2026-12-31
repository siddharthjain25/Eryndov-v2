#include "cuckoo.h"
#include "bitboard.h"
#include <string.h>

#define CUCKOO_SIZE 8192

static uint64_t cuckoo_keys[CUCKOO_SIZE];
static Move     cuckoo_moves[CUCKOO_SIZE];

static inline int h1(uint64_t key) { return (int)(key & 0x1FFF); }
static inline int h2(uint64_t key) { return (int)((key >> 16) & 0x1FFF); }

extern uint64_t ZobristPiece[12][64];
extern uint64_t ZobristSide;

void cuckoo_init(void) {
    memset(cuckoo_keys, 0, sizeof(cuckoo_keys));
    memset(cuckoo_moves, 0, sizeof(cuckoo_moves));

    for (int pc = 0; pc < 12; pc++) {
        PieceType pt = piece_type((Piece)pc);
        if (pt == PAWN) continue;

        for (int s1 = 0; s1 < 64; s1++) {
            for (int s2 = s1 + 1; s2 < 64; s2++) {
                uint64_t atk = 0;
                if (pt == KNIGHT)      atk = KnightAttacks[s1];
                else if (pt == BISHOP) atk = bishop_attacks((Square)s1, 0);
                else if (pt == ROOK)   atk = rook_attacks((Square)s1, 0);
                else if (pt == QUEEN)  atk = queen_attacks((Square)s1, 0);
                else if (pt == KING)   atk = KingAttacks[s1];

                if (!(atk & sq_bb((Square)s2))) continue;

                Move move = make_move((Square)s1, (Square)s2);
                uint64_t key = ZobristPiece[pc][s1] ^ ZobristPiece[pc][s2] ^ ZobristSide;

                int i = h1(key);
                for (;;) {
                    uint64_t tmp_key = cuckoo_keys[i];
                    Move tmp_move = cuckoo_moves[i];
                    cuckoo_keys[i] = key;
                    cuckoo_moves[i] = move;
                    if (tmp_key == 0) break;
                    key = tmp_key;
                    move = tmp_move;
                    i = (i == h1(key)) ? h2(key) : h1(key);
                }
            }
        }
    }
}

bool cuckoo_has_upcoming_repetition(const Position *pos, int ply) {
    int end = pos->st->plies_from_null;
    if (pos->st->halfmove_clock < end) end = pos->st->halfmove_clock;
    if (end < 3) return false;

    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    uint64_t other = pos->st->zobrist_key ^ pos->st[-1].zobrist_key ^ ZobristSide;

    for (int i = 3; i <= end; i += 2) {
        uint64_t prev_key = pos->st[-i].zobrist_key;
        other ^= pos->st[-(i - 1)].zobrist_key ^ pos->st[-i].zobrist_key ^ ZobristSide;
        if (other != 0) continue;

        uint64_t diff = pos->st->zobrist_key ^ prev_key;
        int slot = h1(diff);
        if (cuckoo_keys[slot] != diff) {
            slot = h2(diff);
            if (cuckoo_keys[slot] != diff) continue;
        }

        Move m = cuckoo_moves[slot];
        Square s1 = move_from(m);
        Square s2 = move_to(m);
        if (((occ & BetweenBB[s1][s2]) ^ sq_bb(s1) ^ sq_bb(s2)) == 0) {
            if (ply > i) return true;
            Piece p = (Piece)pos->mailbox[s1];
            if (p == NO_PIECE) p = (Piece)pos->mailbox[s2];
            if (p != NO_PIECE && piece_color(p) == pos->side_to_move) return true;
        }
    }
    return false;
}
