#ifndef BITBOARD_H
#define BITBOARD_H

#include <stdint.h>
#include <stdbool.h>
#include "position.h"

#define FILE_A_BB 0x0101010101010101ULL
#define FILE_B_BB (FILE_A_BB << 1)
#define FILE_C_BB (FILE_A_BB << 2)
#define FILE_D_BB (FILE_A_BB << 3)
#define FILE_E_BB (FILE_A_BB << 4)
#define FILE_F_BB (FILE_A_BB << 5)
#define FILE_G_BB (FILE_A_BB << 6)
#define FILE_H_BB (FILE_A_BB << 7)

#define RANK_1_BB 0x00000000000000FFULL
#define RANK_2_BB (RANK_1_BB << 8)
#define RANK_3_BB (RANK_1_BB << 16)
#define RANK_4_BB (RANK_1_BB << 24)
#define RANK_5_BB (RANK_1_BB << 32)
#define RANK_6_BB (RANK_1_BB << 40)
#define RANK_7_BB (RANK_1_BB << 48)
#define RANK_8_BB (RANK_1_BB << 56)

extern uint64_t PawnAttacks[COLOR_NB][64];
extern uint64_t KnightAttacks[64];
extern uint64_t KingAttacks[64];
extern uint64_t BetweenBB[64][64];
extern uint64_t LineBB[64][64];

static inline uint64_t sq_bb(Square s) {
    return 1ULL << s;
}

static inline int popcount(uint64_t b) {
    return __builtin_popcountll(b);
}

static inline Square lsb(uint64_t b) {
    return (Square)__builtin_ctzll(b);
}

static inline Square pop_lsb(uint64_t *b) {
    Square s = lsb(*b);
    *b &= *b - 1;
    return s;
}

static inline bool more_than_one(uint64_t b) {
    return (b & (b - 1)) != 0;
}

void bitboard_init(void);
uint64_t bishop_attacks(Square s, uint64_t occ);
uint64_t rook_attacks(Square s, uint64_t occ);
static inline uint64_t queen_attacks(Square s, uint64_t occ) {
    return bishop_attacks(s, occ) | rook_attacks(s, occ);
}

#endif /* BITBOARD_H */
