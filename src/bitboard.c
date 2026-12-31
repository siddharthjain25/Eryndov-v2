#include "bitboard.h"
#include <stdlib.h>

#ifdef USE_PEXT
#include <immintrin.h>
#endif

uint64_t PawnAttacks[COLOR_NB][64];
uint64_t KnightAttacks[64];
uint64_t KingAttacks[64];
uint64_t BetweenBB[64][64];
uint64_t LineBB[64][64];

typedef struct Magic {
    uint64_t *attacks;
    uint64_t  mask;
    uint64_t  magic;
    int       shift;
} Magic;

static Magic BishopMagics[64];
static Magic RookMagics[64];

static uint64_t BishopTable[5248];
static uint64_t RookTable[102400];

static uint64_t sliding_attack(int sq, uint64_t occ, const int dirs[4][2]) {
    uint64_t attacks = 0;
    int r = sq_rank((Square)sq);
    int f = sq_file((Square)sq);
    for (int d = 0; d < 4; d++) {
        int cr = r + dirs[d][0];
        int cf = f + dirs[d][1];
        while (cr >= 0 && cr < 8 && cf >= 0 && cf < 8) {
            uint64_t bb = sq_bb(make_sq(cf, cr));
            attacks |= bb;
            if (occ & bb) break;
            cr += dirs[d][0];
            cf += dirs[d][1];
        }
    }
    return attacks;
}

static uint64_t bishop_mask(int sq) {
    uint64_t mask = 0;
    int r = sq_rank((Square)sq), f = sq_file((Square)sq);
    const int dirs[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
    for (int d = 0; d < 4; d++) {
        int cr = r + dirs[d][0], cf = f + dirs[d][1];
        while (cr > 0 && cr < 7 && cf > 0 && cf < 7) {
            mask |= sq_bb(make_sq(cf, cr));
            cr += dirs[d][0];
            cf += dirs[d][1];
        }
    }
    return mask;
}

static uint64_t rook_mask(int sq) {
    uint64_t mask = 0;
    int r = sq_rank((Square)sq), f = sq_file((Square)sq);
    for (int cr = r + 1; cr <= 6; cr++) mask |= sq_bb(make_sq(f, cr));
    for (int cr = r - 1; cr >= 1; cr--) mask |= sq_bb(make_sq(f, cr));
    for (int cf = f + 1; cf <= 6; cf++) mask |= sq_bb(make_sq(cf, r));
    for (int cf = f - 1; cf >= 1; cf--) mask |= sq_bb(make_sq(cf, r));
    return mask;
}

#ifndef USE_PEXT
static uint64_t prng_state = 1070372ULL;
static uint64_t rand64(void) {
    prng_state ^= prng_state >> 12;
    prng_state ^= prng_state << 25;
    prng_state ^= prng_state >> 27;
    return prng_state * 2685821657736338717ULL;
}

static uint64_t rand64_sparse(void) {
    return rand64() & rand64() & rand64();
}
#endif

static void init_magics(Magic magics[64], uint64_t *table, bool is_rook) {
    static const int b_dirs[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
    static const int r_dirs[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
    const int (*dirs)[2] = is_rook ? r_dirs : b_dirs;

    uint64_t occ[4096], ref[4096];
    int offset = 0;

    for (int sq = 0; sq < 64; sq++) {
        Magic *m = &magics[sq];
        m->mask = is_rook ? rook_mask(sq) : bishop_mask(sq);
        int bits = popcount(m->mask);
        m->shift = 64 - bits;
        m->attacks = table + offset;

        int size = 1 << bits;
        uint64_t b = 0;
        for (int i = 0; i < size; i++) {
            occ[i] = b;
            ref[i] = sliding_attack(sq, b, dirs);
            b = (b - m->mask) & m->mask;
        }

#ifdef USE_PEXT
        for (int i = 0; i < size; i++) {
            m->attacks[_pext_u64(occ[i], m->mask)] = ref[i];
        }
#else
        uint64_t used[4096];
        for (;;) {
            m->magic = rand64_sparse();
            if (popcount((m->mask * m->magic) >> 56) < 6) continue;
            for (int i = 0; i < size; i++) used[i] = ~0ULL;
            bool fail = false;
            for (int i = 0; i < size; i++) {
                unsigned idx = (unsigned)((occ[i] * m->magic) >> m->shift);
                if (used[idx] == ~0ULL) {
                    used[idx] = ref[i];
                } else if (used[idx] != ref[i]) {
                    fail = true;
                    break;
                }
            }
            if (!fail) {
                for (int i = 0; i < size; i++) m->attacks[i] = used[i];
                break;
            }
        }
#endif
        offset += size;
    }
}

void bitboard_init(void) {
    for (int sq = 0; sq < 64; sq++) {
        uint64_t b = sq_bb((Square)sq);
        PawnAttacks[WHITE][sq] = ((b << 7) & ~FILE_H_BB) | ((b << 9) & ~FILE_A_BB);
        PawnAttacks[BLACK][sq] = ((b >> 9) & ~FILE_H_BB) | ((b >> 7) & ~FILE_A_BB);

        uint64_t k = 0;
        k |= (b << 17) & ~FILE_A_BB;
        k |= (b << 15) & ~FILE_H_BB;
        k |= (b << 10) & ~(FILE_A_BB | FILE_B_BB);
        k |= (b <<  6) & ~(FILE_G_BB | FILE_H_BB);
        k |= (b >> 17) & ~FILE_H_BB;
        k |= (b >> 15) & ~FILE_A_BB;
        k |= (b >> 10) & ~(FILE_G_BB | FILE_H_BB);
        k |= (b >>  6) & ~(FILE_A_BB | FILE_B_BB);
        KnightAttacks[sq] = k;

        uint64_t kg = ((b << 1) & ~FILE_A_BB) | ((b >> 1) & ~FILE_H_BB);
        uint64_t bkg = b | kg;
        kg |= (bkg << 8) | (bkg >> 8);
        KingAttacks[sq] = kg;
    }

    init_magics(BishopMagics, BishopTable, false);
    init_magics(RookMagics, RookTable, true);

    for (int s1 = 0; s1 < 64; s1++) {
        for (int s2 = 0; s2 < 64; s2++) {
            BetweenBB[s1][s2] = 0;
            LineBB[s1][s2] = 0;
            if (s1 == s2) continue;

            uint64_t b1 = sq_bb((Square)s1);
            uint64_t b2 = sq_bb((Square)s2);
            if (bishop_attacks((Square)s1, 0) & b2) {
                LineBB[s1][s2] = (bishop_attacks((Square)s1, 0) & bishop_attacks((Square)s2, 0)) | b1 | b2;
                BetweenBB[s1][s2] = bishop_attacks((Square)s1, b2) & bishop_attacks((Square)s2, b1);
            } else if (rook_attacks((Square)s1, 0) & b2) {
                LineBB[s1][s2] = (rook_attacks((Square)s1, 0) & rook_attacks((Square)s2, 0)) | b1 | b2;
                BetweenBB[s1][s2] = rook_attacks((Square)s1, b2) & rook_attacks((Square)s2, b1);
            }
        }
    }
}

uint64_t bishop_attacks(Square s, uint64_t occ) {
    const Magic *m = &BishopMagics[s];
#ifdef USE_PEXT
    return m->attacks[_pext_u64(occ, m->mask)];
#else
    return m->attacks[((occ & m->mask) * m->magic) >> m->shift];
#endif
}

uint64_t rook_attacks(Square s, uint64_t occ) {
    const Magic *m = &RookMagics[s];
#ifdef USE_PEXT
    return m->attacks[_pext_u64(occ, m->mask)];
#else
    return m->attacks[((occ & m->mask) * m->magic) >> m->shift];
#endif
}
