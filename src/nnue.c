#include "nnue.h"
#include "nnue_simd.h"
#include "bitboard.h"
#include "movegen.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <malloc.h>
#endif

#define NNUE_THREAT_INPUTS (NNUE_THREAT_FEATURES + NNUE_PAWN_PAIR_FEATURES)

/* Max plies walked back to find a computed ancestor accumulator. */
#define NNUE_MAX_WALK 8

/* Touched threat/pawn-pair records of one board for one move: at most 4
 * changed squares x (8 attacks from + ~18 attackers onto + 8 rays through
 * + 17 pawn partners). */
#define NNUE_MAX_TOUCHED 256

static const NNUEWeights *g_weights = NULL;
static size_t g_weights_size = 0;

/* ------------------------------------------------------------------------ */
/* Threat feature tables (port of PnnThreatInputs.cpp InitThreatInputs)      */
/* ------------------------------------------------------------------------ */

static uint64_t s_empty_attacks[16][64];
static uint16_t s_from_offset[16][64];
static uint32_t s_feature_base[16][16][2];
static bool     s_threats_init = false;

static void init_threat_tables(void) {
    if (s_threats_init) return;
    static const int8_t victim_slot[6][6] = {
        { -1,  0, -1,  1, -1, -1 }, /* PAWN: N, R (2 slots) */
        {  0,  1,  2,  3,  4, -1 }, /* KNIGHT: P, N, B, R, Q (5 slots) */
        {  0,  1,  2,  3, -1, -1 }, /* BISHOP: P, N, B, R (4 slots) */
        {  0,  1,  2,  3, -1, -1 }, /* ROOK: P, N, B, R (4 slots) */
        {  0,  1,  2,  3,  4, -1 }, /* QUEEN: P, N, B, R, Q (5 slots) */
        { -1, -1, -1, -1, -1, -1 }  /* KING */
    };
    static const uint32_t num_victim_slots[6] = { 2, 5, 4, 4, 5, 0 };

    for (int a = 0; a < 16; a++) {
        for (int v = 0; v < 16; v++) {
            s_feature_base[a][v][0] = NNUE_THREAT_INPUTS;
            s_feature_base[a][v][1] = NNUE_THREAT_INPUTS;
        }
    }

    uint32_t block_start = 0;
    for (int ac = 0; ac < 2; ac++) {
        for (int a = PAWN; a < KING; a++) {
            uint8_t acode = (uint8_t)((ac << 3) | a);
            uint32_t num_pairs = 0;
            for (int sq = 0; sq < 64; sq++) {
                uint64_t atk = 0;
                if (a == PAWN)        atk = (sq_rank((Square)sq) == 0 || sq_rank((Square)sq) == 7) ? 0 : PawnAttacks[ac][sq];
                else if (a == KNIGHT) atk = KnightAttacks[sq];
                else if (a == BISHOP) atk = bishop_attacks((Square)sq, 0);
                else if (a == ROOK)   atk = rook_attacks((Square)sq, 0);
                else if (a == QUEEN)  atk = queen_attacks((Square)sq, 0);
                s_empty_attacks[acode][sq] = atk;
                s_from_offset[acode][sq] = (uint16_t)num_pairs;
                num_pairs += (uint32_t)popcount(atk);
            }

            for (int vc = 0; vc < 2; vc++) {
                for (int v = PAWN; v < KING; v++) {
                    int slot = victim_slot[a][v];
                    if (slot < 0) continue;
                    bool mutual = (a == v);
                    uint32_t base = block_start + (uint32_t)(vc * (int)num_victim_slots[a] + slot) * num_pairs;
                    uint8_t vcode = (uint8_t)((vc << 3) | v);
                    s_feature_base[acode][vcode][0] = base;
                    s_feature_base[acode][vcode][1] = mutual ? NNUE_THREAT_INPUTS : base;
                }
            }
            block_start += 2 * num_victim_slots[a] * num_pairs;
        }
    }
    s_threats_init = true;
}

/* ------------------------------------------------------------------------ */
/* Orientation                                                               */
/* ------------------------------------------------------------------------ */

static inline bool king_mirrored(Square ksq) {
    return sq_file(ksq) >= 4;
}

/* Horizontal symmetry king bucket (32 buckets), same as KingBucketIndex. */
static inline int king_bucket(Color perspective, Square ksq) {
    Square rsq = relative_sq(perspective, ksq);
    int f = sq_file(rsq);
    int r = sq_rank(rsq);
    if (f >= 4) f = 7 - f;
    return r * 4 + f;
}

static inline int cache_slot(Color perspective, Square ksq) {
    return king_bucket(perspective, ksq) * 2 + (king_mirrored(ksq) ? 1 : 0);
}

static inline int piece_feature_index(Color perspective, Square ksq, Piece p, Square s) {
    Square rs = relative_sq(perspective, s);
    if (king_mirrored(ksq)) rs = (Square)(rs ^ 7);
    int rel_pc = ((piece_color(p) == perspective) ? 0 : 6) + piece_type(p);
    return rel_pc * 64 + rs;
}

typedef struct Orientation {
    uint8_t sq_xor;
    uint8_t pc_xor;
} Orientation;

static inline Orientation orientation_of(Color perspective, Square ksq) {
    Orientation o;
    o.sq_xor = (uint8_t)((perspective == BLACK ? 56 : 0) | (king_mirrored(ksq) ? 7 : 0));
    o.pc_xor = (uint8_t)(perspective << 3);
    return o;
}

/* ------------------------------------------------------------------------ */
/* Lightweight board (current board and reconstructed ancestors)             */
/* ------------------------------------------------------------------------ */

typedef struct TBoard {
    uint64_t by_type[PIECE_TYPE_NB];
    uint64_t by_color[COLOR_NB];
    uint8_t  mailbox[64];
} TBoard;

static inline void tboard_from_pos(TBoard *b, const Position *pos) {
    memcpy(b->by_type, pos->by_type, sizeof(b->by_type));
    memcpy(b->by_color, pos->by_color, sizeof(b->by_color));
    memcpy(b->mailbox, pos->mailbox, sizeof(b->mailbox));
}

static inline void tb_remove(TBoard *b, Square s) {
    Piece p = (Piece)b->mailbox[s];
    uint64_t bb = sq_bb(s);
    b->by_type[piece_type(p)] ^= bb;
    b->by_color[piece_color(p)] ^= bb;
    b->mailbox[s] = NO_PIECE;
}

static inline void tb_put(TBoard *b, Piece p, Square s) {
    uint64_t bb = sq_bb(s);
    b->by_type[piece_type(p)] |= bb;
    b->by_color[piece_color(p)] |= bb;
    b->mailbox[s] = (uint8_t)p;
}

/* Board before the move described by st, given the board after it. */
static void tboard_unmake(TBoard *before, const TBoard *after, const StateInfo *st) {
    *before = *after;
    for (int i = 0; i < st->dirty_num; i++)
        if (st->dirty_to[i] != SQ_NONE) tb_remove(before, (Square)st->dirty_to[i]);
    for (int i = 0; i < st->dirty_num; i++)
        if (st->dirty_from[i] != SQ_NONE) tb_put(before, (Piece)st->dirty_pc[i], (Square)st->dirty_from[i]);
}

static inline Square tb_king(const TBoard *b, Color c) {
    return lsb(b->by_type[KING] & b->by_color[c]);
}

static inline uint64_t attacks_of(PieceType pt, Color c, Square s, uint64_t occ) {
    switch (pt) {
        case PAWN:   return PawnAttacks[c][s];
        case KNIGHT: return KnightAttacks[s];
        case BISHOP: return bishop_attacks(s, occ);
        case ROOK:   return rook_attacks(s, occ);
        case QUEEN:  return queen_attacks(s, occ);
        default:     return 0;
    }
}

/* Non-king pieces of both colors attacking square t. */
static inline uint64_t attackers_nonking(const TBoard *b, Square t, uint64_t occ) {
    uint64_t pawns = b->by_type[PAWN];
    uint64_t diag = b->by_type[BISHOP] | b->by_type[QUEEN];
    uint64_t orth = b->by_type[ROOK] | b->by_type[QUEEN];
    return (PawnAttacks[BLACK][t] & pawns & b->by_color[WHITE])
         | (PawnAttacks[WHITE][t] & pawns & b->by_color[BLACK])
         | (KnightAttacks[t] & b->by_type[KNIGHT])
         | (bishop_attacks(t, occ) & diag)
         | (rook_attacks(t, occ) & orth);
}

/* ------------------------------------------------------------------------ */
/* Threat / pawn-pair records                                                */
/*                                                                          */
/* A record is a board-coordinate feature, identical for both perspectives:  */
/*   bits 24..31 attacker code (color<<3 | type), bit 31 set = pawn pair     */
/*   bits 16..23 attacker / first pawn square                                */
/*   bits  8..15 victim code / second pawn code                              */
/*   bits  0..7  victim / second pawn square                                 */
/* ------------------------------------------------------------------------ */

#define REC_PAWN_PAIR 0x80u
#define REC_DEAD      0xFFFFFFFFu

static inline uint8_t piece_code(Piece p) {
    return (uint8_t)((piece_color(p) << 3) | piece_type(p));
}

static inline uint32_t make_rec(uint32_t a, uint32_t f, uint32_t v, uint32_t t) {
    return (a << 24) | (f << 16) | (v << 8) | t;
}

static inline uint32_t pawn_pair_rec(const TBoard *b, Square s1, Square s2) {
    Square lo = s1 < s2 ? s1 : s2;
    Square hi = s1 < s2 ? s2 : s1;
    return make_rec(REC_PAWN_PAIR | piece_code((Piece)b->mailbox[lo]), lo,
                    piece_code((Piece)b->mailbox[hi]), hi);
}

/* Feature index of a record in an orientation; >= NNUE_THREAT_INPUTS if the
 * record is not a feature there (e.g. the lower-square side of a mutual
 * threat). */
static inline uint32_t record_feature(uint32_t r, Orientation o) {
    uint32_t a = r >> 24;
    uint32_t f = (r >> 16) & 0xFF;
    uint32_t v = (r >> 8) & 0xFF;
    uint32_t t = r & 0xFF;

    if (a & REC_PAWN_PAIR) {
        /* 48 squares per color, the perspective's own pawns first */
        uint32_t ia = 48 * (((a & 0x7F) ^ o.pc_xor) >> 3) + (f ^ o.sq_xor) - 8;
        uint32_t ib = 48 * ((v ^ o.pc_xor) >> 3) + (t ^ o.sq_xor) - 8;
        uint32_t lo = ia < ib ? ia : ib;
        uint32_t hi = ia < ib ? ib : ia;
        return NNUE_THREAT_FEATURES + hi * (hi - 1) / 2 + lo;
    }

    a ^= o.pc_xor;
    v ^= o.pc_xor;
    f ^= o.sq_xor;
    t ^= o.sq_xor;
    uint64_t lower = (1ULL << t) - 1;
    return s_feature_base[a][v][f < t] + s_from_offset[a][f]
         + (uint32_t)popcount(s_empty_attacks[a][f] & lower);
}

static inline uint64_t pawn_partner_mask(Square s) {
    int f = sq_file(s);
    uint64_t m = FILE_A_BB << f;
    if (f > 0) m |= FILE_A_BB << (f - 1);
    if (f < 7) m |= FILE_A_BB << (f + 1);
    return m;
}

/* All threat and pawn-pair records of a board. */
static int collect_all_records(const TBoard *b, uint32_t *out) {
    uint64_t occ = b->by_color[WHITE] | b->by_color[BLACK];
    uint64_t nonk = occ & ~b->by_type[KING];
    uint64_t pawns = b->by_type[PAWN];
    int n = 0;

    uint64_t att = nonk;
    while (att) {
        Square f = pop_lsb(&att);
        Piece p = (Piece)b->mailbox[f];
        PieceType pt = piece_type(p);
        uint64_t tg = attacks_of(pt, piece_color(p), f, occ) & nonk;
        if (pt == PAWN) tg &= ~pawns;
        while (tg) {
            Square t = pop_lsb(&tg);
            out[n++] = make_rec(piece_code(p), f, piece_code((Piece)b->mailbox[t]), t);
        }
    }

    uint64_t p1 = pawns;
    while (p1) {
        Square s1 = pop_lsb(&p1);
        uint64_t p2 = p1 & pawn_partner_mask(s1);
        while (p2) {
            Square s2 = pop_lsb(&p2);
            out[n++] = pawn_pair_rec(b, s1, s2);
        }
    }
    return n;
}

/* Records of board b that can differ between the two boards of a move whose
 * changed squares are S: a record is touched if its attacker or victim square
 * is in S, or if it is a slider threat whose ray passes through a square of S.
 * Every untouched record exists identically in both boards. Each touched
 * record present in b is emitted exactly once. */
static int collect_touched_records(const TBoard *b, uint64_t S, uint32_t *out) {
    uint64_t occ = b->by_color[WHITE] | b->by_color[BLACK];
    uint64_t kings = b->by_type[KING];
    uint64_t nonk = occ & ~kings;
    uint64_t pawns = b->by_type[PAWN];
    int n = 0;

    /* 1. attacker on a changed square */
    uint64_t s1 = S & nonk;
    while (s1) {
        Square f = pop_lsb(&s1);
        Piece p = (Piece)b->mailbox[f];
        PieceType pt = piece_type(p);
        uint64_t tg = attacks_of(pt, piece_color(p), f, occ) & nonk;
        if (pt == PAWN) tg &= ~pawns;
        while (tg) {
            Square t = pop_lsb(&tg);
            out[n++] = make_rec(piece_code(p), f, piece_code((Piece)b->mailbox[t]), t);
        }
    }

    /* 2. victim on a changed square, attacker not on a changed square */
    uint64_t s2 = S & nonk;
    while (s2) {
        Square t = pop_lsb(&s2);
        Piece v = (Piece)b->mailbox[t];
        uint64_t att = attackers_nonking(b, t, occ) & ~S;
        if (piece_type(v) == PAWN) att &= ~pawns;
        while (att) {
            Square f = pop_lsb(&att);
            out[n++] = make_rec(piece_code((Piece)b->mailbox[f]), f, piece_code(v), t);
        }
    }

    /* 3. slider rays through an empty changed square, both ends unchanged */
    uint64_t diag = (b->by_type[BISHOP] | b->by_type[QUEEN]) & ~S;
    uint64_t orth = (b->by_type[ROOK] | b->by_type[QUEEN]) & ~S;
    uint64_t processed = 0;
    uint64_t s3 = S & ~occ;
    while (s3) {
        Square s = pop_lsb(&s3);
        for (int kind = 0; kind < 2; kind++) {
            uint64_t ray = kind == 0 ? bishop_attacks(s, occ) : rook_attacks(s, occ);
            uint64_t sl = ray & (kind == 0 ? diag : orth);
            while (sl) {
                Square f = pop_lsb(&sl);
                uint64_t beyond = ray & LineBB[f][s] & ~BetweenBB[f][s] & ~sq_bb(f) & occ;
                if (!beyond) continue;
                Square t = lsb(beyond);
                if (sq_bb(t) & (S | kings)) continue;
                if (BetweenBB[f][t] & processed) continue; /* counted via an earlier square */
                out[n++] = make_rec(piece_code((Piece)b->mailbox[f]), f,
                                    piece_code((Piece)b->mailbox[t]), t);
            }
        }
        processed |= sq_bb(s);
    }

    /* 4. pawn pairs with a pawn on a changed square */
    uint64_t sp = S & pawns;
    while (sp) {
        Square s = pop_lsb(&sp);
        uint64_t others = pawns & pawn_partner_mask(s) & ~sq_bb(s);
        while (others) {
            Square o = pop_lsb(&others);
            if ((sq_bb(o) & S) && o < s) continue; /* both changed: emit once */
            out[n++] = pawn_pair_rec(b, s, o);
        }
    }
    return n;
}

/* ------------------------------------------------------------------------ */
/* Accumulator refresh                                                       */
/* ------------------------------------------------------------------------ */

static void refresh_piece(const TBoard *b, Color c, AccumulatorCache *cache, int16_t *out) {
    Square ksq = tb_king(b, c);
    const int16_t *ft_w = g_weights->ft_piece_weights
                        + (size_t)king_bucket(c, ksq) * NNUE_PIECE_FEATURES * NNUE_L1_SIZE;

    AccumulatorCacheEntry *ce = cache ? &cache->entries[c][cache_slot(c, ksq)] : NULL;
    if (ce && ce->valid) {
        memcpy(out, ce->acc, sizeof(ce->acc));
        for (int pc = 0; pc < 12; pc++) {
            Color pcc = piece_color((Piece)pc);
            PieceType pt = piece_type((Piece)pc);
            uint64_t old_bb = ce->by_type[pt] & ce->by_color[pcc];
            uint64_t new_bb = b->by_type[pt] & b->by_color[pcc];
            uint64_t added = new_bb & ~old_bb;
            uint64_t removed = old_bb & ~new_bb;
            while (added) {
                int idx = piece_feature_index(c, ksq, (Piece)pc, pop_lsb(&added));
                simd_acc_add_i16(out, ft_w + (size_t)idx * NNUE_L1_SIZE, NNUE_L1_SIZE);
            }
            while (removed) {
                int idx = piece_feature_index(c, ksq, (Piece)pc, pop_lsb(&removed));
                simd_acc_sub_i16(out, ft_w + (size_t)idx * NNUE_L1_SIZE, NNUE_L1_SIZE);
            }
        }
    } else {
        memcpy(out, g_weights->ft_biases, sizeof(g_weights->ft_biases));
        uint64_t occ = b->by_color[WHITE] | b->by_color[BLACK];
        while (occ) {
            Square s = pop_lsb(&occ);
            int idx = piece_feature_index(c, ksq, (Piece)b->mailbox[s], s);
            simd_acc_add_i16(out, ft_w + (size_t)idx * NNUE_L1_SIZE, NNUE_L1_SIZE);
        }
    }

    if (ce) {
        memcpy(ce->acc, out, sizeof(ce->acc));
        memcpy(ce->by_type, b->by_type, sizeof(ce->by_type));
        memcpy(ce->by_color, b->by_color, sizeof(ce->by_color));
        ce->valid = true;
    }
}

static void refresh_threats(const TBoard *b, Color c, int16_t *out) {
    uint32_t recs[NNUE_MAX_TOUCHED * 4];
    const int8_t *add_ptrs[NNUE_MAX_TOUCHED * 4];
    int n = collect_all_records(b, recs);
    Orientation o = orientation_of(c, tb_king(b, c));
    int n_add = 0;
    for (int i = 0; i < n; i++) {
        uint32_t idx = record_feature(recs[i], o);
        if (idx < NNUE_THREAT_INPUTS)
            add_ptrs[n_add++] = g_weights->ft_threat_weights + (size_t)idx * NNUE_L1_SIZE;
    }
    simd_acc_sum_i8_batch(out, add_ptrs, n_add, NNUE_L1_SIZE);
}

static void refresh_board(const TBoard *b, NNUEAccumulator *acc, AccumulatorCache *cache, Color c) {
    refresh_piece(b, c, cache, acc->piece_acc[c]);
    refresh_threats(b, c, acc->threat_acc[c]);
    acc->computed[c] = true;
}

/* ------------------------------------------------------------------------ */
/* Incremental update of one ply                                             */
/* ------------------------------------------------------------------------ */

/* True if the move needs a full refresh for perspective c: its own king
 * changed bucket or crossed the d/e file (feature orientation). */
static inline bool needs_refresh(const StateInfo *st, Color c) {
    Piece king = make_piece(c, KING);
    for (int i = 0; i < st->dirty_num; i++) {
        if (st->dirty_pc[i] == king)
            return cache_slot(c, (Square)st->dirty_from[i]) != cache_slot(c, (Square)st->dirty_to[i]);
    }
    return false;
}

typedef struct StepDelta {
    uint32_t add[NNUE_MAX_TOUCHED];
    uint32_t sub[NNUE_MAX_TOUCHED];
    int      n_add;
    int      n_sub;
} StepDelta;

/* Threat/pawn-pair records added and removed by the move before -> after. */
static void compute_step_delta(const TBoard *before, const TBoard *after,
                               const StateInfo *st, StepDelta *d) {
    uint64_t S = 0;
    for (int i = 0; i < st->dirty_num; i++) {
        if (st->dirty_from[i] != SQ_NONE) S |= sq_bb((Square)st->dirty_from[i]);
        if (st->dirty_to[i] != SQ_NONE)   S |= sq_bb((Square)st->dirty_to[i]);
    }
    if (!S) {
        d->n_add = d->n_sub = 0;
        return;
    }
    d->n_sub = collect_touched_records(before, S, d->sub);
    d->n_add = collect_touched_records(after, S, d->add);

    /* records present in both boards cancel */
    for (int i = 0; i < d->n_add; i++) {
        for (int j = 0; j < d->n_sub; j++) {
            if (d->sub[j] == d->add[i]) {
                d->sub[j] = REC_DEAD;
                d->add[i] = REC_DEAD;
                break;
            }
        }
    }
}

static void apply_step(const TBoard *after, const StateInfo *st, const StepDelta *d,
                       const NNUEAccumulator *src, NNUEAccumulator *dst, Color c) {
    Square ksq = tb_king(after, c);
    const int16_t *ft_w = g_weights->ft_piece_weights
                        + (size_t)king_bucket(c, ksq) * NNUE_PIECE_FEATURES * NNUE_L1_SIZE;

    if (st->dirty_num == 1 && st->dirty_from[0] != SQ_NONE && st->dirty_to[0] != SQ_NONE) {
        Piece p = (Piece)st->dirty_pc[0];
        int sub_idx = piece_feature_index(c, ksq, p, (Square)st->dirty_from[0]);
        int add_idx = piece_feature_index(c, ksq, p, (Square)st->dirty_to[0]);
        simd_acc_copy_sub_add_i16(dst->piece_acc[c], src->piece_acc[c],
                                  ft_w + (size_t)sub_idx * NNUE_L1_SIZE,
                                  ft_w + (size_t)add_idx * NNUE_L1_SIZE,
                                  NNUE_L1_SIZE);
    } else if (st->dirty_num == 2 && st->dirty_from[0] != SQ_NONE && st->dirty_to[0] == SQ_NONE
               && st->dirty_from[1] != SQ_NONE && st->dirty_to[1] != SQ_NONE) {
        int sub1 = piece_feature_index(c, ksq, (Piece)st->dirty_pc[0], (Square)st->dirty_from[0]);
        int sub2 = piece_feature_index(c, ksq, (Piece)st->dirty_pc[1], (Square)st->dirty_from[1]);
        int add1 = piece_feature_index(c, ksq, (Piece)st->dirty_pc[1], (Square)st->dirty_to[1]);
        simd_acc_copy_sub2_add_i16(dst->piece_acc[c], src->piece_acc[c],
                                   ft_w + (size_t)sub1 * NNUE_L1_SIZE,
                                   ft_w + (size_t)sub2 * NNUE_L1_SIZE,
                                   ft_w + (size_t)add1 * NNUE_L1_SIZE,
                                   NNUE_L1_SIZE);
    } else {
        memcpy(dst->piece_acc[c], src->piece_acc[c], sizeof(dst->piece_acc[c]));
        for (int i = 0; i < st->dirty_num; i++) {
            Piece p = (Piece)st->dirty_pc[i];
            if (st->dirty_from[i] != SQ_NONE) {
                int idx = piece_feature_index(c, ksq, p, (Square)st->dirty_from[i]);
                simd_acc_sub_i16(dst->piece_acc[c], ft_w + (size_t)idx * NNUE_L1_SIZE, NNUE_L1_SIZE);
            }
            if (st->dirty_to[i] != SQ_NONE) {
                int idx = piece_feature_index(c, ksq, p, (Square)st->dirty_to[i]);
                simd_acc_add_i16(dst->piece_acc[c], ft_w + (size_t)idx * NNUE_L1_SIZE, NNUE_L1_SIZE);
            }
        }
    }

    Orientation o = orientation_of(c, ksq);
    const int8_t *sub_ptrs[NNUE_MAX_TOUCHED];
    const int8_t *add_ptrs[NNUE_MAX_TOUCHED];
    int n_sub = 0, n_add = 0;
    for (int i = 0; i < d->n_sub; i++) {
        if (d->sub[i] == REC_DEAD) continue;
        uint32_t idx = record_feature(d->sub[i], o);
        if (idx < NNUE_THREAT_INPUTS)
            sub_ptrs[n_sub++] = g_weights->ft_threat_weights + (size_t)idx * NNUE_L1_SIZE;
    }
    for (int i = 0; i < d->n_add; i++) {
        if (d->add[i] == REC_DEAD) continue;
        uint32_t idx = record_feature(d->add[i], o);
        if (idx < NNUE_THREAT_INPUTS)
            add_ptrs[n_add++] = g_weights->ft_threat_weights + (size_t)idx * NNUE_L1_SIZE;
    }
    if (n_sub == 0 && n_add == 0) {
        memcpy(dst->threat_acc[c], src->threat_acc[c], sizeof(dst->threat_acc[c]));
    } else {
        simd_acc_update_i8_batch(dst->threat_acc[c], src->threat_acc[c],
                                 sub_ptrs, n_sub, add_ptrs, n_add, NNUE_L1_SIZE);
    }
    dst->computed[c] = true;
}

static void update_accumulators(const Position *pos, NNUEAccumulator *acc_stack,
                                int ply, AccumulatorCache *cache) {
    NNUEAccumulator *acc = &acc_stack[ply];
    TBoard boards[NNUE_MAX_WALK + 1];
    int nboards = 1;
    tboard_from_pos(&boards[0], pos);

    /* walk[c] = number of plies to replay from a computed ancestor; -1 = refresh */
    int walk[COLOR_NB];
    for (int c = 0; c < COLOR_NB; c++) {
        walk[c] = 0;
        if (acc->computed[c]) continue;
        walk[c] = -1;
        for (int i = 0; i < ply && i < NNUE_MAX_WALK; i++) {
            const StateInfo *st = pos->st - i;
            if (needs_refresh(st, (Color)c)) break;
            if (i + 1 >= nboards) {
                tboard_unmake(&boards[i + 1], &boards[i], st);
                nboards = i + 2;
            }
            if (acc_stack[ply - i - 1].computed[c]) {
                walk[c] = i + 1;
                break;
            }
        }
        if (walk[c] < 0) refresh_board(&boards[0], acc, cache, (Color)c);
    }

    int steps = walk[WHITE] > walk[BLACK] ? walk[WHITE] : walk[BLACK];
    for (int i = steps - 1; i >= 0; i--) {
        const StateInfo *st = pos->st - i;
        StepDelta d;
        compute_step_delta(&boards[i + 1], &boards[i], st, &d);
        for (int c = 0; c < COLOR_NB; c++) {
            if (walk[c] > i)
                apply_step(&boards[i], st, &d, &acc_stack[ply - i - 1], &acc_stack[ply - i], (Color)c);
        }
    }
}

/* ------------------------------------------------------------------------ */
/* Output network                                                            */
/* ------------------------------------------------------------------------ */

static int output_bucket(const Position *pos) {
    int count = popcount(pos->by_color[WHITE] | pos->by_color[BLACK]);
    bool has_queen = (pos->by_type[QUEEN] != 0);
    int b = (count - 2) / 4;
    if (b > 7) b = 7;
    return b * 2 + (has_queen ? 1 : 0);
}

static int32_t forward(const Position *pos, const NNUEAccumulator *acc) {
    alignas(64) uint8_t l1[NNUE_COMBINED_L1];
    Color stm = pos->side_to_move;
    Color nstm = (Color)(stm ^ 1);

    simd_pairwise_activate(acc->piece_acc[stm], acc->threat_acc[stm], l1, NNUE_PAIRWISE_SIZE);
    simd_pairwise_activate(acc->piece_acc[nstm], acc->threat_acc[nstm], l1 + NNUE_PAIRWISE_SIZE, NNUE_PAIRWISE_SIZE);

    const NNUEOutputNet *net = &g_weights->nets[output_bucket(pos)];

    alignas(64) int32_t l2_raw[NNUE_L2_SIZE];
    simd_linear_l1_sparse(l1, net->l2_weights, net->l2_biases, l2_raw, NNUE_COMBINED_L1, NNUE_L2_SIZE);

    alignas(64) uint8_t l2_act[NNUE_L2_SIZE];
    for (int i = 0; i < NNUE_L2_SIZE; i++)
        l2_act[i] = (uint8_t)clamp_i32(l2_raw[i] >> 6, 0, 127);

    alignas(64) int32_t l3_raw[NNUE_L3_SIZE];
    simd_linear_l1_sparse(l2_act, net->l3_weights, net->l3_biases, l3_raw, NNUE_L2_SIZE, NNUE_L3_SIZE);
    for (int o = 0; o < NNUE_L3_SIZE; o++)
        l3_raw[o] = clamp_i32(l3_raw[o] >> 6, 0, 127);

    int32_t out = net->out_bias;
    for (int i = 0; i < NNUE_L3_SIZE; i++)
        out += l3_raw[i] * (int32_t)net->out_weights[i];

    /* Evaluate.cpp: value /= OutputScale * WeightScale / c_nnOutputToCentiPawns (174), then phase scaling */
    int32_t value = out / ((1024 * 256) / 174);
    int32_t game_phase = popcount(pos->by_type[KNIGHT] | pos->by_type[BISHOP])
                       + 2 * popcount(pos->by_type[ROOK])
                       + 4 * popcount(pos->by_type[QUEEN]);
    if (game_phase > 24) game_phase = 24;
    return value * (52 + game_phase) / 64;
}

/* ------------------------------------------------------------------------ */
/* Public API                                                                */
/* ------------------------------------------------------------------------ */

bool nnue_load(const char *path) {
    init_threat_tables();
#ifdef _WIN32
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    void *buf = _aligned_malloc(sizeof(NNUEWeights), 64);
    if (!buf) { fclose(f); return false; }
    size_t nread = fread(buf, 1, sizeof(NNUEWeights), f);
    fclose(f);
    if (nread != sizeof(NNUEWeights)) {
        _aligned_free(buf);
        return false;
    }
    nnue_free();
    g_weights = (const NNUEWeights *)buf;
    g_weights_size = sizeof(NNUEWeights);
    return true;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size != sizeof(NNUEWeights)) {
        close(fd);
        return false;
    }

    void *mapped = mmap(NULL, sizeof(NNUEWeights), PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return false;

    nnue_free();
    g_weights = (const NNUEWeights *)mapped;
    g_weights_size = sizeof(NNUEWeights);
    return true;
#endif
}

void nnue_free(void) {
    if (g_weights) {
#ifdef _WIN32
        _aligned_free((void *)g_weights);
#else
        munmap((void *)g_weights, g_weights_size);
#endif
        g_weights = NULL;
        g_weights_size = 0;
    }
}

void nnue_cache_init(AccumulatorCache *cache) {
    memset(cache, 0, sizeof(*cache));
}

void nnue_refresh_accumulator(const Position *pos, NNUEAccumulator *acc,
                              AccumulatorCache *cache, Color perspective) {
    if (!g_weights) {
        memset(acc->piece_acc[perspective], 0, sizeof(acc->piece_acc[perspective]));
        memset(acc->threat_acc[perspective], 0, sizeof(acc->threat_acc[perspective]));
        acc->computed[perspective] = true;
        return;
    }
    TBoard b;
    tboard_from_pos(&b, pos);
    refresh_board(&b, acc, cache, perspective);
}

bool nnue_check_accumulator(const Position *pos, const NNUEAccumulator *acc) {
    if (!g_weights) return true;
    TBoard b;
    tboard_from_pos(&b, pos);
    NNUEAccumulator ref;
    for (int c = 0; c < COLOR_NB; c++) {
        refresh_board(&b, &ref, NULL, (Color)c);
        if (memcmp(ref.piece_acc[c], acc->piece_acc[c], sizeof(ref.piece_acc[c])) != 0 ||
            memcmp(ref.threat_acc[c], acc->threat_acc[c], sizeof(ref.threat_acc[c])) != 0)
            return false;
    }
    return true;
}

int32_t nnue_evaluate(const Position *pos, NNUEAccumulator *acc, AccumulatorCache *cache) {
    if (!acc->computed[WHITE]) nnue_refresh_accumulator(pos, acc, cache, WHITE);
    if (!acc->computed[BLACK]) nnue_refresh_accumulator(pos, acc, cache, BLACK);
    if (!g_weights) return 0;
    return forward(pos, acc);
}

int32_t nnue_evaluate_incremental(const Position *pos, NNUEAccumulator *acc_stack,
                                  int ply, AccumulatorCache *cache) {
    if (!g_weights) return 0;
    NNUEAccumulator *acc = &acc_stack[ply];
    if (!acc->computed[WHITE] || !acc->computed[BLACK])
        update_accumulators(pos, acc_stack, ply, cache);

#ifndef NDEBUG
    if (!nnue_check_accumulator(pos, acc)) {
        fprintf(stderr, "NNUE incremental accumulator mismatch at ply %d\n", ply);
        abort();
    }
#endif
    return forward(pos, acc);
}

/* ------------------------------------------------------------------------ */
/* Self-test: random move / unmove / null-move walk                          */
/* ------------------------------------------------------------------------ */

static uint64_t st_rng = 0x2545F4914F6CDD1DULL;
static uint32_t st_rand(void) {
    st_rng ^= st_rng >> 12;
    st_rng ^= st_rng << 25;
    st_rng ^= st_rng >> 27;
    return (uint32_t)((st_rng * 2685821657736338717ULL) >> 32);
}

#define ST_MAX_PLY 96

int nnue_incremental_selftest(int steps_per_fen) {
    static const struct { const char *fen; bool frc; } fens[] = {
        { "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", false },
        { "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", false },
        { "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", false },
        { "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", false },
        { "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", false },
        { "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", false },
        { "8/1P2k3/8/3pP3/8/8/4Kp2/8 w - d6 0 1", false },
        { "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9", true },
        { "2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9", true },
    };
    static Position pos;
    static NNUEAccumulator stack[ST_MAX_PLY + 8];
    static AccumulatorCache cache;
    Move path[ST_MAX_PLY + 8];

    if (!g_weights) {
        printf("nnue selftest: no network loaded\n");
        return 1;
    }

    int nfens = (int)(sizeof(fens) / sizeof(fens[0]));
    long checks = 0, incr_steps = 0, mismatches = 0;

    for (int fi = 0; fi < nfens; fi++) {
        pos_set_fen(&pos, fens[fi].fen, fens[fi].frc);
        nnue_cache_init(&cache);
        memset(stack, 0, sizeof(stack));
        int ply = 0;
        long fen_mismatch = 0;

        for (int step = 0; step < steps_per_fen; step++) {
            MoveList list;
            movegen_legal(&pos, &list);
            uint32_t r = st_rand() % 100;
            bool undo = ply > 0 && (list.count == 0 || ply >= ST_MAX_PLY || r < 30);

            if (undo) {
                ply--;
                if (path[ply] == MOVE_NONE) pos_undo_null_move(&pos);
                else pos_undo_move(&pos, path[ply]);
            } else if (list.count == 0) {
                break; /* mate/stalemate at root */
            } else if (!pos.st->checkers && r < 38) {
                pos_do_null_move(&pos);
                path[ply++] = MOVE_NONE;
                stack[ply].computed[WHITE] = stack[ply].computed[BLACK] = false;
            } else {
                Move m = list.moves[st_rand() % (uint32_t)list.count];
                pos_do_move(&pos, m);
                path[ply++] = m;
                stack[ply].computed[WHITE] = stack[ply].computed[BLACK] = false;
            }

            /* Evaluate only ~60% of plies so multi-ply walk-backs get exercised. */
            if (st_rand() % 100 < 60) {
                bool was = stack[ply].computed[WHITE] && stack[ply].computed[BLACK];
                nnue_evaluate_incremental(&pos, stack, ply, &cache);
                if (!was) incr_steps++;
                checks++;
                if (!nnue_check_accumulator(&pos, &stack[ply])) {
                    if (fen_mismatch < 5) {
                        char buf[8];
                        move_to_uci(&pos, ply > 0 ? path[ply - 1] : MOVE_NONE, buf);
                        printf("  MISMATCH fen #%d step %d ply %d last move %s\n", fi + 1, step, ply, buf);
                    }
                    fen_mismatch++;
                    /* resync so one bug does not cascade */
                    stack[ply].computed[WHITE] = stack[ply].computed[BLACK] = false;
                    nnue_evaluate(&pos, &stack[ply], NULL);
                }
            }
        }
        printf("nnue selftest fen #%d: %s\n", fi + 1, fen_mismatch ? "FAIL" : "ok");
        mismatches += fen_mismatch;
    }

    printf("nnue selftest: %ld checks (%ld incremental updates), %ld mismatches\n",
           checks, incr_steps, mismatches);
    return (int)mismatches;
}

/* ------------------------------------------------------------------------ */
/* Feature extraction C API for external GPU trainer (ctypes)               */
/* ------------------------------------------------------------------------ */

void nnue_feats_init(void) {
    bitboard_init();
    init_threat_tables();
}

int nnue_extract_fen_features(const char *fen,
                              int32_t *stm_piece, int32_t *nstm_piece,
                              int32_t *stm_threat, int32_t *nstm_threat,
                              int32_t *out_bkt, float *phase_sc) {
    Position pos;
    pos_set_fen(&pos, fen, false);
    TBoard tb;
    tboard_from_pos(&tb, &pos);

    Color stm = pos.side_to_move;
    Color nstm = (Color)(stm ^ 1);
    Square k_stm = tb_king(&tb, stm);
    Square k_nstm = tb_king(&tb, nstm);

    const int32_t p_pad = NNUE_KING_BUCKETS * NNUE_PIECE_FEATURES;
    const int32_t t_pad = NNUE_THREAT_INPUTS;
    for (int i = 0; i < 32; i++) { stm_piece[i] = p_pad; nstm_piece[i] = p_pad; }
    for (int i = 0; i < 64; i++) { stm_threat[i] = t_pad; nstm_threat[i] = t_pad; }

    int kb_stm = king_bucket(stm, k_stm) * NNUE_PIECE_FEATURES;
    int kb_nstm = king_bucket(nstm, k_nstm) * NNUE_PIECE_FEATURES;
    uint64_t occ = tb.by_color[WHITE] | tb.by_color[BLACK];
    int np = 0;
    while (occ && np < 32) {
        Square s = pop_lsb(&occ);
        Piece p = (Piece)tb.mailbox[s];
        stm_piece[np] = kb_stm + piece_feature_index(stm, k_stm, p, s);
        nstm_piece[np] = kb_nstm + piece_feature_index(nstm, k_nstm, p, s);
        np++;
    }

    uint32_t recs[NNUE_MAX_TOUCHED * 4];
    int nrec = collect_all_records(&tb, recs);
    Orientation o_stm = orientation_of(stm, k_stm);
    Orientation o_nstm = orientation_of(nstm, k_nstm);
    int nt_stm = 0, nt_nstm = 0;
    for (int i = 0; i < nrec; i++) {
        uint32_t idx_s = record_feature(recs[i], o_stm);
        if (idx_s < NNUE_THREAT_INPUTS && nt_stm < 64)
            stm_threat[nt_stm++] = (int32_t)idx_s;
        uint32_t idx_n = record_feature(recs[i], o_nstm);
        if (idx_n < NNUE_THREAT_INPUTS && nt_nstm < 64)
            nstm_threat[nt_nstm++] = (int32_t)idx_n;
    }

    *out_bkt = output_bucket(&pos);
    int32_t game_phase = popcount(pos.by_type[KNIGHT] | pos.by_type[BISHOP])
                       + 2 * popcount(pos.by_type[ROOK])
                       + 4 * popcount(pos.by_type[QUEEN]);
    if (game_phase > 24) game_phase = 24;
    *phase_sc = (float)(52 + game_phase) / 64.0f;
    return 1;
}
