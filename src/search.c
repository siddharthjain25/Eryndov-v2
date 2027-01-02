#include "search.h"
#include "bitboard.h"
#include "movegen.h"
#include "nnue.h"
#include "tt.h"
#include "cuckoo.h"
#include "endgame.h"
#include "syzygy.h"
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static atomic_bool g_stop_search = false;
static int64_t g_start_time_ms = 0;
static int64_t g_hard_limit_ms = 0;
static int64_t g_soft_limit_ms = 0;
static int64_t g_move_overhead_ms = 100;

void search_set_move_overhead(int ms) {
    if (ms < 0) ms = 0;
    if (ms > 5000) ms = 5000;
    g_move_overhead_ms = ms;
}
static int     LMRQuietTable[64][64];
static int     LMRCapTable[64][64];

#ifdef SEARCH_STATS
static struct {
    uint64_t main_nodes, q_nodes;
    uint64_t tt_probes, tt_hits, tt_cutoffs;
    uint64_t beta_cutoffs, first_move_cutoffs;
    uint64_t rfp_cutoffs, nmp_att, nmp_cut;
    uint64_t lmp_prunes, pc_cut, lmr_s, lmr_re;
    uint64_t sing_chk, sing_ext, multicut;
} g_stats;
#define STAT_INC(f) (g_stats.f++)
#else
#define STAT_INC(f) ((void)0)
#endif

static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

void search_init(void) {
    for (int d = 1; d < 64; d++) {
        for (int m = 1; m < 64; m++) {
            LMRQuietTable[d][m] = (int)(1024.0 * (0.75 + log(d) * log(m) / 2.25));
            LMRCapTable[d][m]   = (int)(1024.0 * (0.35 + log(d) * log(m) / 3.00));
        }
    }
}

void search_reset_stop(void) {
    atomic_store_explicit(&g_stop_search, false, memory_order_relaxed);
}

void search_stop(void) {
    atomic_store_explicit(&g_stop_search, true, memory_order_relaxed);
}

bool search_is_stopped(void) {
    return atomic_load_explicit(&g_stop_search, memory_order_relaxed);
}

static bool check_time(ThreadData *td, const SearchLimits *limits) {
    if (td->thread_id != 0) return search_is_stopped();
    if ((td->nodes & 255) == 0) {
        if (limits->nodes > 0 && td->nodes >= limits->nodes) {
            search_stop();
            return true;
        }
        if (g_hard_limit_ms > 0 && now_ms() - g_start_time_ms >= g_hard_limit_ms) {
            search_stop();
            return true;
        }
    }
    return search_is_stopped();
}

static inline uint32_t material_corr_index(const Position *pos) {
    uint64_t h = 0;
    for (int c = 0; c < 2; c++) {
        uint64_t cb = pos->by_color[c];
        h = h * 31 + (uint64_t)popcount(pos->by_type[PAWN]   & cb);
        h = h * 31 + (uint64_t)popcount(pos->by_type[KNIGHT] & cb);
        h = h * 31 + (uint64_t)popcount(pos->by_type[BISHOP] & cb);
        h = h * 31 + (uint64_t)popcount(pos->by_type[ROOK]   & cb);
        h = h * 31 + (uint64_t)popcount(pos->by_type[QUEEN]  & cb);
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (uint32_t)(h & (CORR_HIST_SIZE - 1));
}

static inline void update_corr_entry(int16_t *entry, int32_t d, int32_t weight) {
    int32_t val = (int32_t)(*entry) + d - (int32_t)(*entry) * weight / 1024;
    if (val > 16384) val = 16384;
    else if (val < -16384) val = -16384;
    *entry = (int16_t)val;
}

static int32_t evaluate(ThreadData *td, int ply) {
    Position *pos = &td->pos;
    int32_t eg_score = 0;
    if (endgame_evaluate(pos, &eg_score)) return eg_score;

    int32_t raw = nnue_evaluate_incremental(pos, td->acc_stack, ply, &td->acc_cache);

    /* Apply Pawn, Non-Pawn, Material & Continuation Correction History */
    Color us = pos->side_to_move;
    int32_t corr = td->pawn_corr[us][pos->st->pawn_key & (CORR_HIST_SIZE - 1)]
                 + td->non_pawn_corr[us][WHITE][pos->st->non_pawn_key[WHITE] & (CORR_HIST_SIZE - 1)]
                 + td->non_pawn_corr[us][BLACK][pos->st->non_pawn_key[BLACK] & (CORR_HIST_SIZE - 1)]
                 + td->mat_corr[us][material_corr_index(pos)];
    if (ply >= 1 && td->ss[ply - 1].moved_piece < 12) {
        corr += td->cont_corr[us][td->ss[ply - 1].moved_piece][td->ss[ply - 1].moved_to];
    }
    if (ply >= 2 && td->ss[ply - 2].moved_piece < 12) {
        corr += td->cont_corr2[us][td->ss[ply - 2].moved_piece][td->ss[ply - 2].moved_to] / 2;
    }
    int32_t score = raw + corr / 256;
    int sf = endgame_scale_factor(pos, score);
    if (sf != 64) score = score * sf / 64;
    if (pos->st->halfmove_clock > 40) {
        int hm = pos->st->halfmove_clock < 100 ? pos->st->halfmove_clock : 100;
        score = score * (120 - hm) / 80;
    }
    return score;
}

static void update_corr_hist(ThreadData *td, int ply, int depth, int32_t diff) {
    const Position *pos = &td->pos;
    Color us = pos->side_to_move;
    if (diff > 512) diff = 512;
    else if (diff < -512) diff = -512;

    int32_t weight = depth * depth;
    if (weight > 128) weight = 128;

    uint32_t pi  = (uint32_t)(pos->st->pawn_key & (CORR_HIST_SIZE - 1));
    uint32_t wni = (uint32_t)(pos->st->non_pawn_key[WHITE] & (CORR_HIST_SIZE - 1));
    uint32_t bni = (uint32_t)(pos->st->non_pawn_key[BLACK] & (CORR_HIST_SIZE - 1));
    uint32_t mi  = material_corr_index(pos);

    int32_t d = diff * weight / 64;
    update_corr_entry(&td->pawn_corr[us][pi], d, weight);
    update_corr_entry(&td->non_pawn_corr[us][WHITE][wni], d, weight);
    update_corr_entry(&td->non_pawn_corr[us][BLACK][bni], d, weight);
    update_corr_entry(&td->mat_corr[us][mi], d, weight);
    if (ply >= 1 && td->ss[ply - 1].moved_piece < 12) {
        update_corr_entry(&td->cont_corr[us][td->ss[ply - 1].moved_piece][td->ss[ply - 1].moved_to], d, weight);
    }
    if (ply >= 2 && td->ss[ply - 2].moved_piece < 12) {
        update_corr_entry(&td->cont_corr2[us][td->ss[ply - 2].moved_piece][td->ss[ply - 2].moved_to], d, weight);
    }
}

static uint64_t see_attackers(const Position *pos, Square s, uint64_t occ) {
    return (PawnAttacks[BLACK][s] & pos->by_type[PAWN] & pos->by_color[WHITE])
         | (PawnAttacks[WHITE][s] & pos->by_type[PAWN] & pos->by_color[BLACK])
         | (KnightAttacks[s] & pos->by_type[KNIGHT])
         | (bishop_attacks(s, occ) & (pos->by_type[BISHOP] | pos->by_type[QUEEN]))
         | (rook_attacks(s, occ) & (pos->by_type[ROOK] | pos->by_type[QUEEN]))
         | (KingAttacks[s] & pos->by_type[KING]);
}

static bool see_ge(const Position *pos, Move m, int threshold) {
    static const int see_val[7] = {100, 320, 330, 500, 900, 20000, 0};
    MoveType mt = move_type(m);
    if (mt == MOVE_CASTLE) return threshold <= 0;

    Square from = move_from(m);
    Square to = move_to(m);
    Piece victim = (mt == MOVE_EP) ? W_PAWN : (Piece)pos->mailbox[to];
    int swap = (victim != NO_PIECE ? see_val[piece_type(victim)] : 0) - threshold;
    if (swap < 0) return false;

    Piece attacker = (Piece)pos->mailbox[from];
    PieceType next_pt = (mt == MOVE_PROMO) ? move_promo_type(m) : piece_type(attacker);
    if (mt == MOVE_PROMO) swap += see_val[next_pt] - see_val[PAWN];

    swap = see_val[next_pt] - swap;
    if (swap <= 0) return true;

    uint64_t occ = (pos->by_color[WHITE] | pos->by_color[BLACK]) ^ sq_bb(from) ^ sq_bb(to);
    if (mt == MOVE_EP) occ ^= sq_bb((Square)(to ^ 8));

    uint64_t attackers = see_attackers(pos, to, occ) & occ;
    Color stm = (Color)(pos->side_to_move ^ 1);
    int res = 1;

    for (;;) {
        uint64_t stm_att = attackers & pos->by_color[stm];
        if (!stm_att) break;
        res ^= 1;

        PieceType pt;
        uint64_t bb = 0;
        for (pt = PAWN; pt <= KING; pt++) {
            bb = stm_att & pos->by_type[pt];
            if (bb) break;
        }
        if (pt == KING) {
            if (attackers & pos->by_color[stm ^ 1]) res ^= 1;
            break;
        }

        swap = see_val[pt] - swap;
        if (swap < res) break;

        occ ^= sq_bb(lsb(bb));
        attackers = see_attackers(pos, to, occ) & occ;
        stm = (Color)(stm ^ 1);
    }
    return res != 0;
}

static int32_t mvv_lva_score(const Position *pos, Move m) {
    static const int piece_val[6] = {100, 320, 330, 500, 900, 20000};
    Piece victim = (move_type(m) == MOVE_EP) ? W_PAWN : (Piece)pos->mailbox[move_to(m)];
    Piece attacker = (Piece)pos->mailbox[move_from(m)];
    int v = (victim != NO_PIECE) ? piece_val[piece_type(victim)] : 0;
    int a = (attacker != NO_PIECE) ? piece_val[piece_type(attacker)] : 0;
    return v * 16 - a;
}

static int32_t get_cont_hist(const ThreadData *td, int ply, Piece pc, Square to) {
    int32_t sum = 0;
    static const int offsets[4] = {1, 2, 4, 6};
    for (int k = 0; k < 4; k++) {
        int p = ply - offsets[k];
        if (p >= 0 && td->ss[p].moved_piece < 12) {
            sum += td->cont_hist[td->ss[p].moved_piece][td->ss[p].moved_to][pc][to];
        }
    }
    return sum;
}

static void update_cont_hist(ThreadData *td, int ply, Piece pc, Square to, int32_t bonus) {
    static const int offsets[4] = {1, 2, 4, 6};
    int32_t ab = bonus < 0 ? -bonus : bonus;
    for (int k = 0; k < 4; k++) {
        int p = ply - offsets[k];
        if (p >= 0 && td->ss[p].moved_piece < 12) {
            int16_t *h = &td->cont_hist[td->ss[p].moved_piece][td->ss[p].moved_to][pc][to];
            *h = (int16_t)(*h + bonus - (*h) * ab / 16384);
        }
    }
}

static void score_moves(const ThreadData *td, const MoveList *list, int32_t *scores,
                        Move tt_move, int ply) {
    const Position *pos = &td->pos;
    Color us = pos->side_to_move;
    Move prev = pos->st->last_move;
    Move cm = (prev != MOVE_NONE) ? td->countermove[pos->mailbox[move_to(prev)]][move_to(prev)] : MOVE_NONE;

    const int16_t (*ch1)[64] = (ply >= 1 && td->ss[ply - 1].moved_piece < 12)
        ? td->cont_hist[td->ss[ply - 1].moved_piece][td->ss[ply - 1].moved_to] : NULL;
    const int16_t (*ch2)[64] = (ply >= 2 && td->ss[ply - 2].moved_piece < 12)
        ? td->cont_hist[td->ss[ply - 2].moved_piece][td->ss[ply - 2].moved_to] : NULL;
    const int16_t (*ch4)[64] = (ply >= 4 && td->ss[ply - 4].moved_piece < 12)
        ? td->cont_hist[td->ss[ply - 4].moved_piece][td->ss[ply - 4].moved_to] : NULL;

    for (int i = 0; i < list->count; i++) {
        Move m = list->moves[i];
        if (m == tt_move) {
            scores[i] = 10000000;
        } else if (pos->mailbox[move_to(m)] != NO_PIECE || move_type(m) == MOVE_EP) {
            Piece att = (Piece)pos->mailbox[move_from(m)];
            Piece vic = (move_type(m) == MOVE_EP) ? W_PAWN : (Piece)pos->mailbox[move_to(m)];
            int32_t ch = td->cap_hist[att][move_to(m)][piece_type(vic)];
            scores[i] = (see_ge(pos, m, 0) ? 1000000 : -500000) + mvv_lva_score(pos, m) + ch;
        } else if (m == td->killers[ply][0]) {
            scores[i] = 900000;
        } else if (m == td->killers[ply][1]) {
            scores[i] = 800000;
        } else if (m == cm) {
            scores[i] = 700000;
        } else {
            Square from = move_from(m);
            Square to = move_to(m);
            Piece pc = (Piece)pos->mailbox[from];
            int32_t s = td->history[us][from][to];
            if (ch1) s += ch1[pc][to];
            if (ch2) s += ch2[pc][to];
            if (ch4) s += ch4[pc][to];
            scores[i] = s;
        }
    }
}

static Move pick_next_move(MoveList *list, int32_t *scores, int idx) {
    int best = idx;
    for (int i = idx + 1; i < list->count; i++) {
        if (scores[i] > scores[best]) best = i;
    }
    if (best != idx) {
        Move tm = list->moves[idx];
        list->moves[idx] = list->moves[best];
        list->moves[best] = tm;
        int32_t ts = scores[idx];
        scores[idx] = scores[best];
        scores[best] = ts;
    }
    return list->moves[idx];
}

typedef enum {
    MP_TT = 0,
    MP_GEN_CAPS,
    MP_GOOD_CAPS,
    MP_KILLER1,
    MP_KILLER2,
    MP_COUNTER,
    MP_GEN_QUIETS,
    MP_QUIETS,
    MP_BAD_CAPS,
    MP_DONE
} MPStage;

typedef struct MovePicker {
    MPStage stage;
    int     ply;
    Move    tt_move;
    Move    excluded;
    Move    killer1;
    Move    killer2;
    Move    counter;
    bool    skip_quiets;

    MoveList caps;
    int32_t  cap_scores[MAX_MOVES];
    int      cap_idx;

    MoveList bad_caps;
    int32_t  bad_cap_scores[MAX_MOVES];
    int      bad_cap_idx;

    MoveList quiets;
    int32_t  quiet_scores[MAX_MOVES];
    int      quiet_idx;
} MovePicker;

static void mp_init(MovePicker *mp, const ThreadData *td, Move tt_move, Move excluded, int ply) {
    const Position *pos = &td->pos;
    mp->stage = MP_TT;
    mp->ply = ply;
    mp->tt_move = tt_move;
    mp->excluded = excluded;
    mp->killer1 = td->killers[ply][0];
    mp->killer2 = td->killers[ply][1];
    Move prev = pos->st->last_move;
    mp->counter = (prev != MOVE_NONE)
                ? td->countermove[pos->mailbox[move_to(prev)]][move_to(prev)]
                : MOVE_NONE;
    mp->skip_quiets = false;
    mp->caps.count = 0;
    mp->cap_idx = 0;
    mp->bad_caps.count = 0;
    mp->bad_cap_idx = 0;
    mp->quiets.count = 0;
    mp->quiet_idx = 0;
}

static inline bool is_quiet_candidate(const Position *pos, Move m) {
    return pos->mailbox[move_to(m)] == NO_PIECE &&
           move_type(m) != MOVE_EP &&
           move_type(m) != MOVE_PROMO;
}

static Move mp_next(MovePicker *mp, const ThreadData *td, int32_t *out_score) {
    const Position *pos = &td->pos;
    for (;;) {
        switch (mp->stage) {
        case MP_TT:
            mp->stage = MP_GEN_CAPS;
            if (mp->tt_move != MOVE_NONE && mp->tt_move != mp->excluded &&
                movegen_is_legal(pos, mp->tt_move)) {
                *out_score = 10000000;
                return mp->tt_move;
            }
            break;

        case MP_GEN_CAPS: {
            MoveList raw;
            movegen_captures(pos, &raw);
            mp->caps.count = 0;
            mp->bad_caps.count = 0;
            for (int i = 0; i < raw.count; i++) {
                Move m = raw.moves[i];
                if (m == mp->tt_move || m == mp->excluded) continue;
                Piece att = (Piece)pos->mailbox[move_from(m)];
                Piece vic = (move_type(m) == MOVE_EP) ? W_PAWN : (Piece)pos->mailbox[move_to(m)];
                int32_t ch = (vic != NO_PIECE) ? td->cap_hist[att][move_to(m)][piece_type(vic)] : 0;
                int32_t s = mvv_lva_score(pos, m) + ch;
                if (see_ge(pos, m, 0)) {
                    mp->cap_scores[mp->caps.count] = 1000000 + s;
                    mp->caps.moves[mp->caps.count++] = m;
                } else {
                    mp->bad_cap_scores[mp->bad_caps.count] = -500000 + s;
                    mp->bad_caps.moves[mp->bad_caps.count++] = m;
                }
            }
            mp->cap_idx = 0;
            mp->bad_cap_idx = 0;
            mp->stage = MP_GOOD_CAPS;
            break;
        }

        case MP_GOOD_CAPS:
            if (mp->cap_idx < mp->caps.count) {
                Move m = pick_next_move(&mp->caps, mp->cap_scores, mp->cap_idx);
                *out_score = mp->cap_scores[mp->cap_idx++];
                return m;
            }
            mp->stage = MP_KILLER1;
            break;

        case MP_KILLER1:
            mp->stage = MP_KILLER2;
            if (!mp->skip_quiets && mp->killer1 != MOVE_NONE &&
                mp->killer1 != mp->tt_move && mp->killer1 != mp->excluded &&
                is_quiet_candidate(pos, mp->killer1) &&
                movegen_is_legal(pos, mp->killer1)) {
                *out_score = 900000;
                return mp->killer1;
            }
            break;

        case MP_KILLER2:
            mp->stage = MP_COUNTER;
            if (!mp->skip_quiets && mp->killer2 != MOVE_NONE &&
                mp->killer2 != mp->tt_move && mp->killer2 != mp->killer1 &&
                mp->killer2 != mp->excluded &&
                is_quiet_candidate(pos, mp->killer2) &&
                movegen_is_legal(pos, mp->killer2)) {
                *out_score = 800000;
                return mp->killer2;
            }
            break;

        case MP_COUNTER:
            mp->stage = MP_GEN_QUIETS;
            if (!mp->skip_quiets && mp->counter != MOVE_NONE &&
                mp->counter != mp->tt_move && mp->counter != mp->killer1 &&
                mp->counter != mp->killer2 && mp->counter != mp->excluded &&
                is_quiet_candidate(pos, mp->counter) &&
                movegen_is_legal(pos, mp->counter)) {
                *out_score = 700000;
                return mp->counter;
            }
            break;

        case MP_GEN_QUIETS:
            if (mp->skip_quiets) {
                mp->stage = MP_BAD_CAPS;
                break;
            }
            {
                MoveList raw;
                movegen_quiets(pos, &raw);
                Color us = pos->side_to_move;
                int ply = mp->ply;
                const int16_t (*ch1)[64] = (ply >= 1 && td->ss[ply - 1].moved_piece < 12)
                    ? td->cont_hist[td->ss[ply - 1].moved_piece][td->ss[ply - 1].moved_to] : NULL;
                const int16_t (*ch2)[64] = (ply >= 2 && td->ss[ply - 2].moved_piece < 12)
                    ? td->cont_hist[td->ss[ply - 2].moved_piece][td->ss[ply - 2].moved_to] : NULL;
                const int16_t (*ch4)[64] = (ply >= 4 && td->ss[ply - 4].moved_piece < 12)
                    ? td->cont_hist[td->ss[ply - 4].moved_piece][td->ss[ply - 4].moved_to] : NULL;
                const int16_t (*ch6)[64] = (ply >= 6 && td->ss[ply - 6].moved_piece < 12)
                    ? td->cont_hist[td->ss[ply - 6].moved_piece][td->ss[ply - 6].moved_to] : NULL;

                mp->quiets.count = 0;
                for (int i = 0; i < raw.count; i++) {
                    Move m = raw.moves[i];
                    if (m == mp->tt_move || m == mp->killer1 || m == mp->killer2 ||
                        m == mp->counter || m == mp->excluded) continue;
                    Square from = move_from(m);
                    Square to = move_to(m);
                    Piece pc = (Piece)pos->mailbox[from];
                    int32_t s = td->history[us][from][to];
                    if (ch1) s += ch1[pc][to];
                    if (ch2) s += ch2[pc][to];
                    if (ch4) s += ch4[pc][to];
                    if (ch6) s += ch6[pc][to];
                    mp->quiet_scores[mp->quiets.count] = s;
                    mp->quiets.moves[mp->quiets.count++] = m;
                }
                mp->quiet_idx = 0;
                mp->stage = MP_QUIETS;
            }
            break;

        case MP_QUIETS:
            if (!mp->skip_quiets && mp->quiet_idx < mp->quiets.count) {
                Move m = pick_next_move(&mp->quiets, mp->quiet_scores, mp->quiet_idx);
                *out_score = mp->quiet_scores[mp->quiet_idx++];
                return m;
            }
            mp->stage = MP_BAD_CAPS;
            break;

        case MP_BAD_CAPS:
            if (mp->bad_cap_idx < mp->bad_caps.count) {
                Move m = pick_next_move(&mp->bad_caps, mp->bad_cap_scores, mp->bad_cap_idx);
                *out_score = mp->bad_cap_scores[mp->bad_cap_idx++];
                return m;
            }
            mp->stage = MP_DONE;
            break;

        case MP_DONE:
            return MOVE_NONE;
        }
    }
}

static inline int16_t score_to_tt(int32_t score, int ply) {
    if (score >= SCORE_MATE_MAX)  return (int16_t)(score + ply);
    if (score <= -SCORE_MATE_MAX) return (int16_t)(score - ply);
    return (int16_t)score;
}

static inline int32_t score_from_tt(int16_t score, int ply) {
    if (score >= SCORE_MATE_MAX)  return score - ply;
    if (score <= -SCORE_MATE_MAX) return score + ply;
    return score;
}

static int32_t qsearch(ThreadData *td, const SearchLimits *limits,
                       int32_t alpha, int32_t beta, int ply, int qply) {
    if (check_time(td, limits)) return 0;
    Position *pos = &td->pos;
    td->nodes++;
    STAT_INC(q_nodes);
    if (ply > td->seldepth) td->seldepth = ply;

    if (pos_is_draw(pos, ply)) return 0;
    if (ply >= MAX_PLY - 1) return evaluate(td, ply);

    bool pv_node = (beta - alpha > 1);
    TTEntry tte;
    bool tt_hit = tt_probe(pos->st->zobrist_key, &tte);
    if (!pv_node && tt_hit) {
        int32_t tt_score = score_from_tt(tte.score, ply);
        Bound b = (Bound)(tte.gen_bound & 3);
        if (b == BOUND_EXACT ||
            (b == BOUND_LOWER && tt_score >= beta) ||
            (b == BOUND_UPPER && tt_score <= alpha)) {
            return tt_score;
        }
    }

    bool in_check = (pos->st->checkers != 0);
    int32_t stand_pat = -SCORE_INFINITE;
    if (!in_check) {
        stand_pat = (tt_hit && tte.eval != 0) ? (int32_t)tte.eval : evaluate(td, ply);
    }

    if (!in_check) {
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    MoveList list;
    if (in_check) {
        movegen_legal(pos, &list);
    } else {
        movegen_captures(pos, &list);
        if (qply == 0) {
            movegen_quiet_checks(pos, &list);
        }
    }

    if (list.count == 0) {
        return in_check ? (-SCORE_MATE + ply) : alpha;
    }

    int32_t scores[MAX_MOVES];
    Move tt_move = tt_hit ? (Move)tte.move : MOVE_NONE;
    score_moves(td, &list, scores, tt_move, ply);

    static const int delta_val[7] = {100, 320, 330, 500, 900, 20000, 0};
    int32_t orig_alpha = alpha;
    Move best_move = MOVE_NONE;
    int32_t best_score = stand_pat;

    for (int i = 0; i < list.count; i++) {
        Move m = pick_next_move(&list, scores, i);
        if (!in_check) {
            bool is_cap = (pos->mailbox[move_to(m)] != NO_PIECE || move_type(m) == MOVE_EP);
            if (!is_cap && move_type(m) != MOVE_PROMO) {
                if (!see_ge(pos, m, 0)) continue;
            } else {
                if (scores[i] < 0) continue;
                if (move_type(m) != MOVE_PROMO) {
                    Piece victim = (move_type(m) == MOVE_EP) ? W_PAWN : (Piece)pos->mailbox[move_to(m)];
                    if (stand_pat + delta_val[victim != NO_PIECE ? piece_type(victim) : 6] + 200 < alpha) {
                        continue;
                    }
                }
            }
        }
        pos_do_move(pos, m);
        tt_prefetch(pos->st->zobrist_key);
        td->acc_stack[ply + 1].computed[WHITE] = false;
        td->acc_stack[ply + 1].computed[BLACK] = false;
        int32_t score = -qsearch(td, limits, -beta, -alpha, ply + 1, qply + 1);
        pos_undo_move(pos, m);

        if (search_is_stopped()) return 0;
        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                if (score >= beta) break;
            }
        }
    }

    Bound b = (best_score >= beta) ? BOUND_LOWER : (best_score > orig_alpha ? BOUND_EXACT : BOUND_UPPER);
    tt_store(pos->st->zobrist_key, best_move, score_to_tt(best_score, ply),
             (int16_t)(in_check ? 0 : stand_pat), 0, b, pv_node);
    return best_score;
}

static int32_t negamax(ThreadData *td, const SearchLimits *limits,
                       int32_t alpha, int32_t beta, int depth, int ply, bool cutnode) {
    if (check_time(td, limits)) return 0;
    if (depth <= 0) return qsearch(td, limits, alpha, beta, ply, 0);

    Position *pos = &td->pos;
    td->nodes++;
    STAT_INC(main_nodes);
    if (ply > td->seldepth) td->seldepth = ply;

    bool pv_node = (beta - alpha > 1);
    if (ply > 0 && (pos_is_draw(pos, ply) || cuckoo_has_upcoming_repetition(pos, ply))) {
        return 0;
    }
    if (ply >= MAX_PLY - 1) return evaluate(td, ply);

    /* Mate distance pruning */
    alpha = (alpha > -SCORE_MATE + ply) ? alpha : (-SCORE_MATE + ply);
    beta  = (beta < SCORE_MATE - ply - 1) ? beta : (SCORE_MATE - ply - 1);
    if (alpha >= beta) return alpha;

    Move excluded = td->ss[ply].excluded_move;
    TTEntry tte;
    if (!excluded) STAT_INC(tt_probes);
    bool tt_hit = !excluded && tt_probe(pos->st->zobrist_key, &tte);
    if (tt_hit) STAT_INC(tt_hits);
    Move tt_move = tt_hit ? (Move)tte.move : MOVE_NONE;
    bool tt_pv = pv_node || (tt_hit && (tte.gen_bound & 4));

    if (!pv_node && tt_hit && tte.depth >= depth) {
        int32_t tt_score = score_from_tt(tte.score, ply);
        Bound b = (Bound)(tte.gen_bound & 3);
        if (b == BOUND_EXACT ||
            (b == BOUND_LOWER && tt_score >= beta) ||
            (b == BOUND_UPPER && tt_score <= alpha)) {
            STAT_INC(tt_cutoffs);
            return tt_score;
        }
    }

    int wdl = 0;
    if (ply > 0 && !excluded && syzygy_probe_wdl(pos, &wdl)) {
        int32_t tb_score = (wdl > 0) ? (SCORE_MATE_MAX - ply) : (wdl < 0 ? (-SCORE_MATE_MAX + ply) : 0);
        return tb_score;
    }

    bool in_check = (pos->st->checkers != 0);
    int32_t static_eval = SCORE_NONE;
    if (!in_check) {
        if (tt_hit && tte.eval != 0) {
            static_eval = tte.eval;
        } else {
            static_eval = evaluate(td, ply);
        }
    }
    td->ss[ply].static_eval = static_eval;

    /* Refine eval with TT bound when available (dramatically improves RFP/NMP accuracy) */
    int32_t eval = static_eval;
    if (!in_check && tt_hit) {
        int32_t tt_score = score_from_tt(tte.score, ply);
        Bound b = (Bound)(tte.gen_bound & 3);
        if (b == BOUND_EXACT ||
            (b == BOUND_LOWER && tt_score > eval) ||
            (b == BOUND_UPPER && tt_score < eval)) {
            eval = tt_score;
        }
    }

    bool improving = false;
    if (!in_check) {
        if (ply >= 2 && td->ss[ply - 2].static_eval != SCORE_NONE)
            improving = static_eval > td->ss[ply - 2].static_eval;
        else if (ply >= 4 && td->ss[ply - 4].static_eval != SCORE_NONE)
            improving = static_eval > td->ss[ply - 4].static_eval;
    }

    /* Internal Iterative Reduction (IIR) */
    if (!in_check && !excluded && depth >= 3 && tt_move == MOVE_NONE) {
        depth--;
    }

    /* Razoring */
    if (!pv_node && !in_check && !excluded && depth <= 3 && eval + 200 * depth < alpha) {
        int32_t q = qsearch(td, limits, alpha, beta, ply, 0);
        if (q <= alpha) return q;
    }

    /* Reverse Futility Pruning */
    if (!pv_node && !in_check && !excluded && depth <= 6 && beta < SCORE_MATE_MAX && beta > -SCORE_MATE_MAX) {
        int rfp_margin = ((improving ? 85 : 65) + (tt_pv ? 25 : 0)) * depth;
        if (eval - rfp_margin >= beta) {
            STAT_INC(rfp_cutoffs);
            return eval;
        }
    }

    /* Null-Move Pruning */
    if (!pv_node && !in_check && !excluded && depth >= 3 && eval >= beta && pos->st->plies_from_null > 0) {
        uint64_t non_pawns = (pos->by_color[pos->side_to_move])
                           & ~(pos->by_type[PAWN] | pos->by_type[KING]);
        if (non_pawns) {
            int R = 3 + depth / 4;
            td->ss[ply].moved_piece = NO_PIECE;
            td->ss[ply].moved_to = SQ_NONE;
            STAT_INC(nmp_att);
            pos_do_null_move(pos);
            tt_prefetch(pos->st->zobrist_key);
            td->acc_stack[ply + 1].computed[WHITE] = false;
            td->acc_stack[ply + 1].computed[BLACK] = false;
            int32_t null_score = -negamax(td, limits, -beta, -beta + 1, depth - R, ply + 1, !cutnode);
            pos_undo_null_move(pos);
            if (search_is_stopped()) return 0;
            if (null_score >= beta) {
                if (depth < 12) {
                    STAT_INC(nmp_cut);
                    return beta;
                }
                /* Null-move verification search at high depths to avoid zugzwang */
                uint8_t saved_pfn = pos->st->plies_from_null;
                pos->st->plies_from_null = 0;
                int32_t v = negamax(td, limits, beta - 1, beta, depth - R, ply, false);
                pos->st->plies_from_null = saved_pfn;
                if (search_is_stopped()) return 0;
                if (v >= beta) {
                    STAT_INC(nmp_cut);
                    return beta;
                }
            }
        }
    }

    /* ProbCut */
    if (!pv_node && !in_check && !excluded && depth >= 5 && beta < SCORE_MATE_MAX && beta > -SCORE_MATE_MAX) {
        int32_t pc_beta = beta + 133;
        if (!(tt_hit && tte.depth >= depth - 3 && score_from_tt(tte.score, ply) < pc_beta)) {
            MoveList cap_list;
            movegen_captures(pos, &cap_list);
            int32_t cap_scores[MAX_MOVES];
            score_moves(td, &cap_list, cap_scores, MOVE_NONE, ply);

            for (int i = 0; i < cap_list.count; i++) {
                Move m = pick_next_move(&cap_list, cap_scores, i);
                if (!see_ge(pos, m, pc_beta - static_eval)) continue;
                td->ss[ply].moved_piece = pos->mailbox[move_from(m)];
                td->ss[ply].moved_to = (uint8_t)move_to(m);
                pos_do_move(pos, m);
                td->acc_stack[ply + 1].computed[WHITE] = false;
                td->acc_stack[ply + 1].computed[BLACK] = false;
                int32_t pc_score = -qsearch(td, limits, -pc_beta, -pc_beta + 1, ply + 1, 0);
                if (pc_score >= pc_beta) {
                    pc_score = -negamax(td, limits, -pc_beta, -pc_beta + 1, depth - 4, ply + 1, !cutnode);
                }
                pos_undo_move(pos, m);
                if (search_is_stopped()) return 0;
                if (pc_score >= pc_beta) { STAT_INC(pc_cut); return pc_beta; }
            }
        }
    }

    MovePicker mp;
    mp_init(&mp, td, tt_move, excluded, ply);

    Move best_move = MOVE_NONE;
    int32_t best_score = -SCORE_INFINITE;
    Bound bound = BOUND_UPPER;
    int moves_searched = 0;
    int legal_moves = 0;
    Move quiets_tried[MAX_MOVES];
    int quiets_count = 0;
    Move caps_tried[MAX_MOVES];
    int caps_count = 0;
    bool tt_capture = (tt_move != MOVE_NONE) &&
                      (pos->mailbox[move_to(tt_move)] != NO_PIECE || move_type(tt_move) == MOVE_EP);
    bool pawn_endgame = (((pos->by_color[WHITE] | pos->by_color[BLACK]) &
                          ~(pos->by_type[PAWN] | pos->by_type[KING])) == 0);

    Move m;
    int32_t move_score = 0;
    while ((m = mp_next(&mp, td, &move_score)) != MOVE_NONE) {
        legal_moves++;
        bool is_capture = (pos->mailbox[move_to(m)] != NO_PIECE || move_type(m) == MOVE_EP);

        /* Late Move Pruning (LMP), Futility Pruning, History Pruning & SEE Pruning */
        if (!pv_node && !in_check && moves_searched > 0) {
            if (!is_capture) {
                int lmp_limit = (3 + depth * depth) / (improving ? 1 : 2);
                if (!pawn_endgame && depth <= 5 && moves_searched >= lmp_limit) {
                    STAT_INC(lmp_prunes);
                    mp.skip_quiets = true;
                    continue;
                }
                if (!pawn_endgame && depth <= 4 && move_score < -2000 * depth) continue;
                if (!pawn_endgame && depth <= 4 && static_eval + 100 * depth <= alpha) continue;
                if (!pawn_endgame && depth <= 6 && !see_ge(pos, m, -25 * depth * depth)) continue;
            } else if (depth <= 6 && !see_ge(pos, m, -90 * depth)) {
                continue;
            }
        }

        int ext = 0;
        if (in_check && depth < 12) {
            ext = 1;
        } else if (ply > 0 && !excluded && depth >= 3 && m == tt_move && tt_hit &&
                   tte.depth >= depth - 3 &&
                   ((tte.gen_bound & 3) == BOUND_LOWER || (tte.gen_bound & 3) == BOUND_EXACT)) {
            int32_t tt_score = score_from_tt(tte.score, ply);
            if (tt_score > -SCORE_MATE_MAX && tt_score < SCORE_MATE_MAX) {
                int32_t s_beta = tt_score - 2 * depth;
                int s_depth = (depth - 1) / 2;
                STAT_INC(sing_chk);
                td->ss[ply].excluded_move = m;
                int32_t s_score = negamax(td, limits, s_beta - 1, s_beta, s_depth, ply, cutnode);
                td->ss[ply].excluded_move = MOVE_NONE;
                if (search_is_stopped()) return 0;

                if (s_score < s_beta) {
                    STAT_INC(sing_ext);
                    ext = (!pv_node && s_score < s_beta - 14) ? 2 : 1;
                } else if (s_beta >= beta) {
                    STAT_INC(multicut);
                    return s_beta; /* Multi-cut */
                } else if (tt_score >= beta || cutnode) {
                    ext = -1; /* Negative extension */
                }
            }
        }

        Piece moved_pc = (Piece)pos->mailbox[move_from(m)];
        if (ext == 0 && depth < 12 && piece_type(moved_pc) == PAWN) {
            int r = sq_rank(move_to(m));
            if (r == 6 || r == 1 || (pawn_endgame && (r == 5 || r == 2))) ext = 1;
        }
        td->ss[ply].moved_piece = (uint8_t)moved_pc;
        td->ss[ply].moved_to = (uint8_t)move_to(m);
        uint64_t nodes_before = td->nodes;
        pos_do_move(pos, m);
        tt_prefetch(pos->st->zobrist_key);
        td->acc_stack[ply + 1].computed[WHITE] = false;
        td->acc_stack[ply + 1].computed[BLACK] = false;
        int32_t score;
        if (moves_searched == 0) {
            score = -negamax(td, limits, -beta, -alpha, depth - 1 + ext, ply + 1, false);
        } else {
            int R = 0;
            if (depth >= 2 && moves_searched >= 2 && (!pv_node || !is_capture) && !in_check) {
                int d_idx = depth < 64 ? depth : 63;
                int m_idx = moves_searched < 64 ? moves_searched : 63;
                bool gives_check = (pos->st->checkers != 0);
                int32_t r = 0;
                if (!is_capture) {
                    r = LMRQuietTable[d_idx][m_idx];
                    if (!pv_node) r += 240;
                    if (tt_capture) r += 1168;
                    if (move_score >= 700000) r -= 2688;
                    if (cutnode) r += 2928;
                    if (!improving) r += 608;
                    if (gives_check) r -= 1136;
                    if (pawn_endgame) r -= 1024;
                    int32_t hist = td->history[pos->side_to_move ^ 1][move_from(m)][move_to(m)]
                                 + get_cont_hist(td, ply, moved_pc, move_to(m));
                    r -= hist / 8;
                } else {
                    r = LMRCapTable[d_idx][m_idx];
                    if (move_score >= 1000000) r -= 1008;
                    if (cutnode) r += 1296;
                    if (!improving) r -= 288;
                }
                if (pv_node) r -= 1024 * depth / (1 + ply + depth);
                if (tt_pv && !pv_node) r -= 512;
                R = r / 1024;
                if (R < 0) R = 0;
                if (R > depth - 2) R = depth - 2;
            }
            if (R > 0) STAT_INC(lmr_s);
            score = -negamax(td, limits, -alpha - 1, -alpha, depth - 1 - R + ext, ply + 1, true);
            if (score > alpha && R > 0) {
                STAT_INC(lmr_re);
                bool do_deeper = score > best_score + 50 + 2 * (depth - 1);
                bool do_shallower = score < best_score + depth;
                int new_depth = depth - 1 + ext + (do_deeper ? 1 : 0) - (do_shallower ? 1 : 0);
                if (new_depth > depth - 1 - R + ext) {
                    score = -negamax(td, limits, -alpha - 1, -alpha, new_depth, ply + 1, !cutnode);
                }
            }
            if (score > alpha && score < beta) {
                score = -negamax(td, limits, -beta, -alpha, depth - 1 + ext, ply + 1, false);
            }
        }
        pos_undo_move(pos, m);
        if (ply == 0) {
            td->root_nodes[move_from(m)][move_to(m)] += td->nodes - nodes_before;
        }

        if (search_is_stopped()) return 0;
        moves_searched++;

        if (score > best_score) {
            best_score = score;
            best_move = m;
            if (score > alpha) {
                alpha = score;
                bound = BOUND_EXACT;
                if (ply == 0) {
                    td->best_move = m;
                    td->best_score = score;
                }
                if (score >= beta) {
                    STAT_INC(beta_cutoffs);
                    if (moves_searched == 1) STAT_INC(first_move_cutoffs);
                    bound = BOUND_LOWER;
                    int16_t bonus = (int16_t)(depth * depth);
                    if (!is_capture) {
                        td->killers[ply][1] = td->killers[ply][0];
                        td->killers[ply][0] = m;
                        Color us = pos->side_to_move;
                        int16_t *h = &td->history[us][move_from(m)][move_to(m)];
                        *h = (int16_t)(*h + bonus - (*h) * bonus / 16384);
                        update_cont_hist(td, ply, moved_pc, move_to(m), bonus);
                        for (int q = 0; q < quiets_count; q++) {
                            Move qm = quiets_tried[q];
                            int16_t *qh = &td->history[us][move_from(qm)][move_to(qm)];
                            *qh = (int16_t)(*qh - bonus - (*qh) * bonus / 16384);
                            update_cont_hist(td, ply, (Piece)pos->mailbox[move_from(qm)], move_to(qm), -bonus);
                        }
                        if (pos->st->last_move != MOVE_NONE) {
                            Move prev = pos->st->last_move;
                            td->countermove[pos->mailbox[move_to(prev)]][move_to(prev)] = m;
                        }
                    } else {
                        Piece vic = (move_type(m) == MOVE_EP) ? W_PAWN : (Piece)pos->mailbox[move_to(m)];
                        int16_t *ch = &td->cap_hist[moved_pc][move_to(m)][piece_type(vic)];
                        *ch = (int16_t)(*ch + bonus - (*ch) * bonus / 16384);
                    }
                    for (int c = 0; c < caps_count; c++) {
                        Move cm = caps_tried[c];
                        Piece ca = (Piece)pos->mailbox[move_from(cm)];
                        Piece cv = (move_type(cm) == MOVE_EP) ? W_PAWN : (Piece)pos->mailbox[move_to(cm)];
                        if (cv != NO_PIECE) {
                            int16_t *ch = &td->cap_hist[ca][move_to(cm)][piece_type(cv)];
                            *ch = (int16_t)(*ch - bonus - (*ch) * bonus / 16384);
                        }
                    }
                    break;
                }
            }
        }
        if (!is_capture && quiets_count < MAX_MOVES) {
            quiets_tried[quiets_count++] = m;
        } else if (is_capture && caps_count < MAX_MOVES) {
            caps_tried[caps_count++] = m;
        }
    }

    if (legal_moves == 0) {
        return excluded ? alpha : (in_check ? (-SCORE_MATE + ply) : 0);
    }

    if (!excluded) {
        tt_store(pos->st->zobrist_key, best_move, score_to_tt(best_score, ply),
                 (int16_t)(static_eval == SCORE_NONE ? 0 : static_eval),
                 depth, bound, tt_pv);
    }

    if (!in_check && (best_move == MOVE_NONE || pos->mailbox[move_to(best_move)] == NO_PIECE)) {
        if ((bound == BOUND_EXACT) ||
            (bound == BOUND_LOWER && best_score > static_eval) ||
            (bound == BOUND_UPPER && best_score < static_eval)) {
            update_corr_hist(td, ply, depth, best_score - static_eval);
        }
    }

    return best_score;
}

void search_worker(ThreadData *td, const SearchLimits *limits) {
    memset(td->root_nodes, 0, sizeof(td->root_nodes));
    if (td->thread_id == 0) {
        g_start_time_ms = now_ms();
        if (limits->movetime > 0) {
            g_hard_limit_ms = limits->movetime;
            g_soft_limit_ms = limits->movetime;
        } else if (limits->time[td->pos.side_to_move] > 0) {
            int64_t t = limits->time[td->pos.side_to_move];
            int64_t inc = limits->inc[td->pos.side_to_move];
            int64_t overhead = g_move_overhead_ms;
            int64_t avail = (t > overhead) ? (t - overhead) : (t / 4);
            if (avail < 10) avail = 10;
            int ply_clamp = td->pos.game_ply < 100 ? td->pos.game_ply : 100;
            int mtg = limits->movestogo > 0 ? limits->movestogo : (40 - ply_clamp / 10);
            if (mtg < 30) mtg = 30;
            g_soft_limit_ms = (avail / mtg) * 4 / 5 + inc * 3 / 4;
            if (t < 10000) {
                g_soft_limit_ms = g_soft_limit_ms * 2 / 3;
            }
            g_hard_limit_ms = g_soft_limit_ms * 5 / 2;
            int64_t max_frac = (t < 10000) ? (avail / 5) : (avail / 4);
            if (g_hard_limit_ms > max_frac) g_hard_limit_ms = max_frac;
            if (g_hard_limit_ms < 10) g_hard_limit_ms = 10;
            if (g_soft_limit_ms > g_hard_limit_ms) g_soft_limit_ms = g_hard_limit_ms;
        } else {
            g_hard_limit_ms = 0;
            g_soft_limit_ms = 0;
        }
        tt_new_search();
    }

    int max_depth = limits->depth > 0 ? limits->depth : MAX_PLY - 1;
    int32_t score = 0;
    int32_t prev_score = 0;
    Move prev_best = MOVE_NONE;
    int bm_stability = 0;

    for (int depth = 1; depth <= max_depth; depth++) {
        int32_t delta = 25;
        int32_t alpha = (depth >= 5) ? (score - delta) : -SCORE_INFINITE;
        int32_t beta  = (depth >= 5) ? (score + delta) : SCORE_INFINITE;

        for (;;) {
            td->acc_stack[0].computed[WHITE] = false;
            td->acc_stack[0].computed[BLACK] = false;
            score = negamax(td, limits, alpha, beta, depth, 0, false);
            if (search_is_stopped()) break;
            if (score <= alpha && alpha > -SCORE_INFINITE) {
                alpha = (alpha - delta > -SCORE_INFINITE) ? (alpha - delta) : -SCORE_INFINITE;
                if (delta < SCORE_INFINITE) delta += delta / 2;
            } else if (score >= beta && beta < SCORE_INFINITE) {
                beta = (beta + delta < SCORE_INFINITE) ? (beta + delta) : SCORE_INFINITE;
                if (delta < SCORE_INFINITE) delta += delta / 2;
            } else {
                break;
            }
        }

        if (search_is_stopped()) break;

        if (td->thread_id == 0) {
            int64_t elapsed = now_ms() - g_start_time_ms;
            if (elapsed <= 0) elapsed = 1;
            uint64_t total_nodes = threads_total_nodes();
            uint64_t nps = total_nodes * 1000 / (uint64_t)elapsed;
            char best_buf[8];
            move_to_uci(&td->pos, td->best_move, best_buf);
            printf("info depth %d seldepth %d score cp %d nodes %llu nps %llu time %lld hashfull %d pv %s\n",
                   depth, td->seldepth, td->best_score,
                   (unsigned long long)total_nodes, (unsigned long long)nps,
                   (long long)elapsed, tt_hashfull(), best_buf);
            fflush(stdout);

            if (td->best_move == prev_best) {
                bm_stability++;
            } else {
                bm_stability = 0;
            }
            prev_best = td->best_move;

            if (g_soft_limit_ms > 0) {
                int64_t stop_limit = g_soft_limit_ms;
                if (limits->movetime == 0 && depth >= 5 && td->best_move != MOVE_NONE) {
                    static const double stab_table[6] = {1.25, 1.10, 1.00, 0.92, 0.85, 0.80};
                    double stab_scale = stab_table[bm_stability < 5 ? bm_stability : 5];

                    double best_frac = (td->nodes > 0)
                        ? (double)td->root_nodes[move_from(td->best_move)][move_to(td->best_move)] / (double)td->nodes
                        : 1.0;
                    double node_tm = (1.5 - best_frac) * 1.35;
                    if (node_tm < 0.55) node_tm = 0.55;
                    if (node_tm > 1.55) node_tm = 1.55;

                    double eval_scale = 1.0;
                    if (depth >= 6 && td->best_score < prev_score - 15) {
                        double drop = (double)(prev_score - td->best_score);
                        if (drop > 150.0) drop = 150.0;
                        eval_scale = 1.0 + drop / 250.0;
                    }

                    double scale = node_tm * stab_scale * eval_scale;
                    if (scale < 0.50) scale = 0.50;
                    if (scale > 1.50) scale = 1.50;
                    stop_limit = (int64_t)((double)g_soft_limit_ms * scale);
                    if (stop_limit > g_hard_limit_ms) stop_limit = g_hard_limit_ms;
                }
                if (elapsed >= stop_limit) {
                    search_stop();
                    break;
                }
            }
            prev_score = td->best_score;
        }
    }

    if (td->thread_id == 0) {
        search_stop();
#ifdef SEARCH_STATS
        printf("STATS: main=%llu q=%llu (q%%=%.1f) | tt_p=%llu hit=%llu(%.1f%%) cut=%llu(%.1f%%) | beta=%llu first=%llu(%.1f%%)\n",
               (unsigned long long)g_stats.main_nodes, (unsigned long long)g_stats.q_nodes,
               100.0 * g_stats.q_nodes / (g_stats.main_nodes + g_stats.q_nodes + 1),
               (unsigned long long)g_stats.tt_probes, (unsigned long long)g_stats.tt_hits,
               100.0 * g_stats.tt_hits / (g_stats.tt_probes + 1),
               (unsigned long long)g_stats.tt_cutoffs, 100.0 * g_stats.tt_cutoffs / (g_stats.tt_hits + 1),
               (unsigned long long)g_stats.beta_cutoffs, (unsigned long long)g_stats.first_move_cutoffs,
               100.0 * g_stats.first_move_cutoffs / (g_stats.beta_cutoffs + 1));
        printf("STATS: rfp=%llu nmp=%llu/%llu lmp=%llu pc=%llu lmr=%llu/%llu sing=%llu/%llu/mc=%llu\n",
               (unsigned long long)g_stats.rfp_cutoffs,
               (unsigned long long)g_stats.nmp_cut, (unsigned long long)g_stats.nmp_att,
               (unsigned long long)g_stats.lmp_prunes, (unsigned long long)g_stats.pc_cut,
               (unsigned long long)g_stats.lmr_s, (unsigned long long)g_stats.lmr_re,
               (unsigned long long)g_stats.sing_chk, (unsigned long long)g_stats.sing_ext,
               (unsigned long long)g_stats.multicut);
        memset(&g_stats, 0, sizeof(g_stats));
#endif
    }
}

void search_bench(int depth) {
    static const char *bench_fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"
    };

    SearchLimits limits = {0};
    limits.depth = depth > 0 ? depth : 10;

    uint64_t total_nodes = 0;
    int64_t t0 = now_ms();
    Position pos;
    for (int i = 0; i < 4; i++) {
        tt_clear();
        pos_set_fen(&pos, bench_fens[i], false);
        search_reset_stop();
        int64_t p0 = now_ms();
        threads_start_search(&pos, &limits);
        threads_wait_all();
        int64_t pdt = now_ms() - p0;
        if (pdt <= 0) pdt = 1;
        uint64_t pnodes = threads_total_nodes();
        total_nodes += pnodes;
        printf("Bench pos %d: %llu nodes in %lld ms (%llu nps)\n",
               i + 1, (unsigned long long)pnodes, (long long)pdt,
               (unsigned long long)(pnodes * 1000 / (uint64_t)pdt));
    }
    int64_t dt = now_ms() - t0;
    if (dt <= 0) dt = 1;
    printf("Bench (depth %d): %llu nodes in %lld ms (%llu nps)\n",
           limits.depth, (unsigned long long)total_nodes,
           (long long)dt, (unsigned long long)(total_nodes * 1000 / (uint64_t)dt));
}
