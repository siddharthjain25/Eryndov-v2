#include "movegen.h"
#include "bitboard.h"

bool pos_is_square_attacked(const Position *pos, Square s, Color attacker) {
    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    uint64_t atk_bb = pos->by_color[attacker];
    if (PawnAttacks[attacker ^ 1][s] & pos->by_type[PAWN] & atk_bb) return true;
    if (KnightAttacks[s] & pos->by_type[KNIGHT] & atk_bb) return true;
    if (KingAttacks[s] & pos->by_type[KING] & atk_bb) return true;
    if (bishop_attacks(s, occ) & (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & atk_bb) return true;
    if (rook_attacks(s, occ) & (pos->by_type[ROOK] | pos->by_type[QUEEN]) & atk_bb) return true;
    return false;
}

static void add_promotions(MoveList *list, Square from, Square to) {
    list->moves[list->count++] = make_promo(from, to, QUEEN);
    list->moves[list->count++] = make_promo(from, to, ROOK);
    list->moves[list->count++] = make_promo(from, to, BISHOP);
    list->moves[list->count++] = make_promo(from, to, KNIGHT);
}

static bool is_ep_legal(const Position *pos, Square ksq, Square from, Square to) {
    Color us = pos->side_to_move;
    Color them = (Color)(us ^ 1);
    Square capsq = (Square)(to ^ 8);
    uint64_t occ = (pos->by_color[WHITE] | pos->by_color[BLACK]) ^ sq_bb(from) ^ sq_bb(capsq) ^ sq_bb(to);
    return !(rook_attacks(ksq, occ) & (pos->by_type[ROOK] | pos->by_type[QUEEN]) & pos->by_color[them])
        && !(bishop_attacks(ksq, occ) & (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & pos->by_color[them]);
}

static void generate_castling(const Position *pos, MoveList *list, Square ksq) {
    Color us = pos->side_to_move;
    Color them = (Color)(us ^ 1);
    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    int rank = (us == WHITE) ? 0 : 7;

    for (int side = 0; side < 2; side++) {
        uint8_t right = (us == WHITE) ? (side == 0 ? CASTLE_WK : CASTLE_WQ)
                                      : (side == 0 ? CASTLE_BK : CASTLE_BQ);
        if (!(pos->st->castling_rights & right)) continue;

        Square rsq = (Square)pos->castle_rook_sq[us][side];
        Square kto = make_sq(side == 0 ? 6 : 2, rank);
        Square rto = make_sq(side == 0 ? 5 : 3, rank);

        uint64_t path = (BetweenBB[ksq][kto] | sq_bb(kto) | BetweenBB[rsq][rto] | sq_bb(rto))
                      & ~(sq_bb(ksq) | sq_bb(rsq));
        if (occ & path) continue;

        uint64_t kpath = BetweenBB[ksq][kto] | sq_bb(kto);
        bool attacked = false;
        while (kpath) {
            Square s = pop_lsb(&kpath);
            if (pos_is_square_attacked(pos, s, them)) {
                attacked = true;
                break;
            }
        }
        if (!attacked) {
            list->moves[list->count++] = make_special(ksq, rsq, MOVE_CASTLE);
        }
    }
}

void movegen_legal(const Position *pos, MoveList *list) {
    list->count = 0;
    Color us = pos->side_to_move;
    Color them = (Color)(us ^ 1);
    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    uint64_t empty = ~occ;
    uint64_t enemies = pos->by_color[them];
    Square ksq = lsb(pos->by_type[KING] & pos->by_color[us]);
    uint64_t checkers = pos->st->checkers;
    uint64_t pinned = pos->st->blockers[us] & pos->by_color[us];

    /* King moves */
    uint64_t k_occ = occ ^ sq_bb(ksq);
    uint64_t k_moves = KingAttacks[ksq] & ~pos->by_color[us];
    while (k_moves) {
        Square to = pop_lsb(&k_moves);
        if (!(PawnAttacks[us][to] & pos->by_type[PAWN] & enemies)
         && !(KnightAttacks[to] & pos->by_type[KNIGHT] & enemies)
         && !(KingAttacks[to] & pos->by_type[KING] & enemies)
         && !(bishop_attacks(to, k_occ) & (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & enemies)
         && !(rook_attacks(to, k_occ) & (pos->by_type[ROOK] | pos->by_type[QUEEN]) & enemies)) {
            list->moves[list->count++] = make_move(ksq, to);
        }
    }

    if (more_than_one(checkers)) return;

    uint64_t target = ~pos->by_color[us];
    if (checkers) {
        Square csq = lsb(checkers);
        target = BetweenBB[ksq][csq] | checkers;
    } else {
        generate_castling(pos, list, ksq);
    }

    /* Pawns */
    uint64_t pawns = pos->by_type[PAWN] & pos->by_color[us];
    int push = (us == WHITE) ? 8 : -8;
    uint64_t rank7 = (us == WHITE) ? RANK_7_BB : RANK_2_BB;
    uint64_t rank3 = (us == WHITE) ? RANK_3_BB : RANK_6_BB;

    uint64_t p_non_promo = pawns & ~rank7;
    uint64_t p_promo = pawns & rank7;

    uint64_t single = ((us == WHITE) ? (p_non_promo << 8) : (p_non_promo >> 8)) & empty;
    uint64_t dbl = ((us == WHITE) ? ((single & rank3) << 8) : ((single & rank3) >> 8)) & empty & target;
    single &= target;

    while (single) {
        Square to = pop_lsb(&single);
        Square from = (Square)(to - push);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }
    while (dbl) {
        Square to = pop_lsb(&dbl);
        Square from = (Square)(to - 2 * push);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }

    /* Pawn captures */
    uint64_t cap_l = ((us == WHITE) ? ((p_non_promo & ~FILE_A_BB) << 7) : ((p_non_promo & ~FILE_H_BB) >> 7)) & enemies & target;
    uint64_t cap_r = ((us == WHITE) ? ((p_non_promo & ~FILE_H_BB) << 9) : ((p_non_promo & ~FILE_A_BB) >> 9)) & enemies & target;
    int off_l = (us == WHITE) ? 7 : -7;
    int off_r = (us == WHITE) ? 9 : -9;

    while (cap_l) {
        Square to = pop_lsb(&cap_l);
        Square from = (Square)(to - off_l);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }
    while (cap_r) {
        Square to = pop_lsb(&cap_r);
        Square from = (Square)(to - off_r);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }

    /* Promotions */
    if (p_promo) {
        uint64_t pr_push = ((us == WHITE) ? (p_promo << 8) : (p_promo >> 8)) & empty & target;
        uint64_t pr_cap_l = ((us == WHITE) ? ((p_promo & ~FILE_A_BB) << 7) : ((p_promo & ~FILE_H_BB) >> 7)) & enemies & target;
        uint64_t pr_cap_r = ((us == WHITE) ? ((p_promo & ~FILE_H_BB) << 9) : ((p_promo & ~FILE_A_BB) >> 9)) & enemies & target;

        while (pr_push) {
            Square to = pop_lsb(&pr_push);
            Square from = (Square)(to - push);
            if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
                add_promotions(list, from, to);
        }
        while (pr_cap_l) {
            Square to = pop_lsb(&pr_cap_l);
            Square from = (Square)(to - off_l);
            if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
                add_promotions(list, from, to);
        }
        while (pr_cap_r) {
            Square to = pop_lsb(&pr_cap_r);
            Square from = (Square)(to - off_r);
            if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
                add_promotions(list, from, to);
        }
    }

    /* En passant */
    if (pos->st->ep_square != SQ_NONE) {
        Square ep = (Square)pos->st->ep_square;
        if (!checkers || (checkers & sq_bb((Square)(ep ^ 8)))) {
            uint64_t ep_pawns = PawnAttacks[them][ep] & pawns;
            while (ep_pawns) {
                Square from = pop_lsb(&ep_pawns);
                if (is_ep_legal(pos, ksq, from, ep))
                    list->moves[list->count++] = make_special(from, ep, MOVE_EP);
            }
        }
    }

    /* Knights */
    uint64_t knights = pos->by_type[KNIGHT] & pos->by_color[us] & ~pinned;
    while (knights) {
        Square from = pop_lsb(&knights);
        uint64_t m = KnightAttacks[from] & target;
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }

    /* Bishops & Queens */
    uint64_t bq = (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & pos->by_color[us];
    while (bq) {
        Square from = pop_lsb(&bq);
        uint64_t m = bishop_attacks(from, occ) & target;
        if (pinned & sq_bb(from)) m &= LineBB[ksq][from];
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }

    /* Rooks & Queens */
    uint64_t rq = (pos->by_type[ROOK] | pos->by_type[QUEEN]) & pos->by_color[us];
    while (rq) {
        Square from = pop_lsb(&rq);
        uint64_t m = rook_attacks(from, occ) & target;
        if (pinned & sq_bb(from)) m &= LineBB[ksq][from];
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }
}

void movegen_captures(const Position *pos, MoveList *list) {
    list->count = 0;
    Color us = pos->side_to_move;
    Color them = (Color)(us ^ 1);
    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    uint64_t empty = ~occ;
    uint64_t enemies = pos->by_color[them];
    Square ksq = lsb(pos->by_type[KING] & pos->by_color[us]);
    uint64_t checkers = pos->st->checkers;
    uint64_t pinned = pos->st->blockers[us] & pos->by_color[us];

    /* King captures */
    uint64_t k_occ = occ ^ sq_bb(ksq);
    uint64_t k_caps = KingAttacks[ksq] & enemies;
    while (k_caps) {
        Square to = pop_lsb(&k_caps);
        if (!(PawnAttacks[us][to] & pos->by_type[PAWN] & enemies)
         && !(KnightAttacks[to] & pos->by_type[KNIGHT] & enemies)
         && !(KingAttacks[to] & pos->by_type[KING] & enemies)
         && !(bishop_attacks(to, k_occ) & (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & enemies)
         && !(rook_attacks(to, k_occ) & (pos->by_type[ROOK] | pos->by_type[QUEEN]) & enemies)) {
            list->moves[list->count++] = make_move(ksq, to);
        }
    }

    if (more_than_one(checkers)) return;

    uint64_t target = enemies;
    uint64_t promo_target = ~pos->by_color[us];
    if (checkers) {
        Square csq = lsb(checkers);
        promo_target = BetweenBB[ksq][csq] | checkers;
        target = checkers;
    }

    /* Pawn captures & promotions */
    uint64_t pawns = pos->by_type[PAWN] & pos->by_color[us];
    int push = (us == WHITE) ? 8 : -8;
    int off_l = (us == WHITE) ? 7 : -7;
    int off_r = (us == WHITE) ? 9 : -9;
    uint64_t rank7 = (us == WHITE) ? RANK_7_BB : RANK_2_BB;
    uint64_t p_non_promo = pawns & ~rank7;
    uint64_t p_promo = pawns & rank7;

    uint64_t cap_l = ((us == WHITE) ? ((p_non_promo & ~FILE_A_BB) << 7) : ((p_non_promo & ~FILE_H_BB) >> 7)) & target;
    uint64_t cap_r = ((us == WHITE) ? ((p_non_promo & ~FILE_H_BB) << 9) : ((p_non_promo & ~FILE_A_BB) >> 9)) & target;
    while (cap_l) {
        Square to = pop_lsb(&cap_l);
        Square from = (Square)(to - off_l);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }
    while (cap_r) {
        Square to = pop_lsb(&cap_r);
        Square from = (Square)(to - off_r);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }

    if (p_promo) {
        uint64_t pr_push = ((us == WHITE) ? (p_promo << 8) : (p_promo >> 8)) & empty & promo_target;
        uint64_t pr_cap_l = ((us == WHITE) ? ((p_promo & ~FILE_A_BB) << 7) : ((p_promo & ~FILE_H_BB) >> 7)) & target;
        uint64_t pr_cap_r = ((us == WHITE) ? ((p_promo & ~FILE_H_BB) << 9) : ((p_promo & ~FILE_A_BB) >> 9)) & target;
        while (pr_push) {
            Square to = pop_lsb(&pr_push);
            Square from = (Square)(to - push);
            if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
                add_promotions(list, from, to);
        }
        while (pr_cap_l) {
            Square to = pop_lsb(&pr_cap_l);
            Square from = (Square)(to - off_l);
            if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
                add_promotions(list, from, to);
        }
        while (pr_cap_r) {
            Square to = pop_lsb(&pr_cap_r);
            Square from = (Square)(to - off_r);
            if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
                add_promotions(list, from, to);
        }
    }

    /* En passant */
    if (pos->st->ep_square != SQ_NONE) {
        Square ep = (Square)pos->st->ep_square;
        if (!checkers || (checkers & sq_bb((Square)(ep ^ 8)))) {
            uint64_t ep_pawns = PawnAttacks[them][ep] & pawns;
            while (ep_pawns) {
                Square from = pop_lsb(&ep_pawns);
                if (is_ep_legal(pos, ksq, from, ep))
                    list->moves[list->count++] = make_special(from, ep, MOVE_EP);
            }
        }
    }

    /* Knight captures */
    uint64_t knights = pos->by_type[KNIGHT] & pos->by_color[us] & ~pinned;
    while (knights) {
        Square from = pop_lsb(&knights);
        uint64_t m = KnightAttacks[from] & target;
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }

    /* Bishop & Queen captures */
    uint64_t bq = (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & pos->by_color[us];
    while (bq) {
        Square from = pop_lsb(&bq);
        uint64_t m = bishop_attacks(from, occ) & target;
        if (pinned & sq_bb(from)) m &= LineBB[ksq][from];
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }

    /* Rook & Queen captures */
    uint64_t rq = (pos->by_type[ROOK] | pos->by_type[QUEEN]) & pos->by_color[us];
    while (rq) {
        Square from = pop_lsb(&rq);
        uint64_t m = rook_attacks(from, occ) & target;
        if (pinned & sq_bb(from)) m &= LineBB[ksq][from];
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }
}

void movegen_quiets(const Position *pos, MoveList *list) {
    list->count = 0;
    Color us = pos->side_to_move;
    Color them = (Color)(us ^ 1);
    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    uint64_t empty = ~occ;
    uint64_t enemies = pos->by_color[them];
    Square ksq = lsb(pos->by_type[KING] & pos->by_color[us]);
    uint64_t checkers = pos->st->checkers;
    uint64_t pinned = pos->st->blockers[us] & pos->by_color[us];

    /* King quiet moves */
    uint64_t k_occ = occ ^ sq_bb(ksq);
    uint64_t k_moves = KingAttacks[ksq] & empty;
    while (k_moves) {
        Square to = pop_lsb(&k_moves);
        if (!(PawnAttacks[us][to] & pos->by_type[PAWN] & enemies)
         && !(KnightAttacks[to] & pos->by_type[KNIGHT] & enemies)
         && !(KingAttacks[to] & pos->by_type[KING] & enemies)
         && !(bishop_attacks(to, k_occ) & (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & enemies)
         && !(rook_attacks(to, k_occ) & (pos->by_type[ROOK] | pos->by_type[QUEEN]) & enemies)) {
            list->moves[list->count++] = make_move(ksq, to);
        }
    }

    if (more_than_one(checkers)) return;

    uint64_t target = empty;
    if (checkers) {
        Square csq = lsb(checkers);
        target = BetweenBB[ksq][csq] & empty;
    } else {
        generate_castling(pos, list, ksq);
    }

    /* Pawn quiet pushes (non-promotions) */
    uint64_t pawns = pos->by_type[PAWN] & pos->by_color[us];
    int push = (us == WHITE) ? 8 : -8;
    uint64_t rank7 = (us == WHITE) ? RANK_7_BB : RANK_2_BB;
    uint64_t rank3 = (us == WHITE) ? RANK_3_BB : RANK_6_BB;
    uint64_t p_non_promo = pawns & ~rank7;

    uint64_t single = ((us == WHITE) ? (p_non_promo << 8) : (p_non_promo >> 8)) & empty;
    uint64_t dbl = ((us == WHITE) ? ((single & rank3) << 8) : ((single & rank3) >> 8)) & empty & target;
    single &= target;

    while (single) {
        Square to = pop_lsb(&single);
        Square from = (Square)(to - push);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }
    while (dbl) {
        Square to = pop_lsb(&dbl);
        Square from = (Square)(to - 2 * push);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }

    /* Knight quiets */
    uint64_t knights = pos->by_type[KNIGHT] & pos->by_color[us] & ~pinned;
    while (knights) {
        Square from = pop_lsb(&knights);
        uint64_t m = KnightAttacks[from] & target;
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }

    /* Bishop & Queen quiets */
    uint64_t bq = (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & pos->by_color[us];
    while (bq) {
        Square from = pop_lsb(&bq);
        uint64_t m = bishop_attacks(from, occ) & target;
        if (pinned & sq_bb(from)) m &= LineBB[ksq][from];
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }

    /* Rook & Queen quiets */
    uint64_t rq = (pos->by_type[ROOK] | pos->by_type[QUEEN]) & pos->by_color[us];
    while (rq) {
        Square from = pop_lsb(&rq);
        uint64_t m = rook_attacks(from, occ) & target;
        if (pinned & sq_bb(from)) m &= LineBB[ksq][from];
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }
}

void movegen_quiet_checks(const Position *pos, MoveList *list) {
    /* Appends legal direct quiet checks to list (caller must not be in check). */
    Color us = pos->side_to_move;
    Color them = (Color)(us ^ 1);
    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    uint64_t empty = ~occ;
    Square ksq = lsb(pos->by_type[KING] & pos->by_color[us]);
    Square eksq = lsb(pos->by_type[KING] & pos->by_color[them]);
    uint64_t pinned = pos->st->blockers[us] & pos->by_color[us];

    uint64_t pawn_chk   = PawnAttacks[them][eksq] & empty;
    uint64_t knight_chk = KnightAttacks[eksq] & empty;
    uint64_t bishop_chk = bishop_attacks(eksq, occ) & empty;
    uint64_t rook_chk   = rook_attacks(eksq, occ) & empty;

    /* Pawn quiet checks (non-promotions) */
    uint64_t pawns = pos->by_type[PAWN] & pos->by_color[us];
    int push = (us == WHITE) ? 8 : -8;
    uint64_t rank7 = (us == WHITE) ? RANK_7_BB : RANK_2_BB;
    uint64_t rank3 = (us == WHITE) ? RANK_3_BB : RANK_6_BB;
    uint64_t p_non_promo = pawns & ~rank7;

    uint64_t single = ((us == WHITE) ? (p_non_promo << 8) : (p_non_promo >> 8)) & empty;
    uint64_t dbl = ((us == WHITE) ? ((single & rank3) << 8) : ((single & rank3) >> 8)) & empty & pawn_chk;
    single &= pawn_chk;

    while (single) {
        Square to = pop_lsb(&single);
        Square from = (Square)(to - push);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }
    while (dbl) {
        Square to = pop_lsb(&dbl);
        Square from = (Square)(to - 2 * push);
        if (!(pinned & sq_bb(from)) || (LineBB[ksq][from] & sq_bb(to)))
            list->moves[list->count++] = make_move(from, to);
    }

    /* Knight quiet checks */
    uint64_t knights = pos->by_type[KNIGHT] & pos->by_color[us] & ~pinned;
    while (knights) {
        Square from = pop_lsb(&knights);
        uint64_t m = KnightAttacks[from] & knight_chk;
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }

    /* Bishop & Queen diagonal quiet checks */
    uint64_t bq = (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & pos->by_color[us];
    while (bq) {
        Square from = pop_lsb(&bq);
        uint64_t m = bishop_attacks(from, occ) & bishop_chk;
        if (pinned & sq_bb(from)) m &= LineBB[ksq][from];
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }

    /* Rook & Queen orthogonal quiet checks */
    uint64_t rq = (pos->by_type[ROOK] | pos->by_type[QUEEN]) & pos->by_color[us];
    while (rq) {
        Square from = pop_lsb(&rq);
        uint64_t m = rook_attacks(from, occ) & rook_chk;
        if (pinned & sq_bb(from)) m &= LineBB[ksq][from];
        while (m) list->moves[list->count++] = make_move(from, pop_lsb(&m));
    }
}

bool movegen_is_legal(const Position *pos, Move m) {
    if (m == MOVE_NONE) return false;

    Color us = pos->side_to_move;
    Color them = (Color)(us ^ 1);
    Square from = move_from(m);
    Square to = move_to(m);
    MoveType mt = move_type(m);

    Piece pc = (Piece)pos->mailbox[from];
    if (pc == NO_PIECE || piece_color(pc) != us) return false;

    PieceType pt = piece_type(pc);
    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    uint64_t enemies = pos->by_color[them];
    Square ksq = lsb(pos->by_type[KING] & pos->by_color[us]);
    uint64_t checkers = pos->st->checkers;

    if (mt == MOVE_CASTLE) {
        if (pt != KING || checkers != 0) return false;
        int rank = (us == WHITE) ? 0 : 7;
        for (int side = 0; side < 2; side++) {
            uint8_t right = (us == WHITE) ? (side == 0 ? CASTLE_WK : CASTLE_WQ)
                                          : (side == 0 ? CASTLE_BK : CASTLE_BQ);
            if (!(pos->st->castling_rights & right)) continue;
            if (to != (Square)pos->castle_rook_sq[us][side]) continue;
            Square kto = make_sq(side == 0 ? 6 : 2, rank);
            Square rto = make_sq(side == 0 ? 5 : 3, rank);
            uint64_t path = (BetweenBB[ksq][kto] | sq_bb(kto) | BetweenBB[to][rto] | sq_bb(rto))
                          & ~(sq_bb(ksq) | sq_bb(to));
            if (occ & path) return false;
            uint64_t kpath = BetweenBB[ksq][kto] | sq_bb(kto);
            while (kpath) {
                Square s = pop_lsb(&kpath);
                if (pos_is_square_attacked(pos, s, them)) return false;
            }
            return true;
        }
        return false;
    }

    if (pos->mailbox[to] != NO_PIECE && piece_color((Piece)pos->mailbox[to]) == us)
        return false;

    if (mt == MOVE_EP) {
        if (pt != PAWN || to != (Square)pos->st->ep_square) return false;
        if (!(PawnAttacks[them][to] & sq_bb(from))) return false;
        if (checkers && (more_than_one(checkers) || !(checkers & sq_bb((Square)(to ^ 8)))))
            return false;
        return is_ep_legal(pos, ksq, from, to);
    }

    if (pt == KING) {
        if (mt != MOVE_NORMAL) return false;
        if (!(KingAttacks[from] & sq_bb(to))) return false;
        uint64_t k_occ = occ ^ sq_bb(from);
        return !(PawnAttacks[us][to] & pos->by_type[PAWN] & enemies)
            && !(KnightAttacks[to] & pos->by_type[KNIGHT] & enemies)
            && !(KingAttacks[to] & pos->by_type[KING] & enemies)
            && !(bishop_attacks(to, k_occ) & (pos->by_type[BISHOP] | pos->by_type[QUEEN]) & enemies)
            && !(rook_attacks(to, k_occ) & (pos->by_type[ROOK] | pos->by_type[QUEEN]) & enemies);
    }

    if (more_than_one(checkers)) return false;
    if (checkers) {
        Square csq = lsb(checkers);
        if (!(sq_bb(to) & (BetweenBB[ksq][csq] | checkers))) return false;
    }

    uint64_t pinned = pos->st->blockers[us] & pos->by_color[us];
    if ((pinned & sq_bb(from)) && !(LineBB[ksq][from] & sq_bb(to)))
        return false;

    if (pt == PAWN) {
        int push = (us == WHITE) ? 8 : -8;
        int promo_rank = (us == WHITE) ? 7 : 0;
        if (mt == MOVE_PROMO) {
            if (sq_rank(to) != promo_rank) return false;
        } else {
            if (mt != MOVE_NORMAL || sq_rank(to) == promo_rank) return false;
        }
        if (pos->mailbox[to] != NO_PIECE) {
            return (PawnAttacks[us][from] & sq_bb(to)) != 0;
        }
        if ((int)to == (int)from + push) return true;
        int start_rank = (us == WHITE) ? 1 : 6;
        if (mt == MOVE_NORMAL && sq_rank(from) == start_rank &&
            (int)to == (int)from + 2 * push &&
            pos->mailbox[from + push] == NO_PIECE) {
            return true;
        }
        return false;
    }

    if (mt != MOVE_NORMAL) return false;
    if (pt == KNIGHT) return (KnightAttacks[from] & sq_bb(to)) != 0;
    if (pt == BISHOP) return (bishop_attacks(from, occ) & sq_bb(to)) != 0;
    if (pt == ROOK)   return (rook_attacks(from, occ) & sq_bb(to)) != 0;
    if (pt == QUEEN)  return ((bishop_attacks(from, occ) | rook_attacks(from, occ)) & sq_bb(to)) != 0;
    return false;
}
