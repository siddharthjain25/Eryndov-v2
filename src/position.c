#include "position.h"
#include "bitboard.h"
#include "movegen.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>

uint64_t ZobristPiece[12][64];
uint64_t ZobristCastling[16];
uint64_t ZobristEP[8];
uint64_t ZobristSide;

static uint64_t z_state = 0x98f107ULL;
static uint64_t z_rand64(void) {
    z_state ^= z_state >> 12;
    z_state ^= z_state << 25;
    z_state ^= z_state >> 27;
    return z_state * 2685821657736338717ULL;
}

void pos_init_zobrist(void) {
    for (int p = 0; p < 12; p++)
        for (int s = 0; s < 64; s++)
            ZobristPiece[p][s] = z_rand64();
    for (int i = 0; i < 16; i++)
        ZobristCastling[i] = z_rand64();
    for (int f = 0; f < 8; f++)
        ZobristEP[f] = z_rand64();
    ZobristSide = z_rand64();
}

static void put_piece(Position *pos, Piece p, Square s) {
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    uint64_t bb = sq_bb(s);
    pos->by_type[pt] |= bb;
    pos->by_color[c] |= bb;
    pos->mailbox[s] = (uint8_t)p;
}

static void remove_piece(Position *pos, Square s) {
    Piece p = (Piece)pos->mailbox[s];
    if (p == NO_PIECE) return;
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    uint64_t bb = sq_bb(s);
    pos->by_type[pt] ^= bb;
    pos->by_color[c] ^= bb;
    pos->mailbox[s] = NO_PIECE;
}

static void move_piece(Position *pos, Square from, Square to) {
    Piece p = (Piece)pos->mailbox[from];
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    uint64_t from_to = sq_bb(from) | sq_bb(to);
    pos->by_type[pt] ^= from_to;
    pos->by_color[c] ^= from_to;
    pos->mailbox[from] = NO_PIECE;
    pos->mailbox[to] = (uint8_t)p;
}

static uint64_t attackers_to(const Position *pos, Square s, uint64_t occ) {
    return (PawnAttacks[BLACK][s] & pos->by_type[PAWN] & pos->by_color[WHITE])
         | (PawnAttacks[WHITE][s] & pos->by_type[PAWN] & pos->by_color[BLACK])
         | (KnightAttacks[s] & pos->by_type[KNIGHT])
         | (bishop_attacks(s, occ) & (pos->by_type[BISHOP] | pos->by_type[QUEEN]))
         | (rook_attacks(s, occ) & (pos->by_type[ROOK] | pos->by_type[QUEEN]))
         | (KingAttacks[s] & pos->by_type[KING]);
}

static void update_check_info(Position *pos) {
    StateInfo *st = pos->st;
    Color us = pos->side_to_move;
    Color them = (Color)(us ^ 1);
    Square ksq = lsb(pos->by_type[KING] & pos->by_color[us]);
    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];

    st->checkers = attackers_to(pos, ksq, occ) & pos->by_color[them];

    for (int c = 0; c < 2; c++) {
        Square cksq = lsb(pos->by_type[KING] & pos->by_color[c]);
        Color opp = (Color)(c ^ 1);
        st->blockers[c] = 0;
        st->pinners[opp] = 0;

        uint64_t snipers = ((rook_attacks(cksq, 0) & (pos->by_type[ROOK] | pos->by_type[QUEEN]))
                         |  (bishop_attacks(cksq, 0) & (pos->by_type[BISHOP] | pos->by_type[QUEEN])))
                         & pos->by_color[opp];
        uint64_t occ_no_snipers = occ ^ snipers;

        while (snipers) {
            Square s = pop_lsb(&snipers);
            uint64_t b = BetweenBB[cksq][s] & occ_no_snipers;
            if (b && !more_than_one(b)) {
                st->blockers[c] |= b;
                if (b & pos->by_color[c])
                    st->pinners[opp] |= sq_bb(s);
            }
        }
    }
}

static void compute_keys(Position *pos) {
    StateInfo *st = pos->st;
    st->zobrist_key = 0;
    st->pawn_key = 0;
    st->non_pawn_key[WHITE] = 0;
    st->non_pawn_key[BLACK] = 0;

    for (int s = 0; s < 64; s++) {
        Piece p = (Piece)pos->mailbox[s];
        if (p == NO_PIECE) continue;
        st->zobrist_key ^= ZobristPiece[p][s];
        if (piece_type(p) == PAWN)
            st->pawn_key ^= ZobristPiece[p][s];
        else
            st->non_pawn_key[piece_color(p)] ^= ZobristPiece[p][s];
    }
    if (pos->side_to_move == BLACK)
        st->zobrist_key ^= ZobristSide;
    st->zobrist_key ^= ZobristCastling[st->castling_rights];
    if (st->ep_square != SQ_NONE)
        st->zobrist_key ^= ZobristEP[sq_file((Square)st->ep_square)];
}

void pos_set_fen(Position *pos, const char *fen, bool chess960) {
    memset(pos, 0, sizeof(*pos));
    for (int i = 0; i < 64; i++) {
        pos->mailbox[i] = NO_PIECE;
        pos->castling_mask[i] = 0xFF;
    }
    pos->is_chess960 = chess960;
    pos->st = &pos->state_stack[64];
    pos->st->ep_square = SQ_NONE;
    pos->st->captured_piece = NO_PIECE;

    const char *p = fen;
    int r = 7, f = 0;
    while (*p && *p != ' ') {
        if (*p == '/') {
            r--; f = 0;
        } else if (isdigit((unsigned char)*p)) {
            f += *p - '0';
        } else {
            Piece pc = NO_PIECE;
            switch (*p) {
                case 'P': pc = W_PAWN; break;
                case 'N': pc = W_KNIGHT; break;
                case 'B': pc = W_BISHOP; break;
                case 'R': pc = W_ROOK; break;
                case 'Q': pc = W_QUEEN; break;
                case 'K': pc = W_KING; break;
                case 'p': pc = B_PAWN; break;
                case 'n': pc = B_KNIGHT; break;
                case 'b': pc = B_BISHOP; break;
                case 'r': pc = B_ROOK; break;
                case 'q': pc = B_QUEEN; break;
                case 'k': pc = B_KING; break;
            }
            if (pc != NO_PIECE) put_piece(pos, pc, make_sq(f, r));
            f++;
        }
        p++;
    }

    if (*p == ' ') p++;
    pos->side_to_move = (*p == 'b') ? BLACK : WHITE;
    while (*p && *p != ' ') p++;

    if (*p == ' ') p++;
    pos->castle_rook_sq[WHITE][0] = SQ_NONE;
    pos->castle_rook_sq[WHITE][1] = SQ_NONE;
    pos->castle_rook_sq[BLACK][0] = SQ_NONE;
    pos->castle_rook_sq[BLACK][1] = SQ_NONE;

    if (*p != '-') {
        while (*p && *p != ' ') {
            Color c = isupper((unsigned char)*p) ? WHITE : BLACK;
            char ch = (char)toupper((unsigned char)*p);
            Square ksq = lsb(pos->by_type[KING] & pos->by_color[c]);
            int rank = (c == WHITE) ? 0 : 7;
            Square rsq = SQ_NONE;

            if (ch == 'K') {
                for (int file = 7; file > sq_file(ksq); file--) {
                    if (pos->mailbox[make_sq(file, rank)] == make_piece(c, ROOK)) {
                        rsq = make_sq(file, rank);
                        break;
                    }
                }
                if (rsq != SQ_NONE) {
                    pos->st->castling_rights |= (c == WHITE) ? CASTLE_WK : CASTLE_BK;
                    pos->castle_rook_sq[c][0] = rsq;
                }
            } else if (ch == 'Q') {
                for (int file = 0; file < sq_file(ksq); file++) {
                    if (pos->mailbox[make_sq(file, rank)] == make_piece(c, ROOK)) {
                        rsq = make_sq(file, rank);
                        break;
                    }
                }
                if (rsq != SQ_NONE) {
                    pos->st->castling_rights |= (c == WHITE) ? CASTLE_WQ : CASTLE_BQ;
                    pos->castle_rook_sq[c][1] = rsq;
                }
            } else if (ch >= 'A' && ch <= 'H') {
                int file = ch - 'A';
                rsq = make_sq(file, rank);
                if (file > sq_file(ksq)) {
                    pos->st->castling_rights |= (c == WHITE) ? CASTLE_WK : CASTLE_BK;
                    pos->castle_rook_sq[c][0] = rsq;
                } else {
                    pos->st->castling_rights |= (c == WHITE) ? CASTLE_WQ : CASTLE_BQ;
                    pos->castle_rook_sq[c][1] = rsq;
                }
            }
            p++;
        }
    } else {
        p++;
    }

    for (int c = 0; c < 2; c++) {
        Square ksq = lsb(pos->by_type[KING] & pos->by_color[c]);
        uint8_t both = (c == WHITE) ? (CASTLE_WK | CASTLE_WQ) : (CASTLE_BK | CASTLE_BQ);
        pos->castling_mask[ksq] &= ~both;
        if (pos->castle_rook_sq[c][0] != SQ_NONE)
            pos->castling_mask[pos->castle_rook_sq[c][0]] &= ~((c == WHITE) ? CASTLE_WK : CASTLE_BK);
        if (pos->castle_rook_sq[c][1] != SQ_NONE)
            pos->castling_mask[pos->castle_rook_sq[c][1]] &= ~((c == WHITE) ? CASTLE_WQ : CASTLE_BQ);
    }

    if (*p == ' ') p++;
    if (*p != '-' && *p >= 'a' && *p <= 'h' && p[1] >= '1' && p[1] <= '8') {
        pos->st->ep_square = make_sq(p[0] - 'a', p[1] - '1');
        p += 2;
    } else if (*p == '-') {
        p++;
    }

    int hm = 0, fm = 1;
    if (*p == ' ') {
        sscanf(p, " %d %d", &hm, &fm);
    }
    pos->st->halfmove_clock = (uint8_t)hm;
    pos->fullmove_number = (uint16_t)fm;

    compute_keys(pos);
    update_check_info(pos);
}

static inline void add_dirty(StateInfo *st, Piece p, Square from, Square to) {
    int n = st->dirty_num++;
    st->dirty_pc[n] = (uint8_t)p;
    st->dirty_from[n] = (uint8_t)from;
    st->dirty_to[n] = (uint8_t)to;
}

void pos_do_move(Position *pos, Move m) {
    StateInfo *prev = pos->st;
    StateInfo *st = prev + 1;
    *st = *prev;
    pos->st = st;

    st->last_move = m;
    st->plies_from_null++;
    st->halfmove_clock++;
    st->captured_piece = NO_PIECE;
    st->dirty_num = 0;

    Color us = pos->side_to_move;
    Color them = (Color)(us ^ 1);
    Square from = move_from(m);
    Square to = move_to(m);
    MoveType mt = move_type(m);
    Piece pc = (Piece)pos->mailbox[from];

    uint64_t key = prev->zobrist_key ^ ZobristSide;
    if (prev->ep_square != SQ_NONE)
        key ^= ZobristEP[sq_file((Square)prev->ep_square)];
    st->ep_square = SQ_NONE;

    if (mt == MOVE_CASTLE) {
        bool kingside = (sq_file(to) > sq_file(from));
        Square rfrom = to;
        Square kto = make_sq(kingside ? 6 : 2, us == WHITE ? 0 : 7);
        Square rto = make_sq(kingside ? 5 : 3, us == WHITE ? 0 : 7);
        Piece rook = make_piece(us, ROOK);

        key ^= ZobristPiece[pc][from] ^ ZobristPiece[pc][kto];
        key ^= ZobristPiece[rook][rfrom] ^ ZobristPiece[rook][rto];
        st->non_pawn_key[us] ^= ZobristPiece[pc][from] ^ ZobristPiece[pc][kto]
                             ^  ZobristPiece[rook][rfrom] ^ ZobristPiece[rook][rto];

        remove_piece(pos, from);
        remove_piece(pos, rfrom);
        put_piece(pos, pc, kto);
        put_piece(pos, rook, rto);
        add_dirty(st, pc, from, kto);
        add_dirty(st, rook, rfrom, rto);

        st->castling_rights &= pos->castling_mask[from] & pos->castling_mask[rfrom];
    } else {
        Piece cap = (mt == MOVE_EP) ? make_piece(them, PAWN) : (Piece)pos->mailbox[to];
        if (cap != NO_PIECE) {
            Square capsq = (mt == MOVE_EP) ? (Square)(to ^ 8) : to;
            st->captured_piece = cap;
            st->halfmove_clock = 0;
            remove_piece(pos, capsq);
            add_dirty(st, cap, capsq, SQ_NONE);
            key ^= ZobristPiece[cap][capsq];
            if (piece_type(cap) == PAWN)
                st->pawn_key ^= ZobristPiece[cap][capsq];
            else
                st->non_pawn_key[them] ^= ZobristPiece[cap][capsq];
        }

        if (piece_type(pc) == PAWN) {
            st->halfmove_clock = 0;
            if ((from ^ to) == 16) {
                Square ep = (Square)((from + to) >> 1);
                if (PawnAttacks[us][ep] & pos->by_type[PAWN] & pos->by_color[them]) {
                    st->ep_square = ep;
                    key ^= ZobristEP[sq_file(ep)];
                }
            }
        }

        move_piece(pos, from, to);
        key ^= ZobristPiece[pc][from] ^ ZobristPiece[pc][to];
        add_dirty(st, pc, from, mt == MOVE_PROMO ? SQ_NONE : to);

        if (piece_type(pc) == PAWN)
            st->pawn_key ^= ZobristPiece[pc][from] ^ ZobristPiece[pc][to];
        else
            st->non_pawn_key[us] ^= ZobristPiece[pc][from] ^ ZobristPiece[pc][to];

        if (mt == MOVE_PROMO) {
            Piece promo = make_piece(us, move_promo_type(m));
            remove_piece(pos, to);
            put_piece(pos, promo, to);
            add_dirty(st, promo, SQ_NONE, to);
            key ^= ZobristPiece[pc][to] ^ ZobristPiece[promo][to];
            st->pawn_key ^= ZobristPiece[pc][to];
            st->non_pawn_key[us] ^= ZobristPiece[promo][to];
        }

        st->castling_rights &= pos->castling_mask[from] & pos->castling_mask[to];
    }

    if (st->castling_rights != prev->castling_rights)
        key ^= ZobristCastling[prev->castling_rights] ^ ZobristCastling[st->castling_rights];

    st->zobrist_key = key;
    pos->side_to_move = them;
    if (us == BLACK) pos->fullmove_number++;
    pos->game_ply++;

    update_check_info(pos);
}

void pos_undo_move(Position *pos, Move m) {
    pos->side_to_move = (Color)(pos->side_to_move ^ 1);
    Color us = pos->side_to_move;
    if (us == BLACK) pos->fullmove_number--;
    pos->game_ply--;

    Square from = move_from(m);
    Square to = move_to(m);
    MoveType mt = move_type(m);

    if (mt == MOVE_CASTLE) {
        bool kingside = (sq_file(to) > sq_file(from));
        Square rfrom = to;
        Square kto = make_sq(kingside ? 6 : 2, us == WHITE ? 0 : 7);
        Square rto = make_sq(kingside ? 5 : 3, us == WHITE ? 0 : 7);
        Piece king = make_piece(us, KING);
        Piece rook = make_piece(us, ROOK);

        remove_piece(pos, kto);
        remove_piece(pos, rto);
        put_piece(pos, king, from);
        put_piece(pos, rook, rfrom);
    } else {
        if (mt == MOVE_PROMO) {
            remove_piece(pos, to);
            put_piece(pos, make_piece(us, PAWN), to);
        }
        move_piece(pos, to, from);
        if (pos->st->captured_piece != NO_PIECE) {
            Square capsq = (mt == MOVE_EP) ? (Square)(to ^ 8) : to;
            put_piece(pos, pos->st->captured_piece, capsq);
        }
    }

    pos->st--;
}

void pos_do_null_move(Position *pos) {
    StateInfo *prev = pos->st;
    StateInfo *st = prev + 1;
    *st = *prev;
    pos->st = st;

    st->last_move = MOVE_NONE;
    st->plies_from_null = 0;
    st->ep_square = SQ_NONE;
    st->captured_piece = NO_PIECE;
    st->dirty_num = 0;

    uint64_t key = prev->zobrist_key ^ ZobristSide;
    if (prev->ep_square != SQ_NONE)
        key ^= ZobristEP[sq_file((Square)prev->ep_square)];
    st->zobrist_key = key;

    pos->side_to_move = (Color)(pos->side_to_move ^ 1);
    pos->game_ply++;
    update_check_info(pos);
}

void pos_undo_null_move(Position *pos) {
    pos->side_to_move = (Color)(pos->side_to_move ^ 1);
    pos->game_ply--;
    pos->st--;
}

bool pos_is_draw(const Position *pos, int ply) {
    if (pos->st->halfmove_clock >= 100) {
        if (!pos->st->checkers) return true;
        MoveList list;
        movegen_legal(pos, &list);
        return list.count > 0;
    }

    int end = pos->st->plies_from_null;
    if (pos->st->halfmove_clock < end) end = pos->st->halfmove_clock;
    int reps = 0;
    for (int i = 4; i <= end; i += 2) {
        if (pos->st[-i].zobrist_key == pos->st->zobrist_key) {
            reps++;
            if (ply > i || reps >= 2) return true;
        }
    }
    return false;
}

void move_to_uci(const Position *pos, Move m, char *buf) {
    if (m == MOVE_NONE) {
        strcpy(buf, "0000");
        return;
    }
    Square from = move_from(m);
    Square to = move_to(m);
    if (move_type(m) == MOVE_CASTLE && !pos->is_chess960) {
        bool kingside = (sq_file(to) > sq_file(from));
        to = make_sq(kingside ? 6 : 2, sq_rank(from));
    }
    buf[0] = (char)('a' + sq_file(from));
    buf[1] = (char)('1' + sq_rank(from));
    buf[2] = (char)('a' + sq_file(to));
    buf[3] = (char)('1' + sq_rank(to));
    if (move_type(m) == MOVE_PROMO) {
        static const char promo_chars[] = "nbrq";
        buf[4] = promo_chars[move_promo_type(m) - KNIGHT];
        buf[5] = '\0';
    } else {
        buf[4] = '\0';
    }
}
