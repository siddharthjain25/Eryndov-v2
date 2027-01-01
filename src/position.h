#ifndef POSITION_H
#define POSITION_H

#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>

#define MAX_PLY 256
#define MAX_MOVES 256

typedef enum {
    WHITE = 0,
    BLACK = 1,
    COLOR_NB = 2
} Color;

typedef enum {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    PIECE_TYPE_NB = 6,
    NO_PIECE_TYPE = 6
} PieceType;

typedef enum {
    W_PAWN = 0, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN = 6, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    NO_PIECE = 12
} Piece;

typedef enum {
    SQ_A1 = 0, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64
} Square;

/* Compact 16-bit move encoding:
 * bits  0..5 : from square (0..63)
 * bits  6..11: to square (0..63) (for castling, king's target or rook sq in 960)
 * bits 12..13: promotion piece type - KNIGHT (0..3 -> N, B, R, Q)
 * bits 14..15: move type (0 = normal, 1 = promotion, 2 = en passant, 3 = castling)
 */
typedef uint16_t Move;

#define MOVE_NONE 0

typedef enum {
    MOVE_NORMAL = 0,
    MOVE_PROMO  = 1 << 14,
    MOVE_EP     = 2 << 14,
    MOVE_CASTLE = 3 << 14
} MoveType;

typedef enum {
    CASTLE_WK = 1 << 0,
    CASTLE_WQ = 1 << 1,
    CASTLE_BK = 1 << 2,
    CASTLE_BQ = 1 << 3
} CastlingRight;

typedef struct StateInfo {
    uint64_t zobrist_key;
    uint64_t pawn_key;
    uint64_t non_pawn_key[COLOR_NB];

    uint64_t checkers;
    uint64_t blockers[COLOR_NB];
    uint64_t pinners[COLOR_NB];

    uint8_t  castling_rights;
    uint8_t  ep_square;
    uint8_t  halfmove_clock;
    uint8_t  plies_from_null;
    Piece    captured_piece;
    Move     last_move;

    /* NNUE dirty pieces of the move that led here (0 for null move / root).
     * Entry i: piece dirty_pc[i] went dirty_from[i] -> dirty_to[i];
     * SQ_NONE as from = piece added (promotion), as to = piece removed
     * (capture / promoted pawn). Castling = king + rook entries. */
    uint8_t  dirty_num;
    uint8_t  dirty_pc[3];
    uint8_t  dirty_from[3];
    uint8_t  dirty_to[3];
} StateInfo;

typedef struct Position {
    alignas(64) uint64_t by_type[PIECE_TYPE_NB];
    uint64_t by_color[COLOR_NB];
    uint8_t  mailbox[64];

    Color    side_to_move;
    bool     is_chess960;

    /* Chess960 / FRC castling rook squares: [color][0=kingside, 1=queenside] */
    uint8_t  castle_rook_sq[COLOR_NB][2];
    uint8_t  castling_mask[64];

    uint16_t fullmove_number;
    int      game_ply;

    StateInfo *st;
    StateInfo  state_stack[MAX_PLY + 512];
} Position;

static inline Color piece_color(Piece p) { return (Color)(p >= B_PAWN); }
static inline PieceType piece_type(Piece p) { return (PieceType)(p % 6); }
static inline Piece make_piece(Color c, PieceType pt) { return (Piece)(c * 6 + pt); }

static inline Square move_from(Move m) { return (Square)(m & 0x3F); }
static inline Square move_to(Move m)   { return (Square)((m >> 6) & 0x3F); }
static inline MoveType move_type(Move m) { return (MoveType)(m & (3 << 14)); }
static inline PieceType move_promo_type(Move m) { return (PieceType)(((m >> 12) & 3) + KNIGHT); }

static inline Move make_move(Square from, Square to) {
    return (Move)(from | (to << 6));
}
static inline Move make_promo(Square from, Square to, PieceType pt) {
    return (Move)(from | (to << 6) | ((pt - KNIGHT) << 12) | MOVE_PROMO);
}
static inline Move make_special(Square from, Square to, MoveType mt) {
    return (Move)(from | (to << 6) | mt);
}

static inline int sq_file(Square s) { return s & 7; }
static inline int sq_rank(Square s) { return s >> 3; }
static inline Square make_sq(int file, int rank) { return (Square)((rank << 3) | file); }
static inline Square relative_sq(Color c, Square s) { return (Square)(s ^ (c * 56)); }

void pos_init_zobrist(void);
void pos_set_fen(Position *pos, const char *fen, bool chess960);
void pos_do_move(Position *pos, Move m);
void pos_undo_move(Position *pos, Move m);
void pos_do_null_move(Position *pos);
void pos_undo_null_move(Position *pos);
bool pos_is_draw(const Position *pos, int ply);
void move_to_uci(const Position *pos, Move m, char *buf);

#endif /* POSITION_H */
