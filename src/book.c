#define _POSIX_C_SOURCE 200809L
#include "book.h"
#include "bitboard.h"
#include "book_keys.h"
#include "movegen.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <stdio.h>
#endif

typedef struct {
    uint64_t key;
    uint16_t move;
    uint16_t weight;
    uint32_t learn;
} PolyEntry;

static const uint8_t *g_book_data = NULL;
static size_t         g_book_size = 0;
static size_t         g_book_entries = 0;
static bool           g_book_enabled = false;
static uint64_t       g_book_rng = 0;

static inline uint64_t read_be64(const uint8_t *p) {
    return ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) |
           ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32) |
           ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16) |
           ((uint64_t)p[6] <<  8) | ((uint64_t)p[7]);
}

static inline uint16_t read_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint64_t book_rand(void) {
    if (g_book_rng == 0) {
        g_book_rng = (uint64_t)time(NULL) ^ 0x9E3779B97F4A7C15ULL;
        if (g_book_rng == 0) g_book_rng = 0x123456789ABCDEF0ULL;
    }
    g_book_rng ^= g_book_rng >> 12;
    g_book_rng ^= g_book_rng << 25;
    g_book_rng ^= g_book_rng >> 27;
    return g_book_rng * 2685821657736338717ULL;
}

static int polyglot_piece_index(Piece pc) {
    /* Polyglot order: BP=0, WP=1, BN=2, WN=3, BB=4, WB=5, BR=6, WR=7, BQ=8, WQ=9, BK=10, WK=11 */
    int pt = (int)piece_type(pc); /* PAWN=0..KING=5 */
    int is_white = (piece_color(pc) == WHITE) ? 1 : 0;
    return pt * 2 + is_white;
}

static uint64_t polyglot_key(const Position *pos) {
    uint64_t key = 0;
    uint64_t occ = pos->by_color[WHITE] | pos->by_color[BLACK];
    while (occ) {
        Square sq = pop_lsb(&occ);
        Piece pc = (Piece)pos->mailbox[sq];
        int p = polyglot_piece_index(pc);
        key ^= POLYGLOT_RANDOM[64 * p + (int)sq];
    }

    uint8_t cr = pos->st->castling_rights;
    if (cr & CASTLE_WK) key ^= POLYGLOT_RANDOM[768];
    if (cr & CASTLE_WQ) key ^= POLYGLOT_RANDOM[769];
    if (cr & CASTLE_BK) key ^= POLYGLOT_RANDOM[770];
    if (cr & CASTLE_BQ) key ^= POLYGLOT_RANDOM[771];

    if (pos->st->ep_square != SQ_NONE) {
        Square ep = (Square)pos->st->ep_square;
        int ep_file = sq_file(ep);
        Color us = pos->side_to_move;
        int pawn_rank = (us == WHITE) ? 4 : 3;
        uint64_t our_pawns = pos->by_type[PAWN] & pos->by_color[us];
        bool has_adj = false;
        if (ep_file > 0 && (our_pawns & sq_bb(make_sq(ep_file - 1, pawn_rank)))) has_adj = true;
        if (ep_file < 7 && (our_pawns & sq_bb(make_sq(ep_file + 1, pawn_rank)))) has_adj = true;
        if (has_adj) key ^= POLYGLOT_RANDOM[772 + ep_file];
    }

    if (pos->side_to_move == WHITE)
        key ^= POLYGLOT_RANDOM[780];

    return key;
}

static Move decode_polyglot_move(const Position *pos, uint16_t raw) {
    int to_file   = (raw >> 0) & 7;
    int to_rank   = (raw >> 3) & 7;
    int from_file = (raw >> 6) & 7;
    int from_rank = (raw >> 9) & 7;
    int promo     = (raw >> 12) & 7;

    Square from = make_sq(from_file, from_rank);
    Square to   = make_sq(to_file, to_rank);

    MoveList list;
    movegen_legal(pos, &list);

    for (int i = 0; i < list.count; i++) {
        Move m = list.moves[i];
        if (move_from(m) != from) continue;
        if (move_type(m) == MOVE_CASTLE) {
            /* Polyglot encodes standard castling as king->rook (e1h1, e1a1, e8h8, e8a8) */
            if (move_to(m) == to) return m;
            continue;
        }
        if (move_to(m) != to) continue;
        if (move_type(m) == MOVE_PROMO) {
            PieceType want = (promo == 1) ? KNIGHT : (promo == 2) ? BISHOP :
                             (promo == 3) ? ROOK   : (promo == 4) ? QUEEN : NO_PIECE_TYPE;
            if (move_promo_type(m) == want) return m;
        } else if (promo == 0) {
            return m;
        }
    }
    return MOVE_NONE;
}

void book_free(void) {
    if (g_book_data) {
#ifdef _WIN32
        free((void *)g_book_data);
#else
        munmap((void *)g_book_data, g_book_size);
#endif
        g_book_data = NULL;
        g_book_size = 0;
        g_book_entries = 0;
    }
}

bool book_load(const char *path) {
    book_free();
    if (!path || !*path || strcmp(path, "<empty>") == 0) return false;

#ifdef _WIN32
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    if (sz < 16 || (sz % 16) != 0) { fclose(f); return false; }
    rewind(f);
    uint8_t *buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return false; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return false; }
    fclose(f);
    g_book_data = buf;
    g_book_size = (size_t)sz;
    g_book_entries = g_book_size / 16;
    return true;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16 || (st.st_size % 16) != 0) {
        close(fd);
        return false;
    }

    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return false;

    g_book_data = (const uint8_t *)mapped;
    g_book_size = (size_t)st.st_size;
    g_book_entries = g_book_size / 16;
    return true;
#endif
}

void book_set_enabled(bool enabled) {
    g_book_enabled = enabled;
}

bool book_is_enabled(void) {
    return g_book_enabled && g_book_data != NULL && g_book_entries > 0;
}

Move book_probe(const Position *pos) {
    if (!book_is_enabled()) return MOVE_NONE;

    uint64_t key = polyglot_key(pos);

    /* Binary search for the first entry with entry.key >= key */
    size_t lo = 0, hi = g_book_entries;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        uint64_t k = read_be64(g_book_data + mid * 16);
        if (k < key) lo = mid + 1;
        else hi = mid;
    }

    if (lo >= g_book_entries || read_be64(g_book_data + lo * 16) != key)
        return MOVE_NONE;

    Move moves[64];
    uint32_t weights[64];
    int count = 0;
    uint32_t total_weight = 0;

    for (size_t idx = lo; idx < g_book_entries && count < 64; idx++) {
        const uint8_t *e = g_book_data + idx * 16;
        if (read_be64(e) != key) break;
        uint16_t raw_move = read_be16(e + 8);
        uint16_t weight   = read_be16(e + 10);
        if (weight == 0) continue;
        Move m = decode_polyglot_move(pos, raw_move);
        if (m != MOVE_NONE) {
            moves[count] = m;
            weights[count] = weight;
            total_weight += weight;
            count++;
        }
    }

    if (count == 0 || total_weight == 0) return MOVE_NONE;

    uint32_t pick = (uint32_t)(book_rand() % total_weight);
    uint32_t acc = 0;
    for (int i = 0; i < count; i++) {
        acc += weights[i];
        if (pick < acc) return moves[i];
    }
    return moves[0];
}
