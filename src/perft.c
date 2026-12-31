#include "perft.h"
#include "movegen.h"
#include <stdio.h>
#include <time.h>

uint64_t perft(Position *pos, int depth) {
    if (depth == 0) return 1;
    MoveList list;
    movegen_legal(pos, &list);
    if (depth == 1) return (uint64_t)list.count;

    uint64_t nodes = 0;
    for (int i = 0; i < list.count; i++) {
        pos_do_move(pos, list.moves[i]);
        nodes += perft(pos, depth - 1);
        pos_undo_move(pos, list.moves[i]);
    }
    return nodes;
}

void perft_divide(Position *pos, int depth) {
    MoveList list;
    movegen_legal(pos, &list);
    uint64_t total = 0;
    char buf[8];
    for (int i = 0; i < list.count; i++) {
        move_to_uci(pos, list.moves[i], buf);
        pos_do_move(pos, list.moves[i]);
        uint64_t n = (depth > 1) ? perft(pos, depth - 1) : 1;
        pos_undo_move(pos, list.moves[i]);
        printf("%s: %llu\n", buf, (unsigned long long)n);
        total += n;
    }
    printf("Total: %llu\n", (unsigned long long)total);
}

typedef struct {
    const char *fen;
    bool chess960;
    int depth;
    uint64_t expected;
} PerftTest;

void perft_run_suite(void) {
    static const PerftTest tests[] = {
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", false, 5, 4865609ULL},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", false, 4, 4085603ULL},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", false, 5, 674624ULL},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", false, 4, 422333ULL},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", false, 4, 2103487ULL},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", false, 4, 3894594ULL},
        /* Chess960 */
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w AHah - 0 1", true, 4, 197281ULL},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w AHah - 0 1", true, 4, 4085603ULL},
    };

    int n = (int)(sizeof(tests) / sizeof(tests[0]));
    int passed = 0;
    Position pos;
    for (int i = 0; i < n; i++) {
        pos_set_fen(&pos, tests[i].fen, tests[i].chess960);
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        uint64_t got = perft(&pos, tests[i].depth);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        bool ok = (got == tests[i].expected);
        if (ok) passed++;
        printf("Perft %d (d=%d, 960=%d): %llu / %llu [%.2f MNPS] %s\n",
               i + 1, tests[i].depth, tests[i].chess960,
               (unsigned long long)got, (unsigned long long)tests[i].expected,
               (got / dt) / 1e6, ok ? "PASS" : "FAIL");
    }
    printf("Perft summary: %d/%d passed\n", passed, n);
}
