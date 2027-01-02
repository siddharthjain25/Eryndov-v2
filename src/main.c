#include "bitboard.h"
#include "position.h"
#include "cuckoo.h"
#include "perft.h"
#include "nnue.h"
#include "tt.h"
#include "numa.h"
#include "thread.h"
#include "search.h"
#include "uci.h"
#include "datagen.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    pos_init_zobrist();
    bitboard_init();
    cuckoo_init();
    numa_init();
    search_init();
    tt_resize(32);
    threads_init(1);

    bool eval_loaded = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--eval-file") == 0 && i + 1 < argc) {
            if (!nnue_load(argv[++i])) {
                fprintf(stderr, "Failed to load NNUE file: %s\n", argv[i]);
                goto cleanup;
            }
            eval_loaded = true;
        } else if (strcmp(argv[i], "--perft") == 0) {
            perft_run_suite();
            goto cleanup;
        } else if (strcmp(argv[i], "--bench") == 0) {
            int depth = (i + 1 < argc) ? atoi(argv[++i]) : 8;
            search_bench(depth);
            goto cleanup;
        } else if (strcmp(argv[i], "--eval-test") == 0 && i + 1 < argc) {
            eval_test_file(argv[++i]);
            goto cleanup;
        } else if (strcmp(argv[i], "--datagen") == 0 && i + 3 < argc) {
            const char *out = argv[++i];
            int games = atoi(argv[++i]);
            int depth = atoi(argv[++i]);
            int nth = (i + 1 < argc && argv[i + 1][0] != '-') ? atoi(argv[++i]) : 1;
            datagen_run(out, games, depth, nth);
            goto cleanup;
        } else if (strcmp(argv[i], "--nnue-selftest") == 0) {
            int steps = (i + 1 < argc) ? atoi(argv[++i]) : 20000;
            int bad = nnue_incremental_selftest(steps > 0 ? steps : 20000);
            threads_free();
            tt_free();
            nnue_free();
            return bad ? 1 : 0;
        }
    }

    if (!eval_loaded) {
        nnue_load("eryndov.nnue");
    }

    uci_loop();

cleanup:
    threads_free();
    tt_free();
    nnue_free();
    return 0;
}
