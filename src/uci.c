#include "uci.h"
#include "book.h"
#include "position.h"
#include "movegen.h"
#include "nnue.h"
#include "tt.h"
#include "thread.h"
#include "search.h"
#include "syzygy.h"
#include "perft.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_t    g_search_thread;
static bool         g_search_active = false;
static Position     g_search_pos;
static SearchLimits g_search_limits;

static void wait_search_thread(void) {
    if (g_search_active) {
        pthread_join(g_search_thread, NULL);
        g_search_active = false;
    }
}

static void *search_thread_entry(void *arg) {
    (void)arg;
    threads_start_search(&g_search_pos, &g_search_limits);
    threads_wait_all();

    char best_buf[8];
    move_to_uci(&g_search_pos, threads_get(0)->best_move, best_buf);
    printf("bestmove %s\n", best_buf);
    fflush(stdout);
    return NULL;
}

static Move parse_uci_move(const Position *pos, const char *str) {
    MoveList list;
    movegen_legal(pos, &list);
    char buf[8];
    for (int i = 0; i < list.count; i++) {
        Move m = list.moves[i];
        move_to_uci(pos, m, buf);
        if (strncmp(buf, str, strlen(buf)) == 0) {
            return m;
        }
        /* In Chess960, also accept standard e1g1/e1c1/e8g8/e8c8 castling notation */
        if (pos->is_chess960 && move_type(m) == MOVE_CASTLE) {
            Square from = move_from(m);
            Square to = move_to(m);
            bool kingside = (sq_file(to) > sq_file(from));
            Square std_to = make_sq(kingside ? 6 : 2, sq_rank(from));
            buf[0] = (char)('a' + sq_file(from));
            buf[1] = (char)('1' + sq_rank(from));
            buf[2] = (char)('a' + sq_file(std_to));
            buf[3] = (char)('1' + sq_rank(std_to));
            buf[4] = '\0';
            if (strncmp(buf, str, 4) == 0) {
                return m;
            }
        }
    }
    return MOVE_NONE;
}

static void handle_position(Position *pos, char *line, bool chess960) {
    char *p = line + 8;
    while (*p == ' ') p++;

    if (strncmp(p, "startpos", 8) == 0) {
        pos_set_fen(pos, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", chess960);
        p += 8;
    } else if (strncmp(p, "fen", 3) == 0) {
        p += 3;
        while (*p == ' ') p++;
        pos_set_fen(pos, p, chess960);
    }

    char *moves = strstr(p, "moves");
    if (moves) {
        moves += 5;
        char *tok = strtok(moves, " \t\r\n");
        while (tok) {
            Move m = parse_uci_move(pos, tok);
            if (m != MOVE_NONE) pos_do_move(pos, m);
            tok = strtok(NULL, " \t\r\n");
        }
    }
}

static void handle_go(const Position *pos, char *line) {
    SearchLimits limits = {0};
    limits.multipv = 1;

    char *tok = strtok(line + 2, " \t\r\n");
    while (tok) {
        if (strcmp(tok, "wtime") == 0) {
            tok = strtok(NULL, " \t\r\n");
            if (tok) limits.time[WHITE] = atoll(tok);
        } else if (strcmp(tok, "btime") == 0) {
            tok = strtok(NULL, " \t\r\n");
            if (tok) limits.time[BLACK] = atoll(tok);
        } else if (strcmp(tok, "winc") == 0) {
            tok = strtok(NULL, " \t\r\n");
            if (tok) limits.inc[WHITE] = atoll(tok);
        } else if (strcmp(tok, "binc") == 0) {
            tok = strtok(NULL, " \t\r\n");
            if (tok) limits.inc[BLACK] = atoll(tok);
        } else if (strcmp(tok, "movestogo") == 0) {
            tok = strtok(NULL, " \t\r\n");
            if (tok) limits.movestogo = atoi(tok);
        } else if (strcmp(tok, "movetime") == 0) {
            tok = strtok(NULL, " \t\r\n");
            if (tok) limits.movetime = atoll(tok);
        } else if (strcmp(tok, "depth") == 0) {
            tok = strtok(NULL, " \t\r\n");
            if (tok) limits.depth = atoi(tok);
        } else if (strcmp(tok, "nodes") == 0) {
            tok = strtok(NULL, " \t\r\n");
            if (tok) limits.nodes = strtoull(tok, NULL, 10);
        } else if (strcmp(tok, "infinite") == 0) {
            limits.infinite = true;
        } else if (strcmp(tok, "perft") == 0) {
            tok = strtok(NULL, " \t\r\n");
            int d = tok ? atoi(tok) : 1;
            Position copy = *pos;
            copy.st = &copy.state_stack[pos->st - pos->state_stack];
            perft_divide(&copy, d);
            return;
        }
        tok = strtok(NULL, " \t\r\n");
    }

    wait_search_thread();
    search_reset_stop();
    g_search_pos = *pos;
    g_search_pos.st = &g_search_pos.state_stack[pos->st - pos->state_stack];
    if (!limits.infinite && !limits.depth && !limits.nodes && !limits.movetime && book_is_enabled()) {
        Move bm = book_probe(pos);
        if (bm != MOVE_NONE) {
            char buf[8];
            move_to_uci(pos, bm, buf);
            printf("info string book move %s\n", buf);
            printf("bestmove %s\n", buf);
            fflush(stdout);
            return;
        }
    }

    g_search_limits = limits;
    g_search_active = true;
    pthread_create(&g_search_thread, NULL, search_thread_entry, NULL);
}

void uci_loop(void) {
    char line[8192];
    Position pos;
    bool chess960 = false;
    pos_set_fen(&pos, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", false);

    while (fgets(line, sizeof(line), stdin)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (strcmp(line, "uci") == 0) {
            printf("id name Eryndov-v2\n");
            printf("id author Eryndov\n");
            printf("option name Hash type spin default 64 min 1 max 65536\n");
            printf("option name Threads type spin default 1 min 1 max 256\n");
            printf("option name MultiPV type spin default 1 min 1 max 64\n");
            printf("option name SyzygyPath type string default <empty>\n");
            printf("option name OwnBook type check default false\n");
            printf("option name BookFile type string default <empty>\n");
            printf("option name UCI_Chess960 type check default false\n");
            printf("option name Move Overhead type spin default 100 min 0 max 5000\n");
            printf("option name EvalFile type string default <empty>\n");
            printf("uciok\n");
            fflush(stdout);
        } else if (strcmp(line, "isready") == 0) {
            printf("readyok\n");
            fflush(stdout);
        } else if (strcmp(line, "ucinewgame") == 0) {
            search_stop();
            wait_search_thread();
            tt_clear();
            threads_clear_history();
        } else if (strncmp(line, "setoption ", 10) == 0) {
            wait_search_thread();
            char *name = strstr(line, "name ");
            char *val = strstr(line, "value ");
            if (name && val) {
                name += 5;
                val += 6;
                if (strncmp(name, "Hash", 4) == 0) {
                    tt_resize((size_t)atoll(val));
                } else if (strncmp(name, "Threads", 7) == 0) {
                    threads_init(atoi(val));
                } else if (strncmp(name, "UCI_Chess960", 12) == 0) {
                    chess960 = (strcmp(val, "true") == 0);
                } else if (strncmp(name, "SyzygyPath", 10) == 0) {
                    syzygy_init(val);
                } else if (strncmp(name, "OwnBook", 7) == 0) {
                    book_set_enabled(strcmp(val, "true") == 0);
                } else if (strncmp(name, "BookFile", 8) == 0) {
                    book_load(val);
                } else if (strncmp(name, "Move Overhead", 13) == 0) {
                    search_set_move_overhead(atoi(val));
                } else if (strncmp(name, "EvalFile", 8) == 0) {
                    nnue_load(val);
                }
            }
        } else if (strncmp(line, "position", 8) == 0) {
            wait_search_thread();
            handle_position(&pos, line, chess960);
        } else if (strncmp(line, "go", 2) == 0) {
            handle_go(&pos, line);
        } else if (strcmp(line, "stop") == 0) {
            search_stop();
            wait_search_thread();
        } else if (strcmp(line, "bench") == 0) {
            wait_search_thread();
            search_bench(8);
        } else if (strcmp(line, "quit") == 0) {
            search_stop();
            wait_search_thread();
            break;
        }
    }
}

void eval_test_file(const char *fen_file) {
    FILE *f = fopen(fen_file, "r");
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", fen_file);
        return;
    }
    char line[512];
    Position pos;
    NNUEAccumulator acc;
    AccumulatorCache cache;
    nnue_cache_init(&cache);

    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '\0' || line[0] == '#') continue;
        pos_set_fen(&pos, line, false);
        acc.computed[WHITE] = false;
        acc.computed[BLACK] = false;
        int32_t score = nnue_evaluate(&pos, &acc, &cache);
        printf("%d | %s\n", score, line);
    }
    fclose(f);
}
