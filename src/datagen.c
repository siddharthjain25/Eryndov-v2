#include "datagen.h"
#include "bitboard.h"
#include "position.h"
#include "movegen.h"
#include "search.h"
#include "thread.h"
#include "tt.h"
#include "nnue.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <malloc.h>
#endif

typedef struct {
    char    fen[128];
    int32_t score;
    Color   stm;
} GameSample;

typedef struct {
    int         worker_id;
    int         depth;
    int         total_games;
    double      start_time;
    FILE       *out_fp;
    pthread_mutex_t *io_mutex;
    atomic_int *games_done;
    atomic_int *games_finished;
    atomic_ullong *samples_written;
} DatagenWorker;

static void pos_to_fen(const Position *pos, char *buf) {
    static const char pc_char[] = "PNBRQKpnbrqk";
    char *p = buf;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            Piece pc = (Piece)pos->mailbox[make_sq(f, r)];
            if (pc == NO_PIECE) {
                empty++;
            } else {
                if (empty) { *p++ = (char)('0' + empty); empty = 0; }
                *p++ = pc_char[pc];
            }
        }
        if (empty) *p++ = (char)('0' + empty);
        if (r > 0) *p++ = '/';
    }
    *p++ = ' ';
    *p++ = (pos->side_to_move == WHITE) ? 'w' : 'b';
    *p++ = ' ';
    *p++ = '-';
    *p++ = ' ';
    *p++ = '-';
    *p++ = ' ';
    *p++ = '0';
    *p++ = ' ';
    *p++ = '1';
    *p = '\0';
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static bool generate_pawn_endgame_fen(uint64_t *rng, char *buf) {
    int board[64];
    for (int i = 0; i < 64; i++) board[i] = -1;

    /* Place kings not adjacent to each other */
    int wk = (int)(xorshift64(rng) % 64);
    int bk;
    do {
        bk = (int)(xorshift64(rng) % 64);
    } while (bk == wk || (abs((wk & 7) - (bk & 7)) <= 1 && abs((wk >> 3) - (bk >> 3)) <= 1));
    board[wk] = 5;  /* WHITE KING */
    board[bk] = 11; /* BLACK KING */

    /* Place 3 to 6 pawns per side on ranks 2..7 (indices 8..55) */
    int wp = 3 + (int)(xorshift64(rng) % 4);
    int bp = wp + (int)(xorshift64(rng) % 3) - 1;
    if (bp < 2) bp = 2;
    if (bp > 6) bp = 6;

    for (int i = 0; i < wp; i++) {
        int sq;
        int tries = 0;
        do {
            sq = 8 + (int)(xorshift64(rng) % 48);
            tries++;
        } while (board[sq] != -1 && tries < 64);
        if (board[sq] != -1) return false;
        board[sq] = 0; /* WHITE PAWN */
    }
    for (int i = 0; i < bp; i++) {
        int sq;
        int tries = 0;
        do {
            sq = 8 + (int)(xorshift64(rng) % 48);
            tries++;
        } while (board[sq] != -1 && tries < 64);
        if (board[sq] != -1) return false;
        board[sq] = 6; /* BLACK PAWN */
    }

    static const char pc_char[] = "PNBRQKpnbrqk";
    char *p = buf;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            int pc = board[r * 8 + f];
            if (pc == -1) {
                empty++;
            } else {
                if (empty) { *p++ = (char)('0' + empty); empty = 0; }
                *p++ = pc_char[pc];
            }
        }
        if (empty) *p++ = (char)('0' + empty);
        if (r > 0) *p++ = '/';
    }
    bool wtm = (xorshift64(rng) & 1) == 0;
    sprintf(p, " %c - - 0 1", wtm ? 'w' : 'b');
    return true;
}

static void generate_chess960_fen(uint64_t *rng, char *buf) {
    /* Scharnagl 960 back-rank generator (0..959) */
    int n = (int)(xorshift64(rng) % 960);
    char rank[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    /* 1. Light-square bishop (files 1, 3, 5, 7) */
    int b1 = n % 4;
    n /= 4;
    rank[b1 * 2 + 1] = 'B';

    /* 2. Dark-square bishop (files 0, 2, 4, 6) */
    int b2 = n % 4;
    n /= 4;
    rank[b2 * 2] = 'B';

    /* 3. Queen on one of the 6 remaining squares */
    int q = n % 6;
    n /= 6;
    for (int i = 0, c = 0; i < 8; i++) {
        if (!rank[i]) {
            if (c == q) { rank[i] = 'Q'; break; }
            c++;
        }
    }

    /* 4. Two knights on the 5 remaining squares (10 combinations) */
    static const int kn_table[10][2] = {
        {0,1}, {0,2}, {0,3}, {0,4}, {1,2},
        {1,3}, {1,4}, {2,3}, {2,4}, {3,4}
    };
    int k1 = kn_table[n][0], k2 = kn_table[n][1];
    for (int i = 0, c = 0; i < 8; i++) {
        if (!rank[i]) {
            if (c == k1 || c == k2) rank[i] = 'N';
            c++;
        }
    }

    /* 5. Remaining 3 squares: Rook, King, Rook (left to right) */
    int r_files[2] = {0, 7};
    int r_idx = 0;
    for (int i = 0, c = 0; i < 8; i++) {
        if (!rank[i]) {
            if (c == 0 || c == 2) {
                rank[i] = 'R';
                r_files[r_idx++] = i;
            } else {
                rank[i] = 'K';
            }
            c++;
        }
    }

    char black_rank[9], white_rank[9];
    for (int i = 0; i < 8; i++) {
        white_rank[i] = rank[i];
        black_rank[i] = (char)(rank[i] + ('a' - 'A'));
    }
    white_rank[8] = '\0';
    black_rank[8] = '\0';

    /* Shredder-FEN castling rights: kingside rook file, queenside rook file */
    char wk = (char)('A' + r_files[1]);
    char wq = (char)('A' + r_files[0]);
    char bk = (char)('a' + r_files[1]);
    char bq = (char)('a' + r_files[0]);
    sprintf(buf, "%s/pppppppp/8/8/8/8/PPPPPPPP/%s w %c%c%c%c - 0 1",
            black_rank, white_rank, wk, wq, bk, bq);
}

static void *datagen_worker_fn(void *arg) {
    DatagenWorker *w = (DatagenWorker *)arg;
    size_t td_sz = (sizeof(ThreadData) + 63) & ~(size_t)63;
#ifdef _WIN32
    ThreadData *td = _aligned_malloc(td_sz, 64);
#else
    ThreadData *td = aligned_alloc(64, td_sz);
#endif
    if (!td) return NULL;
    memset(td, 0, sizeof(ThreadData));
    td->thread_id = w->worker_id + 1; /* non-zero: silent (no UCI info spam) */
    nnue_cache_init(&td->acc_cache);

    GameSample *samples = calloc(400, sizeof(GameSample));
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(w->worker_id + 1) * 0xBF58476D1CE4E5B9ULL ^ (uint64_t)time(NULL);

    SearchLimits limits = {0};
    limits.depth = w->depth;

    for (;;) {
        int g = atomic_fetch_add(w->games_done, 1);
        if (g >= w->total_games) break;

        int n_samples = 0;
        bool aborted = false;

        /* 15% King+Pawn endgames, 35% Chess960 (FRC), 50% Standard Chess */
        int bucket = g % 20;
        if (bucket < 3) {
            char kp_fen[128];
            bool ok = false;
            for (int tries = 0; tries < 16; tries++) {
                if (!generate_pawn_endgame_fen(&rng, kp_fen)) continue;
                pos_set_fen(&td->pos, kp_fen, false);
                /* Ensure side not to move is not in check (illegal position) */
                Color them = (Color)(td->pos.side_to_move ^ 1);
                Square their_king = lsb(td->pos.by_type[KING] & td->pos.by_color[them]);
                if (!pos_is_square_attacked(&td->pos, their_king, td->pos.side_to_move)) {
                    ok = true;
                    break;
                }
            }
            if (!ok) continue;
        } else if (bucket < 10) {
            char frc_fen[128];
            generate_chess960_fen(&rng, frc_fen);
            pos_set_fen(&td->pos, frc_fen, true);
            /* 4 random opening plies for Chess960 diversity */
            for (int p = 0; p < 4; p++) {
                MoveList list;
                movegen_legal(&td->pos, &list);
                if (list.count == 0) { aborted = true; break; }
                Move m = list.moves[xorshift64(&rng) % (uint64_t)list.count];
                pos_do_move(&td->pos, m);
            }
            if (aborted) continue;
        } else {
            pos_set_fen(&td->pos, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", false);
            /* 6 random opening plies for position diversity */
            for (int p = 0; p < 6; p++) {
                MoveList list;
                movegen_legal(&td->pos, &list);
                if (list.count == 0) { aborted = true; break; }
                Move m = list.moves[xorshift64(&rng) % (uint64_t)list.count];
                pos_do_move(&td->pos, m);
            }
            if (aborted) continue;
        }

        double wdl = 0.5; /* White perspective: 1.0 = W win, 0.5 = draw, 0.0 = B win */
        int win_streak = 0;

        for (int ply = 0; ply < 400; ply++) {
            if (pos_is_draw(&td->pos, ply)) { wdl = 0.5; break; }
            MoveList list;
            movegen_legal(&td->pos, &list);
            if (list.count == 0) {
                if (td->pos.st->checkers) {
                    wdl = (td->pos.side_to_move == WHITE) ? 0.0 : 1.0;
                } else {
                    wdl = 0.5;
                }
                break;
            }

            td->nodes = 0;
            td->seldepth = 0;
            td->best_move = list.moves[0];
            td->best_score = 0;
            bool is_pawn_eg = (((td->pos.by_color[WHITE] | td->pos.by_color[BLACK]) &
                                ~(td->pos.by_type[PAWN] | td->pos.by_type[KING])) == 0);
            limits.depth = is_pawn_eg ? (w->depth + 2) : w->depth;
            search_reset_stop();
            search_worker(td, &limits);

            Move best = td->best_move;
            int32_t sc = td->best_score;
            bool is_cap = (td->pos.mailbox[move_to(best)] != NO_PIECE || move_type(best) == MOVE_EP);

            /* Record quiet, non-check positions for clean NNUE training */
            if (!td->pos.st->checkers && !is_cap && n_samples < 400 && sc > -SCORE_MATE_MAX && sc < SCORE_MATE_MAX) {
                pos_to_fen(&td->pos, samples[n_samples].fen);
                samples[n_samples].score = sc;
                samples[n_samples].stm = td->pos.side_to_move;
                n_samples++;
            }

            /* Adjudicate decisive games */
            int32_t white_sc = (td->pos.side_to_move == WHITE) ? sc : -sc;
            if (white_sc >= 1500) {
                win_streak = (win_streak > 0) ? win_streak + 1 : 1;
                if (win_streak >= 4) { wdl = 1.0; break; }
            } else if (white_sc <= -1500) {
                win_streak = (win_streak < 0) ? win_streak - 1 : -1;
                if (win_streak <= -4) { wdl = 0.0; break; }
            } else {
                win_streak = 0;
            }

            pos_do_move(&td->pos, best);
        }

        pthread_mutex_lock(w->io_mutex);
        for (int i = 0; i < n_samples; i++) {
            double stm_wdl = (samples[i].stm == WHITE) ? wdl : (1.0 - wdl);
            fprintf(w->out_fp, "%s | %d | %.1f\n", samples[i].fen, samples[i].score, stm_wdl);
        }
        fflush(w->out_fp);
        unsigned long long total_samp = atomic_fetch_add(w->samples_written, (unsigned long long)n_samples)
                                      + (unsigned long long)n_samples;
        int finished = atomic_fetch_add(w->games_finished, 1) + 1;
        int step = (w->total_games >= 200) ? 25 : ((w->total_games >= 40) ? 10 : 5);
        if (finished % step == 0 || finished == w->total_games) {
            struct timespec ts_now;
            clock_gettime(CLOCK_MONOTONIC, &ts_now);
            double elapsed = ((double)ts_now.tv_sec + (double)ts_now.tv_nsec * 1e-9) - w->start_time;
            if (elapsed < 0.001) elapsed = 0.001;
            printf("[datagen] %d/%d games (%.1f%%) | %llu samples | %.1f pos/s | %.1fs\n",
                   finished, w->total_games, 100.0 * finished / w->total_games,
                   total_samp, (double)total_samp / elapsed, elapsed);
            fflush(stdout);
        }
        pthread_mutex_unlock(w->io_mutex);
    }

    free(samples);
#ifdef _WIN32
    _aligned_free(td);
#else
    free(td);
#endif
    return NULL;
}

void datagen_run(const char *out_path, int total_games, int depth, int num_threads) {
    if (num_threads < 1) num_threads = 1;
    if (depth < 1) depth = 6;
    FILE *fp = fopen(out_path, "a");
    if (!fp) {
        fprintf(stderr, "datagen: failed to open %s\n", out_path);
        return;
    }

    pthread_mutex_t io_mutex = PTHREAD_MUTEX_INITIALIZER;
    atomic_int games_done = 0;
    atomic_int games_finished = 0;
    atomic_ullong samples_written = 0;

    pthread_t *tids = calloc((size_t)num_threads, sizeof(pthread_t));
    DatagenWorker *workers = calloc((size_t)num_threads, sizeof(DatagenWorker));

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double start_time = (double)t0.tv_sec + (double)t0.tv_nsec * 1e-9;

    printf("[datagen] Starting %d games at depth %d using %d threads -> %s\n",
           total_games, depth, num_threads, out_path);
    fflush(stdout);

    for (int i = 0; i < num_threads; i++) {
        workers[i].worker_id = i;
        workers[i].depth = depth;
        workers[i].total_games = total_games;
        workers[i].start_time = start_time;
        workers[i].out_fp = fp;
        workers[i].io_mutex = &io_mutex;
        workers[i].games_done = &games_done;
        workers[i].games_finished = &games_finished;
        workers[i].samples_written = &samples_written;
        pthread_create(&tids[i], NULL, datagen_worker_fn, &workers[i]);
    }
    for (int i = 0; i < num_threads; i++) {
        pthread_join(tids[i], NULL);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    unsigned long long sw = atomic_load(&samples_written);
    printf("Datagen complete: %d games, %llu samples in %.2fs (%.1f pos/s) -> %s\n",
           total_games, sw, dt, dt > 0 ? sw / dt : 0.0, out_path);

    fclose(fp);
    free(tids);
    free(workers);
}
