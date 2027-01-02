#ifndef THREAD_H
#define THREAD_H

#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <pthread.h>
#include "position.h"
#include "nnue.h"

#define CORR_HIST_SIZE 16384

typedef struct SearchLimits {
    int64_t time[COLOR_NB];
    int64_t inc[COLOR_NB];
    int64_t movetime;
    int     movestogo;
    int     depth;
    uint64_t nodes;
    int     multipv;
    bool    infinite;
} SearchLimits;

typedef struct SearchStack {
    int32_t static_eval;
    Move    excluded_move;
    uint8_t moved_piece;
    uint8_t moved_to;
} SearchStack;

typedef struct ThreadData {
    alignas(64) Position pos;
    NNUEAccumulator  acc_stack[MAX_PLY + 8];
    AccumulatorCache acc_cache;
    SearchStack      ss[MAX_PLY + 8];

    /* Move ordering & pruning tables */
    Move     killers[MAX_PLY][2];
    int16_t  history[COLOR_NB][64][64];
    int16_t  cont_hist[12][64][12][64];
    int16_t  cap_hist[12][64][6];
    Move     countermove[12][64];
    int16_t  pawn_corr[COLOR_NB][CORR_HIST_SIZE];
    int16_t  non_pawn_corr[COLOR_NB][COLOR_NB][CORR_HIST_SIZE];
    int16_t  mat_corr[COLOR_NB][CORR_HIST_SIZE];
    int16_t  cont_corr[COLOR_NB][12][64];
    int16_t  cont_corr2[COLOR_NB][12][64];

    uint64_t nodes;
    uint64_t root_nodes[64][64];
    int      seldepth;
    int      thread_id;
    Move     best_move;
    int32_t  best_score;

    pthread_t handle;
    bool      searching;
} ThreadData;

void threads_init(int count);
void threads_free(void);
void threads_clear_history(void);
int  threads_count(void);
ThreadData *threads_get(int idx);
void threads_start_search(const Position *root_pos, const SearchLimits *limits);
void threads_wait_all(void);
uint64_t threads_total_nodes(void);

#endif /* THREAD_H */
