#ifndef NNUE_H
#define NNUE_H

#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include "position.h"

#define NNUE_KING_BUCKETS       32
#define NNUE_PIECE_FEATURES     768
#define NNUE_THREAT_FEATURES    59808
#define NNUE_PAWN_PAIR_FEATURES 4560

#define NNUE_L1_SIZE            768
#define NNUE_PAIRWISE_SIZE      384
#define NNUE_COMBINED_L1        768
#define NNUE_L2_SIZE            16
#define NNUE_L3_SIZE            32
#define NNUE_OUTPUT_BUCKETS     16

typedef struct NNUEAccumulator {
    alignas(64) int16_t piece_acc[COLOR_NB][NNUE_L1_SIZE];
    alignas(64) int16_t threat_acc[COLOR_NB][NNUE_L1_SIZE];
    bool computed[COLOR_NB];
} NNUEAccumulator;

typedef struct ThreatState {
    uint64_t piece_occ;
    uint8_t  king_sq[COLOR_NB];
    bool     dirty;
} ThreatState;

typedef struct AccumulatorCacheEntry {
    alignas(64) int16_t acc[NNUE_L1_SIZE];
    uint64_t by_type[PIECE_TYPE_NB];
    uint64_t by_color[COLOR_NB];
    bool     valid;
} AccumulatorCacheEntry;

/* Refresh cache slot = king bucket * 2 + mirror flag. Buckets fold files e-h
 * onto d-a, but piece features are file-mirrored when the king is on e-h, so
 * a bucket alone does not identify the feature orientation. */
#define NNUE_CACHE_SLOTS (NNUE_KING_BUCKETS * 2)

typedef struct AccumulatorCache {
    AccumulatorCacheEntry entries[COLOR_NB][NNUE_CACHE_SLOTS];
} AccumulatorCache;

typedef struct NNUEHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t padding[14];
} NNUEHeader;

typedef struct NNUEOutputNet {
    alignas(64) int8_t  l2_weights[NNUE_COMBINED_L1 * NNUE_L2_SIZE];
    alignas(64) int32_t l2_biases[NNUE_L2_SIZE];

    alignas(64) int8_t  l3_weights[NNUE_L2_SIZE * NNUE_L3_SIZE];
    alignas(64) int32_t l3_biases[NNUE_L3_SIZE];

    alignas(64) int16_t out_weights[NNUE_L3_SIZE];
    int32_t out_bias;
    int32_t padding[15];
} NNUEOutputNet;

typedef struct NNUEWeights {
    NNUEHeader header;
    alignas(64) int16_t ft_piece_weights[NNUE_KING_BUCKETS * NNUE_PIECE_FEATURES * NNUE_L1_SIZE];
    alignas(64) int16_t ft_biases[NNUE_L1_SIZE];
    alignas(64) int8_t  ft_threat_weights[(NNUE_THREAT_FEATURES + NNUE_PAWN_PAIR_FEATURES) * NNUE_L1_SIZE];

    NNUEOutputNet nets[NNUE_OUTPUT_BUCKETS];
} NNUEWeights;

bool nnue_load(const char *path);
void nnue_free(void);

void nnue_cache_init(AccumulatorCache *cache);
/* Full refresh of one perspective (piece part via the refresh cache). */
void nnue_refresh_accumulator(const Position *pos, NNUEAccumulator *acc,
                              AccumulatorCache *cache, Color perspective);

/* Evaluate with full refreshes of any perspective not yet computed. */
int32_t nnue_evaluate(const Position *pos, NNUEAccumulator *acc,
                      AccumulatorCache *cache);

/* Evaluate acc_stack[ply], updating it incrementally from the nearest computed
 * ancestor accumulator using the StateInfo dirty-piece records. acc_stack[i]
 * must correspond to pos->st - (ply - i), and a ply's computed[] flags must be
 * cleared whenever a new move/null move enters that ply. */
int32_t nnue_evaluate_incremental(const Position *pos, NNUEAccumulator *acc_stack,
                                  int ply, AccumulatorCache *cache);

/* True if acc matches a from-scratch refresh bit-for-bit (both perspectives). */
bool nnue_check_accumulator(const Position *pos, const NNUEAccumulator *acc);

/* Random move/unmove walk comparing incremental vs full refresh. Returns the
 * number of mismatches. */
int nnue_incremental_selftest(int steps_per_fen);

#endif /* NNUE_H */
