#ifndef TT_H
#define TT_H

#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include "position.h"

typedef enum {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = 3
} Bound;

typedef struct TTEntry {
    uint16_t key16;
    uint16_t move;
    int16_t  score;
    int16_t  eval;
    uint8_t  depth;
    uint8_t  gen_bound; /* bits 0..1: bound, bit 2: tt_pv, bits 3..7: generation */
} TTEntry;

typedef struct TTCluster {
    alignas(32) TTEntry entries[3];
    uint16_t padding;
} TTCluster;

void tt_resize(size_t mb);
void tt_clear(void);
void tt_free(void);
void tt_new_search(void);
void tt_prefetch(uint64_t key);

bool tt_probe(uint64_t key, TTEntry *out_entry);
void tt_store(uint64_t key, Move move, int16_t score, int16_t eval,
              int depth, Bound bound, bool pv);
int  tt_hashfull(void);

#endif /* TT_H */
