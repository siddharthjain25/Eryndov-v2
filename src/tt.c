#define _GNU_SOURCE
#include "tt.h"
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/mman.h>
#else
#include <malloc.h>
#endif

static TTCluster *g_tt = NULL;
static size_t     g_tt_clusters = 0;
static uint8_t    g_tt_gen = 0;

void tt_resize(size_t mb) {
    tt_free();
    if (mb < 1) mb = 1;
    size_t bytes = mb * 1024ULL * 1024ULL;
    size_t clusters = bytes / sizeof(TTCluster);

    /* Round down to power of 2 for fast masking */
    size_t p2 = 1;
    while (p2 * 2 <= clusters) p2 *= 2;
    g_tt_clusters = p2;
    size_t alloc_bytes = g_tt_clusters * sizeof(TTCluster);

#ifdef _WIN32
    g_tt = _aligned_malloc(alloc_bytes, 64);
#else
    g_tt = aligned_alloc(2 * 1024 * 1024, alloc_bytes);
    if (!g_tt) {
        g_tt = aligned_alloc(64, alloc_bytes);
    }
#endif
    if (g_tt) {
#if !defined(_WIN32) && defined(MADV_HUGEPAGE)
        madvise(g_tt, alloc_bytes, MADV_HUGEPAGE);
#endif
        memset(g_tt, 0, alloc_bytes);
    }
}

void tt_clear(void) {
    if (g_tt) {
        memset(g_tt, 0, g_tt_clusters * sizeof(TTCluster));
    }
    g_tt_gen = 0;
}

void tt_free(void) {
#ifdef _WIN32
    _aligned_free(g_tt);
#else
    free(g_tt);
#endif
    g_tt = NULL;
    g_tt_clusters = 0;
}

void tt_new_search(void) {
    g_tt_gen = (uint8_t)((g_tt_gen + 8) & 0xF8);
}

void tt_prefetch(uint64_t key) {
    if (g_tt) {
        __builtin_prefetch(&g_tt[(size_t)(key & (g_tt_clusters - 1))], 0, 1);
    }
}

bool tt_probe(uint64_t key, TTEntry *out_entry) {
    if (!g_tt) return false;
    size_t idx = (size_t)(key & (g_tt_clusters - 1));
    uint16_t k16 = (uint16_t)(key >> 48);
    TTCluster *cl = &g_tt[idx];

    for (int i = 0; i < 3; i++) {
        if (cl->entries[i].key16 == k16 && (cl->entries[i].gen_bound & 3) != BOUND_NONE) {
            *out_entry = cl->entries[i];
            return true;
        }
    }
    return false;
}

void tt_store(uint64_t key, Move move, int16_t score, int16_t eval,
              int depth, Bound bound, bool pv) {
    if (!g_tt) return;
    size_t idx = (size_t)(key & (g_tt_clusters - 1));
    uint16_t k16 = (uint16_t)(key >> 48);
    TTCluster *cl = &g_tt[idx];

    TTEntry *replace = &cl->entries[0];
    int worst_score = 1000000;

    for (int i = 0; i < 3; i++) {
        TTEntry *e = &cl->entries[i];
        if (e->key16 == k16 || (e->gen_bound & 3) == BOUND_NONE) {
            replace = e;
            break;
        }
        int age = (int)((g_tt_gen - (e->gen_bound & 0xF8)) & 0xF8);
        int s = (int)e->depth - age;
        if (s < worst_score) {
            worst_score = s;
            replace = e;
        }
    }

    if (replace->key16 != k16 || move != MOVE_NONE) {
        replace->move = move;
    }
    if (replace->key16 != k16 || bound == BOUND_EXACT || depth + 4 > replace->depth || pv) {
        replace->key16 = k16;
        replace->score = score;
        replace->eval  = eval;
        replace->depth = (uint8_t)depth;
        replace->gen_bound = (uint8_t)(g_tt_gen | (pv ? 4 : 0) | (bound & 3));
    }
}

int tt_hashfull(void) {
    if (!g_tt || g_tt_clusters < 1000) return 0;
    int cnt = 0;
    for (int i = 0; i < 1000; i++) {
        for (int j = 0; j < 3; j++) {
            if ((g_tt[i].entries[j].gen_bound & 3) != BOUND_NONE &&
                (g_tt[i].entries[j].gen_bound & 0xF8) == g_tt_gen) {
                cnt++;
            }
        }
    }
    return cnt / 3;
}
