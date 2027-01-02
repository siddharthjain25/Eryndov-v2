#include "thread.h"
#include "numa.h"
#include "search.h"
#include <stdlib.h>
#include <string.h>

static ThreadData **g_threads = NULL;
static int          g_thread_count = 0;
static SearchLimits g_limits;

void threads_init(int count) {
    threads_free();
    if (count < 1) count = 1;
    g_thread_count = count;
    g_threads = calloc((size_t)count, sizeof(ThreadData *));
    for (int i = 0; i < count; i++) {
        g_threads[i] = numa_alloc_on_node(sizeof(ThreadData), i);
        memset(g_threads[i], 0, sizeof(ThreadData));
        g_threads[i]->thread_id = i;
        nnue_cache_init(&g_threads[i]->acc_cache);
    }
}

void threads_free(void) {
    if (!g_threads) return;
    for (int i = 0; i < g_thread_count; i++) {
        numa_free_mem(g_threads[i], sizeof(ThreadData));
    }
    free(g_threads);
    g_threads = NULL;
    g_thread_count = 0;
}

void threads_clear_history(void) {
    for (int i = 0; i < g_thread_count; i++) {
        ThreadData *td = g_threads[i];
        memset(td->killers, 0, sizeof(td->killers));
        memset(td->history, 0, sizeof(td->history));
        memset(td->cont_hist, 0, sizeof(td->cont_hist));
        memset(td->cap_hist, 0, sizeof(td->cap_hist));
        memset(td->countermove, 0, sizeof(td->countermove));
        memset(td->pawn_corr, 0, sizeof(td->pawn_corr));
        memset(td->non_pawn_corr, 0, sizeof(td->non_pawn_corr));
        memset(td->mat_corr, 0, sizeof(td->mat_corr));
        memset(td->cont_corr, 0, sizeof(td->cont_corr));
        memset(td->cont_corr2, 0, sizeof(td->cont_corr2));
    }
}

int threads_count(void) {
    return g_thread_count;
}

ThreadData *threads_get(int idx) {
    return g_threads[idx];
}

static void *worker_entry(void *arg) {
    ThreadData *td = (ThreadData *)arg;
    numa_bind_thread(td->thread_id);
    search_worker(td, &g_limits);
    td->searching = false;
    return NULL;
}

void threads_start_search(const Position *root_pos, const SearchLimits *limits) {
    g_limits = *limits;
    for (int i = 0; i < g_thread_count; i++) {
        ThreadData *td = g_threads[i];
        td->pos = *root_pos;
        td->pos.st = &td->pos.state_stack[root_pos->st - root_pos->state_stack];
        td->nodes = 0;
        td->seldepth = 0;
        td->best_move = MOVE_NONE;
        td->best_score = 0;
        td->searching = true;
        pthread_create(&td->handle, NULL, worker_entry, td);
    }
}

void threads_wait_all(void) {
    for (int i = 0; i < g_thread_count; i++) {
        pthread_join(g_threads[i]->handle, NULL);
    }
}

uint64_t threads_total_nodes(void) {
    uint64_t total = 0;
    for (int i = 0; i < g_thread_count; i++) {
        total += g_threads[i]->nodes;
    }
    return total;
}
