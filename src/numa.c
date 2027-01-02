#include "numa.h"
#include <stdlib.h>
#ifdef _WIN32
#include <malloc.h>
#endif

#ifdef USE_NUMA
#include <numa.h>
#include <sched.h>
#endif

static bool g_numa_available = false;
static int  g_numa_nodes = 1;

void numa_init(void) {
#ifdef USE_NUMA
    if (numa_available() >= 0) {
        g_numa_available = true;
        g_numa_nodes = numa_num_configured_nodes();
        if (g_numa_nodes < 1) g_numa_nodes = 1;
    }
#else
    g_numa_available = false;
    g_numa_nodes = 1;
#endif
}

void numa_bind_thread(int thread_id) {
#ifdef USE_NUMA
    if (g_numa_available) {
        int node = thread_id % g_numa_nodes;
        numa_run_on_node(node);
    }
#else
    (void)thread_id;
#endif
}

void *numa_alloc_on_node(size_t size, int thread_id) {
#ifdef USE_NUMA
    if (g_numa_available) {
        int node = thread_id % g_numa_nodes;
        return numa_alloc_onnode(size, node);
    }
#else
    (void)thread_id;
#endif
#ifdef _WIN32
    return _aligned_malloc((size + 63) & ~63ULL, 64);
#else
    return aligned_alloc(64, (size + 63) & ~63ULL);
#endif
}

void numa_free_mem(void *ptr, size_t size) {
#ifdef USE_NUMA
    if (g_numa_available) {
        numa_free(ptr, size);
        return;
    }
#else
    (void)size;
#endif
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}
