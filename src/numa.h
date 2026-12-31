#ifndef NUMA_H
#define NUMA_H

#include <stddef.h>
#include <stdbool.h>

void numa_init(void);
void numa_bind_thread(int thread_id);
void *numa_alloc_on_node(size_t size, int thread_id);
void numa_free_mem(void *ptr, size_t size);

#endif /* NUMA_H */
