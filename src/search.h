#ifndef SEARCH_H
#define SEARCH_H

#include <stdbool.h>
#include <stdint.h>
#include "thread.h"

#define SCORE_MATE      30000
#define SCORE_MATE_MAX  29000
#define SCORE_INFINITE  31000
#define SCORE_NONE      32000

void search_init(void);
void search_set_move_overhead(int ms);
void search_reset_stop(void);
void search_stop(void);
bool search_is_stopped(void);
void search_worker(ThreadData *td, const SearchLimits *limits);
void search_bench(int depth);

#endif /* SEARCH_H */
