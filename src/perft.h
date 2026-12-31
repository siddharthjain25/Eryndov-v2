#ifndef PERFT_H
#define PERFT_H

#include <stdint.h>
#include "position.h"

uint64_t perft(Position *pos, int depth);
void perft_divide(Position *pos, int depth);
void perft_run_suite(void);

#endif /* PERFT_H */
