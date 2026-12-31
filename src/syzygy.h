#ifndef SYZYGY_H
#define SYZYGY_H

#include <stdbool.h>
#include "position.h"

void syzygy_init(const char *path);
void syzygy_free(void);
int  syzygy_max_pieces(void);
bool syzygy_probe_wdl(const Position *pos, int *wdl);
bool syzygy_probe_dtz(const Position *pos, Move *best_move, int *wdl);

#endif /* SYZYGY_H */
