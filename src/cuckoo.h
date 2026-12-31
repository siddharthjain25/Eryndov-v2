#ifndef CUCKOO_H
#define CUCKOO_H

#include <stdbool.h>
#include <stdint.h>
#include "position.h"

void cuckoo_init(void);
bool cuckoo_has_upcoming_repetition(const Position *pos, int ply);

#endif /* CUCKOO_H */
