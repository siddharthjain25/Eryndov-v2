#ifndef ENDGAME_H
#define ENDGAME_H

#include <stdbool.h>
#include <stdint.h>
#include "position.h"

bool endgame_evaluate(const Position *pos, int32_t *score);
int  endgame_scale_factor(const Position *pos, int32_t score);

#endif /* ENDGAME_H */
