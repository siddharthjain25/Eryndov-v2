#ifndef MOVEGEN_H
#define MOVEGEN_H

#include "position.h"

typedef struct MoveList {
    Move moves[MAX_MOVES];
    int  count;
} MoveList;

void movegen_legal(const Position *pos, MoveList *list);
void movegen_captures(const Position *pos, MoveList *list);
void movegen_quiets(const Position *pos, MoveList *list);
void movegen_quiet_checks(const Position *pos, MoveList *list);
bool movegen_is_legal(const Position *pos, Move m);
bool pos_is_square_attacked(const Position *pos, Square s, Color attacker);

#endif /* MOVEGEN_H */
