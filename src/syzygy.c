#include "syzygy.h"
#include <stddef.h>

static int g_tb_max_pieces = 0;

void syzygy_init(const char *path) {
    (void)path;
    /* Placeholder for Fathom / Syzygy tablebase integration */
    g_tb_max_pieces = 0;
}

void syzygy_free(void) {
    g_tb_max_pieces = 0;
}

int syzygy_max_pieces(void) {
    return g_tb_max_pieces;
}

bool syzygy_probe_wdl(const Position *pos, int *wdl) {
    (void)pos;
    (void)wdl;
    return false;
}

bool syzygy_probe_dtz(const Position *pos, Move *best_move, int *wdl) {
    (void)pos;
    (void)best_move;
    (void)wdl;
    return false;
}
