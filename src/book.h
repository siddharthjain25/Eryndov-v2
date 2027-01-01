#ifndef BOOK_H
#define BOOK_H

#include "position.h"
#include <stdbool.h>

bool book_load(const char *path);
void book_free(void);
void book_set_enabled(bool enabled);
bool book_is_enabled(void);

/* Probe loaded Polyglot .bin book. Returns MOVE_NONE if not found or disabled. */
Move book_probe(const Position *pos);

#endif /* BOOK_H */
