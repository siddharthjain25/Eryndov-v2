CC ?= gcc
CFLAGS_COMMON = -std=c11 -Wall -Wextra -Werror -MMD -MP -pthread -Isrc -Isrc/fathom
LDFLAGS = -pthread -lm

# Configurations (each has its own object dir and binary, so switching never
# links objects compiled with different flags):
#   make release            -> ./eryndov              (-O3 -march=native, NDEBUG)
#   make debug              -> ./eryndov-debug        (-O1 -g, asserts, ASan+UBSan)
#   make debug-nosan        -> ./eryndov-debug-nosan  (-O1 -g, asserts, no sanitizers)
#   make scalar             -> ./eryndov-scalar       (release, NNUE SIMD disabled)
DEBUG  ?= 0
SAN    ?= 1
SCALAR ?= 0

ifeq ($(DEBUG), 1)
    CFLAGS = $(CFLAGS_COMMON) -O1 -g -march=native -DDEBUG
    ifeq ($(SAN), 1)
        CFLAGS  += -fsanitize=address,undefined
        LDFLAGS += -fsanitize=address,undefined
        CONFIG = debug
    else
        CONFIG = debug-nosan
    endif
else
    ifeq ($(PORTABLE), 1)
        CFLAGS = $(CFLAGS_COMMON) -O3 -DNDEBUG
    else
        CFLAGS = $(CFLAGS_COMMON) -O3 -march=native -DNDEBUG
    endif
    CONFIG = release
endif

ifeq ($(SCALAR), 1)
    CFLAGS += -DNNUE_FORCE_SCALAR
    CONFIG := $(CONFIG)-scalar
endif

ifeq ($(AVX512), 1)
    CFLAGS += -mavx512f -mavx512bw -mavx512vnni -mavx512vbmi2 -DUSE_AVX512
endif
ifeq ($(AVX2), 1)
    CFLAGS += -mavx -mfma -mavx2 -DUSE_AVX2
endif
ifeq ($(SSE4), 1)
    CFLAGS += -msse4.1 -DUSE_SSE4
endif
ifeq ($(NEON), 1)
    CFLAGS += -DUSE_NEON
endif
ifeq ($(PEXT), 1)
    CFLAGS += -mbmi2 -DUSE_PEXT
endif
ifeq ($(NUMA), 1)
    CFLAGS += -DUSE_NUMA
    LDFLAGS += -lnuma
endif

SRCS = src/main.c src/bitboard.c src/position.c src/movegen.c \
       src/cuckoo.c src/perft.c src/nnue.c src/tt.c src/endgame.c \
       src/syzygy.c src/book.c src/numa.c src/thread.c src/search.c \
       src/uci.c src/datagen.c
FATHOM_OBJ = $(OBJDIR)/fathom_tbprobe.o

OBJDIR = build/$(CONFIG)
OBJS = $(patsubst src/%.c,$(OBJDIR)/%.o,$(SRCS)) $(FATHOM_OBJ)

ifeq ($(CONFIG), release)
    TARGET = eryndov
else
    TARGET = eryndov-$(subst release-,,$(CONFIG))
endif

.PHONY: all release debug debug-nosan scalar feats-lib clean

all: release

feats-lib:
	mkdir -p build
	$(CC) -std=c11 -O3 -fPIC -shared -Isrc -DNDEBUG src/bitboard.c src/position.c src/movegen.c src/cuckoo.c src/nnue.c -o build/liberyndov_feats.so -lm

release:
	$(MAKE) DEBUG=0 SCALAR=0 build-target

debug:
	$(MAKE) DEBUG=1 SAN=1 build-target

debug-nosan:
	$(MAKE) DEBUG=1 SAN=0 build-target

scalar:
	$(MAKE) DEBUG=0 SCALAR=1 build-target

.PHONY: build-target
build-target: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(OBJS) -o $@ $(LDFLAGS)

$(OBJDIR)/%.o: src/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(FATHOM_OBJ): src/fathom/tbprobe.c | $(OBJDIR)
	$(CC) $(CFLAGS) -Wno-error -Wno-unused-parameter -Wno-sign-compare -Wno-type-limits -c $< -o $@

$(OBJDIR):
	mkdir -p $@

-include $(OBJS:.o=.d)

clean:
	rm -rf build src/*.o src/*.d eryndov eryndov-debug eryndov-debug-nosan eryndov-scalar
