# SalmonBot — lichess gateway for salmonengine, ZeroMQ-meshed.
#
# Usage:  make            build ./salmonbot
#         make check      compile-only sanity pass
#
# Dependencies:
#   - pthread, libm (always)
#   - libzmq  (runtime libzmq.so.5 is enough; install libzmq3-dev for headers)
#   - curl CLI on PATH (used as an HTTP subprocess)
#   - The engine's own board library (../src/board.c, bitboard.c, movegen.c)
#
# ZeroMQ detection: pkg-config first, then -lzmq, then any libzmq.so.5
# found on the library path, then a path you pass via LIBZMQ=/path/to/libzmq.so.

CFLAGS  ?= -O2 -g -std=c11 -Wall -Wextra -pthread
LDFLAGS := -pthread

SRC     := src/main.c src/config.c src/yaml.c src/util.c src/json.c src/http.c \
	    src/uci.c src/chess.c src/classify.c src/books.c src/pgkey.c \
	    src/game.c src/mesh.c \
	    ../src/board.c ../src/bitboard.c ../src/movegen.c
OBJ     := $(SRC:.c=.o)
INC     := -Isrc -I../include

# ── ZeroMQ linkage detection ─────────────────────────────────────────
ZMQ_PC   := $(shell pkg-config --libs libzmq 2>/dev/null)
ZMQ_TRY  := -lzmq
ZMQ_FILE := $(shell ls /usr/lib/x86_64-linux-gnu/libzmq.so.5 /lib/x86_64-linux-gnu/libzmq.so.5 /usr/local/lib/libzmq.so.5 2>/dev/null | head -1)

ifneq ($(ZMQ_PC),)
  ZMQ_LIB := $(ZMQ_PC)
else ifneq ($(LIBZMQ),)
  ZMQ_LIB := $(LIBZMQ)
else ifneq ($(wildcard /usr/lib/*/libzmq.so /lib/*/libzmq.so),)
  ZMQ_LIB := $(ZMQ_TRY)
else ifneq ($(ZMQ_FILE),)
  ZMQ_LIB := $(ZMQ_FILE)
else
  $(warning libzmq not found — pass LIBZMQ=/path/to/libzmq.so.5 (see README))
  ZMQ_LIB := $(ZMQ_TRY)
endif

all: salmonbot

salmonbot: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDFLAGS) $(ZMQ_LIB) -lm

%.o: %.c
	$(CC) $(CFLAGS) $(INC) -c -o $@ $<

check: $(SRC)
	$(CC) $(CFLAGS) $(INC) -fsyntax-only $(SRC)

clean:
	rm -f salmonbot $(OBJ)

.PHONY: all clean check
