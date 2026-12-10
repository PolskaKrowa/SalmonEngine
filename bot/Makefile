# SalmonBot — lichess gateway for salmonengine, ZeroMQ-meshed.
#
# Usage:  make            build ./salmonbot
#         make check     compile-only sanity pass
#
# Dependencies:
#   - pthread, libm (always)
#   - libzmq  (runtime libzmq.so.5 is enough; install libzmq3-dev for headers)
#   - curl CLI on PATH (used as an HTTP subprocess)
#   - The engine's own board library (../src/board.c, bitboard.c, movegen.c)
#   - OPTIONAL: FLTK 1.3 (fltk-config) — builds the master's GUI.
#     Without FLTK the master still runs headless (console log only).
#     Override the detection with FLTK_CONFIG=/path/to/fltk-config.
#
# ZeroMQ detection: pkg-config first, then -lzmq, then any libzmq.so.5
# found on the library path, then a path you pass via LIBZMQ=/path/to/libzmq.so.

CFLAGS  ?= -O2 -g -std=c11 -Wall -Wextra -pthread
LDFLAGS := -pthread

SRC := src/main.c src/config.c src/netcfg.c src/sha256.c src/yaml.c \
        src/util.c src/json.c src/http.c src/uci.c src/chess.c src/classify.c \
        src/books.c src/pgkey.c src/game.c src/mesh.c \
        ../src/board.c ../src/bitboard.c ../src/movegen.c
OBJ := $(SRC:.c=.o)
INC := -Isrc -I../include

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

# ── FLTK (optional): the master's GUI ────────────────────────────────
# Detect via FLTK_CONFIG=<path> (make or environment), then fltk-config
# on PATH, then the usual local-prefix installs.
FLTK_CONFIG := $(if $(FLTK_CONFIG),$(FLTK_CONFIG),$(shell which fltk-config 2>/dev/null))
ifeq ($(FLTK_CONFIG),)
  FLTK_CONFIG := $(firstword $(wildcard /usr/local/bin/fltk-config \
                                      $(HOME)/fltk/bin/fltk-config \
                                      $(HOME)/fltk-install/bin/fltk-config))
endif

ifneq ($(FLTK_CONFIG),)
  DEFINES     := -DSALMONBOT_HAVE_GUI
  GUI_CXXFLAGS := $(shell $(FLTK_CONFIG) --cxxflags) -DSALMONBOT_HAVE_GUI
  GUI_LDFLAGS  := $(shell $(FLTK_CONFIG) --ldflags --use-images) -lstdc++
  SRC += src/gui.cxx
  OBJ += src/gui.o
  $(info FLTK found: $(FLTK_CONFIG) — building the master GUI)
else
  DEFINES     := -DSALMONBOT_NO_GUI
  GUI_CXXFLAGS := -DSALMONBOT_NO_GUI
  GUI_LDFLAGS  :=
  $(info FLTK not found — the master will run headless (GUI optional))
endif

all: salmonbot

salmonbot: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDFLAGS) $(ZMQ_LIB) $(GUI_LDFLAGS) -lm

%.o: %.c
	$(CC) $(CFLAGS) $(DEFINES) $(INC) -c -o $@ $<

# gui.cxx is C++ (FLTK); the rest is C11
src/gui.o: src/gui.cxx src/gui.h src/bot.h src/netcfg.h src/xpm_icons.h
	$(CXX) $(CXXFLAGS) $(GUI_CXXFLAGS) $(INC) -c -o $@ $<

# syntax-only pass compiles the C sources; the GUI (C++) is checked
# separately below -- cc cannot parse gui.cxx's FLTK headers
CSRC := $(filter-out src/gui.cxx,$(SRC))
check: $(CSRC)
	$(CC) $(CFLAGS) $(DEFINES) $(INC) -fsyntax-only $(CSRC)
ifneq ($(FLTK_CONFIG),)
	$(CXX) $(CXXFLAGS) $(GUI_CXXFLAGS) $(INC) -fsyntax-only src/gui.cxx
endif

clean:
	rm -f salmonbot $(OBJ)

.PHONY: all clean check
