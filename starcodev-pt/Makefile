# StarcodeV, multithreaded with POSIX threads.
#
#   make                 build ./starcodev
#   make test            run tests/run_tests.sh

CC      ?= gcc
CFLAGS  ?= -O2 -std=gnu11 -Wall -Wextra -Wno-unused-parameter
LDLIBS  += -lm -lpthread

SRC = main.c starcodev.c pairgen.c exactcons.c autocal.c output_writer.c sv_parallel.c
OBJ = $(SRC:.c=.o)
HDR = starcodev.h pairgen.h exactcons.h autocal.h output_writer.h sv_parallel.h

starcodev: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDLIBS)

%.o: %.c $(HDR)
	$(CC) $(CFLAGS) -c $< -o $@

test: starcodev
	sh tests/run_tests.sh ./starcodev

clean:
	rm -f $(OBJ) starcodev

.PHONY: test clean
