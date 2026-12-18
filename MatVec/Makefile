CC = mpicc
CFLAGS = -O2 -Wall -Wextra

all: rows cols blocks

rows: rows.c my_rand.c my_rand.h
	$(CC) $(CFLAGS) rows.c my_rand.c -o rows

cols: cols.c my_rand.c my_rand.h
	$(CC) $(CFLAGS) cols.c my_rand.c -o cols

blocks: blocks.c my_rand.c my_rand.h
	$(CC) $(CFLAGS) blocks.c my_rand.c -o blocks

time: all
	bash time_test.sh

clean:
	rm -f rows cols blocks

.PHONY: all time clean