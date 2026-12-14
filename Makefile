CC        := gcc
AR        := ar
CFLAGS    := -std=c11 -Wall -Wextra -Werror -O3 -march=native -pthread -fPIC -D_POSIX_C_SOURCE=200809L -I.
SANFLAGS  := -std=c11 -Wall -Wextra -Werror -g -O1 -mavx2 -mpclmul -msse4.1 -pthread -fsanitize=address,undefined -D_POSIX_C_SOURCE=200809L -I.
TSANFLAGS := -std=c11 -Wall -Wextra -Werror -g -O1 -mavx2 -mpclmul -msse4.1 -pthread -fsanitize=thread -D_POSIX_C_SOURCE=200809L -I.

STATIC_LIB := libcbtree.a
SHARED_LIB := libcbtree.so
TEST_BIN   := test_cbtree
TSAN_BIN   := test_cbtree_tsan
CHAOS_BIN  := chaos_cbtree
CHAOS_TSAN := chaos_cbtree_tsan
BENCH_BIN  := bench_cbtree
REDIS_BIN  := cbtree-redis

.PHONY: all lib server test test-tsan test-server chaos chaos-tsan bench proof clean

all: lib

lib: $(STATIC_LIB) $(SHARED_LIB)

server: $(REDIS_BIN)

cbtree.o: cbtree.c cbtree.h
	$(CC) $(CFLAGS) -c cbtree.c -o cbtree.o

$(STATIC_LIB): cbtree.o
	$(AR) rcs $(STATIC_LIB) cbtree.o

$(SHARED_LIB): cbtree.o
	$(CC) -shared -pthread cbtree.o -o $(SHARED_LIB)

$(TEST_BIN): cbtree.c cbtree.h examples/test_cbtree.c
	$(CC) $(SANFLAGS) cbtree.c examples/test_cbtree.c -o $(TEST_BIN)

$(TSAN_BIN): cbtree.c cbtree.h examples/test_cbtree.c
	$(CC) $(TSANFLAGS) cbtree.c examples/test_cbtree.c -o $(TSAN_BIN)

$(CHAOS_BIN): cbtree.c cbtree.h examples/chaos_cbtree.c
	$(CC) $(SANFLAGS) cbtree.c examples/chaos_cbtree.c -o $(CHAOS_BIN)

$(CHAOS_TSAN): cbtree.c cbtree.h examples/chaos_cbtree.c
	$(CC) $(TSANFLAGS) cbtree.c examples/chaos_cbtree.c -o $(CHAOS_TSAN)

$(BENCH_BIN): $(STATIC_LIB) cbtree.h examples/bench_cbtree.c
	$(CC) $(CFLAGS) examples/bench_cbtree.c $(STATIC_LIB) -o $(BENCH_BIN)

$(REDIS_BIN): $(STATIC_LIB) cbtree.h examples/redis_server.c
	$(CC) $(CFLAGS) examples/redis_server.c $(STATIC_LIB) -o $(REDIS_BIN)

test: $(TEST_BIN)
	./$(TEST_BIN)

test-tsan: $(TSAN_BIN)
	setarch $$(uname -m) -R ./$(TSAN_BIN)

test-server: $(REDIS_BIN)
	python3 examples/redis_server_test.py ./$(REDIS_BIN)

chaos: $(CHAOS_BIN)
	./$(CHAOS_BIN)

chaos-tsan: $(CHAOS_TSAN)
	setarch $$(uname -m) -R ./$(CHAOS_TSAN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

proof:
	lean proofs/CbtreeProofs.lean

clean:
	rm -f cbtree.o $(STATIC_LIB) $(SHARED_LIB) $(TEST_BIN) $(TSAN_BIN) $(CHAOS_BIN) $(CHAOS_TSAN) $(BENCH_BIN) $(REDIS_BIN)
