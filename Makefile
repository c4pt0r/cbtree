CC        ?= gcc
AR        ?= ar
UNAME_S   := $(shell uname -s)
UNAME_M   := $(shell uname -m)

ifeq ($(UNAME_M),x86_64)
SIMD_SAN  := -mavx2 -mpclmul -msse4.1
else
SIMD_SAN  :=
endif

ifeq ($(UNAME_S),Linux)
TSAN_RUN  := setarch $$(uname -m) -R
SHARED_FL := -shared
PLAT_DEFS := -D_POSIX_C_SOURCE=200809L
else ifeq ($(UNAME_S),Darwin)
TSAN_RUN  :=
SHARED_FL := -dynamiclib
PLAT_DEFS := -D_DARWIN_C_SOURCE -D_POSIX_C_SOURCE=200809L
else
TSAN_RUN  :=
SHARED_FL := -shared
PLAT_DEFS := -D_POSIX_C_SOURCE=200809L
endif

CFLAGS    := -std=c11 -Wall -Wextra -Werror -O3 -march=native -pthread -fPIC $(PLAT_DEFS) -I.
SANFLAGS  := -std=c11 -Wall -Wextra -Werror -g -O1 $(SIMD_SAN) -pthread -fsanitize=address,undefined $(PLAT_DEFS) -I.
TSANFLAGS := -std=c11 -Wall -Wextra -Werror -g -O1 $(SIMD_SAN) -pthread -fsanitize=thread $(PLAT_DEFS) -I.
FAULTFLAGS:= -std=c11 -Wall -Wextra -Werror -g -O1 $(SIMD_SAN) -pthread $(PLAT_DEFS) -I. \
             -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc -Wl,--wrap=posix_memalign \
             -Wl,--wrap=pwrite -Wl,--wrap=pwritev2 -Wl,--wrap=fdatasync -Wl,--wrap=fsync
FUZZFLAGS := -std=c11 -Wall -Wextra -Werror -g -O1 $(SIMD_SAN) -pthread -fsanitize=fuzzer,address,undefined $(PLAT_DEFS) -I.
FUZZ_SECONDS ?= 15

STATIC_LIB := libcbtree.a
SHARED_LIB := libcbtree.so
TEST_BIN   := test_cbtree
TSAN_BIN   := test_cbtree_tsan
CHAOS_BIN  := chaos_cbtree
CHAOS_TSAN := chaos_cbtree_tsan
FAULT_BIN  := fault_cbtree
FUZZ_DEC   := fuzz_cbtree_decode
FUZZ_API   := fuzz_cbtree_api
BENCH_BIN  := bench_cbtree
REDIS_BIN  := cbtree-redis

.PHONY: all lib server test test-tsan chaos chaos-tsan fault fuzz fuzz-smoke bench proof clean

all: lib

lib: $(STATIC_LIB) $(SHARED_LIB)

server: $(REDIS_BIN)

cbtree.o: cbtree.c cbtree.h
	$(CC) $(CFLAGS) -c cbtree.c -o cbtree.o

$(STATIC_LIB): cbtree.o
	$(AR) rcs $(STATIC_LIB) cbtree.o

$(SHARED_LIB): cbtree.o
	$(CC) $(SHARED_FL) -pthread cbtree.o -o $(SHARED_LIB)

$(TEST_BIN): cbtree.c cbtree.h examples/test_cbtree.c
	$(CC) $(SANFLAGS) cbtree.c examples/test_cbtree.c -o $(TEST_BIN)

$(TSAN_BIN): cbtree.c cbtree.h examples/test_cbtree.c
	$(CC) $(TSANFLAGS) cbtree.c examples/test_cbtree.c -o $(TSAN_BIN)

$(CHAOS_BIN): cbtree.c cbtree.h examples/chaos_cbtree.c
	$(CC) $(SANFLAGS) cbtree.c examples/chaos_cbtree.c -o $(CHAOS_BIN)

$(CHAOS_TSAN): cbtree.c cbtree.h examples/chaos_cbtree.c
	$(CC) $(TSANFLAGS) cbtree.c examples/chaos_cbtree.c -o $(CHAOS_TSAN)

$(FAULT_BIN): cbtree.c cbtree.h examples/fault_cbtree.c
	$(CC) $(FAULTFLAGS) cbtree.c examples/fault_cbtree.c -o $(FAULT_BIN)

$(FUZZ_DEC): cbtree.c cbtree.h examples/fuzz_cbtree_decode.c
	clang $(FUZZFLAGS) examples/fuzz_cbtree_decode.c -o $(FUZZ_DEC)

$(FUZZ_API): cbtree.c cbtree.h examples/fuzz_cbtree_api.c
	clang $(FUZZFLAGS) cbtree.c examples/fuzz_cbtree_api.c -o $(FUZZ_API)

$(BENCH_BIN): $(STATIC_LIB) cbtree.h examples/bench_cbtree.c
	$(CC) $(CFLAGS) examples/bench_cbtree.c $(STATIC_LIB) -o $(BENCH_BIN)

$(REDIS_BIN): $(STATIC_LIB) cbtree.h examples/redis_server.c
	$(CC) $(CFLAGS) examples/redis_server.c $(STATIC_LIB) -o $(REDIS_BIN)

test: $(TEST_BIN)
	mkdir -p /tmp/opencode
	./$(TEST_BIN)

test-tsan: $(TSAN_BIN)
	mkdir -p /tmp/opencode
	$(TSAN_RUN) ./$(TSAN_BIN)

chaos: $(CHAOS_BIN)
	mkdir -p /tmp/opencode
	./$(CHAOS_BIN)

chaos-tsan: $(CHAOS_TSAN)
	mkdir -p /tmp/opencode
	$(TSAN_RUN) ./$(CHAOS_TSAN)

fault: $(FAULT_BIN)
	mkdir -p /tmp/opencode
	./$(FAULT_BIN)

fuzz: $(FUZZ_DEC) $(FUZZ_API)

fuzz-smoke: $(FUZZ_DEC) $(FUZZ_API)
	mkdir -p /tmp/opencode
	./$(FUZZ_DEC) -max_total_time=$(FUZZ_SECONDS) -max_len=4096
	./$(FUZZ_API) -max_total_time=$(FUZZ_SECONDS) -max_len=512

bench: $(BENCH_BIN)
	mkdir -p /tmp/opencode
	./$(BENCH_BIN)

proof:
	lean proofs/CbtreeProofs.lean

clean:
	rm -f cbtree.o $(STATIC_LIB) $(SHARED_LIB) $(TEST_BIN) $(TSAN_BIN) $(CHAOS_BIN) $(CHAOS_TSAN) $(FAULT_BIN) $(FUZZ_DEC) $(FUZZ_API) $(BENCH_BIN) $(REDIS_BIN)
