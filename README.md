# cbtree

A zero-dependency, single-file amalgamated (`cbtree.h` + `cbtree.c`) C11 disk-backed, concurrent **B+Tree key-value storage library** with Write-Ahead Logging (WAL).

## Features

- **Amalgamated Library**: Drop `cbtree.h` and `cbtree.c` directly into any C/C++ project, or link `libcbtree.a` / `libcbtree.so`. Zero third-party dependencies (C11 + POSIX + pthreads).
- **Disk Persistence & Crash-Safe WAL**: Fixed-size pages (256 B – 64 KiB, default 4 KiB), physical page-image WAL with atomic multi-page commits, PCLMULQDQ / Slicing-by-8 IEEE CRC32 checksums, torn-write truncation, Salt/Epoch checkpoint protocol, and FreeList page reclamation.
- **Arbitrary-Length Values**: Inline values for short records and chained overflow pages (up to 1 GiB) for large values without polluting the hot index LRU cache.
- **Cacheline & SIMD Optimized**: 64B-aligned single-allocation flat SoA nodes, per-node common prefix stripping, 1-byte hash tags, and AVX2 4-way prefix scanning.
- **Lock-Free Multi-Core Reads**: Wait-free concurrent reads via RCU atomic pointer swizzling and 64B-isolated 3-Epoch Memory Reclamation (EBR); verified with ThreadSanitizer (0 data races).
- **Formal Proofs**: Core WAL recovery, checkpoint salt-epoch, leaf split feasibility, prefix stripping, EBR zero-UAF, and pointer swizzling invariants machine-checked in Lean 4 (`proofs/CbtreeProofs.lean`, 0 `sorry`).

## Build & Verify

```bash
cd /home/dongxu/cbtree
make            # builds libcbtree.a and libcbtree.so
make test       # 22 unit/crash/concurrency tests under ASan + UBSan
make test-tsan  # 22 tests under ThreadSanitizer (0 data races)
make bench      # parameterized benchmark suite
make proof      # Lean 4 machine-checked formal proofs
```

## Quick Start

```c
#include "cbtree.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    CbtreeDB *db = NULL;
    CbtreeOptions opts = { .page_size = 4096, .cache_size = 1024 };
    if (cbtree_open("app.db", &opts, &db) != CBTREE_OK) return 1;

    cbtree_put(db, "hello", 5, "world", 5);

    char buf[64];
    size_t len = 0;
    if (cbtree_get_into(db, "hello", 5, buf, sizeof(buf), &len) == CBTREE_OK) {
        printf("hello = %.*s\n", (int)len, buf);
    }

    cbtree_checkpoint(db);
    cbtree_close(db);
    return 0;
}
```

Compile and link against `libcbtree.a`:

```bash
gcc -std=c11 -O2 -pthread app.c -I. libcbtree.a -o app
```
