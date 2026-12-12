# cbtree

A zero-dependency, single-header/single-source (`cbtree.h` + `cbtree.c`) C11 disk-backed, concurrent **B+Tree key-value storage engine** with dual-mode WAL, Doublewrite torn-page protection, NVMe/Linux OS co-design, Lean 4 formal proofs, and a multi-threaded Redis (RESP2) server example (`cbtree-redis`).

- **Paper:** [`docs/paper.md`](docs/paper.md)
- **Design Document & API Limitations:** [`docs/design.md`](docs/design.md)
- **Formal Proofs:** [`proofs/CbtreeProofs.lean`](proofs/CbtreeProofs.lean) (Lean 4.33.1, 0 `sorry`)

---

## Benchmarks

All benchmarks were measured on **AMD Ryzen 9 9950X** (16C/32T, 64 MiB L3, AVX2 + PCLMULQDQ), **Linux 6.17.0**, ext4 on NVMe SSD (raw 4KB overwrite + `fdatasync`: `781.8 ops/s` / `1,279 us`; 16MB sequential write + `fdatasync`: `2,923 MB/s`).

### 1. `cbtree-redis` vs Redis 7.0.15 (`redis-benchmark`, TCP loopback)

Redis 7.0.15 (`jemalloc-5.3.0`) was configured with `--io-threads 8 --io-threads-do-reads yes`.

#### (A) Strict Zero-Data-Loss Durability (`--sync --wal-prealloc 32` vs `AOF appendfsync always`)

| Workload (`redis-benchmark`) | Redis 7.0.15 (`appendfsync always`) | **`cbtree-redis` (`--sync -t 4`)** | Speedup |
|---|---:|---:|---:|
| **`P=1 SET`** (`-c 16 -n 5000 -r 10000`) | `1,797 req/s` (`p50=9.96 ms`) | **`4,088 req/s` (`p50=3.72 ms`)** | **2.27x** |
| **`P=32 SET`** (`-c 32 -n 50000 -r 10000`) | `73,553 req/s` (`p50=10.48 ms`) | **`204,984 req/s` (`p50=5.27 ms`)** | **2.79x** |
| **`P=32 GET`** (`-c 32 -n 50000 -r 10000`) | `3,334,400 req/s` (`p50=0.255 ms`) | **`8,336,000 req/s` (`p50=0.071 ms`)** | **2.50x** |

#### (B) Peak Throughput (`--no-sync` with Disk WAL vs Pure In-Memory Redis)

| Workload (`redis-benchmark`) | Redis 7.0.15 (In-Memory, No Disk I/O) | **`cbtree-redis` (`--no-sync`, Disk WAL)** | Comparison |
|---|---:|---:|---:|
| **`P=1 SET`** (`-c 50 -n 200k -r 100k`) | `339,559 req/s` (`p50=0.079 ms`) | **`357,143 req/s`** (`-t 1`) / `341,880` (`-t 2`) | **Beats Redis** |
| **`P=1 GET`** (`-c 50 -n 200k -r 100k`) | `345,423 req/s` (`p50=0.079 ms`) | **`359,712 req/s`** (`-t 1`, `p50=0.071 ms`) / `344,828` (`-t 2`) | **Beats Redis** |
| **`P=32 GET`** (`-c 50 -n 500k -r 100k`, 3 runs) | `3,105,590-3,676,471 req/s` (`p50=0.335-0.431 ms`) | **`8,196,721 req/s`** (`-t 2`, `p50=0.103 ms`) | **2.23-2.64x Faster** |
| **4KB `GET`** (`-d 4096 -c 32 -P 16`) | `781,250 req/s` (`p50=0.407 ms`) | **`1,785,714 req/s`** (`-t 4`, `p50=0.167 ms`) | **2.29x Faster** |
| **`P=32 SET`** (`-c 50 -n 500k -r 100k`, 3 runs) | `3,246,753-3,378,378 req/s` (`p50=0.359-0.383 ms`) | **`2,732,241-2,906,977 req/s`** (`-t 2`, `p50=0.543-0.583 ms`) | 83-86% of in-memory Redis |
| **4KB `SET`** (`-d 4096 -c 32 -P 16`) | `666,667 req/s` (`p50=0.263 ms`) | `156,740 req/s` (`-t 1`) / `154,321` (`-t 2`) | Disk overflow pages |

---

### 2. Embedded `cbtree` Benchmarks (1M Keys, 79 MB DB, Real `--sync`)

The 79 MB database is larger than the default cache (16,384 pages = 64 MiB), so the first table caches the whole database (`--cache-size 32768`); the second keeps the default cache, so part of every read workload misses it. Ranges are over 3 runs.

| Benchmark (`bench_cbtree --keys 1000000 --threads 16 --sync --wal-prealloc 64 --cache-size 32768`) | Result | Latency / Notes |
|---|---:|---|
| **1M Logical Batch Load (`--sync`, 50k/batch)** | **`1,534,496 ops/s`** | `651.7 ns/op` (real `fdatasync`) |
| **1-Thread Random Put (`--sync`)** | **`784-788 ops/s`** | `1,270 us/op` (~100% of raw NVMe `782 ops/s`) |
| **16-Thread Group Commit Put (`--sync`)** | **`9,827-10,222 ops/s`** | Every ACKed write physically synced to NVMe; concurrent puts are coalesced into one transaction per round |
| **1M Random GetInto (1 / 8 / 16 threads)** | **`3.99M` / `34.74M` / `70.62-72.36M ops/s`** | `250.6 ns` / `28.8 ns` / **`13.8-14.2 ns/op`** |
| **1M Full Scan / Bounded Range64** | **`84.27M keys/s`** / **`1.14M scans/s`** | `11.87 ns/key` / `879 ns/scan` |
| **Mixed 15 Readers + 1 `--sync` Writer** | **`60.9-67.3M read ops/s`** + `767-778 write ops/s` | Lock-free reads unblocked by disk flushes (0.65 s run: ±10% run to run) |

| Default cache (`bench_cbtree --keys 1000000 --threads 16 --sync --wal-prealloc 64`) | Result |
|---|---:|
| **1M Random GetInto (1 / 4 / 8 / 16 threads)** | `2.97M` / `10.49M` / `17.70M` / `21.0-22.5M ops/s` |
| **1M Full Scan / Bounded Range64** | `80.3-86.2M keys/s` / `896-910K scans/s` |
| **Mixed 15 Readers + 1 `--sync` Writer** | `20.3-20.9M read ops/s` + `669-713 write ops/s` |

Cache misses read through without caching (admission filter, lock-free optimistic misses), so throughput keeps scaling with threads when the working set exceeds the cache: before read-through the same default-cache run reached `3.7M` GetInto ops/s at 16 threads and `3.2M` mixed reads.

**Tuning `page_size`.** 4 KiB (the default) is the best all-round choice. Smaller pages make each cache miss verify and copy fewer bytes, so random point reads on data larger than the cache get faster, at the cost of scans, bulk loads and large values. Same benchmark, equal cache memory:

| `page_size` | Point reads, 40% cached (1 / 16 threads) | Mixed reads, 40% cached | Fully cached: GetInto 16T / full scan / batch load / 4 KB-value get |
|---|---:|---:|---:|
| 4096 (default) | 1.99M / 14.3M | 13.0M | 57.6M / 81.5M keys/s / 1.58M / 972K |
| 2048 | 2.43M / 16.8M | 15.6M | 51.6M / 49.0M keys/s / 1.18M / 809K |

Size `cache_size` to hold at least the internal pages (about 1% of the database at 4 KiB pages): point reads also stay fast when internal pages do not fit (they are read through without caching), but each descent then reads them from the page cache.

### 3. Embedded Read Comparison vs [`bbtree-store`](https://github.com/XiangpengHao/bbtree) (1M Keys, 20B Key + 32B Value)

Comparison against [`XiangpengHao/bbtree`](https://github.com/XiangpengHao/bbtree) (`bbtree-store`) on an identical 1M-entry hashed-key workload:

| Benchmark | [`bbtree-store`](https://github.com/XiangpengHao/bbtree) | **`cbtree`** | Speedup |
|---|---:|---:|---:|
| **1-Thread Random Get** | `237 ns/op` | **`126.2 ns/op`** | **1.88x** |
| **8-Thread Random Get** | `33 ns/op` | **`19.6 ns/op`** | **1.68x** |
| **1-Thread Full Scan** | `17.1 ns/key` | **`7.1 ns/key`** | **2.41x** |

---

## Key Features

- **Single-File Amalgamated C11 Library:** Drop `cbtree.h` and `cbtree.c` into any C/C++ project, or link `libcbtree.a` / `libcbtree.so` (52 exported `cbtree_*` symbols, zero third-party dependencies).
- **Rich Ergonomic KV API:** Pull-based bidirectional iterators (`CbtreeIter`: `Seek`/`Next`/`Prev`), mixed atomic `CbtreeWriteBatch` (`PUT` + `DELETE` in one compact Logical WAL frame), high-QD `io_uring` `cbtree_get_batch()` (7.68x faster on cold NVMe reads), cross-process `flock()` safety + `read_only` mode, `cbtree_exists()`, `cbtree_sync()`, `cbtree_try_begin()`, online `cbtree_backup()`, and online `cbtree_compact()`.
- **Cache-Conscious & SIMD-Accelerated:** 128B (2-cacheline) `BtNode`, 4B per-node prefix-stripped `key_prefixes[]` (16 keys/cacheline), slot-only flat leaf slabs (`BtLeafSlot` over interleaved `[key][val]` arenas without redundant pointer arrays), AVX2 8-way scan (`n <= 64`), and branchless `cmov` binary search (`n > 64`).
- **Lock-Free Multi-Core Reads:** Atomic pointer swizzling (internal children + leaf `swizzled_next`), high-water 3-Epoch Memory Reclamation (`BtEbr`), and lock-free parallel overflow page reads (up to 1 GiB values).
- **Zero-Data-Loss NVMe Persistence:** Physical (`WALF`) + compact 59B/entry Logical (`WALL`) WAL, Doublewrite (`<db>.dw`) torn-page guard, `fallocate` extent preallocation, adaptive Group Commit, `pwritev2(RWF_DSYNC)`, PCLMULQDQ + GF(2) zero-extension CRC32, and native Linux `io_uring` (QD=64) reads & checkpointing.
- **Preallocated WAL by default:** the WAL grows in zero-filled 4 MiB chunks, so a durable commit's `fdatasync` flushes data only, with no filesystem-journal commit of a new file size: about 4× the durable write throughput of an appending WAL. `CBTREE_WAL_PREALLOC_NONE` opts out.
- **Background Checkpointer:** Automatic checkpoints run on a per-handle thread. The WAL rotates between `<db>.wal` and `<db>.wal-old`, so writers keep committing while the frozen WAL is flushed; the checkpointer holds the writer lock only for the rotation itself. Crash recovery tells the two files apart by salt. `cbtree_checkpoint()` stays synchronous, and `disable_background_checkpoint` restores inline auto-checkpoints.
- **Verified Correctness:** 66 unit/crash/concurrency tests (ASan+UBSan & TSan), 5 chaos fault-injection suites (real `SIGKILL` storm, WAL bit-flip/truncation, Doublewrite crash, 13-thread eviction storm, 5,000-step differential fuzz), and 8 Lean 4 machine-checked abstract-model theorems (0 `sorry`).

---

## Build & Verify

```bash
make             # builds libcbtree.a and libcbtree.so
make server      # builds cbtree-redis (RESP2 server example)
make test        # 66 unit/crash/concurrency tests under ASan + UBSan
make test-tsan   # 66 tests under ThreadSanitizer (0 data races)
make chaos       # 5 chaos fault-injection suites under ASan + UBSan
make chaos-tsan  # 5 chaos suites under ThreadSanitizer (0 data races)
make bench       # builds and runs bench_cbtree
make proof       # checks proofs/CbtreeProofs.lean with Lean 4
```

---

## Quick Start

### Embedded C API

```c
#include "cbtree.h"
#include <stdio.h>

int main(void) {
    CbtreeDB *db = NULL;
    CbtreeOptions opts = {
        .page_size = 4096,
        .cache_size = 16384,
        .wal_prealloc_bytes = 32U * 1024U * 1024U,
    };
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

```bash
gcc -std=c11 -O3 -march=native -pthread app.c -I. libcbtree.a -o app
```

### Redis Protocol Server Example (`cbtree-redis`)

```bash
make server
./cbtree-redis --port 6379 --db data.db --threads 4 --wal-prealloc 32

redis-cli -p 6379 SET user:1 alice
redis-cli -p 6379 RANGE user:1 user:9
redis-benchmark -p 6379 -c 32 -n 50000 -P 32 -t set,get -q
```

---

## API Limitations (User Perspective)

- **Key / Value Sizes & Ordering:** Keys must be non-empty and `<= 512` bytes (at default 4 KiB pages), ordered strictly by unsigned bytewise `memcmp` (no custom comparators). Values can be empty and up to `1 GiB` (stored in overflow chains when exceeding ~half a page).
- **Isolation:** Point reads (`cbtree_get` / `cbtree_get_into` / `cbtree_exists`) are linearizable; multi-page scans (`cbtree_scan` / `CbtreeIter`) provide Read-Committed semantics rather than frozen MVCC snapshots.
- **Concurrency & Process Model:** Single-writer serialization on `write_mu` (one active explicit `CbtreeTx` at a time; use `cbtree_try_begin()` for non-blocking acquire). Cross-process safety is enforced via `flock()` (`CBTREE_ERR_LOCKED` on conflict; concurrent multi-process sharing is supported in `read_only` mode). Up to 256 concurrent threads per process.
- **Feature & Platform Scope:** Pure byte KV store (no native TTL, secondary indexes, or atomic `INCR`/`CAS`). Page size is fixed at DB creation, and full hardware acceleration targets Linux x86-64.

See [`docs/design.md`](docs/design.md#8-user-facing-api-limitations--practical-constraints) for full details.

