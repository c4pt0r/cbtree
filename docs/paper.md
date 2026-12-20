# cbtree: A Zero-Dependency, Cache-Conscious, NVMe-Native Concurrent B+Tree Storage Engine

**Artifacts:** `cbtree.h`, `cbtree.c` (amalgamated C11 library), `examples/redis_server.c` (`cbtree-redis`), `proofs/CbtreeProofs.lean` (Lean 4.33.1)

---

## Abstract

Modern storage engines face a sharp trade-off between performance and durability. Pure in-memory key-value stores such as Redis achieve high throughput when persistence is disabled, yet suffer from single-threaded command execution and severe latency degradation under strict per-write durability (`appendfsync always`). Conversely, traditional disk-backed B+Tree engines incur latch contention, write amplification, and cache-unfriendly memory layouts that underutilize modern multi-core CPUs and NVMe SSDs.

We present **`cbtree`**, a zero-dependency, single-header/single-source C11 persistent concurrent B+Tree storage engine, together with **`cbtree-redis`**, a multi-threaded RESP2 network frontend built directly on `libcbtree.a`. `cbtree` co-designs four layers: (1) a **cache-conscious node representation** featuring 128-byte (two-cacheline) `BtNode` headers, per-node 4-byte prefix-stripped key arrays (16 keys per cacheline), 8-byte compact leaf slots over interleaved key/value arenas, hybrid AVX2 SIMD search (a vector scan for small nodes and a branch-free two-level sample-then-popcount search for large ones), and an interleaved, prefetching batch point lookup that overlaps the cache misses of independent keys; (2) **lock-free concurrent reads** combining atomic pointer swizzling (both internal-to-child and leaf-to-next-leaf), 3-epoch memory reclamation (EBR) with high-water slot pruning, and lock-free parallel overflow page reads; (3) a **zero-data-loss NVMe write pipeline** uniting dual-mode WAL (compact physical page frames `WALF` and 59-byte/entry logical batches `WALL`), doublewrite torn-page protection, `fallocate`-preallocated written extents that bypass ext4 `i_size` metadata journaling, adaptive group commit, and native Linux `io_uring` (QD=64) checkpointing; and (4) a **3-phase `epoll` + `SO_REUSEPORT` network loop** that automatically coalesces `SET` commands into batched commits and `GET` commands into interleaved batch lookups across pipelined and concurrent connections.

Critical safety invariants are machine-checked in **Lean 4** (23 theorems, 0 `sorry`), and the implementation passes **AddressSanitizer, UndefinedBehaviorSanitizer, ThreadSanitizer (0 data races)**, and **5 chaos fault-injection suites** including real `SIGKILL` storms. On an AMD Ryzen 9 9950X with an NVMe SSD:
- On a 1M-key read/scan workload, `cbtree` outperforms `bbtree-store` by **1.88x** on single-thread `Get` (`126.2 ns` vs `237 ns`), **1.68x** on 8-thread `Get` (`19.6 ns` vs `33 ns`), and **2.41x** on full scan (`7.1 ns` vs `17.1 ns`), scaling to **70.6-72.4M ops/s** across 16 threads.
- Under strict `--sync` durability, single-thread random `Put` reaches **`784-788 ops/s`** (~100% of raw NVMe `fdatasync` bandwidth at `781.8 ops/s`), 16-thread flat-combined group-commit `Put` reaches **`9,827-10,222 ops/s`**, and 1M-key durable batch ingestion reaches **`1,534,496 ops/s`** (`0.65 s`).
- Against official **Redis 7.0.15** (`jemalloc`, `--io-threads 8`), `cbtree-redis` in strict `--sync` mode beats Redis `appendfsync always` by **2.27x** on `P=1 SET`, **2.79x** on `P=32 SET`, and **2.50x** on `P=32 GET`. In `--no-sync` mode (while still writing WAL to disk), `cbtree-redis` beats pure in-memory Redis by **2.23-2.64x** on `P=32 GET` (`8.20M req/s`), **2.29x** on 4KB `GET` (`1.79M req/s`), surpasses Redis on both `P=1 SET` (`357K req/s`) and `P=1 GET` (`360K req/s`), and reaches **83-86%** of in-memory Redis on `P=32 SET` (`2.73-2.91M req/s`).
- On a second testbed (Intel Core Ultra 9 185H, §8.4), the batched read path raises `cbtree-redis` `P=32 GET` throughput by **17-18%** over the per-key path, to **6.36M req/s on one core** and **17.8M req/s on three cores** (**5.5x** Redis 7.0.15 with the same number of I/O threads).

---

## 1. Introduction

Storage engines running on contemporary server hardware (16+ cores, 64 MiB L3 caches, AVX2/PCLMULQDQ SIMD, and NVMe SSDs delivering >2.9 GB/s sequential throughput and ~1.28 ms `fdatasync` latency) are frequently bottlenecked by software overheads rather than physical media limits:

1. **CPU Cache & Branch Prediction Bottlenecks:** Pointer-chasing B+Tree layouts suffer repeated LLC misses and branch mispredictions during intra-node search.
2. **Read/Write Latch Contention:** Traditional latch coupling causes cacheline bouncing across cores on read-heavy workloads and stalls readers during flushes or checkpoints.
3. **Filesystem Metadata Journaling & Write Amplification:** Appending to a WAL on Linux ext4 forces `fdatasync` to flush `jbd2` metadata updates for `i_size`, roughly doubling NVMe flush latency. Rewriting full 4KB B+Tree pages for small random updates amplifies disk traffic by >40x.
4. **Concurrency & Crash-Safety Fragility:** Combining lock-free pointer swizzling, epoch-based reclamation, and crash recovery introduces subtle memory-ordering and torn-write hazards that conventional unit tests rarely expose.

`cbtree` addresses all four bottlenecks within a self-contained, zero-dependency C11 codebase (`cbtree.h` + `cbtree.c`), accompanied by a machine-checked Lean 4 specification and an idiomatic multi-threaded Redis protocol frontend (`cbtree-redis`).

---

## 2. System Architecture Overview

```text
+---------------------------------------------------------------------------------+
|                Clients (redis-cli / redis-benchmark / Direct C API)             |
+----------------------------------------+----------------------------------------+
                                         | TCP (RESP2) / C11 Library Calls
                                         v
+---------------------------------------------------------------------------------+
|      cbtree-redis Multi-Worker Frontend (SO_REUSEPORT + 3-Phase epoll Loop)     |
|   [Worker 0] [Worker 1] ... [Worker N-1]  -->  WorkerBatch Cross-Conn Coalesce  |
+---------------------+-------------------------------------------+---------------+
                      | Lock-Free Read (No Mutex)                 | Serialized Write (write_mu)
                      v                                           v
+----------------------------------------+   +------------------------------------+
|       Lock-Free RCU Read Path          |   |      CoW + Radix + Batch Write     |
|  root_cache_node (atomic)              |   |  1. 2-Pass 16-bit Radix (>512 ops) |
|    -> Internal.swizzled[] (atomic)     |   |  2. CoW Flat Leaf (512 Slab Pool)  |
|          -> Leaf.swizzled_next         |   |  3. Private In-Place Overwrite     |
|  AVX2 2-Level Search + 4B Prefix Strip |   |  4. Zero-Copy Move into LRU Cache  |
+---------------------+------------------+   +------------------+-----------------+
                      | Miss / Overflow (Lock-Free pread)       | WAL Append + Group Commit
                      v                                         v
+---------------------------------------------------------------------------------+
|                Pager, Cache & Durability Layer (No-Steal + 3-Epoch EBR)         |
|  +-------------------------+   +-----------------------+   +------------------+ |
|  |  Hash+LRU Page Cache    |   |  Dual-Mode WAL        |   |  Doublewrite     | |
|  |  • No-Steal dirty guard |   |  • WALF physical page |   |  <db>.dw torn    | |
|  |  • 512-slot Slab Pool   |   |  • WALL 59B/op batch  |   |    protection    | |
|  |  • High-water 3-Ep EBR  |   |  • Adaptive Group Cmt |   |  • io_uring QD64 | |
|  +------------+------------+   +-----------+-----------+   +--------+---------+ |
+---------------|----------------------------|------------------------|-----------+
                v                            v                        v
     +--------------------+       +--------------------+    +--------------------+
     |   <db> Main File   |       |   <db>.wal Log     |    |  <db>.dw Buffer    |
     | (4KB pages + mmap) |       | (fallocate extent) |    | (Checkpoint guard) |
     +--------------------+       +--------------------+    +--------------------+
```

Reads traverse swizzled pointers under an EBR epoch guard without acquiring any mutex. Writes serialize on `db->write_mu`, append compact WAL records, apply copy-on-write (CoW) updates to private flat leaf slabs, atomically publish new nodes into the cache, and wait for physical durability outside `db->write_mu` via adaptive group commit.

---

## 3. Cache-Conscious Memory Layout & Search

### 3.1 Two-Cacheline `BtNode` & Single-Slab Flat Leaves

`BtNode` is statically asserted to be **exactly 128 bytes** (two 64-byte cachelines). Cacheline 0 holds 100% of hot read-only fields (`key_prefixes`, `slots`/`swizzled`, `arena`, `count`, `prefix_len`), while Cacheline 1 holds cold metadata and an 8-byte `union` that overlays `children[]` (for internal nodes) with `_Atomic(BtNode *) swizzled_next` (for leaf nodes), enabling lock-free leaf-to-leaf scanning with zero space overhead.

Cached read-only leaves are allocated as a **single 64-byte-aligned contiguous slab**:

```text
+---------------+--------------------+--------------------+------------+-------------------+
| BtNode (128B) | key_prefixes[cap]  |  BtLeafSlot[cap]   | hash_tags  | Interleaved Arena |
|  CL0 + CL1    | 4B x cap (16/CL)   |  8B x cap (8/CL)   |  1B x cap  | [k0][v0][k1][v1]..|
+---------------+--------------------+--------------------+------------+-------------------+
```

1. **Per-Node Prefix Stripping:** Each node computes the longest common prefix `plen` between its minimum and maximum keys. Every key strips its leading `plen` bytes and packs the next 4 bytes in big-endian order into `key_prefixes[i]`, packing **16 key prefixes per 64-byte cacheline**. Full key comparison skips `plen + 4` already-matched bytes.
2. **Compact 8-Byte `BtLeafSlot` + Interleaved Arena:** Each slot packs `(k_off, k_len, v_off, raw_vlen)` into a single 64-bit load. Adjacent `[key][val]` storage ensures that verifying a key automatically prefetches its value into L1d.
3. **1-Byte `hash_tags[]`:** Filters prefix-collision tie-runs before invoking `memcmp`.

### 3.2 Hybrid AVX2 SIMD Lower-Bound Search

```text
                        key_prefixes[0 .. n-1]
                                  |
                  +---------------+---------------+
                  | n <= 64                       | n > 64
                  v                               v
     [ AVX2 8-Way Vector Scan ]        [ Branch-Free 2-Level Search ]
     Broadcast (kpfx ^ 0x80000000)     1. blk = #{ j : pfxs[32j+31] < kpfx }
     Compare 8 x uint32 per cycle         (n/32 independent loads, no
     _mm256_movemask_ps -> count           dependency chain between them)
     (Zero branch mispredictions)      2. AVX2 compare the 32 entries of
                                          block blk, popcount the masks
                                       3. lo = 32*blk + count
```

The large-node path originally used a branchless `cmov` binary search. Each of its `log2(n)` probes depends on the previous one, so its latency is a chain of L1 loads. The two-level form issues all block-sample loads independently, then counts inside one block with four vector compares; it is exact (validated against a reference on 4M random inputs) and cut single-thread `cbtree_get_into` on a 100K-key tree from 64 ns to 58 ns. Builds without AVX2 keep the `cmov` search.

### 3.3 Interleaved Batch Point Lookup

Even with a cache-resident tree, a point lookup is a chain of dependent loads (node → `key_prefixes` → slot → arena) repeated per level. `cbtree_get_batch_visit()` hides this latency across keys in the style of asynchronous memory-access chaining (AMAC): it keeps 16 lookups in flight, advances each by one step (descend one level, search a leaf, load a slot, compare the suffix), issues a software prefetch for what that lookup touches next, and switches to the next lookup. A whole chunk of up to 256 keys runs inside one EBR section, and found values are handed to a callback in index order as pointers into the cached leaf arena, so `cbtree-redis` copies each value exactly once, straight into the socket buffer. Lookups that leave the fully cached path (unswizzled children, overflow values) fall back to `cbtree_get`, so the batch call has the same per-key linearizable semantics as single gets. On a 1M-key tree that exceeds L2, a batch of 32 costs ~77-86 ns per key versus ~200-240 ns for `cbtree_get_into`.

---

## 4. Lock-Free Read Concurrency & Memory Reclamation

### 4.1 Atomic Pointer Swizzling & 3-Epoch EBR

Internal nodes lazily swizzle child `PageID`s into atomic `BtNode *` pointers (`swizzled[cidx]`), and leaf nodes lazily swizzle `next_page` into `swizzled_next`. When a node is replaced or evicted, `cache_put_owned()` atomically clears `root_cache_node` (if matched) and `node_unswizzle_on_retire()` clears parent/predecessor swizzled links **before** retiring the node into the 3-Epoch EBR (`BtEbr`).

```text
Global Epoch:       [ Epoch g ]  ========>  [ Epoch g+1 ]  ========>  [ Epoch g+2 ]
                         |                        |                         |
Reader T1:        ebr_enter(g) ---- read node N ---- ebr_exit()             |
                         |                                                  |
Writer / Evict:   1. Clear all entry pointers (root_cache_node, swizzled[]) |
                  2. retire(N) -> retired[g % 3]                            |
                  3. All active slots >= g? Advance to g+1 (drain (g-1)%3)  |
                  4. All active slots >= g+1? Advance to g+2                |
                     Reclaim retired[g % 3] -> free(N) (Zero UAF)           v
```

Two subtle concurrency hazards were discovered under ThreadSanitizer chaos testing and resolved:
- **Store-Load Reordering in `bt_ebr_enter()`:** Storing `slots[idx].epoch` requires `memory_order_seq_cst` so reader epoch publication cannot be reordered after pointer loads.
- **Pre-Retire Root Invalidation:** Invalidating `root_cache_node` *after* `cache_put_owned()` allowed `bt_ebr_retire()` to advance the epoch while `root_cache_node` still pointed to the retired root. Moving root invalidation inside `cache_put_owned()` prior to `bt_ebr_retire()` eliminated this window completely.
- **High-Water Pruning & Throttling:** Tracking `g_ebr_high_water` (highest allocated thread slot) and triggering reclaim checks every 64 retirements reduced EBR scan overhead inside `cache_mu` by **~1,792x**.

### 4.2 Lock-Free Parallel Overflow Page Reads

Values exceeding ~1/2 page size (`cbtree_max_leaf_record_size`) are stored in `CBTREE_PAGE_OVERFLOW` chains (up to 1 GiB). Rather than holding `cache_mu` across `pread()` and CRC32, `bt_pager_read_overflow_page()` locks `cache_mu` for ~10 ns solely to query `wal_index_get()`, releases the lock, and executes `pread()` + PCLMULQDQ CRC32 into a 64B-aligned 4KB stack buffer completely in parallel across all reader threads. To prevent ABA page-ID reuse under concurrent overwrites, freed page IDs are quarantined across 3 EBR epochs; if a concurrent writer frees an overflow chain mid-read (`CBTREE_PAGE_FREE` with valid CRC32), the reader transparently retries from the fresh root.

---

## 5. Zero-Data-Loss Durability & NVMe Write Pipeline

### 5.1 Dual-Mode WAL & Doublewrite Torn-Page Protection

```text
WAL Sequential Layout (<db>.wal, fallocate preallocated written extent):
+----------------+----------------------------------+----------------------------------+
| WAL Header 32B |  WALF Physical Frame (Single/Tx) |  WALL Logical Batch (put_batch)  |
| magic + salt   |  48B hdr + compact used payload  |  32B hdr + N x (7B+klen+vlen)    |
| + page_size    |  + PCLMULQDQ CRC32               |  ~59B/entry (42x smaller!)       |
+----------------+----------------------------------+----------------------------------+
```

- **WALF vs WALL:** Single updates, deletes, and overflow transactions write compact physical frames (`WALF`), trimming unused intra-page gaps. Batch writes (`cbtree_put_batch`) write compact logical records (`WALL`, ~59B/entry) and track affected pages in `logical_dirty`, protected by a **No-Steal** eviction guard in `cache_put_owned()`.
- **Doublewrite + `io_uring` Checkpoint:** Checkpoints first write all dirty pages sequentially to `<db>.dw` with `fdatasync`, then flush them in parallel to `<db>` via native Linux `io_uring` (QD=64, zero `liburing` dependency), and finally atomically update the Meta Page with an incremented `checkpoint_epoch` (next WAL `salt`).
- **NVMe/ext4 Co-Design:** `fallocate` + zero-initialization (`wal_prealloc_bytes`) pre-converts WAL extents to written blocks, eliminating ext4 `jbd2` `i_size` metadata commits on `fdatasync` and cutting single-thread `--sync` latency from `2,600 us` to `1,270 us`. Adaptive WAL Group Commit batches concurrent `--sync` writers outside `write_mu` with zero single-thread latency penalty.

### 5.2 High-Throughput Batch Ingestion Pipeline

For large batches (`> 512` entries), `cbtree_put_batch()` runs a stable 2-pass 16-bit radix sort (256-bucket L1d-resident histograms, ~25 ns/entry) to cluster random keys to leaf granularity, paired with a `cursor_leaf` fast path. On non-splitting leaves (90%+ of updates), `bt_node_cow_flat_leaf()` clones directly from a 512-slot `slab_pool`, `try_flat_leaf_put()` updates keys (overwriting equal/shorter values in-place inside the private CoW copy to prevent arena bloat), and `bt_tx_state_publish_logical()` zero-copy moves the flat leaf into the LRU cache while re-swizzling its parent via integer page-ID lookup.

---

## 6. Multi-Threaded Redis Frontend (`cbtree-redis`)

`examples/redis_server.c` implements a multi-worker RESP2 server using `SO_REUSEPORT` (zero accept lock contention) and a 3-phase `epoll` event loop:

```text
                  Linux Kernel (SO_REUSEPORT Connection Hashing)
                    /                   |                   \
                   v                    v                    v
            [ Worker 0 ]         [ Worker 1 ]  ...    [ Worker N-1 ]
                 |
    +------------+--------------------------------------------------------+
    | 3-Phase Epoll Tick (Adaptive Brief Spin + Transition-Only epoll_ctl)|
    | Phase 1 (Drain) : read() all EPOLLIN sockets (stop on short read)   |
    | Phase 2 (Exec)  : Parse RESP2 frames across all ready connections   |
    |                   • GET (cross-conn) -> coalesce, one interleaved   |
    |                     cbtree_get_batch_visit() writes replies in place|
    |                   • MGET/RANGE -> immediate lock-free execution     |
    |                   • SET (cross-conn) -> coalesce into WorkerBatch   |
    |                   -> single cbtree_put_batch() commit               |
    | Phase 3 (Flush) : compact rbuf + zero-snprintf reply + write()      |
    +---------------------------------------------------------------------+
```

Coalescing `SET`s across all ready connections in the same `epoll_wait` tick amortizes `write_mu`, WAL `pwrite()`, and `fdatasync` even under non-pipelined (`P=1`) client workloads, with zero artificial batching delay. `GET`s are coalesced the same way, so a pipelined read burst becomes one interleaved batch lookup (§3.3). Switching between a `GET` run and a `SET` run flushes the pending batch first, which keeps per-connection read-your-writes and reply order intact. A fixed-shape parser for `GET` frames and a single-reservation reply path for short values remove most of the remaining per-request parsing and formatting work.

---

## 7. Formal Verification & Chaos Testing

### 7.1 Machine-Checked Proofs in Lean 4 (`proofs/CbtreeProofs.lean`)

Twenty-three safety and algebraic theorems (plus 7 supporting lemmas) are formally verified in Lean 4.33.1 with **0 `sorry`** and **0 custom axioms** (zero external dependencies):

| Theorem | Verified Invariant |
|---|---|
| `wal_recover_torn_tail_invariance` | Arbitrary WAL tail truncation/corruption preserves deterministic recovery of all committed prefix transactions |
| `checkpoint_crash_before_wal_reset_safe` | Crash after DB meta update but before WAL reset selects the DB meta cleanly |
| `mid_checkpoint_torn_meta_recoverable` | Torn DB meta page mid-checkpoint recovers via the WAL overlay when WAL meta is intact |
| `active_wal_always_recovered` | Valid active WAL transactions are never skipped on restart |
| `leaf_split_always_exists` | Every overflowing leaf admits a valid split point honoring fill invariants |
| `prefix_stripping_preserves_order` | Per-node prefix stripping preserves lexicographical byte order for keys sharing the node prefix |
| `ebr_reclaim_no_use_after_free` | 3-epoch arithmetic condition guarantees a bucket two epochs behind active readers is disjoint from active epochs |
| `swizzle_retire_preserves_safety` | Clearing parent swizzle links on node retirement preserves global swizzle safety |
| `swizzle_install_preserves_safety` | Guarding swizzle install on both `live parent` and `live child` preserves global swizzle safety |
| `swizzle_install_unchecked_breaks_safety` | Counterexample proving omitting the `live child` check violates swizzle safety (models PR #54 Phase C fix) |
| `dual_wal_crash_before_meta_orders_replay` | Dual-WAL rotation crash before DB meta update deterministically replays `E+1` before `E+2` regardless of filename |
| `dual_wal_crash_after_meta_selects_new_active` | Dual-WAL crash after DB meta update to `E+1` ignores stale `E+1` and selects `E+2` |
| `dual_wal_missing_frozen_is_corrupt_gap` | Losing an unsynced frozen `E+1` WAL while `E+2` survives yields `corruptSaltGap` (motivates syncing `wal_frozen` in `cbtree_sync`) |
| `src_seq_unchanged_implies_img_unchanged` | Unchanged monotonic `src_seq` across an optimistic read guarantees zero in-place overwrites during the window |
| `crcAppendZeros_add` | Bit-exact IEEE 802.3 (`0xEDB88320`, `BitVec 32`) chunked zero-extension additivity |
| `crcUpdate_replicate_zero` | Bit-exact equivalence between `page_checksum_compact` zero-tail folding and hashing trailing zeros |
| `crcUpdate_split_exact` | Bit-exact equivalence of prepacked `WALL` split-CRC32 (`crcAppendZeros(hc, len) ^^^ crc(0, pay)`) |
| `asymmetric_ebr_no_uaf` | Linux `membarrier` asymmetric EBR guarantees zero use-after-free without a reader-side `seq_cst` fence |
| `filter_bucketPass_eq` | Diverging-prefix stable bucket/radix sort preserves exact duplicate-key arrival order under any key projection |
| `wal_foreign_db_id_never_overlaid` | Foreign WAL carrying a distinct non-zero `db_id` is never overlaid onto a restored DB regardless of salt |
| `wal_same_db_id_salt_gap_rejected` | Non-empty WAL `>= 2` epochs ahead without a frozen `E+1` WAL is deterministically rejected (`corruptSaltGap`) |
| `logical_dw_phase1_crash_recovers_exact` | Crashing mid-Phase-1 (flushing WALF pages `W` before writing `<db>.dw`) recovers exact state via WALF + WALL |
| `logical_dw_phase3_4_crash_recovers_exact` | Crashing mid-Phase-3/4 after durable Phase 1 (`W`) + logical-only `<db>.dw` (`L ∪ {0}`) recovers every page exactly |

### 7.2 Dynamic Sanitizer, Fault-Injection, Fuzzing & Chaos Verification
- **79 unit/crash/concurrency/API tests:** 79/79 PASS under ASan+UBSan and ThreadSanitizer (GCC & Clang, 0 leaks, 0 UB, 0 data races), including regression tests for mixed WALL/WALF recovery, small-cache batch No-Steal, concurrent 40KB overflow ABA reads, nested EBR callbacks, 300-thread TLS slot recycling, slot-only 64 KiB flat leaves, concurrent `cbtree_get_batch()` `io_uring` reads under writes and compaction, `cbtree_get_batch_visit()` equivalence with `cbtree_get` (cold/hot caches, overflow values, edge keys) and torn-value checks under a concurrent put/delete/compact writer, Phase C evicted-swizzle prevention, concurrent `cbtree_stats()` TSan safety, legacy zero-hint `page_verify()` compatibility, concurrent optimistic `mmap` overflow reads with `FREE`-page reuse, out-of-band backup restores next to uncheckpointed WALs (`db_id` binding + strict salt gap check), 4-phase logical-only Doublewrite crash recovery, `NULL`-value rejection across all write paths, boundary coverage of all 56 exported `cbtree_*` symbols, wait-free concurrent `cbtree_metrics()`/`cbtree_last_error()` polling, self-backup rejection, tx-scan callback writes, stale WAL isolation on empty DBs, and symlinked WAL path resolution.
- **5 chaos fault-injection suites (ASan+UBSan & TSan):** (1) 16-round real `SIGKILL` storm (0 lost ACKed writes); (2) 30-round WAL torn-write & bit-flip storm (100% recovery); (3) Doublewrite mid-checkpoint torn-DB & torn-DW recovery; (4) 13-thread concurrent storm under a tiny 24-page cache (>339K ops, 0 corruption); (5) 5,000-step differential fuzzing against an in-memory oracle (inline + overflow + rollback + restart).
- **Deterministic OOM/EIO/ENOSPC & Out-of-Order Power-Loss Suites (`examples/fault_cbtree.c`):** Link-time `--wrap` sweeps failing every allocation point (`malloc`/`calloc`/`realloc`/`posix_memalign`) and every `pwrite`/`pwritev2`/`fdatasync`/`fsync` syscall with `EIO` and `ENOSPC` (verifying zero leftover `.compact*`/`.tmp` files, captured `errno`, and fail-stop log callbacks), plus a 512-byte sector out-of-order & torn-sector power-loss simulator covering both appending and preallocated WALs across mixed WALF/WALL/overflow/4-phase DW checkpoints.
- **libFuzzer Harnesses (`examples/fuzz_cbtree_decode.c`, `examples/fuzz_cbtree_api.c`):** Byte-level fuzzing of `bt_meta_decode`, `page_verify_ex`, `bt_node_decode_ex`, `raw_leaf_find`, `raw_internal_find_child`, `bt_wal_recover`, and `pager_recover_doublewrite`, plus stateful differential fuzzing across all 56 public APIs under Clang ASan+UBSan.

---

## 8. Experimental Evaluation

**Testbed:** AMD Ryzen 9 9950X (16C/32T, 64 MiB L3, AVX2, PCLMULQDQ), Linux 6.17.0, ext4 on `/dev/nvme0n1p2` (raw 4KB overwrite + `fdatasync`: `781.8 ops/s` / `1,279 us`; 16MB seq write + `fdatasync`: `2,923 MB/s`).

### 8.1 Embedded Read Comparison: `cbtree` vs `bbtree-store` (1M keys, 20B key + 32B val)

| Benchmark | `bbtree-store` | **`cbtree`** | Speedup |
|---|---:|---:|---:|
| **1-Thread Random Get** | `237 ns/op` | **`126.2 ns/op`** | **1.88x** |
| **8-Thread Random Get** | `33 ns/op` | **`19.6 ns/op`** | **1.68x** |
| **1-Thread Full Scan** | `17.1 ns/key` | **`7.1 ns/key`** | **2.41x** |

### 8.2 Iterative Optimization Progression (1M keys, 79 MB DB, `--sync --wal-prealloc 64`)

| Metric | Baseline | Iter 1 (Swizzled Leaf + Adaptive GC) | Iter 2 (16-bit Radix + Cursor) | **Final (CoW Flat Leaf + 512 Slab + High-Water EBR)** |
|---|---:|---:|---:|---:|
| **1M Batch Load (`--sync`)** | `714K ops/s` | `667K ops/s` | `889K ops/s` | **`1,301,510 ops/s` (`0.77 s`)** |
| **1M Full Scan** | `68.4M keys/s` | `80.4M keys/s` | `79.1M keys/s` | **`77.1M keys/s`** (strict `seq_cst` EBR) |
| **1M Range64** | `762K scans/s` | `983K scans/s` | `965K scans/s` | **`952K scans/s`** |
| **16T Group Commit `--sync`** | `6,334 ops/s` | `7,964 ops/s` | `7,610 ops/s` | **`7,422-7,964 ops/s`** |
| **1T Random `--sync` Put** | `380 ops/s` (no prealloc) | `788 ops/s` | `795 ops/s` | **`787-795 ops/s` (~100% raw NVMe)** |
| **16T Random GetInto** | -- | -- | -- | **`60.28M ops/s` (`16.6 ns/op`)** |

### 8.3 Network Frontend Comparison: `cbtree-redis` vs Redis 7.0.15 (`jemalloc`, `--io-threads 8`)

#### (A) Strict Zero-Data-Loss Durability (`--sync --wal-prealloc 32` vs `AOF appendfsync always`)

| Workload (`redis-benchmark`) | Redis 7.0.15 (`appendfsync always`) | **`cbtree-redis` (`--sync -t 4`)** | Speedup |
|---|---:|---:|---:|
| **`P=1 SET`** (`-c 16 -n 5000 -r 10000`) | `1,797 req/s` (`p50=9.96 ms`) | **`4,088 req/s` (`p50=3.72 ms`)** | **2.27x** |
| **`P=32 SET`** (`-c 32 -n 50000 -r 10000`) | `73,553 req/s` (`p50=10.48 ms`) | **`204,984 req/s` (`p50=5.27 ms`)** | **2.79x** |
| **`P=32 GET`** (`-c 32 -n 50000 -r 10000`) | `3,334,400 req/s` (`p50=0.255 ms`) | **`8,336,000 req/s` (`p50=0.071 ms`)** | **2.50x** |

#### (B) Peak Throughput (`--no-sync` with Disk WAL vs Pure In-Memory Redis)

| Workload (`redis-benchmark`) | Redis 7.0.15 (In-Memory) | **`cbtree-redis` (`--no-sync`)** | Comparison |
|---|---:|---:|---:|
| **`P=1 SET`** (`-c 50 -n 200k -r 100k`) | `339,559 req/s` (`p50=0.079 ms`) | **`357,143 req/s`** (`-t 1`) / `341,880` (`-t 2`) | **Beats Redis** |
| **`P=1 GET`** (`-c 50 -n 200k -r 100k`) | `345,423 req/s` (`p50=0.079 ms`) | **`359,712 req/s`** (`-t 1`, `p50=0.071 ms`) / `344,828` (`-t 2`) | **Beats Redis** |
| **`P=32 GET`** (`-c 50 -n 500k -r 100k`, 3 runs) | `3,105,590-3,676,471 req/s` (`p50=0.335-0.431 ms`) | **`8,196,721 req/s`** (`-t 2`, `p50=0.103 ms`) | **2.23-2.64x Faster** |
| **4KB `GET`** (`-d 4096 -c 32 -P 16`) | `781,250 req/s` (`p50=0.407 ms`) | **`1,785,714 req/s`** (`-t 4`, `p50=0.167 ms`) | **2.29x Faster** |
| **`P=32 SET`** (`-c 50 -n 500k -r 100k`, 3 runs) | `3,246,753-3,378,378 req/s` (`p50=0.359-0.383 ms`) | **`2,732,241-2,906,977 req/s`** (`-t 2`, `p50=0.543-0.583 ms`) | 83-86% of in-memory Redis |
| **4KB `SET`** (`-d 4096 -c 32 -P 16`) | `666,667 req/s` (`p50=0.263 ms`) | `156,740 req/s` (`-t 1`) / `154,321` (`-t 2`) | Disk overflow pages |

### 8.4 Batched Read Path: Per-Key vs Interleaved `GET` (`cbtree-redis --no-sync`)

**Testbed:** Intel Core Ultra 9 185H (6 P-cores with HT, 8 E-cores, AVX2), Linux 7.2, btrfs on NVMe. Server workers are pinned one per physical P-core; the load generator runs on the remaining cores. 100K keys, 3-byte values, `P=32` pipelined `GET`s over loopback TCP. `redis-benchmark` saturates its own core at about 5.3M req/s and cannot drive these rates, so a closed-loop pinned generator with pre-built requests is used; each data point checks that the server cores are 100% busy.

| Server cores | `cbtree-redis` per-key `GET` | **`cbtree-redis` batched `GET`** | Gain | Redis 7.0.15 (same `io-threads`) |
|---:|---:|---:|---:|---:|
| 1 | `5.36-5.41M req/s` | **`6.35-6.37M req/s`** | **+18%** | `2.95-3.00M req/s` |
| 2 | `10.29-10.31M req/s` | **`12.03-12.17M req/s`** | **+17%** | `3.24-3.30M req/s` |
| 3 | `15.04-15.14M req/s` | **`17.66-17.94M req/s`** | **+17%** | `3.22-3.23M req/s` |

Of the single-core gain, the interleaved lookup and inline compares account for ~12%, the `GET` fast parser ~4%, and the reply fast path ~1.5%. Server IPC rises from 2.18 to 2.51. `P=1` throughput is unchanged (`0.38M req/s`), since it is bound by one `read`/`write` pair per request. At `P=32` the server already issues about one `read` and one `write` per 32 requests, and roughly half of its CPU time is kernel TCP loopback processing, which bounds further user-space gains.

On this testbed's btrfs filesystem, appending to a preallocated WAL costs the same `fdatasync` latency as overwriting (~600 us both), so the `fallocate` advantage measured on ext4 (§8.3A) does not apply there; durable `SET` results track Redis `appendfsync always` closely rather than exceeding it.

---

## 9. Limitations & Future Work

1. **Sharded / Fine-Grained Multi-Writer Scaling:** All mutations currently serialize on `db->write_mu` (amortized across threads via flat-combining and batching). Partitioning the keyspace across independent B+Tree shards or adding per-leaf write latches would scale memory-bound `--no-sync` writes further across cores.
2. **Multi-Page MVCC Snapshot Isolation:** Point lookups are linearizable, while multi-page scans (`cbtree_scan`, `CbtreeIter`) and `cbtree_get_batch()` offer Read-Committed / per-key linearizable semantics rather than frozen point-in-time snapshots across concurrent writes.
3. **Cross-Platform Hardware Backends:** Core C11 code is POSIX-portable, whereas SIMD search, carry-less CRC32, `io_uring`, `RWF_DSYNC`, `fallocate`, and Linux `membarrier` currently target Linux x86-64; adding ARM64 NEON/CRC32C and BSD/macOS async I/O backends remains future work.

---

## 10. Conclusion

`cbtree` demonstrates that a zero-dependency, single-file C11 persistent B+Tree can simultaneously saturate raw NVMe `fdatasync` limits, deliver lock-free multi-core read throughput exceeding pure in-memory Redis by 2.2-2.6x, and maintain machine-checked crash and memory-reclamation safety.
