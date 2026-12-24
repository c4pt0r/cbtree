# cbtree Engineering Design Document

This document describes the internal data structures, on-disk file formats, concurrency protocols, crash-recovery state machine, and tuning interfaces of **`cbtree`** (`cbtree.h`, `cbtree.c`) and its RESP2 server example **`cbtree-redis`** (`examples/redis_server.c`).

---

## 1. Repository Layout & Build Artifacts

```text
cbtree/
├── cbtree.h                 # Single public C/C++ header (56 exported cbtree_* symbols)
├── cbtree.c                 # Amalgamated C11 implementation (zero third-party deps)
├── Makefile                 # Targets: lib, server, install, test, test-tsan, chaos, chaos-tsan, fault, soak, fuzz-smoke, bench, proof
├── .github/workflows/ci.yml # CI matrix: Linux GCC/Clang (ASan/TSan/Chaos/Fault/libFuzzer), Lean 4, macOS ARM64
├── docs/
│   ├── design.md            # This engineering design specification
│   ├── ops.md               # Production operations, alerting, backup/compact & burn-in runbook
│   └── paper.md             # Architecture & experimental evaluation paper
├── examples/
│   ├── redis_server.c       # Multi-threaded RESP2 server (cbtree-redis)
│   ├── bench_cbtree.c       # Parameterized micro & durability benchmark
│   ├── soak_cbtree.c        # Multi-worker mixed workload, SIGKILL & RLIMIT_FSIZE soak suite
│   ├── test_cbtree.c        # 80 unit, crash, concurrency & 56-API boundary tests
│   ├── chaos_cbtree.c       # 5 chaos fault-injection suites
│   ├── fault_cbtree.c       # Deterministic OOM/EIO/ENOSPC/io_uring sweeps & out-of-order 512B-sector power-loss simulator
│   ├── fuzz_cbtree_decode.c # libFuzzer byte-level parser harness (meta/page/WAL/DW)
│   ├── fuzz_cbtree_api.c    # libFuzzer stateful differential harness across all 56 public APIs
│   └── bench_seq_load.c     # Sequential ascending-key cbtree_put_batch benchmark
└── proofs/
    └── CbtreeProofs.lean    # Lean 4.33.1 machine-checked safety proofs
```

---

## 2. On-Disk Storage Formats

A database at `<path>` consists of up to four files:
- `<path>`: Main fixed-size page file (page size configurable from `256 B` to `65536 B`, default `4096 B`).
- `<path>.wal`: Dual-mode Write-Ahead Log (`WALF` physical frames + `WALL` logical batches).
- `<path>.wal-old`: Second WAL file for background checkpoints (§5.3): the frozen WAL while a checkpoint flushes it, otherwise a spare (truncated, or keeping its preallocated extent). Created on read-write opens unless `disable_background_checkpoint` is set.
- `<path>.dw`: Transient Doublewrite file created during checkpoints and unlinked upon completion.

### 2.1 Common Page Header (32 Bytes)

Every page in `<path>` starts with a 32-byte header (`CBTREE_PAGE_HEADER_SIZE = 32`):

```text
Offset  Size  Field           Description
------  ----  --------------  ---------------------------------------------------------
0       1     page_type       1=LEAF, 2=INTERNAL, 3=FREE, 4=OVERFLOW (page 0 is META)
1       1     flags           Reserved (0)
2       2     count/dlen      LEAF: num_entries; INTERNAL: num_keys; OVERFLOW: data_len
4       4     checksum        PCLMULQDQ IEEE CRC32 over full page (with [4..7] zeroed)
8       8     next/child0     LEAF/OVERFLOW/FREE: next_page; INTERNAL: leftmost child[0]
16      8     prev_page       LEAF: prev_page (doubly-linked leaf chain)
24      8     reserved/hint   LEAF/INTERNAL: [24..27]=used_len hint (0=legacy); OVERFLOW: self page_id; META: page_count
```

### 2.2 Record Encodings & Fanout Limits

- **Leaf Record (`CBTREE_LEAF_REC_HDR_SIZE = 4`):**
  `[klen: u16][raw_vlen: u16][key: klen bytes][val_or_ovf_ref]`
  - If `(raw_vlen & 0x8000)` is set (`CBTREE_VAL_OVERFLOW_FLAG`), the inline value is a 12-byte overflow descriptor `[total_len: u32][first_overflow_page_id: u64]`. Maximum value size is `1 GiB`.
- **Internal Record (`CBTREE_INT_REC_HDR_SIZE = 10`):**
  `[klen: u16][right_child_id: u64][key: klen bytes]`
- **Maximum Branching Factor (Fanout = `count + 1`):**
  ```text
  max_fanout = floor((page_size - 32) / (10 + key_len)) + 1
  ```
  - At `page_size = 4096`: up to `370` (1B key), `226` (8B key), `157` (16B key), `136` (20B key).
  - At `page_size = 65536` (`CBTREE_MAX_PAGE_SIZE`): up to `5,955` (1B key), `2,520` (16B key).
  - Structural limit: `BtNode.count`, `cap`, `swizzle_parent_idx`, and `BtLeafSlot` offsets are `uint16_t` (`<= 65,535`).

### 2.3 Dual-Mode WAL Layout (`<path>.wal`)

```text
+-----------------------------------------------------------------------+
| WAL Header (32B): magic("BTWL") | version | page_size | salt (epoch)  |
+-----------------------------------------------------------------------+
| Frame Type A: Physical Page Frame ("WALF", 48B header + compact data) |
|   magic(4) | salt(8) | lsn(8) | page_id(8) | flags(4) |               |
|   payload_len(4) | full_page_size(4) | crc32(4) | pad(4) | payload... |
+-----------------------------------------------------------------------+
| Frame Type B: Logical Batch Frame ("WALL", 32B header + KV stream)    |
|   magic(4) | salt(8) | lsn(8) | rec_count(4) | payload_len(4) |crc(4) |
|   rec_count x [ op(1) | klen(2) | vlen(4) | key | val ]               |
+-----------------------------------------------------------------------+
```

- **Salt-Epoch Binding:** Every WAL header and frame carries `salt = meta.checkpoint_epoch + 1`. Stale frames left over in a preallocated WAL file from earlier epochs fail the `salt` check and stop replay deterministically. While a background checkpoint flushes the frozen WAL (salt `E+1`), writers append to the other file under salt `E+2`. Salts only grow, so the two files are told apart by salt alone (§5.3).
- **Extent Preallocation (`wal_prealloc_bytes`, default 4 MiB chunks):** the WAL grows in chunks that are `fallocate`d and zero-written, so appends overwrite allocated, written extents within a fixed file size. A durable commit's `fdatasync` then flushes only data: no ext4 `jbd2` `i_size` or extent-conversion commit, about 4× lower latency than a WAL grown by appending (`CBTREE_WAL_PREALLOC_NONE`). With `disable_sync` the fsync after the zero-fill is skipped; the zero-fill itself still runs, because recovery never zero-fills and unwritten extents would slow every later durable session of the files. A failed zero write or fsync poisons the handle: that fsync also flushes earlier frames, so it may have consumed an error their own `fdatasync` would report. Reopening does not rewrite the extent (see §5.3, stale tail), so an open that can write runs one checkpoint (a few ms). A preallocated WAL keeps its body across resets, which is only safe while no frame in it can carry the new salt or a later one. Recovery therefore truncates the WAL whenever it resets it at open and the header is missing or damaged, or its salt is not below the new salt: a deleted database's WAL, or a backup restored next to a newer WAL. A recycled spare (`<db>.wal-old`) has its header zeroed. Preallocation is the default on Linux only (it needs `fallocate`).
- **Index packing:** the in-memory WAL index stores `offset (47 bits) | compact length << 47`; bit 63 must stay clear because negative values mark empty slots (frames of 32 KiB or more were invisible with the former `<< 48` layout).

---

## 3. In-Memory Data Structures

### 3.1 `BtNode` (128 Bytes Exact, 2 Cachelines)

```text
Cacheline 0 (Offset 0..63) — Hot Read-Only Lookup Path
+---------------+--------------------+-----------+-----------+-----------+
| key_prefixes* | slots* / swizzled* |  arena*   |  keys**   | key_lens* |
|   (0..7)      |      (8..15)       |  (16..23) |  (24..31) |  (32..39) |
+-------+-------+-------+------------+---+---+---+---+---+---+-----------+
| count |  cap  | plen  | swz_p_idx  |ty |dr |ar |hp |fl |pad|  vals**   |
|(40..41|(42..43|(44..45|  (46..47)  |48 |49 |50 |51 |52 |3B |  (56..63) |
+-------+-------+-------+------------+---+---+---+---+---+---+-----------+

Cacheline 1 (Offset 64..127) — Links, Page IDs, Cold Write Metadata
+--------+-------------------------+-----------+-----------+-----------+
|   id   | children* / swizzled_nx | val_lens* | hash_tags | prev_page |
|(64..71)|        (72..79)         |  (80..87) |  (88..95) | (96..103) |
+--------+-------------+-----------+-----------+-----------+-----------+
| next_page (104..111) | arena_sz  | arena_cap | swizzle_parent*       |
|                      |(112..115) | (116..119)|      (120..127)       |
+----------------------+-----------+-----------+-----------------------+
```

### 3.2 Slot-Only Flat Leaf Slab Allocation & Batched Slab Pool

Every cached read-only leaf is allocated in a single 64-byte-aligned block (`alloc_flat_leaf_with_mem`) without legacy `keys[]`/`vals[]`/`key_lens[]`/`val_lens[]` arrays (~20 bytes/slot saved, zero pointer-fixup loop on CoW, `arena_cap` clamped to `<= 65535` so `uint16_t` offsets fit all page sizes up to 64 KiB):

```text
[ BtNode (128B) | key_prefixes[cap] | BtLeafSlot[cap] | arena[arena_cap] | hash_tags[cap] ]
```

When a flat leaf is retired and later freed by EBR (`ebr_free_node_cb`), its slab is returned to `BtPager.slab_pool` (capacity `CBTREE_SLAB_POOL_CAP = 512`). During `cbtree_put_batch()`, a stack-allocated 32-slot `BtLocalSlabCache` batch-refills from `slab_pool` under a single `cache_mu` lock, reducing per-leaf lock acquisitions by up to 32x. Single puts use the same kind of cache, `BtPager.writer_slabs`, which persists across calls (protected by `write_mu`, freed at close).

### 3.3 `BtTxState` (Per-Transaction Staged Page Pool)

`BtTxState` maps modified `PageID -> BtNode *` using a 16-byte open-addressed slot (`BtTxSlot`). The first 64 slots (`inline_slots[64]`, 1 KB) live directly on the stack, eliminating heap allocation for single writes and medium batches (`<= 32` dirty leaves).

---

## 4. Concurrency Model & Memory Reclamation

### 4.1 Locking Hierarchy

To guarantee deadlock freedom, mutexes are strictly ordered:

```text
db->write_mu  (serializes all mutating transactions, synchronous checkpoints & WAL rotation)
   └──> pager->cache_mu  (short critical sections: LRU, swizzle install, WAL index, EBR retire)
           └──> wal->sync_mu  (Group Commit leader election & fdatasync coordination)
pager->ckpt_mu  (leaf lock: background checkpointer requests, busy flag, write_mu hand-off)
```

The background checkpointer thread takes `write_mu` only to rotate the WAL and marks itself busy before releasing it; it never takes `write_mu` again during that checkpoint. A `write_mu` holder that needs a full checkpoint can therefore wait for it to go idle without deadlocking. Since pthread mutexes are not fair, a tight writer loop could keep the checkpointer from ever getting `write_mu`. So while the checkpointer waits for it (`ckpt_lock_wait`), new writers defer in `db_write_lock()`.

Readers (`cbtree_get`, `cbtree_get_into`, `cbtree_scan`, `cbtree_prefix_scan`) **never acquire `write_mu`** and only acquire `cache_mu` on cache/swizzle misses. Writers keep syscalls out of `cache_mu` too: WAL frames and WALL records are written (and, with RWF_DSYNC, made durable) before the short section that indexes and publishes them. CoW leaf copies take slabs from the writer-owned `writer_slabs`, refilled from `slab_pool` 32 at a time.

Holding `write_mu` does **not** keep a borrowed cached node alive: readers can evict and EBR-retire any clean page at any time. Every writer path that borrows nodes (`cbtree_put`/`delete` slow paths, batch paths, each `cbtree_tx_*` call, `cbtree_verify`, `cbtree_dump_tree`) therefore holds an EBR guard for the duration of the call (per call, never across `begin..commit`).

- **Cold loads run outside `cache_mu` under contention:** reader lock sites use `pager_lock_cache()` (trylock first); while some reader had to wait for `cache_mu` within the last 256 misses, `pager_pin_node_locked()` snapshots the page's source under the lock (WAL index entry, `wal->reset_seq`, current mapping), drops the lock to read, verify and decode into a private buffer, and re-locks. The decoded node is kept only if nobody cached the page meanwhile and its source is unchanged (same index entry, no WAL reset, and `src_seq` unchanged, i.e. no stored image was overwritten: a page that lives only in the db file keeps the same index state across a compaction, or across a checkpoint that flushed a newer version, reset the WAL and let it be evicted); otherwise the page is reloaded under the lock. `get_batch` applies the same `src_seq` check before caching the pages a wave read. Callers pass the node the ID was read from (re-checked with `node_ids_stale` after re-locking, see §4.5), and `bt_pager_pin_root()` loops until the root ID it loaded is still the root. Replaced mappings and db fds are retired through EBR (`res_quarantine`), so an unlocked reader never touches an unmapped region or a recycled fd. Without recent contention the miss is loaded under the lock as before (no second lock round-trip).
- **Point-read misses skip the cache (read-through):** `cbtree_get`, `cbtree_get_into` and `cbtree_exists` descend with `descend_point_read()`. On a child miss, `bt_pager_peek_child()` takes one `cache_mu` section. In it, the admission filter (`pager_admit_locked`, TinyLFU) counts the miss in a count-min sketch of 4-bit counters, halved every 10 × sketch-width misses (8 counters per cache page; a shorter period makes estimates noisy enough to churn the cache again). The page is decoded and cached only if its estimate exceeds that of the entry CLOCK would evict by `CBTREE_ADMIT_MARGIN` (2), or if the cache is not full. The margin keeps equally hot pages of a hot set larger than the cache from evicting each other on sketch noise. Otherwise the section snapshots the page's source and `src_seq`, and the page is read without the lock, straight from the db mapping when possible. Its CRC is verified, and the leaf image is searched in place (`raw_leaf_find`): no allocation, no decode, no second lock section, no eviction. Internal pages, overflow values, corrupt or unparsable images, and FREE pages go through the cached path.
  - Safety: the source was snapshotted while the parent was current, and the reader's EBR guard keeps the page ID from being reused (quarantine). Every event that can overwrite a stored page image in place bumps `src_seq` *before* overwriting: checkpoint flushes, WAL resets/clears (offsets are reused), and compaction. `point_raw_done()` re-reads it after all reads of the image, and on a change the lookup is redone on the cached path. Nothing read this way is cached, so the result is the snapshot taken during the call.
- **Optimistic misses (no lock at all):** the one `cache_mu` section of a read-through miss would still serialize many cores, so `bt_pager_peek_child()` first does the same lookups without the lock: cache membership (`cache_contains_racy`), the active and frozen WAL index (`pager_wal_lookup_racy`), the mapping and `src_seq`. It validates them with `cache_seq`, a seqlock that every `cache_mu` holder (`cache_lock` / `cache_unlock` / `pager_lock_cache`, and WAL index growth) keeps odd while it holds the lock. The fields read this way are stored with release semantics and loaded with acquire semantics, with no fences: a reader that saw the same even sequence before and after its loads raced with no holder.
  - The optimistic path serves only misses the admission filter would reject anyway: sketch estimate not above `admit_floor` (the last CLOCK victim's estimate) plus the margin. Every 64th eligible miss of a thread takes the locked section anyway, so the floor is resampled, and the floor is halved along with the sketch. A reader that fails validation retries (waiting out an odd sequence) and takes the lock only after 64 failed attempts; otherwise every holder would turn into a convoy of readers.
  - Structures it walks are never freed while the pager is open: cache entries go back to the free list (including over-commit entries), and replaced WAL index arrays are kept until close. Each index array carries its own capacity in a header slot, so a racy probe never pairs one array with another's capacity.
  - The sketch's aging counter is bumped once per 64 misses of a thread; a per-miss shared atomic would serialize the cores again.
  - Effect (1M keys, cache 1024 pages, page cache warm, uniform / skewed, `main` before read-through → read-through → optimistic):
    - 1 thread: 0.96 → 1.36 → 1.4–1.5M / 1.2 → 2.0 → 2.2M ops/s.
    - 8 threads: 1.3 → 2.9 → 7.2M / 1.1 → 3.4 → 12.1M.
    - 16 threads: 0.7 → 1.7 → 9.0M / 0.8 → 2.0 → 11.9M.
    - Hot-cache reads unchanged.
- **Internal pages read through too (point reads):** an internal page the admission filter rejects is searched in its verified image for the child (`raw_internal_find_child`), and the next level is peeked by page ID while `publish_seq` still equals the image's (`bt_pager_peek_next`); internal nodes only change in commits, which bump it. Without this, a working set whose internal nodes did not fit the cache sent every descent through the locked decode-and-cache path: 1M keys with 4 KiB pages and a 64-256 page cache collapsed to 0.74-1.5M point reads/s at 16 threads (1 KiB pages, 4096-page cache: 1.17M). Now 8.3-8.9M and 14.9M. A widened-window test (0-200 us sleep before the child peek, concurrent splits, merges and compactions) passes, and fails with 570 lost or misplaced keys when publishes in the window are ignored.
- **Scans read through too:** a lock-free `cbtree_scan` uses the same miss path for its first leaf (`bt_pager_peek_child`) and for each right neighbour (`bt_pager_peek_next`, same admission filter, optimistic section and fallback). A leaf that is not admitted is copied into a scan-private buffer, validated with `src_seq` before any record reaches the callback, and its records are delivered from the copy (`scan_raw_leaf`).
  - Following the copy's `next` link is safe only while no publish could have moved keys between leaves: the copy carries the `publish_seq` it was read under, and `bt_pager_peek_next` checks it in the same section that snapshots the neighbour. Every transaction commit and logical-batch publish (which covers all splits, merges and rebalances) and compaction bump it; the only publish that does not, the fast path's in-place rewrite of one leaf, keeps that leaf's neighbours. Logical-dirty pages stay cached, so they never take this path. On a mismatch the scan restarts after the last key it delivered, which is the cached path's resume protocol.
  - A copy whose source was overwritten during the copy is reloaded through the cache. A raw leaf holding an overflow value hands the rest of the scan to the cached path, which reads overflow chains with its own stale-source checks.
  - Effect (1M keys, cache 1024 pages, page cache warm, `limit` 100, `main` → read-through): 1 thread 0.28 → 0.49M scans/s, 4 threads 0.44 → 1.65M, 16 threads 0.15 → 2.38M (it collapsed as threads queued on `cache_mu`); `limit` 10 at 16 threads 0.66 → 8.9M. Hot-cache scans and point reads unchanged.
- **Pins by page ID skip the lock when cached:** `bt_pager_pin_node` (writers descending by ID, iterators re-pinning their leaf on every step, tx reads) first looks the page up with `pager_cached_node_racy`, the same `cache_seq`-validated walk as the optimistic misses, now returning the entry's node (cache entries publish `node` with release stores). A hit marks the node for CLOCK like a swizzled hit; a miss or a failed validation takes `cache_mu` as before. The caller's EBR guard keeps the node alive once it leaves the cache, as for any borrowed node. Effect: iterators (seek + 100 × next, cache hot) 256K → 325K/s on 1 thread and 59K → 3.7M/s on 16 (each step used to take `cache_mu`).
- **Iterators read through too:** `cbtree_iter_seek` descends with `descend_point_read`, and steps to a right neighbour go through `iter_forward_from` (`bt_pager_peek_next`). A leaf the cache does not admit becomes the iterator's private copy (`iter_take_raw`: copied, validated with `src_seq`, record offsets indexed) together with its source snapshot (WAL frame or db page, `src_seq`). An iterator must still see every write committed before each step, so every `next`/`prev` within the copy first re-validates it lock-free (`iter_raw_current`, in one `cache_seq` window): the page is still not cached, has the same WAL frame, and `src_seq` is unchanged. That is equivalent to "no newer version exists", since every new version is published into the cache and leaves it again only with a new WAL frame, a checkpoint flush, a WAL reset or a compaction. Following the copy's next link uses the `publish_seq` read in the same window. On any failure the step takes the cached path, which re-finds the position by key. Overflow values use the cached path. `prev` across leaves follows the copy's prev link the same way. Leaves have no swizzled prev pointer, so a cached leaf's prev link is also followed through `bt_pager_peek_next` with the `publish_seq` read in a window in which the leaf was not stale (`node_link_pub`). A raw copy's cached neighbour is returned from a lock-free lookup validated by `publish_seq` in the same window. Effect (1M keys, cache 1024 pages, page cache warm, seek + 100 steps): 1 thread 194K → 311K/s, 4 threads 278K → 1.13M/s, 16 threads 101K → 1.82M/s; backward (16 threads) 110K → 1.96M/s uncached and 522K → 3.67M/s hot.
- **Batch gets read through too:** each `cbtree_get_batch` wave asks the admission filter about every page it misses (in the `cache_mu` section that already snapshots the pages' sources) and records `src_seq`. A rejected page whose verified image is a leaf answers all keys waiting on it from the wave's private copy (`get_batch_raw_leaf`) once `src_seq` shows no source was overwritten during the copy, and is neither decoded nor cached. Results are staged, so a leaf where any key has an overflow value or an unparsable record takes the decode-and-cache path as before. The admission decision takes the point-read shortcut: a miss whose sketch estimate does not beat `admit_floor` is rejected without a victim search under the lock (every 64th such miss of a thread decides fully, refreshing the floor). A wave whose misses were all answered this way skips Phase C's `cache_mu` section. Effect (1M keys, cache 1024 pages, page cache warm, 64 keys per call): 1 thread 1.09 → 1.65M keys/s, 4 threads 1.69 → 5.9M, 16 threads 2.08 → 10.4M; hot unchanged. With the db mapping (the default), a wave would read db-file pages synchronously from the mapping anyway (io_uring serves only WAL frames, which are in the page cache, and unmapped pages), so the keys that miss after the lock-free first pass are answered as point reads instead (read-through, optimistic misses): cold batches then match single gets (1M keys, cache 1024 pages, 16 threads: 10.3 → 11.65M keys/s; 1 thread 1.66 → 1.84M), hot batches unchanged. The waves (with read-through and io_uring) run with `disable_mmap`.
- **CLOCK second chance:** lock-free hits (root pointer, swizzled child / next pointers) never touch the LRU list, so they set the node's `ref` bit instead (test-before-set, so hot nodes' read-mostly cacheline stays shared). Eviction walks from the LRU tail and rotates referenced pages, and logical-dirty pages it may not evict, to the head: each is skipped once per LRU cycle instead of on every miss.
- **A FREE child is a retry:** a reader that reaches a page freed by a concurrent merge gets the private retry status instead of `CBTREE_ERR_CORRUPT_PAGE` (see also §4.5 for stale parents).

### 4.2 Atomic Pointer Swizzling & Unswizzle Protocol

1. **Install (under `cache_mu`):**
   - Internal -> Child: verify `parent` is still live in `p->cache`, set `child->swizzle_parent = parent`, `child->swizzle_parent_idx = cidx`, then `atomic_store_explicit(&parent->swizzled[cidx], child, memory_order_release)`.
   - Leaf -> Next Leaf: verify `leaf` is still live and `next->prev_page == leaf->id`, then `atomic_store_explicit(&leaf->swizzled_next, next, memory_order_release)`.
2. **Retire (under `cache_mu`, inside `cache_put_owned` BEFORE `bt_ebr_retire`):**
   - If `old == p->root_cache_node`, atomically store `NULL` to `p->root_cache_node` (`memory_order_release`) and `0` to `p->root_cache_id`.
   - Call `node_unswizzle_on_retire(c, old)`:
     - Clear `old->swizzle_parent->swizzled[old->swizzle_parent_idx]` if it still points to `old`.
     - If `old` is an internal node, clear `swizzle_parent` on any currently swizzled children.
     - If `old` is a leaf with `prev_page != 0`, look up `prev_page` in cache and clear `prev->swizzled_next` if it points to `old`.
   - Only after all entry pointers are cleared, call `bt_ebr_retire(&p->ebr, old)`.

### 4.3 3-Epoch EBR (`BtEbr`)

- Each thread obtains a TLS slot index `0..255` via `get_thread_slot()`, updating `g_ebr_high_water`.
- `bt_ebr_enter()`: loads `global_epoch` (`acquire`); on Linux with `SYS_membarrier` (non-TSan), writes `slots[idx].epoch` with `memory_order_relaxed` + `atomic_signal_fence(memory_order_seq_cst)` (asymmetric EBR paired with `membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED)` in `bt_ebr_try_reclaim()`, removing the per-read `xchg` fence); elsewhere uses `memory_order_seq_cst`.
- `bt_ebr_exit()`: stores `CBTREE_EBR_INACTIVE` (`UINT64_MAX`) with `memory_order_release`.
- Threads beyond `CBTREE_EBR_MAX_SLOTS` simultaneously live threads never share a slot: they get `CBTREE_EBR_OVERFLOW_SLOT` and are counted in `overflow_readers` (`seq_cst` RMW). `bt_ebr_try_reclaim()` does not advance the epoch while that counter is non-zero.
- `bt_ebr_retire()`: appends pointer to `retired[g % 3]`. Every 64 retirements (when `retired_count >= reclaim_threshold`), calls `bt_ebr_try_reclaim()`, which scans only `slots[0 .. g_ebr_high_water - 1]`. If all active threads have `epoch >= g`, advances `global_epoch` to `g + 1` (`seq_cst`) and drains `retired[(g + 2) % 3]` (which is two epochs old and guaranteed unreachable).

### 4.4 Lock-Free Parallel Overflow Reads

```text
Reader Thread:
  0. seq0 = publish_seq (acquire)
  1. lock(cache_mu) -> wal_index_get(id, &packed) -> unlock(cache_mu)   [~10 ns]
  2. pread(in_wal ? wal_fd : db_fd, stack_raw[4096], offset)            [parallel]
  3. verify page_type == OVERFLOW && header page_id (bytes 24..31) == id
     && page_checksum(stack_raw) == want                                [parallel PCLMULQDQ]
  4. if mismatch (concurrent checkpoint reset/reused the WAL offset):
       lock(cache_mu) -> pager_read_raw_page(id, stack_raw) -> unlock(cache_mu)
  5. if that page is FREE (chain freed by a concurrent commit): private CBTREE_INTERNAL_RETRY
       -> retry from the root if publish_seq != seq0, else CBTREE_ERR_CORRUPT_PAGE
```

- **Single publish section:** `bt_tx_state_commit()` writes its WAL frames without `cache_mu` (`bt_wal_write_txn`: readers ignore frames until they are indexed), then indexes them and publishes the new nodes in **one** `cache_mu` critical section (`bt_wal_index_txn`, which cannot fail because index capacity was reserved before the write), then bumps `publish_seq`. A reader that sees a FREE page while `publish_seq` is unchanged therefore found a corrupt tree, not a race.
- **Page-ID quarantine:** page IDs freed by a transaction are quarantined in the current EBR bucket only **after** the publish has unlinked the nodes referencing them (`pager_publish_done_locked`). They are never reused within the freeing transaction, and they become reusable once that bucket drains (two epoch advances). A reused ID can therefore never be observed by a reader that still holds an old leaf.
- **Checksums hash the used bytes only:** encoders checksum a page's used bytes followed by zeros to page_size (`page_checksum_compact`), and appending the zero tail is a multiplication of the CRC state by x^(8n) mod P: with PCLMUL, one carry-less multiply plus Barrett reduction per set bit of n, against 20 precomputed constants (`crc32_mulmod`); without it, four 256-entry byte tables per power. LEAF/INTERNAL encoders store `used_len` as a backward-compatible O(1) hint in header bytes `24..27` (covered by CRC32; legacy `0` falls back to `page_used_len()`), so `page_verify_ex()` skips the record-header walk and avoids prefetching trailing zero bytes, also supplying `used` directly to cold scans and iterators.
- **Lock-free optimistic `mmap` overflow reads & contiguous runs:** both `bt_pager_read_overflow_run()` (up to 64 contiguous pages / 256 KiB) and `bt_pager_read_overflow_page()` resolve the WAL index and `db_map` optimistically under `cache_seq` without locking `cache_mu`, reading DB-resident overflow pages directly from `db_map` (zero `pread` syscall, zero heap allocation) and re-validating `src_seq` + `node_ids_stale` afterwards. Overwriting or deleting a value frees its chain last page first so rewritten chains stay contiguous; `bt_tx_state_commit()` keeps `OVERFLOW` and `FREE` pages out of the hot LRU cache, `bt_tx_state_alloc_page_id()` reads `FREE` `prev_page` via `pager_read_free_prev()` without caching `FREE` nodes, and auto-commit/batch overflow writes borrow caller buffers directly into `wal_buf` (`borrow_overflow_vals`).
- **Retry everywhere:** `cbtree_get`/`get_into`/`exists` retry from the root; `cbtree_scan`/`prefix_scan` resume at the undelivered key, or strictly after the last passed key when the restart happens at a leaf boundary (`ScanResume.exclusive`); iterators repeat the step from their unchanged position, or re-seek to the key they had already moved to (`iter_step`). The private status never reaches API callers.

### 4.5 Stale Nodes: Node Stamps (Supersede, Evict, Compaction)

A lock-free reader may hold a node that is no longer the current version of its page. Resolving one of its page IDs (child, `next_page`/`prev_page`, overflow chain) would then mix versions: after a split, merge or rebalance the newer neighbours cover different key ranges (keys are skipped or seen twice), and after `cbtree_compact()` every page ID names an unrelated page of the new file. Every node therefore carries a 16-bit stamp `BtNode.file_gen`:

| Stamp | Meaning | IDs from it may be resolved |
|---|---|---|
| `0` | tx-private node (only writers, under `write_mu`) | always |
| current `BtPager.file_gen` | cached, current version | yes |
| older file generation | from a file `cbtree_compact()` replaced | never |
| `CBTREE_GEN_SUPERSEDED` (0xFFFF) | a commit published a newer version (`cache_put_owned` replace, `cache_evict_if_present`) | never |
| `CBTREE_GEN_EVICTED` (0xFFFE) + `evict_seq` | evicted while current (clean), or rewritten in place by a fast put (same neighbours) | until the next `publish_seq` bump |

- `node_ids_stale(p, src)` implements the table. `evict_seq` shares storage with `swizzle_parent`, which is cleared when a node leaves the cache. File generations skip 0, 0xFFFE and 0xFFFF; with 16 bits, a reader would have to stay inside one operation across ~65k compactions to see a false match.
- **Checked under `cache_mu`:** every by-ID load from a node (`bt_pager_pin_child_mut`, `bt_pager_pin_next_leaf`, `bt_pager_pin_node_from`, overflow reads, the re-check after an unlocked cold load) returns `CBTREE_INTERNAL_RETRY` for a stale source. Every event that makes a node stale bumps `publish_seq` in the same critical section (tx and logical publishes, compaction), so the reader re-descends instead of reporting corruption. The lock-free overflow `pread` re-checks afterwards and falls back to the locked path.
- **Why a reader can rely on `EVICTED`:** it can only hold an evicted node it reached before the eviction (eviction unswizzles it and clears the root pointer), so its attempt's `seq0` is at most `evict_seq`; any later publish makes the node stale *and* lets the attempt retry.
- **Compaction swap order (under `cache_mu`):** bump `file_gen`, bump `publish_seq` (before a lock-free overflow reader can load the new fd, so `EVICTED` nodes from before become stale), publish the new `db_fd`, evict all cached nodes as superseded, reset the WAL, bump `publish_seq`.
- **Old fd:** the replaced `db_fd` is not closed immediately: it is retired into the current EBR bucket (`res_quarantine`, shared with replaced mappings) and closed when the bucket drains, so an overflow reader that already loaded it never `pread`s a recycled descriptor.
- **Cross-process lock:** the compacted file is opened and `flock`ed **before** `rename()`, so another process cannot lock the new inode in between.
- **Iterators** treat `leaf_id` as a hint: the pinned page must still hold the current key at `leaf_idx`, and any failure (including an ID renumbered by compaction) falls through to a re-seek by key.

### 4.6 Interleaved Batch Point Lookup (`cbtree_get_batch_visit`)

A single `cbtree_get` on a hot tree is a chain of dependent loads (node header → `key_prefixes` → `slots[lo]` → arena), so its latency is the sum of those misses. `cbtree_get_batch_visit()` overlaps the misses of independent keys (AMAC-style):

- Keys are processed in chunks of `CBTREE_GV_CHUNK = 256` under **one** `bt_ebr_enter()`/`bt_ebr_exit()` pair. Inside a chunk a window of `CBTREE_GV_WINDOW = 16` cursors is stepped round-robin; a finished cursor is refilled with the next key.
- Each cursor is a small state machine — `NODE` (touch + classify the node), `INTERNAL` (`bt_node_find_child` + `acquire` load of `swizzled[cidx]`), `LEAF` (prefix check + `bt_prefix_lower_bound`), `SLOT` (load the 8-byte `BtLeafSlot`), `FINAL` (suffix compare). Every step ends by issuing `__builtin_prefetch` for what the next step will touch (child node's two cachelines, `slots[lo]`, arena key/value lines) and yielding to the next cursor.
- The fast path only follows `root_cache_node` and swizzled child pointers, i.e. nodes already resident and protected by EBR, exactly like the lock-free part of `cbtree_get`. Leaves whose 4-byte prefix occurs more than once are resolved inline with `bt_node_find_leaf_slot()` (hash-tag filtered). Anything else — no cached root, an unswizzled child, a free or non-flat node, `arena_cap > 65535`, an overflow value, an empty key — marks the key `FALLBACK`, and it is answered by a nested `cbtree_get()` (which handles cold loads, overflow chains and errors).
- Results are emitted to the callback strictly in index order; a completed prefix of the chunk is emitted eagerly so values are consumed while still in L1. `FOUND` values are passed as pointers into the cached leaf arena (valid only during the callback, since the EBR section is still open).
- Short key comparisons (`<= 16` bytes) use overlapping 8/4-byte loads instead of a libc `memcmp` call.

Prefetching the whole `key_prefixes[]` range of the next node was tried and removed: it helps when the tree is far larger than L2 (~10% at 1M keys) but costs ~9% end-to-end in `cbtree-redis` on a cache-resident 100K-key working set.

---

## 5. Write Paths, Group Commit & Crash Recovery

### 5.1 Single Write vs Batch Write

- **`cbtree_put()`**: Uses a swizzled fast path when the target leaf is flat and does not split (`bt_node_cow_flat_leaf` + `try_flat_leaf_put`), appending a compact `WALF` frame and publishing directly. Falls back to `BtTxState` for splits/overflows.
- **WAL ordering rule:** within one epoch, physical `WALF` frames must never follow logical `WALL` records, because recovery applies the WALF overlay first and then replays WALL. The same holds across a WAL rotation: frozen logical-dirty pages count as dirty until their background checkpoint publishes. While logical dirty pages exist, `cbtree_put()` and `cbtree_delete()` therefore stay on the logical path (`cbtree_put_batch(…, 1)` / `logical_delete_locked`) instead of checkpointing. Explicit transactions stay on the logical path too: a transaction that begins while logical dirty pages exist records its puts and deletes and commits them as one `WALL` record. It checkpoints first only when the logical dirty set is already at 3/4 of `cache.cap` (at begin), or at commit when it wrote an overflow value, its recorded log would pass 64 MiB (key and value bytes, 20 bytes per recorded op plus array growth, 7 bytes of `WALL` header per op), it staged as many pages as the cache holds, or its dirty pages would exceed the No-Steal budget. Overflow values (which need physical frames) always checkpoint first.
- **`cbtree_put_batch()`**:
  1. If any value requires overflow pages, executes inside a single `cbtree_begin`/`cbtree_tx_commit` transaction.
  2. Otherwise, for `count > 512`, performs a stable 2-pass 16-bit radix sort on key prefixes (`items[0..511]` are stack-allocated for smaller batches).
  3. Acquires `write_mu`; triggers checkpoint if `logical_dirty_count + count >= 0.75 * cache.cap` (enforcing **No-Steal**).
  4. Applies all keys into a private `BtTxState` under a single hoisted `bt_ebr_enter/exit` guard using:
     - `cursor_leaf` O(1) fast path when the next key falls strictly inside the previous leaf's bounds;
     - swizzled descent + `bt_node_cow_flat_leaf` + `try_flat_leaf_put` (overwriting equal/smaller values in-place inside the private CoW copy);
     - `tx_unflatten_node` + `tree_put_ex` fallback only when a leaf splits.
  5. If the resulting dirty pages would exceed `cache.cap`, commits them as one physical `WALF` transaction instead (after a checkpoint if logical dirty pages exist). The integer parent hints stashed in `swizzle_parent` are cleared before nodes enter the cache.
  6. Otherwise does every allocation the publish needs first (`bt_tx_state_prepare_logical`: cache-ready copies of non-flat nodes, `logical_dirty` capacity, over-commit cache entries), so an OOM fails the batch with nothing logged; then appends a single `WALL` logical batch frame and publishes dirty flat leaves zero-copy into the LRU cache (`bt_tx_state_publish_logical`, which cannot fail), re-swizzling parents via integer `hint_parent_id` lookup, and records dirty IDs in `logical_dirty`. WALL records are written without `cache_mu`. The single-key fast path reserves its `logical_dirty` slot first, appends the WALL record, then marks the page dirty and publishes it in **one** `cache_mu` section, so a reader can never evict the new page as clean in between.
  7. Requests a checkpoint when the WAL reached `auto_checkpoint_frames` (each WALL record counts as one frame), so rewriting a small hot set cannot grow the WAL without bound, or when the dirty set since the last rotation reaches 1/2 of the cache. The request goes to the background checkpointer (§5.3). The writer checkpoints synchronously itself only as backpressure: when the dirty set (frozen + current) reaches 3/4 of the cache, or when the WAL reaches 4x the limit (2x while a background checkpoint is already running).
  8. Releases `write_mu` and calls `bt_wal_wait_durable(wal, next_lsn)` if `!disable_sync`.

### 5.2 Adaptive WAL Group Commit (`bt_wal_wait_durable`)

When multiple threads wait for durability (`target_lsn > durable_lsn`):
- The first thread becomes the **Leader** (`sync_in_progress = true`); concurrent arrivals sleep on `sync_cv` as **Followers**.
- On multi-core bursts (`waiters > 0`), the Leader briefly yields to coalesce in-flight `write_mu` commits before issuing a single `fdatasync(wal->fd)`, then updates `durable_lsn = flush_target` and broadcasts `sync_cv`. The window is a quarter of the smoothed `fdatasync` latency (`fsync_ewma_ns`), capped at 60 µs (150 µs with 4+ writers), so fast devices are not slowed by a fixed sleep.
- When only 1 thread is active (`waiters == 0`), the Leader flushes immediately with **zero added delay**.

Durable `cbtree_put` calls from many threads are also **combined** before they reach the WAL. Each caller pushes a stack-allocated request onto a lock-free queue (`put_q`), and whichever writer holds `write_mu` takes the queue, oldest first. Each round of queued puts (up to `CBTREE_PUT_COALESCE_MAX` = 64) is applied as **one transaction** (`put_coalesce_locked`, or `put_coalesce_logical_locked` into one compact `WALL` logical batch when `logical_dirty_count > 0`), so there is one WAL write and one publish for the round. Nothing becomes visible before the commit wrote it to the WAL. Each caller then waits for that commit to be durable, and same-key puts apply in queue order. If the round's transaction fails, nothing was published, and the puts run one by one, so a failing put cannot fail the others. Waiters park on `put_cv` rather than `write_mu`, so a finished put returns at once. Effect (durable, 200K keys): 4 writers +23–28%, 8 writers +52–59%, 16 writers +25–49% ops/s over one commit per put. A kill -9 test (8 writers, 30 crashes) lost no acknowledged put. Puts without durability take `write_mu` directly when it is free and nobody is queued (single-leaf fast path, then they serve the queue); under contention they queue too, and wait by spinning and then `sched_yield` instead of parking (a round finishes in microseconds; parking costs a futex round trip, and yielding lets the combiner run when threads outnumber cores). No-sync writers: 4 threads +8–11%, 16 threads +11–21%, 64 threads +11–12% over blocking on `write_mu`; 1 thread unchanged. Spinning without yielding collapsed when oversubscribed (64 threads: −36%).

### 5.3 Checkpoint & Crash Recovery State Machine

Automatic checkpoints run on a background thread, one per read-write handle (`disable_background_checkpoint` turns it off). Writers keep committing while it flushes, because the WAL **rotates** between two files.

```text
Background checkpoint (checkpointer thread; write_mu only for rotation):
  1. [write_mu] Rotate (pager_rotate_wal_locked):
     a. [cache_mu] Snapshot the dirty set: every page in wal->index U logical_dirty, with its image
        source (the cached node of a logical-dirty page, else its WAL frame offset). An EBR guard,
        entered before the snapshot, keeps the snapshotted nodes alive.
     b. Write the spare file's header with salt = active salt + 1, fdatasync it.
     c. Become the group-commit leader; fdatasync the active file if frames are not yet durable.
     d. [cache_mu] Mark every logical-dirty page frozen, swap the two files' state (fd, salt, index,
        frame bookkeeping) so p->wal stays the active handle, and set p->wal_frozen.
     e. renameat2(RENAME_EXCHANGE) so <db>.wal names the active file (cosmetic: recovery goes by salt).
  2. Encode ONLY the logical-dirty pages L plus the new meta into job.dw_buf in memory (when L is
     non-empty), then leave the EBR guard. Writers may replace frozen nodes from here on.
  3. 4-phase crash-safe flush (logical-only doublewrite):
     a. Flush WALF-backed dirty pages W (disjoint from L) to <db> via io_uring + fdatasync (no <db>.dw
        exists yet; WALF frames cover any torn page of W while L and Page 0 remain untouched).
     b. Persist job.dw_buf (ONLY L + new meta, stamped with db_id) to <db>.dw + RWF_DSYNC.
     c. Flush logical-dirty pages L from job.dw_buf to <db> via io_uring + fdatasync (on crash, <db>.dw
        heals L + new meta while W is already durable from step 3a).
     d. Write the Meta Page (rotation-time meta, checkpoint_epoch = frozen salt) + RWF_DSYNC.
  4. [cache_mu] Publish: checkpoint epoch/LSN, remap db_mmap, drop logical-dirty pages still marked
     frozen (pages dirtied again since stay dirty), clear the frozen WAL (p->wal_frozen = NULL).
  5. unlink(<db>.dw); truncate the frozen file, which becomes the spare.
  Readers resolve pages to the cache, then the active WAL, then the frozen WAL, then <db>. A frozen
  page never resolves to <db> while it is overwritten. While frozen logical-dirty pages exist,
  physical writes stay on the logical path, so WALF never follows WALL in a later epoch either.

Synchronous checkpoint (cbtree_checkpoint, transactions that cannot commit logically (§5.1), backup,
compaction, cache pressure; under
write_mu; cache_mu only in steps 1 and 5):
  0. Wait for a running background checkpoint to finish.
  1. [cache_mu] Snapshot the dirty set (active WAL, a frozen WAL left by a failed background run or
     by recovery, and logical_dirty).
  2-4. Doublewrite, flush, Meta Page (checkpoint_epoch = active salt) as above.
  5. [cache_mu] Publish meta, remap db_mmap, clear logical_dirty, shrink any No-Steal cache
     over-commit, clear the in-memory WAL index (wal_reset_mem: readers now resolve to <db>).
  6. Rewrite the WAL header with new salt = epoch + 1, truncate / keep prealloc, fsync (wal_reset_file).
  7. unlink(<db>.dw) + fsync(parent dir).
  Steps 2-4 run without cache_mu: write_mu freezes the WAL, the dirty set and the dirty nodes, and
  readers never read a page being overwritten (it resolves to the WAL index or to the pinned cache
  entry until step 5). A reader that took a WAL offset before step 5 gets a short read or a changed
  reset_seq and reloads under cache_mu.

Fail-stop: any failed fsync / RWF_DSYNC write (WAL, DB, DW, meta, `cbtree_sync()`, or post-compaction WAL reset) or DB page write poisons the handle (`wal->io_failed`). Every mutating API and checkpoint then returns CBTREE_ERR_IO before touching state, because a later fsync could falsely succeed after the kernel dropped dirty pages. Reads keep working; reopen to recover from the WAL. A rotation that fails after writing the spare header is fail-stop too: otherwise a later in-place reset could give both files the same salt.

Recovery on cbtree_open():
  1. Validate <db>.dw (magic, size and checksums). If Page 0 decodes, also check db_id
     (legacy 0 matches) and compare epochs.
     - Read-write: unlink invalid, foreign or older (dw_epoch < db_epoch) files without replay.
       Otherwise replay data pages + fdatasync, then Page 0 + fdatasync. Replay even on equal
       epochs: a failed fdatasync can leave the new Page 0 in the OS page cache.
       A replay write or fdatasync failure returns CBTREE_ERR_IO and keeps <db>.dw for retry.
       On success, unlink <db>.dw + fsync(parent dir). disable_sync skips the syncs.
     - Read-only: write nothing. Ignore invalid or foreign files and dw_epoch <= db_epoch;
       otherwise return CBTREE_ERR_READ_ONLY.
  2. Read Meta Page -> obtain checkpoint_epoch E, checkpoint_lsn, and random 32-bit db_id.
  3. Ignore (and on read-write open, truncate) any WAL file whose non-zero db_id differs from db_meta.db_id
     (protects restored cbtree_backup() copies from leftover uncheckpointed WALs).
     A header with bad magic or a bad CRC counts as no header. An intact header in either file with
     an unknown version or an unsupported page size returns CBTREE_ERR_CORRUPT_WAL instead, before
     either WAL is changed: the file may hold the only copy of commits.
  4. Classify matching WAL files by header salt, regardless of name: salt E+1 is the live WAL. A
     crash during a background checkpoint also leaves salt E+2 (the active file) next to it; then
     E+1 is the frozen WAL and both are replayed, E+1 first. Any non-empty WAL at salt >= E+2 without
     a matching frozen E+1 file is CBTREE_ERR_CORRUPT_WAL. Files with salt <= E are stale.
     After a failed Phase 4 writeback, Linux can leave epoch E cached but clean. A later
     fdatasync alone need not persist it. When either decoded matching header is stale,
     durable read-write recovery rewrites the metadata bytes read from Page 0 and calls
     fdatasync before changing either WAL (including trimming a tail), unless doublewrite
     replay already wrote and synced Page 0. A rewrite or sync failure returns CBTREE_ERR_IO
     with both WALs intact. Read-only and disable_sync opens skip this barrier.
  4. Scan each live WAL with its salt:
     - WALF frames: validate CRC32 & commit boundary; index latest physical page offsets (lookups
       try the E+2 index first).
     - WALL frames: validate CRC32 & LSN > checkpoint_lsn; replay logical KV batches into B+Tree
       (all E+1 batches, then E+2). The WAL ordering rule makes this exact: E+2 holds WALF frames
       only if E+1 holds no logical batch that dirtied pages.
     - Stop at first torn/corrupt/stale-salt frame and truncate the tail. A preallocated tail is
       not zeroed (that cost O(prealloc) on every open): frames with the current salt may still
       follow the stop point, so cbtree_open() runs one checkpoint, which moves to a new salt and
       makes the whole old tail permanently invalid (wal->stale_tail).
  5. With two live WALs, cbtree_open() runs one synchronous checkpoint (read-write) or keeps both
     overlaid in memory (read_only).
  WAL meta frames written while a background checkpoint ran carry an older checkpoint epoch, so the
  db file's epoch is authoritative.
  An empty <db> is a new database: its Meta Page is written before its WAL is used, so any
  <db>.wal / <db>.wal-old next to it was left by a deleted database. A read-write open truncates
  them without replay (there is no db_id to check them against); a read-only open returns
  CBTREE_ERR_CORRUPT_META.
```

Tests reach each crash point with a hidden hook (`cbtree_test_ckpt_hook`, stages: after rotation, before the meta write, after publish) that copies the files while writers keep running, then recover the copy.

---

## 6. `cbtree-redis` Frontend Design

`examples/redis_server.c` spawns `N` independent worker threads (`--threads N`), each binding a `SO_REUSEPORT` TCP listener on the same port and running its own Linux `epoll` instance:

- **Phase 1 (Drain):** Accept pending connections (`TCP_NODELAY`, `O_NONBLOCK`); read from all `EPOLLIN` sockets, stopping immediately on short reads (`nr < avail`) to avoid redundant `EAGAIN` syscalls.
- **Phase 2 (Parse & Coalesce):** Stream-parse RESP2 multibulk and inline commands across all ready connections. `MGET`/`RANGE`/`KEYS`/`EXISTS`/`PING` execute immediately without locks. Consecutive `SET key val` commands across all ready connections accumulate in a stack-allocated `WorkerBatch` (`WB_CAP = 512`) and commit together in one `cbtree_put_batch()` call. Consecutive `GET key` commands accumulate the same way in a separate GET queue and are answered by one `cbtree_get_batch_visit()` call, whose callback appends each reply straight into the owning connection's `wbuf` (no value copy). A `SET` flushes pending GETs first, a `GET` flushes pending SETs first, and any other command flushes both, so per-connection read-your-writes and reply ordering are unchanged. An exact-match parser for the common `*2\r\n$3\r\nGET\r\n$<n>\r\n<key>\r\n` frame skips the general RESP parser, and replies for values under 100 bytes are written with a single buffer reservation.
- **Phase 3 (Flush):** Compact each connection's `rbuf`, format bulk replies without `snprintf`, flush `wbuf`, and invoke `epoll_ctl(EPOLL_CTL_MOD)` only when `EPOLLOUT` interest changes. Adaptive brief polling (`timeout_ms = 0` for 64 idle ticks, then `50 ms`) minimizes `P=1` wakeup latency.

---

## 7. Public API & Configuration (`CbtreeOptions`)

`cbtree.h` exports 56 `cbtree_*` symbols (compiled with `-fvisibility=hidden` and explicit `CBTREE_API` exports) covering:
- **Lifecycle, Version & Defaults:** `cbtree_version`, `cbtree_options_default`, `cbtree_open` (with cross-process `flock()` exclusive/shared locking), `cbtree_close`.
- **Point & Batch Operations:** `cbtree_put`, `cbtree_put_batch`, `cbtree_get`, `cbtree_get_into` (returns `CBTREE_ERR_BUFFER_TOO_SMALL` on truncation), `cbtree_get_batch` (high-QD Linux `io_uring` `IORING_OP_READ` level-synchronous wave lookup), `cbtree_get_batch_visit` (zero-copy interleaved, prefetching lookup of cached keys with an in-order callback; see §4.6), `cbtree_exists`, `cbtree_delete`.
- **Mixed Atomic WriteBatch:** `cbtree_batch_new`, `cbtree_batch_put`, `cbtree_batch_delete`, `cbtree_batch_count`, `cbtree_batch_clear`, `cbtree_batch_commit` (single compact `WALL` logical WAL frame supporting both `PUT` and `DELETE`), `cbtree_batch_free`.
- **Bidirectional Pull Iterator & Callback Scans:** `cbtree_iter_new`, `cbtree_iter_seek_first`, `cbtree_iter_seek_last`, `cbtree_iter_seek`, `cbtree_iter_next`, `cbtree_iter_prev`, `cbtree_iter_valid`, `cbtree_iter_key`, `cbtree_iter_val`, `cbtree_iter_free`, plus `cbtree_scan` and `cbtree_prefix_scan`.
- **Explicit Transactions:** `cbtree_begin` (blocks on `write_mu`), `cbtree_try_begin` (non-blocking), `cbtree_tx_put`, `cbtree_tx_get`, `cbtree_tx_delete`, `cbtree_tx_scan`, `cbtree_tx_prefix_scan`, `cbtree_tx_commit`, `cbtree_tx_rollback`.
- **Maintenance & Observability:** `cbtree_checkpoint` (synchronous: waits for a background checkpoint, then flushes everything), `cbtree_sync` (waits for any active background checkpoint, `fdatasync`s active/frozen WALs and `<db>`, advances `durable_lsn`, and poisons the handle on I/O failure), `cbtree_backup` (atomic crash-consistent standalone copy; a read-only handle also copies the WAL(s), since it cannot checkpoint, and stale `<dst>.wal`/`.wal-old`/`.dw` files are removed; a destination whose file, `.tmp`, `.wal`, `.wal-old` or `.dw` name is the open database's own file or WAL, under any name, is refused with `CBTREE_ERR_INVALID_ARG`), `cbtree_compact` (online space reclamation & file shrinking), `cbtree_verify`, `cbtree_stats`, `cbtree_metrics` (wait-free runtime counters: cache misses/evictions, TinyLFU rejections, WAL sync count/total/max/EWMA ns, WAL bytes written, checkpoint/compact counts, and background fail-stop status), `cbtree_last_error` (returns first background/fail-stop `CbtreeStatus` and OS `errno`), `cbtree_wal_info` (snapshots both active and frozen WALs consistently under `cache_mu`), `cbtree_dump_tree`.

Key tuning knobs in `CbtreeOptions`:
- `page_size`: Page size in bytes (`256..65536`, power of 2, `0` => `4096` on create / auto-detect on reopen).
- `cache_size`: LRU page cache capacity in pages (default `256`).
- `auto_checkpoint_frames`: WAL frame threshold for automatic checkpointing (default `1000`).
- `disable_background_checkpoint`: Runs automatic checkpoints inline on the committing writer instead of on the background checkpointer thread (default `false`).
- `wal_prealloc_bytes`: WAL preallocation chunk in bytes (default `4 MiB`; each WAL file keeps at least one chunk on disk). `CBTREE_WAL_PREALLOC_NONE` grows the WAL by appending instead: smaller files, but every durable commit also journals the new file size (about 4× the `fdatasync` latency on ext4).
- `read_only`: Opens an existing DB read-only with a shared `flock(LOCK_SH | LOCK_NB)`; mutating APIs return `CBTREE_ERR_READ_ONLY` (default `false`). A WAL from a superseded epoch is ignored (neither overlaid nor replayed). If a valid `<db>.dw` newer than the meta exists (a checkpoint crashed mid-flush, so the file may hold torn pages), the open fails with `CBTREE_ERR_READ_ONLY`: open it read-write once to finish recovery. Two live WALs (a crash during a background checkpoint) are overlaid in memory.
- `disable_sync`: Skips `fdatasync` on commit (survives process `SIGKILL` via OS page cache, does not survive power loss; call `cbtree_sync()` to flush on demand; default `false`).
- `disable_pointer_swizzling`: Disables atomic pointer swizzling (diagnostic/testing flag; default `false`).

---

## 8. User-Facing API Limitations & Practical Constraints

Application developers integrating `cbtree` should be aware of the following remaining constraints:

### 8.1 Key & Value Constraints
- **Non-empty keys up to 512 bytes:** `key == NULL` or `key_len == 0` returns `CBTREE_ERR_KEY_EMPTY`. Maximum key length is `min((page_size - 32) / 4 - 16, 512)` (i.e., **512 bytes** at default 4 KiB pages, down to 40 bytes at 256-byte pages); larger keys return `CBTREE_ERR_KEY_TOO_LARGE`.
- **Fixed bytewise ordering:** Keys are strictly ordered by unsigned bytewise lexicographical order (`memcmp`). Custom comparators are not supported.
- **Values up to 1 GiB:** Empty values (`val_len == 0`) are valid. Maximum value size is `0x3FFFFFFF` (1 GiB - 1 B); larger values return `CBTREE_ERR_VALUE_TOO_LARGE`. Values exceeding half-page inline capacity (`4 + key_len + val_len > (page_size - 32) / 2`, ~2,032 B on 4 KiB pages) are stored in overflow page chains outside the hot leaf cache and incur extra `pread()` + CRC32 work on reads (one `pread` per contiguous run of up to 64 pages).

### 8.2 Read, Scan & Iterator Semantics
- **No multi-page MVCC snapshot isolation:** Point lookups (`cbtree_get` / `cbtree_get_into` / `cbtree_exists`) are linearizable. `cbtree_get_batch()` and `cbtree_get_batch_visit()` resolve each key independently at its own point in time (no cross-key snapshot); a `cbtree_get_batch_visit()` value pointer is valid only inside its callback, and the callback must not call mutating APIs on the same handle; with the default `mmap`, cache misses use optimistic read-through point reads, while `io_uring` cold-read waves run when `disable_mmap = true`. Multi-page traversals (`cbtree_scan`, `cbtree_prefix_scan`, and `CbtreeIter`) provide Read-Committed semantics rather than a frozen point-in-time MVCC snapshot across concurrent writes.
- **Iterator & callback lifetimes:** `CbtreeIter` is **not thread-safe** — create a separate iterator per thread. Pointers returned by `cbtree_iter_key()` / `cbtree_iter_val()` are invalidated by the next seek/next/prev call or `cbtree_iter_free()`, and all iterators must be freed before `cbtree_close()`. Likewise, `key` and `val` slices passed to `CbtreeScanCallback` are valid only for the duration of the callback invocation (copy them if retained). `cbtree_scan()` / `cbtree_prefix_scan()` release internal locks before invoking the callback (so nested reads or auto-commit writes inside the callback are safe), whereas `cbtree_tx_scan()` / `cbtree_tx_prefix_scan()` execute under `write_mu` and must not invoke auto-commit write APIs. Their callbacks may write through the same transaction (`cbtree_tx_put()` / `cbtree_tx_delete()`): such a write can change or free the transaction's private leaf under the scan, so the scan stops after that callback and restarts from the root just after the last key it delivered. It therefore sees the transaction's own changes (keys added after the current key are delivered, deleted keys are not) and delivers no key twice; a callback that keeps adding keys after the current one keeps the scan going.
- **Pure byte-slice KV model:** No built-in TTL/expiration, secondary indexes, compression, encryption, partial value updates, or atomic read-modify-write primitives (`CAS`/`INCR`); those must be layered on top via transactions or application locks (as in `cbtree-redis`).

### 8.3 Write, Transaction & Concurrency Constraints
- **Single-writer serialization & explicit transaction rules:** Mutating operations (`put`, `put_batch`, `batch_commit`, `delete`, `begin`, `compact`) serialize on `db->write_mu`. `cbtree_begin()` holds `write_mu` until `cbtree_tx_commit()` or `cbtree_tx_rollback()` (so concurrent writer threads block until the transaction finishes; use `cbtree_try_begin()` for non-blocking acquire). Do not call auto-commit write APIs on the same thread while holding an open `CbtreeTx` (would self-deadlock), and always commit/rollback on the same thread that called `cbtree_begin()`. If `cbtree_tx_put()` or `cbtree_tx_delete()` fails after validating its arguments (I/O error, OOM, corrupt page), the transaction is **poisoned/aborted** so partial mutations cannot be committed (`cbtree_tx_commit()` rolls it back and returns that error); argument validation errors leave the transaction usable.
- **Checkpoint lock scope:** Reads never wait for checkpoint I/O: a checkpoint holds `cache_mu` only to snapshot the dirty set and to publish its result (§5.3). Automatic checkpoints run on a background thread and hold `write_mu` only to rotate the WAL. A writer stalls only when it outruns the checkpointer (backpressure at 3/4 of the cache dirty, or 4x `auto_checkpoint_frames`). `cbtree_checkpoint`, backup and compaction still checkpoint synchronously, and so does an explicit transaction after logical writes that cannot commit as one logical record (overflow values, a log over 64 MiB, or pages beyond the No-Steal budget). The checkpoint's work now overlaps the writer instead of pausing it. With 4 readers and a writer at a fixed 100K puts/s (no fsync), measured reads dropped 10–20%; mean write latency fell 18–35% and p999 fell 80–90%. `disable_background_checkpoint` restores inline checkpoints.
- **Cache sizing vs. logical dirty set:** `cbtree_put_batch()` and `cbtree_batch_commit()` enforce the No-Steal invariant; batches whose size could exceed 75% of `cache_size` automatically route to the atomic `WALF` transactional path. As a last line of defence the cache never evicts an uncheckpointed logical dirty page: if every resident page is dirty (for example when replaying a WAL written with a larger `cache_size`), it temporarily over-commits beyond `cache_size` and shrinks back once pages become clean.
- **Durability failures are fail-stop:** after any WAL/DB/DW/meta write or fsync/dsync failure (including `cbtree_sync()` and post-compaction WAL reset), the handle rejects all mutating APIs and checkpoints with `CBTREE_ERR_IO` (see §5.3); reads keep working, and closing and reopening recovers from the last durable WAL prefix.
- **Close precondition:** Callers must drain all concurrent reader/writer threads, commit or rollback any active `CbtreeTx` (otherwise `cbtree_close()` returns `CBTREE_ERR_TX_ACTIVE`), and free all `CbtreeIter` handles before calling `cbtree_close()`.

### 8.4 Process, File, Recovery & Platform Constraints
- **Single-writer process exclusivity (`flock`):** `cbtree_open()` acquires a non-blocking `flock()` lock (`LOCK_EX` for read-write, `LOCK_SH` for `read_only = true`) and returns `CBTREE_ERR_LOCKED` on conflict. Multi-process concurrent read-write sharing of the same file is not supported (and `flock()` semantics are unreliable on remote network filesystems such as NFS); multiple processes may share read-only access concurrently on local filesystems.
- **Backup restore & database identity binding (`db_id`):** Every database receives a random non-zero 32-bit `db_id` stored in Page 0 (bytes `84..91`, CRC32-protected), WAL headers (bytes `24..27`), and `<db>.dw` headers (bytes `24..27`); `cbtree_backup()` stamps a fresh `db_id` onto standalone read-write copies. Restoring a `cbtree_backup()` file next to leftover uncheckpointed `.wal`/`.wal-old`/`.dw` files therefore detects the `db_id` mismatch and safely ignores/truncates the foreign sidecars rather than overlaying them. Exception: a leftover WAL whose header is intact but has an unknown format version or an unsupported page size makes the open fail with `CBTREE_ERR_CORRUPT_WAL` and is left unchanged, whatever its `db_id`. It may hold the only copy of commits, so open the database with the build that wrote it; remove the file only if it belongs to another database. If you manually restore a raw OS `cp` of `<db>` (same `db_id`), still delete any leftover `.wal`/`.wal-old`/`.dw` files before opening — any non-empty WAL `>= 2` epochs ahead without a matching frozen `E+1` WAL is deterministically rejected with `CBTREE_ERR_CORRUPT_WAL` instead of corrupting the tree. (Legacy files with `db_id == 0` remain backward compatible.)
- **Read-only recovery limitation:** `read_only = true` overlays up to two live WAL files in memory (including after a crash during background checkpointing), but refuses to open with `CBTREE_ERR_READ_ONLY` if a valid `<db>.dw` Doublewrite file newer than the meta page is present (indicating possible torn pages in `<db>`). Open read-write once to complete Doublewrite recovery.
- **Disk footprint & space reclamation:** On Linux, WAL preallocation defaults to `4 MiB` chunks per WAL file (`<db>.wal` and `<db>.wal-old` with background checkpointing enabled = up to ~8 MiB on disk even for small databases); opt out with `CBTREE_WAL_PREALLOC_NONE` or `disable_background_checkpoint`. Deleting keys returns pages to the internal free list for reuse rather than truncating `<db>` automatically; call `cbtree_compact()` to shrink the file on disk (temporarily requires free disk space for a rewritten copy of the live database).
- **Live thread limit, immutable page size & path length:** Within a single process, up to `CBTREE_EBR_MAX_SLOTS = 256` *simultaneously live* threads get private EBR slots (exiting threads automatically recycle their slot via `pthread_key_t`, and nested EBR entries such as `cbtree_get` inside a `cbtree_scan` callback are supported). Additional live threads remain safe, but while any of them is inside a read, memory reclamation pauses. `page_size` is fixed at database creation (reopening with a mismatched non-zero `page_size` returns `CBTREE_ERR_PAGE_SIZE_MISMATCH`; pass `0` or use `cbtree_options_default()` to auto-detect). `db_path` length is capped at **507 bytes** (`<db>.wal` must fit in 512 bytes). When `db_path` is a symlink, `cbtree_open()` names `<db>.wal`, `<db>.wal-old`, `<db>.dw` and the compaction target after the file it points to (`realpath()`, checked against the opened file's device and inode; it must fit the same limit), so every symlink to a database shares one WAL and compaction keeps the symlink. Hard links are not detected: open a hard-linked database through one name only.
- **Platform optimizations:** Core code is portable POSIX C11, while peak performance paths (`AVX2`, `PCLMULQDQ`, `io_uring`, `pwritev2(RWF_DSYNC)`, `fallocate`, `renameat2(RENAME_EXCHANGE)`, and `cbtree-redis`'s `epoll`/`SO_REUSEPORT`) target Linux x86-64.

