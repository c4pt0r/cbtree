# cbtree Engineering Design Document

This document describes the internal data structures, on-disk file formats, concurrency protocols, crash-recovery state machine, and tuning interfaces of **`cbtree`** (`cbtree.h`, `cbtree.c`) and its RESP2 server example **`cbtree-redis`** (`examples/redis_server.c`).

---

## 1. Repository Layout & Build Artifacts

```text
cbtree/
├── cbtree.h                 # Single public C/C++ header (51 exported cbtree_* symbols)
├── cbtree.c                 # Amalgamated C11 implementation (zero third-party deps)
├── Makefile                 # Targets: lib, server, test, test-tsan, chaos, chaos-tsan, bench, proof
├── docs/
│   ├── design.md            # This engineering design specification
│   └── paper.md             # Architecture & experimental evaluation paper
├── examples/
│   ├── redis_server.c       # Multi-threaded RESP2 server (cbtree-redis)
│   ├── bench_cbtree.c       # Parameterized micro & durability benchmark
│   ├── test_cbtree.c        # 29 unit, crash, concurrency & API tests
│   └── chaos_cbtree.c       # 5 chaos fault-injection suites
└── proofs/
    └── CbtreeProofs.lean    # Lean 4.33.1 machine-checked safety proofs
```

---

## 2. On-Disk Storage Formats

A database at `<path>` consists of up to three files:
- `<path>`: Main fixed-size page file (page size configurable from `256 B` to `65536 B`, default `4096 B`).
- `<path>.wal`: Dual-mode Write-Ahead Log (`WALF` physical frames + `WALL` logical batches).
- `<path>.dw`: Transient Doublewrite file created during checkpoints and unlinked upon completion.

### 2.1 Common Page Header (32 Bytes)

Every page in `<path>` starts with a 32-byte header (`CBTREE_PAGE_HEADER_SIZE = 32`):

```text
Offset  Size  Field           Description
------  ----  --------------  ---------------------------------------------------------
0       1     page_type       1=META, 2=INTERNAL, 3=LEAF, 4=FREE, 5=OVERFLOW
1       1     flags           Reserved (0)
2       2     count/dlen      LEAF: num_entries; INTERNAL: num_keys; OVERFLOW: data_len
4       4     checksum        PCLMULQDQ IEEE CRC32 over full page (with [4..7] zeroed)
8       8     next/child0     LEAF/OVERFLOW/FREE: next_page; INTERNAL: leftmost child[0]
16      8     prev_page       LEAF: prev_page (doubly-linked leaf chain)
24      8     reserved        Reserved / alignment padding (0)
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

- **Salt-Epoch Binding:** Every WAL header and frame carries `salt = meta.checkpoint_epoch + 1`. Stale frames left over in a preallocated WAL file from earlier epochs fail the `salt` check and stop replay deterministically.
- **Extent Preallocation (`wal_prealloc_bytes`):** On open/reset, `fallocate` + zero-write converts the WAL file into allocated written extents so `fdatasync` does not trigger ext4 `jbd2` `i_size` metadata journaling.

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

### 3.2 Flat Leaf Slab Allocation & 512-Slot Slab Pool

Every cached read-only leaf is allocated in a single 64-byte-aligned block (`alloc_flat_leaf_with_mem`):

```text
[ BtNode (128B) | key_prefixes[cap] | BtLeafSlot[cap] | keys[cap] | vals[cap]
  | key_lens[cap] | val_lens[cap] | hash_tags[cap] | arena[arena_cap] ]
```

When a flat leaf is retired and later freed by EBR (`ebr_free_node_cb`), its slab is returned to `BtPager.slab_pool` (capacity `CBTREE_SLAB_POOL_CAP = 512`). Subsequent CoW clones (`bt_node_cow_flat_leaf`) pop a matching slab in O(1) LIFO order, avoiding `posix_memalign`/`free` contention.

### 3.3 `BtTxState` (Per-Transaction Staged Page Pool)

`BtTxState` maps modified `PageID -> BtNode *` using a 16-byte open-addressed slot (`BtTxSlot`). The first 64 slots (`inline_slots[64]`, 1 KB) live directly on the stack, eliminating heap allocation for single writes and medium batches (`<= 32` dirty leaves).

---

## 4. Concurrency Model & Memory Reclamation

### 4.1 Locking Hierarchy

To guarantee deadlock freedom, mutexes are strictly ordered:

```text
db->write_mu  (serializes all mutating transactions & checkpoints)
   └──> pager->cache_mu  (short critical sections: LRU, swizzle install, WAL index, EBR retire)
           └──> wal->sync_mu  (Group Commit leader election & fdatasync coordination)
```

Readers (`cbtree_get`, `cbtree_get_into`, `cbtree_scan`, `cbtree_prefix_scan`) **never acquire `write_mu`** and only acquire `cache_mu` on cache/swizzle misses.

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
- `bt_ebr_enter()`: loads `global_epoch` (`acquire`), stores to `slots[idx].epoch` with **`memory_order_seq_cst`** (prevents Store-Load reordering with subsequent pointer loads).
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

- **Single publish section:** `bt_tx_state_commit()` appends the WAL frames and publishes the new nodes in **one** `cache_mu` critical section, then bumps `publish_seq`. A reader that sees a FREE page while `publish_seq` is unchanged therefore found a corrupt tree, not a race.
- **Page-ID quarantine:** page IDs freed by a transaction are quarantined in the current EBR bucket only **after** the publish has unlinked the nodes referencing them (`pager_publish_done_locked`). They are never reused within the freeing transaction, and they become reusable once that bucket drains (two epoch advances). A reused ID can therefore never be observed by a reader that still holds an old leaf.
- **Retry everywhere:** `cbtree_get`/`get_into`/`exists` retry from the root; `cbtree_scan`/`prefix_scan` resume at the undelivered key, or strictly after the last passed key when the restart happens at a leaf boundary (`ScanResume.exclusive`); iterators repeat the step from their unchanged position, or re-seek to the key they had already moved to (`iter_step`). The private status never reaches API callers.

### 4.5 Compaction vs Lock-Free Readers (File Generation)

`cbtree_compact()` rewrites the tree into a new file in which every page ID changes, while lock-free readers may still hold nodes of the old file through EBR. Following an old node's child, `next_page`/`prev_page` or overflow ID into the new file would land on an unrelated page.

- **Generation stamp:** `BtPager.file_gen` (low 16 bits never 0) is stamped into `BtNode.file_gen` by `cache_put_owned()`. Tx-private nodes keep 0 and are exempt: only writers see them, and writers hold `write_mu`, which excludes compaction. The stamp fits in `BtNode`'s former padding (16 bits), so a reader would have to stay inside one operation across 65535 compactions to see a false match.
- **Checked under `cache_mu`:** every by-ID load taken from a node (`bt_pager_pin_child_mut`, `bt_pager_pin_next_leaf`, `bt_pager_pin_node_gen`, overflow reads) compares the source node's stamp with `file_gen` under `cache_mu` and returns `CBTREE_INTERNAL_RETRY` on mismatch. The lock-free overflow `pread` re-checks after the read and falls back to the locked path.
- **Swap order (under `cache_mu`):** bump `file_gen` -> publish the new `db_fd` -> evict all cached nodes -> reset the WAL -> bump `publish_seq`. Because stale stamps are only acted on under `cache_mu`, a reader that sees one also sees the `publish_seq` bump and re-descends instead of reporting corruption.
- **Old fd:** the replaced `db_fd` is not closed immediately: it is retired into the current EBR bucket (`fd_quarantine`) and closed when the bucket drains, so an overflow reader that already loaded it never `pread`s a recycled descriptor.
- **Cross-process lock:** the compacted file is opened and `flock`ed **before** `rename()`, so another process cannot lock the new inode in between.
- **Iterators** remember `leaf_gen`; a stale one skips the `leaf_id` fast path and re-seeks by key.

---

## 5. Write Paths, Group Commit & Crash Recovery

### 5.1 Single Write vs Batch Write

- **`cbtree_put()`**: Uses a swizzled fast path when the target leaf is flat and does not split (`bt_node_cow_flat_leaf` + `try_flat_leaf_put`), appending a compact `WALF` frame and publishing directly. Falls back to `BtTxState` for splits/overflows.
- **WAL ordering rule:** within one epoch, physical `WALF` frames must never follow logical `WALL` records, because recovery applies the WALF overlay first and then replays WALL. While logical dirty pages exist, `cbtree_put()` and `cbtree_delete()` therefore stay on the logical path (`cbtree_put_batch(…, 1)` / `logical_delete_locked`) instead of checkpointing. Only explicit transactions and overflow values (which need physical frames) checkpoint first.
- **`cbtree_put_batch()`**:
  1. If any value requires overflow pages, executes inside a single `cbtree_begin`/`cbtree_tx_commit` transaction.
  2. Otherwise, for `count > 512`, performs a stable 2-pass 16-bit radix sort on key prefixes (`items[0..511]` are stack-allocated for smaller batches).
  3. Acquires `write_mu`; triggers checkpoint if `logical_dirty_count + count >= 0.75 * cache.cap` (enforcing **No-Steal**).
  4. Applies all keys into a private `BtTxState` under a single hoisted `bt_ebr_enter/exit` guard using:
     - `cursor_leaf` O(1) fast path when the next key falls strictly inside the previous leaf's bounds;
     - swizzled descent + `bt_node_cow_flat_leaf` + `try_flat_leaf_put` (overwriting equal/smaller values in-place inside the private CoW copy);
     - `tx_unflatten_node` + `tree_put_ex` fallback only when a leaf splits.
  5. If the resulting dirty pages would exceed `cache.cap`, commits them as one physical `WALF` transaction instead (after a checkpoint if logical dirty pages exist). The integer parent hints stashed in `swizzle_parent` are cleared before nodes enter the cache.
  6. Otherwise appends a single `WALL` logical batch frame, then publishes dirty flat leaves zero-copy into the LRU cache (`bt_tx_state_publish_logical`), re-swizzling parents via integer `hint_parent_id` lookup, and records dirty IDs in `logical_dirty`.
  7. Releases `write_mu` and calls `bt_wal_wait_durable(wal, next_lsn)` if `!disable_sync`.

### 5.2 Adaptive WAL Group Commit (`bt_wal_wait_durable`)

When multiple threads wait for durability (`target_lsn > durable_lsn`):
- The first thread becomes the **Leader** (`sync_in_progress = true`); concurrent arrivals sleep on `sync_cv` as **Followers**.
- On multi-core bursts (`waiters > 0`), the Leader briefly yields to coalesce in-flight `write_mu` commits before issuing a single `fdatasync(wal->fd)`, then updates `durable_lsn = flush_target` and broadcasts `sync_cv`.
- When only 1 thread is active (`waiters == 0`), the Leader flushes immediately with **zero added delay**.

### 5.3 Checkpoint & Crash Recovery State Machine

```text
Checkpoint (under write_mu + cache_mu):
  1. Collect all dirty page IDs (wal->index U logical_dirty).
  2. Write dirty pages sequentially to <db>.dw + fdatasync(<db>.dw).
  3. Flush dirty pages to <db> in parallel via native io_uring (QD=64) + fdatasync(<db>).
  4. Encode & write Meta Page (checkpoint_epoch += 1, checkpoint_lsn = last_lsn) + RWF_DSYNC.
  5. Remap read-only db_mmap, clear logical_dirty, shrink any No-Steal cache over-commit, reset WAL with new salt = epoch + 1.
  6. unlink(<db>.dw) + fsync(parent dir).

Fail-stop: any failed fsync / RWF_DSYNC write (WAL, DB, DW, meta) or DB page write poisons the handle
(`wal->io_failed`). Every mutating API and checkpoint then returns CBTREE_ERR_IO before touching
state, because a later fsync could falsely succeed after the kernel dropped dirty pages. Reads keep
working; reopen to recover from the WAL.

Recovery on cbtree_open():
  1. If <db>.dw exists and has valid magic/checksum -> replay <db>.dw into <db> + fdatasync, unlink <db>.dw.
  2. Read Meta Page -> obtain checkpoint_epoch, checkpoint_lsn.
  3. Scan <db>.wal with expected salt = checkpoint_epoch + 1:
     - WALF frames: validate CRC32 & commit boundary; index latest physical page offsets.
     - WALL frames: validate CRC32 & LSN > checkpoint_lsn; replay logical KV batches into B+Tree.
     - Stop at first torn/corrupt/stale-salt frame and truncate/zero tail.
```

---

## 6. `cbtree-redis` Frontend Design

`examples/redis_server.c` spawns `N` independent worker threads (`--threads N`), each binding a `SO_REUSEPORT` TCP listener on the same port and running its own Linux `epoll` instance:

- **Phase 1 (Drain):** Accept pending connections (`TCP_NODELAY`, `O_NONBLOCK`); read from all `EPOLLIN` sockets, stopping immediately on short reads (`nr < avail`) to avoid redundant `EAGAIN` syscalls.
- **Phase 2 (Parse & Coalesce):** Stream-parse RESP2 multibulk and inline commands across all ready connections. `GET`/`MGET`/`RANGE`/`KEYS`/`EXISTS`/`PING` execute immediately without locks. Consecutive `SET key val` commands across all ready connections accumulate in a stack-allocated `WorkerBatch` (`WB_CAP = 512`) and commit together in one `cbtree_put_batch()` call. Any non-`SET` command flushes `WorkerBatch` first to preserve strict per-connection reply ordering.
- **Phase 3 (Flush):** Compact each connection's `rbuf`, format bulk replies without `snprintf`, flush `wbuf`, and invoke `epoll_ctl(EPOLL_CTL_MOD)` only when `EPOLLOUT` interest changes. Adaptive brief polling (`timeout_ms = 0` for 64 idle ticks, then `50 ms`) minimizes `P=1` wakeup latency.

---

## 7. Public API & Configuration (`CbtreeOptions`)

`cbtree.h` exports 51 `cbtree_*` symbols covering:
- **Lifecycle & Defaults:** `cbtree_options_default`, `cbtree_open` (with cross-process `flock()` exclusive/shared locking), `cbtree_close`.
- **Point Operations:** `cbtree_put`, `cbtree_put_batch`, `cbtree_get`, `cbtree_get_into` (returns `CBTREE_ERR_BUFFER_TOO_SMALL` on truncation), `cbtree_exists`, `cbtree_delete`.
- **Mixed Atomic WriteBatch:** `cbtree_batch_new`, `cbtree_batch_put`, `cbtree_batch_delete`, `cbtree_batch_count`, `cbtree_batch_clear`, `cbtree_batch_commit` (single compact `WALL` logical WAL frame supporting both `PUT` and `DELETE`), `cbtree_batch_free`.
- **Bidirectional Pull Iterator & Callback Scans:** `cbtree_iter_new`, `cbtree_iter_seek_first`, `cbtree_iter_seek_last`, `cbtree_iter_seek`, `cbtree_iter_next`, `cbtree_iter_prev`, `cbtree_iter_valid`, `cbtree_iter_key`, `cbtree_iter_val`, `cbtree_iter_free`, plus `cbtree_scan` and `cbtree_prefix_scan`.
- **Explicit Transactions:** `cbtree_begin` (blocks on `write_mu`), `cbtree_try_begin` (non-blocking), `cbtree_tx_put`, `cbtree_tx_get`, `cbtree_tx_delete`, `cbtree_tx_scan`, `cbtree_tx_prefix_scan`, `cbtree_tx_commit`, `cbtree_tx_rollback`.
- **Maintenance & Operations:** `cbtree_checkpoint`, `cbtree_sync`, `cbtree_backup` (atomic crash-consistent standalone copy; a read-only handle also copies the WAL, since it cannot checkpoint, and stale `<dst>.wal`/`.dw` files are removed), `cbtree_compact` (online space reclamation & file shrinking), `cbtree_verify`, `cbtree_stats`, `cbtree_wal_info`, `cbtree_dump_tree`.

Key tuning knobs in `CbtreeOptions`:
- `page_size`: Page size in bytes (`256..65536`, power of 2, `0` => `4096` on create / auto-detect on reopen).
- `cache_size`: LRU page cache capacity in pages (default `256`).
- `auto_checkpoint_frames`: WAL frame threshold for automatic checkpointing (default `1000`).
- `wal_prealloc_bytes`: Preallocated WAL extent size in bytes (e.g., `32 MiB`–`64 MiB` for optimal NVMe `--sync` latency).
- `read_only`: Opens an existing DB read-only with a shared `flock(LOCK_SH | LOCK_NB)`; mutating APIs return `CBTREE_ERR_READ_ONLY` (default `false`).
- `disable_sync`: Skips `fdatasync` on commit (survives process `SIGKILL` via OS page cache, does not survive power loss; call `cbtree_sync()` to flush on demand; default `false`).
- `disable_pointer_swizzling`: Disables atomic pointer swizzling (diagnostic/testing flag; default `false`).

---

## 8. User-Facing API Limitations & Practical Constraints

Application developers integrating `cbtree` should be aware of the following remaining constraints:

### 8.1 Key & Value Constraints
- **Non-empty keys up to 512 bytes:** `key == NULL` or `key_len == 0` returns `CBTREE_ERR_KEY_EMPTY`. Maximum key length is `min((page_size - 32) / 4 - 16, 512)` (i.e., **512 bytes** at default 4 KiB pages, down to 40 bytes at 256-byte pages); larger keys return `CBTREE_ERR_KEY_TOO_LARGE`.
- **Fixed bytewise ordering:** Keys are strictly ordered by unsigned bytewise lexicographical order (`memcmp`). Custom comparators are not supported.
- **Values up to 1 GiB:** Empty values (`val_len == 0`) are valid. Maximum value size is `0x3FFFFFFF` (1 GiB - 1 B); larger values return `CBTREE_ERR_VALUE_TOO_LARGE`. Values exceeding half-page inline capacity (`4 + key_len + val_len > (page_size - 32) / 2`, ~2,032 B on 4 KiB pages) are stored in overflow page chains outside the hot leaf cache and incur extra `pread()` + CRC32 work on reads.

### 8.2 Read & Scan Semantics
- **No multi-page MVCC snapshot isolation:** Point lookups (`cbtree_get` / `cbtree_get_into` / `cbtree_exists`) are linearizable. Multi-page traversals (`cbtree_scan` and `CbtreeIter`) provide Read-Committed semantics rather than a frozen point-in-time MVCC snapshot across concurrent writes.
- **Pure byte-slice KV model:** No built-in TTL/expiration, secondary indexes, partial value updates, or atomic read-modify-write primitives (`CAS`/`INCR`); those must be layered on top via transactions or application locks (as in `cbtree-redis`).

### 8.3 Write & Concurrency Constraints
- **Single-writer serialization & explicit transaction rules:** Mutating operations (`put`, `put_batch`, `batch_commit`, `delete`, `begin`, `compact`) serialize on `db->write_mu`. `cbtree_begin()` holds `write_mu` until `cbtree_tx_commit()` or `cbtree_tx_rollback()` (so concurrent writer threads block until the transaction finishes; use `cbtree_try_begin()` for non-blocking acquire). Do not call auto-commit write APIs on the same thread while holding an open `CbtreeTx` (would self-deadlock), and always commit/rollback on the same thread that called `cbtree_begin()`.
- **Checkpoint lock scope:** Cached/swizzled reads remain lock-free during `fdatasync` and checkpoints, whereas cache misses and overflow page reads briefly acquire `cache_mu` and will wait while an active checkpoint holds `cache_mu`.
- **Cache sizing vs. logical dirty set:** `cbtree_put_batch()` and `cbtree_batch_commit()` enforce the No-Steal invariant; batches whose size could exceed 75% of `cache_size` automatically route to the atomic `WALF` transactional path. As a last line of defence the cache never evicts an uncheckpointed logical dirty page: if every resident page is dirty (for example when replaying a WAL written with a larger `cache_size`), it temporarily over-commits beyond `cache_size` and shrinks back once pages become clean.
- **Durability failures are fail-stop:** after any fsync/dsync failure the handle rejects all writes with `CBTREE_ERR_IO` (see §5.3); close and reopen to recover.

### 8.4 Process, File & Platform Constraints
- **Single-writer process exclusivity (`flock`):** `cbtree_open()` acquires a non-blocking `flock()` lock (`LOCK_EX` for read-write, `LOCK_SH` for `read_only = true`) and returns `CBTREE_ERR_LOCKED` on conflict. Multi-process concurrent read-write sharing of the same file is not supported; multiple processes may share read-only access concurrently.
- **Live thread limit & immutable page size:** Within a single process, up to `CBTREE_EBR_MAX_SLOTS = 256` *simultaneously live* threads get private EBR slots (exiting threads automatically recycle their slot via `pthread_key_t`, and nested EBR entries such as `cbtree_get` inside a `cbtree_scan` callback are supported). Additional live threads remain safe, but while any of them is inside a read, memory reclamation pauses. `page_size` is fixed at database creation (reopening with a mismatched non-zero `page_size` returns `CBTREE_ERR_PAGE_SIZE_MISMATCH`; pass `0` or use `cbtree_options_default()` to auto-detect). File paths are capped at 512 bytes.
- **Platform optimizations:** Core code is portable POSIX C11, while peak performance paths (`AVX2`, `PCLMULQDQ`, `io_uring`, `pwritev2(RWF_DSYNC)`, `fallocate`, and `cbtree-redis`'s `epoll`/`SO_REUSEPORT`) target Linux x86-64.

