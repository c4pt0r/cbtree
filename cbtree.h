/*
 * cbtree.h — Single-header public API for cbtree, a disk-backed, concurrent
 * B+Tree key-value storage engine with Write-Ahead Logging (WAL).
 *
 * Features:
 *   - Page-based disk persistence with CRC32-IEEE (PCLMULQDQ / Slicing-by-8)
 *   - Physical page-image WAL with atomic commits, crash recovery, and safe checkpointing
 *   - Variable-length keys & arbitrary-length values (via overflow page chains)
 *   - Cacheline-aligned flat SoA nodes, per-node prefix stripping, 1-byte hash tags, AVX2 scan
 *   - Lock-free multi-core reads via RCU atomic pointer swizzling + 3-epoch reclamation (EBR)
 *   - Explicit atomic transactions (begin / commit / rollback) and free-page reclamation
 *   - Zero external dependencies (C11 + POSIX + pthreads)
 */

#ifndef CBTREE_H
#define CBTREE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Format & default tuning constants */
#define CBTREE_DEFAULT_PAGE_SIZE            4096U
#define CBTREE_MIN_PAGE_SIZE                256U
#define CBTREE_MAX_PAGE_SIZE                65536U
#define CBTREE_PAGE_HEADER_SIZE             32U
#define CBTREE_DEFAULT_CACHE_SIZE           256U
#define CBTREE_DEFAULT_AUTO_CHECKPOINT      1000
#define CBTREE_DEFAULT_UNDERFLOW_DIVISOR    4U
#define CBTREE_DEFAULT_LEAF_SLOT_HEADROOM   16U
#define CBTREE_DEFAULT_LEAF_ARENA_HEADROOM  1024U
#define CBTREE_DEFAULT_EBR_RECLAIM_THRESH   32U
#define CBTREE_MAX_KEY_LIMIT                512U
#define CBTREE_FORMAT_VERSION               1U
#define CBTREE_HEADROOM_ZERO                0xFFFFFFFFU
#define CBTREE_DEFAULT_WAL_PREALLOC         (4U * 1024U * 1024U)
#define CBTREE_WAL_PREALLOC_NONE            0xFFFFFFFFU

typedef uint64_t CbtreePageID;
#define CBTREE_META_PAGE_ID ((CbtreePageID)0)

typedef enum {
    CBTREE_OK = 0,
    CBTREE_ERR_NOT_FOUND = 1,
    CBTREE_ERR_KEY_EMPTY = 2,
    CBTREE_ERR_KEY_TOO_LARGE = 3,
    CBTREE_ERR_VALUE_TOO_LARGE = 4,
    CBTREE_ERR_CORRUPT_META = 5,
    CBTREE_ERR_CORRUPT_PAGE = 6,
    CBTREE_ERR_CORRUPT_WAL = 7,
    CBTREE_ERR_PAGE_SIZE_MISMATCH = 8,
    CBTREE_ERR_INVALID_ARG = 9,
    CBTREE_ERR_IO = 10,
    CBTREE_ERR_NOMEM = 11,
    CBTREE_ERR_TX_ACTIVE = 12,
    CBTREE_ERR_VERIFY = 13,
    CBTREE_ERR_LOCKED = 14,
    CBTREE_ERR_READ_ONLY = 15,
    CBTREE_ERR_BUFFER_TOO_SMALL = 16
} CbtreeStatus;

typedef enum {
    CBTREE_OP_INIT = 1,
    CBTREE_OP_PUT = 2,
    CBTREE_OP_DELETE = 3,
    CBTREE_OP_BATCH = 4
} CbtreeOpType;

/* Configuration and tuning knobs (0 / false selects recommended defaults). */
typedef struct {
    uint32_t page_size;              /* 0 => 4096 on create, auto-detect on reopen (256..65536) */
    uint32_t cache_size;             /* 0 => 256 pages in the LRU buffer pool */
    int auto_checkpoint_frames;      /* 0 => 1000 WAL frames; < 0 disables auto-checkpoint */
    bool disable_sync;               /* true => skip fsync on commit/checkpoint (for benchmarks) */

    /* Advanced tuning knobs */
    uint32_t underflow_divisor;      /* 0 => 4 (1/4 page); valid range 2..16 */
    uint32_t leaf_slot_headroom;     /* 0 => 16; CBTREE_HEADROOM_ZERO => 0; valid 0..256 */
    uint32_t leaf_arena_headroom;    /* 0 => 1024; CBTREE_HEADROOM_ZERO => 0; valid 0..16384 */
    uint32_t ebr_reclaim_threshold;  /* 0 => 32 retired nodes before advancing EBR epoch (1..4096) */
    uint32_t wal_prealloc_bytes;     /* 0 => 4 MiB chunks; CBTREE_WAL_PREALLOC_NONE => grow by appending (see below) */
    bool disable_pointer_swizzling;  /* true => disable direct parent->child pointer swizzling */
    bool disable_fast_put;           /* true => disable RCU CoW fast-path put */
    bool disable_mmap;               /* true => use pread instead of mmap for DB page reads */
    bool read_only;                  /* true => open existing DB read-only with shared flock() */
    bool disable_background_checkpoint; /* true => auto-checkpoints run inline on the committing writer */
} CbtreeOptions;

typedef struct {
    char db_path[512];
    char wal_path[512];
    uint32_t page_size;
    CbtreePageID root_page_id;
    uint64_t page_count;
    uint64_t free_page_count;
    uint64_t entry_count;
    int tree_height;
    uint64_t last_lsn;
    uint64_t checkpoint_lsn;
    uint64_t checkpoint_epoch;
    uint32_t wal_frames;
    uint32_t wal_dirty_pages;
    int64_t wal_file_bytes;
    int64_t db_file_bytes;
    uint32_t cache_entries;
    uint32_t cache_capacity;
} CbtreeStats;

typedef struct {
    uint64_t lsn;
    CbtreeOpType op;
    int64_t offset;
    CbtreePageID *pages;
    uint32_t page_count;
} CbtreeWALRecordSummary;

typedef struct {
    char path[512];
    int64_t file_size;
    int64_t valid_end_offset;
    uint64_t salt;
    uint32_t page_size;
    uint32_t committed_txns;
    uint32_t committed_frames;
    uint32_t dirty_page_count;
    CbtreeWALRecordSummary *txns;
    uint32_t txn_count;
} CbtreeWALInfo;

/* Scan callback: return true to continue scanning, false to stop early. */
typedef bool (*CbtreeScanCallback)(const uint8_t *key, size_t key_len,
                                   const uint8_t *val, size_t val_len,
                                   void *user_data);

typedef struct CbtreeDB CbtreeDB;
typedef struct CbtreeTx CbtreeTx;
typedef struct CbtreeWriteBatch CbtreeWriteBatch;
typedef struct CbtreeIter CbtreeIter;

/* Human-readable names & default options */
const char *cbtree_status_str(CbtreeStatus st);
const char *cbtree_op_str(CbtreeOpType op);
CbtreeOptions cbtree_options_default(void);

/* Database lifecycle */
CbtreeStatus cbtree_open(const char *db_path, const CbtreeOptions *opts, CbtreeDB **out_db);
CbtreeStatus cbtree_close(CbtreeDB *db);

/* Auto-commit thread-safe KV operations.
 * For all put APIs (put, put_batch, batch_put, tx_put), val may be NULL only when val_len == 0
 * (empty value); val == NULL with val_len > 0 returns CBTREE_ERR_INVALID_ARG with no effect. */
CbtreeStatus cbtree_put(CbtreeDB *db, const void *key, size_t key_len,
                        const void *val, size_t val_len);

/*
 * High-throughput atomic batch put using compact Logical WAL:
 *   - Writes all `count` KV pairs as one CRC32-protected logical WAL batch and
 *     flushes to disk via fdatasync (when !disable_sync) before returning CBTREE_OK.
 *   - Eliminates physical page WAL write amplification for 1M+ durable ops/sec on NVMe.
 */
CbtreeStatus cbtree_put_batch(CbtreeDB *db,
                              const void *const *keys, const size_t *key_lens,
                              const void *const *vals, const size_t *val_lens,
                              size_t count);

/* Lock-free read: allocates *out_val (caller must free()); appends a trailing NUL byte. */
CbtreeStatus cbtree_get(CbtreeDB *db, const void *key, size_t key_len,
                        uint8_t **out_val, size_t *out_len);

/* Lock-free zero-malloc read into caller-supplied buffer. Always sets *out_len if non-NULL.
 * Returns CBTREE_ERR_BUFFER_TOO_SMALL if buf_cap < actual value length (copies prefix up to buf_cap). */
CbtreeStatus cbtree_get_into(CbtreeDB *db, const void *key, size_t key_len,
                             void *buf, size_t buf_cap, size_t *out_len);

/*
 * High-throughput lock-free batch lookup with Linux io_uring QD=64 cold-read wave parallelism:
 *   - Hot/swizzled keys resolve immediately under one EBR guard.
 *   - Without the db mapping (disable_mmap), cold page misses across the batch are deduplicated
 *     and read concurrently via io_uring IORING_OP_READ (pread fallback), accelerating out-of-core
 *     random reads on NVMe. With the mapping, missed keys are answered as point reads.
 *   - Each key is answered at its own moment (no snapshot across keys), like cbtree_get.
 *   - For each i in [0, count), out_statuses[i] is set (CBTREE_OK / CBTREE_ERR_NOT_FOUND / err);
 *     when CBTREE_OK, out_vals[i] is caller-owned (free() by caller, NUL-terminated) and
 *     out_lens[i] holds the value length. Otherwise out_vals[i] = NULL, out_lens[i] = 0.
 */
CbtreeStatus cbtree_get_batch(CbtreeDB *db,
                              const void *const *keys, const size_t *key_lens,
                              size_t count,
                              uint8_t **out_vals, size_t *out_lens,
                              CbtreeStatus *out_statuses);

/*
 * Zero-copy, latency-hiding batch point lookup for hot (cached) data:
 *   - Interleaves up to 16 lookups at a time, issuing software prefetches for each lookup's next
 *     node header / slot / arena line before switching to another one, so the cache
 *     misses of independent keys overlap instead of serializing.
 *   - Calls `fn` exactly once per key, in index order 0..count-1, with that key's status
 *     (CBTREE_OK / CBTREE_ERR_NOT_FOUND / error). On CBTREE_OK `val` / `val_len` is the value;
 *     `val` is valid only for the duration of the callback (it may point into the page cache).
 *   - Each key is answered at its own moment (no snapshot across keys), like cbtree_get.
 *   - Keys not on the fully-cached fast path (uncached pages, overflow values) are answered by
 *     cbtree_get. `fn` must not call mutating cbtree functions on the same db.
 */
typedef void (*CbtreeGetVisitFn)(void *ud, size_t idx, CbtreeStatus st, const void *val, size_t val_len);
CbtreeStatus cbtree_get_batch_visit(CbtreeDB *db,
                                    const void *const *keys, const size_t *key_lens,
                                    size_t count, CbtreeGetVisitFn fn, void *ud);

/* Lock-free existence check without copying value bytes or reading overflow pages. */
CbtreeStatus cbtree_exists(CbtreeDB *db, const void *key, size_t key_len, bool *out_exists);

CbtreeStatus cbtree_delete(CbtreeDB *db, const void *key, size_t key_len, bool *out_deleted);

/* Mixed atomic WriteBatch (PUT + DELETE in one compact Logical WAL frame). */
CbtreeWriteBatch *cbtree_batch_new(void);
void cbtree_batch_clear(CbtreeWriteBatch *batch);
void cbtree_batch_free(CbtreeWriteBatch *batch);
CbtreeStatus cbtree_batch_put(CbtreeWriteBatch *batch, const void *key, size_t key_len,
                              const void *val, size_t val_len);
CbtreeStatus cbtree_batch_delete(CbtreeWriteBatch *batch, const void *key, size_t key_len);
size_t cbtree_batch_count(const CbtreeWriteBatch *batch);
CbtreeStatus cbtree_batch_commit(CbtreeDB *db, const CbtreeWriteBatch *batch);

/* Pull-based bidirectional iterator (Seek / Next / Prev, safe across concurrent writes). */
CbtreeIter *cbtree_iter_new(CbtreeDB *db);
void cbtree_iter_free(CbtreeIter *it);
CbtreeStatus cbtree_iter_seek_first(CbtreeIter *it);
CbtreeStatus cbtree_iter_seek_last(CbtreeIter *it);
CbtreeStatus cbtree_iter_seek(CbtreeIter *it, const void *key, size_t key_len);
CbtreeStatus cbtree_iter_next(CbtreeIter *it);
CbtreeStatus cbtree_iter_prev(CbtreeIter *it);
bool cbtree_iter_valid(const CbtreeIter *it);
const uint8_t *cbtree_iter_key(const CbtreeIter *it, size_t *out_len);
const uint8_t *cbtree_iter_val(const CbtreeIter *it, size_t *out_len);

/* Inclusive range scan [start, end] (pass NULL for open bound; limit == 0 => unlimited). */
CbtreeStatus cbtree_scan(CbtreeDB *db, const void *start, size_t start_len,
                         const void *end, size_t end_len, size_t limit,
                         CbtreeScanCallback cb, void *user_data);

CbtreeStatus cbtree_prefix_scan(CbtreeDB *db, const void *prefix, size_t prefix_len,
                                size_t limit, CbtreeScanCallback cb, void *user_data);

/* Maintenance, WAL inspection, backup, compaction, and full structural verification.
 * cbtree_checkpoint() is synchronous: it waits for a running background checkpoint, then flushes
 * everything, so the WAL is empty when it returns. cbtree_backup() returns CBTREE_ERR_INVALID_ARG
 * if dst_path (or its .tmp, .wal, .wal-old or .dw name) is the database's own file or WAL. */
CbtreeStatus cbtree_checkpoint(CbtreeDB *db);
CbtreeStatus cbtree_sync(CbtreeDB *db);
CbtreeStatus cbtree_backup(CbtreeDB *db, const char *dst_path);
CbtreeStatus cbtree_compact(CbtreeDB *db);
CbtreeStatus cbtree_stats(CbtreeDB *db, CbtreeStats *out_stats);
CbtreeStatus cbtree_wal_info(CbtreeDB *db, CbtreeWALInfo *out_info);
void cbtree_wal_info_free(CbtreeWALInfo *info);
CbtreeStatus cbtree_dump_tree(CbtreeDB *db, FILE *out);
CbtreeStatus cbtree_verify(CbtreeDB *db, char *err_buf, size_t err_buf_len);

/* Explicit atomic read-write transactions. If cbtree_tx_put/cbtree_tx_delete fail after their
 * arguments were accepted (I/O error, out of memory, corrupt page), the transaction may be
 * partly applied and is aborted: later calls return that error, and cbtree_tx_commit rolls it
 * back and returns it. Argument errors (empty/oversized key or value, or NULL val with
 * val_len > 0) leave it usable. A cbtree_tx_scan/cbtree_tx_prefix_scan callback may call
 * cbtree_tx_get/cbtree_tx_put/cbtree_tx_delete on the same transaction: after a put or delete,
 * the scan goes on after the last key it delivered and sees that change (keys added after that
 * key are delivered, deleted ones are not; no key is delivered twice). */
CbtreeStatus cbtree_begin(CbtreeDB *db, CbtreeTx **out_tx);
CbtreeStatus cbtree_try_begin(CbtreeDB *db, CbtreeTx **out_tx);
CbtreeStatus cbtree_tx_put(CbtreeTx *tx, const void *key, size_t key_len,
                           const void *val, size_t val_len);
CbtreeStatus cbtree_tx_get(CbtreeTx *tx, const void *key, size_t key_len,
                           uint8_t **out_val, size_t *out_len);
CbtreeStatus cbtree_tx_delete(CbtreeTx *tx, const void *key, size_t key_len,
                              bool *out_deleted);
CbtreeStatus cbtree_tx_scan(CbtreeTx *tx, const void *start, size_t start_len,
                            const void *end, size_t end_len, size_t limit,
                            CbtreeScanCallback cb, void *user_data);
CbtreeStatus cbtree_tx_prefix_scan(CbtreeTx *tx, const void *prefix, size_t prefix_len,
                                   size_t limit, CbtreeScanCallback cb, void *user_data);
CbtreeStatus cbtree_tx_commit(CbtreeTx *tx);
void cbtree_tx_rollback(CbtreeTx *tx);

/* Sizing & checksum utilities */
uint32_t cbtree_max_key_size(uint32_t page_size);
uint32_t cbtree_max_leaf_record_size(uint32_t page_size);
uint32_t cbtree_crc32(const void *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* CBTREE_H */
