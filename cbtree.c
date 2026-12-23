/*
 * cbtree.c — Amalgamated single-file implementation of cbtree.
 *
 * Disk-backed, concurrent B+Tree key-value storage engine with:
 *   - Hardware-accelerated IEEE CRC32 (PCLMULQDQ / Slicing-by-8 fallback)
 *   - 64B cacheline-isolated 3-Epoch Memory Reclamation (EBR)
 *   - Physical page-image Write-Ahead Log (WAL) with crash recovery
 *   - Single-allocation flat SoA B+Tree nodes with per-node prefix stripping,
 *     1-byte hash tags, AVX2 SIMD scan, and RCU atomic pointer swizzling
 *   - Overflow page chains for arbitrary-length values
 *
 * Build static library:
 *   gcc -std=c11 -Wall -Wextra -Werror -O2 -mavx2 -mpclmul -msse4.1 -pthread -fPIC -c cbtree.c -o cbtree.o
 *   ar rcs libcbtree.a cbtree.o
 *
 * Zero external dependencies (C11 + POSIX + pthreads).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "cbtree.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdalign.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/io_uring.h>
#include <linux/membarrier.h>
#include <sys/syscall.h>
#define CBTREE_HAVE_LINUX_NVME 1
#if defined(SYS_membarrier) && !defined(__SANITIZE_THREAD__)
#define CBTREE_HAVE_MEMBARRIER 1
#else
#define CBTREE_HAVE_MEMBARRIER 0
#endif
#else
#define CBTREE_HAVE_LINUX_NVME 0
#define CBTREE_HAVE_MEMBARRIER 0
#endif

#if defined(__APPLE__)
static inline int bt_macos_fdatasync(int fd) {
    return fsync(fd);
}
#define fdatasync(fd) bt_macos_fdatasync(fd)
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__PCLMUL__) && defined(__SSE4_1__)
#include <smmintrin.h>
#include <wmmintrin.h>
#define CBTREE_HAVE_PCLMUL 1
#else
#define CBTREE_HAVE_PCLMUL 0
#endif
#if CBTREE_HAVE_PCLMUL && defined(__AVX2__) && defined(__AVX512F__) && defined(__VPCLMULQDQ__)
#define CBTREE_HAVE_VPCLMUL 1
#else
#define CBTREE_HAVE_VPCLMUL 0
#endif


/* ==========================================================================
 * Section 1: Low-Level Utilities, Alignment & Prefix Helpers
 * ========================================================================== */



#define CBTREE_CACHELINE_SIZE 64U

#if defined(__GNUC__) || defined(__clang__)
#define CBTREE_LIKELY(x) __builtin_expect(!!(x), 1)
#define CBTREE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define CBTREE_PREFETCH_R(addr) __builtin_prefetch((addr), 0, 3)
/* For tiny helpers on the hottest paths: GCC's `inline` heuristics otherwise drop them out of
 * line as unrelated code changes the number of call sites (a measurable loss in key compares). */
#define CBTREE_ALWAYS_INLINE inline __attribute__((always_inline))
#define CBTREE_NOINLINE __attribute__((noinline)) /* keeps cold paths out of hot loops */
#if defined(__x86_64__) || defined(__i386__)
#define CBTREE_CPU_RELAX() __builtin_ia32_pause()
#elif defined(__aarch64__)
#define CBTREE_CPU_RELAX() __asm__ __volatile__("yield" ::: "memory")
#else
#define CBTREE_CPU_RELAX() ((void)0)
#endif
#else
#define CBTREE_LIKELY(x) (x)
#define CBTREE_UNLIKELY(x) (x)
#define CBTREE_PREFETCH_R(addr) ((void)(addr))
#define CBTREE_ALWAYS_INLINE inline
#define CBTREE_NOINLINE
#define CBTREE_CPU_RELAX() ((void)0)
#endif

static const uint8_t g_zero_page[4096];

static inline void *bt_alloc_aligned64(size_t size) {
    if (size == 0) size = CBTREE_CACHELINE_SIZE;
    size_t aligned = (size + (CBTREE_CACHELINE_SIZE - 1U)) & ~(size_t)(CBTREE_CACHELINE_SIZE - 1U);
    void *ptr = NULL;
    if (posix_memalign(&ptr, CBTREE_CACHELINE_SIZE, aligned) != 0) {
        return NULL;
    }
    return ptr;
}

static inline void *bt_calloc_aligned64(size_t size) {
    void *ptr = bt_alloc_aligned64(size);
    if (ptr) {
        size_t aligned = (size + (CBTREE_CACHELINE_SIZE - 1U)) & ~(size_t)(CBTREE_CACHELINE_SIZE - 1U);
        memset(ptr, 0, aligned);
    }
    return ptr;
}

/*
 * Packs up to the first 4 bytes of `key` in big-endian order into a uint32_t.
 * Preserves lexicographical order strictly (16 keys fit in ONE 64B cacheline!):
 *   prefix(a) < prefix(b)  ==>  a < b
 *   prefix(a) > prefix(b)  ==>  a > b
 *   prefix(a) == prefix(b) ==>  fall back to remaining byte comparison.
 */
static inline uint32_t bt_key_prefix(const uint8_t *key, size_t len) {
    if (CBTREE_LIKELY(len >= 4)) {
        uint32_t v;
        memcpy(&v, key, 4);
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        return __builtin_bswap32(v);
#else
        return v;
#endif
    }
    uint32_t v = 0;
    for (size_t i = 0; i < len; i++) {
        v |= ((uint32_t)key[i]) << (24U - (uint32_t)i * 8U);
    }
    return v;
}

/* Extracts the 4-byte big-endian key window starting at byte offset `off`. */
static inline uint32_t bt_key_prefix_at(const uint8_t *key, size_t len, size_t off) {
    if (off >= len) return 0;
    return bt_key_prefix(key + off, len - off);
}

static inline uint8_t bt_key_hash_tag(const uint8_t *key, size_t len) {
    if (len == 0) return 0;
    uint32_t h = (uint32_t)len * 2654435761U;
    h ^= (uint32_t)key[len - 1] * 2246822519U;
    h ^= (uint32_t)key[len >> 1] * 3266489917U;
    return (uint8_t)(h ^ (h >> 16) ^ (h >> 8));
}

static inline uint16_t bt_common_prefix_len(const uint8_t *a, size_t alen,
                                            const uint8_t *b, size_t blen) {
    size_t lim = alen < blen ? alen : blen;
    size_t i = 0;
    while (i + 8 <= lim) {
        uint64_t va, vb;
        memcpy(&va, a + i, 8);
        memcpy(&vb, b + i, 8);
        if (va != vb) break;
        i += 8;
    }
    while (i < lim && a[i] == b[i]) {
        i++;
    }
    return (uint16_t)i;
}

static inline void bt_put_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static inline uint16_t bt_get_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline void bt_put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static inline uint32_t bt_get_u32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline void bt_put_u64(uint8_t *p, uint64_t v) {
    p[0] = (uint8_t)(v & 0xFFULL);
    p[1] = (uint8_t)((v >> 8) & 0xFFULL);
    p[2] = (uint8_t)((v >> 16) & 0xFFULL);
    p[3] = (uint8_t)((v >> 24) & 0xFFULL);
    p[4] = (uint8_t)((v >> 32) & 0xFFULL);
    p[5] = (uint8_t)((v >> 40) & 0xFFULL);
    p[6] = (uint8_t)((v >> 48) & 0xFFULL);
    p[7] = (uint8_t)((v >> 56) & 0xFFULL);
}

static inline uint64_t bt_get_u64(const uint8_t *p) {
    return (uint64_t)p[0] |
           ((uint64_t)p[1] << 8) |
           ((uint64_t)p[2] << 16) |
           ((uint64_t)p[3] << 24) |
           ((uint64_t)p[4] << 32) |
           ((uint64_t)p[5] << 40) |
           ((uint64_t)p[6] << 48) |
           ((uint64_t)p[7] << 56);
}

static CBTREE_ALWAYS_INLINE int bt_bytes_cmp(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen) {
    size_t min_len = alen < blen ? alen : blen;
    if (min_len > 0) {
        int c = memcmp(a, b, min_len);
        if (c != 0) {
            return c;
        }
    }
    if (alen < blen) return -1;
    if (alen > blen) return 1;
    return 0;
}

static inline ssize_t bt_pread_full(int fd, void *buf, size_t count, off_t offset) {
    uint8_t *p = (uint8_t *)buf;
    size_t total = 0;
    while (total < count) {
        ssize_t n = pread(fd, p + total, count - total, offset + (off_t)total);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) {
            break; /* EOF */
        }
        total += (size_t)n;
    }
    return (ssize_t)total;
}

static inline int bt_pwrite_full(int fd, const void *buf, size_t count, off_t offset) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t total = 0;
    while (total < count) {
        ssize_t n = pwrite(fd, p + total, count - total, offset + (off_t)total);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) {
            return -1;
        }
        total += (size_t)n;
    }
    return 0;
}

/* Single-syscall pwrite + fdatasync on Linux NVMe via pwritev2(RWF_DSYNC), with safe fallback. */
static inline int bt_pwrite_dsync(int fd, const void *buf, size_t count, off_t offset) {
#if CBTREE_HAVE_LINUX_NVME && defined(RWF_DSYNC)
    const uint8_t *p = (const uint8_t *)buf;
    size_t total = 0;
    while (total < count) {
        struct iovec iov = { .iov_base = (void *)(p + total), .iov_len = count - total };
        ssize_t n = pwritev2(fd, &iov, 1, offset + (off_t)total, RWF_DSYNC);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EOPNOTSUPP || errno == EINVAL || errno == ENOSYS) {
                if (bt_pwrite_full(fd, p + total, count - total, offset + (off_t)total) != 0) return -1;
                return fdatasync(fd);
            }
            return -1;
        }
        if (n == 0) return -1;
        total += (size_t)n;
    }
    return 0;
#else
    if (bt_pwrite_full(fd, buf, count, offset) != 0) return -1;
    return fdatasync(fd);
#endif
}

/* Seqlock write side (caller holds the mutex the sequence belongs to): the sequence is odd from
 * enter to exit. Fields optimistic readers load are stored with release semantics inside the
 * section (so the odd value is visible before any of them) and loaded with acquire semantics (so
 * the reader's closing sequence load cannot pass them): no fences, which TSan does not model. A
 * reader that saw the same even value before and after its loads raced with no holder. */
static inline void cache_seq_enter(_Atomic uint64_t *seq) {
    atomic_store_explicit(seq, atomic_load_explicit(seq, memory_order_relaxed) + 1, memory_order_relaxed);
}

static inline void cache_seq_exit(_Atomic uint64_t *seq) {
    atomic_store_explicit(seq, atomic_load_explicit(seq, memory_order_relaxed) + 1, memory_order_release);
}

/* ==================== Native Linux io_uring (Zero-Dependency) ==================== */
#if CBTREE_HAVE_LINUX_NVME
typedef struct {
    int ring_fd;
    void *sq_ring;
    size_t sq_ring_sz;
    struct io_uring_sqe *sqes;
    size_t sqes_sz;
    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_mask;
    uint32_t *sq_array;
    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_mask;
    struct io_uring_cqe *cqes;
    uint32_t entries;
    bool ready;
} BtIoUring;

static bool bt_uring_init(BtIoUring *u, uint32_t entries) {
    memset(u, 0, sizeof(*u));
    u->ring_fd = -1;
    if (getenv("CBTREE_DISABLE_URING")) return false;
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    int fd = (int)syscall(__NR_io_uring_setup, entries, &params);
    if (fd < 0) return false;
    if (!(params.features & IORING_FEAT_SINGLE_MMAP)) {
        close(fd);
        return false;
    }

    size_t sq_sz = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
    size_t cq_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    size_t ring_sz = sq_sz > cq_sz ? sq_sz : cq_sz;
    void *ring = mmap(NULL, ring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    if (ring == MAP_FAILED) {
        close(fd);
        return false;
    }
    size_t sqes_sz = params.sq_entries * sizeof(struct io_uring_sqe);
    struct io_uring_sqe *sqes = mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE,
                                     MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        munmap(ring, ring_sz);
        close(fd);
        return false;
    }

    uint8_t *base = (uint8_t *)ring;
    u->ring_fd = fd;
    u->sq_ring = ring;
    u->sq_ring_sz = ring_sz;
    u->sqes = sqes;
    u->sqes_sz = sqes_sz;
    u->sq_head = (uint32_t *)(base + params.sq_off.head);
    u->sq_tail = (uint32_t *)(base + params.sq_off.tail);
    u->sq_mask = (uint32_t *)(base + params.sq_off.ring_mask);
    u->sq_array = (uint32_t *)(base + params.sq_off.array);
    u->cq_head = (uint32_t *)(base + params.cq_off.head);
    u->cq_tail = (uint32_t *)(base + params.cq_off.tail);
    u->cq_mask = (uint32_t *)(base + params.cq_off.ring_mask);
    u->cqes = (struct io_uring_cqe *)(base + params.cq_off.cqes);
    u->entries = params.sq_entries;
    u->ready = true;
    return true;
}

static void bt_uring_destroy(BtIoUring *u) {
    if (!u || !u->ready) return;
    munmap(u->sqes, u->sqes_sz);
    munmap(u->sq_ring, u->sq_ring_sz);
    close(u->ring_fd);
    memset(u, 0, sizeof(*u));
    u->ring_fd = -1;
}

/* Submits `count` queued IORING_OP_WRITE SQEs (whose user_data carries the expected byte length)
 * and waits for their completions. Returns 0 when every write completed with its full length.
 * Sets *out_ring_err on any io_uring_enter failure (unsubmitted SQEs or unreaped CQEs may remain,
 * so the caller must destroy the ring); sets *out_in_flight to the number of submitted writes whose
 * CQEs could not be reaped (their staging buffer must not be reused or freed). */
static int bt_uring_submit_and_wait(BtIoUring *u, uint32_t count,
                                    uint32_t *out_in_flight, bool *out_ring_err) {
    *out_in_flight = 0;
    *out_ring_err = false;
    if (count == 0) return 0;
    uint32_t submitted = 0;
    bool ring_err = false;
    int err_no = 0;
    while (submitted < count) {
        long r = syscall(__NR_io_uring_enter, u->ring_fd, count - submitted,
                         count - submitted, IORING_ENTER_GETEVENTS, NULL, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            if (r == 0) errno = EIO;
            err_no = errno;
            ring_err = true;
            break;
        }
        submitted += (uint32_t)r;
    }
    int status = 0;
    uint32_t reaped = 0;
    uint32_t head = atomic_load_explicit((_Atomic uint32_t *)u->cq_head, memory_order_relaxed);
    while (reaped < submitted) {
        uint32_t tail = atomic_load_explicit((_Atomic uint32_t *)u->cq_tail, memory_order_acquire);
        if (head == tail) {
            long r = syscall(__NR_io_uring_enter, u->ring_fd, 0, submitted - reaped,
                             IORING_ENTER_GETEVENTS, NULL, 0);
            if (r < 0 && errno != EINTR) {
                if (err_no == 0) err_no = errno;
                ring_err = true;
                break;
            }
            continue;
        }
        while (head != tail && reaped < submitted) {
            struct io_uring_cqe *cqe = &u->cqes[head & *u->cq_mask];
            /* Strict check: reject both negative errors and partial/short writes. */
            if (cqe->res < 0 || (uint64_t)cqe->res != cqe->user_data) {
                if (err_no == 0) err_no = cqe->res < 0 ? -cqe->res : EIO;
                status = -1;
            }
            head++;
            reaped++;
        }
        atomic_store_explicit((_Atomic uint32_t *)u->cq_head, head, memory_order_release);
    }
    *out_in_flight = submitted - reaped;
    *out_ring_err = ring_err;
    if (ring_err || status != 0) {
        errno = err_no ? err_no : EIO;
        return -1;
    }
    return 0;
}

/* Submits `count` queued IORING_OP_READ SQEs (whose user_data carries caller index 0..max_idx-1)
 * and waits for them, recording each CQE's byte result in `out_res[idx]`. Returns 0 when every read
 * completed. On -1 the ring is unusable (unsubmitted SQEs stay queued in it): the caller must
 * destroy it, and when *out_in_flight > 0 some reads may still land in their buffers, which must
 * then never be reused or freed. */
static int bt_uring_submit_reads(BtIoUring *u, uint32_t count, int *out_res, size_t max_idx,
                                 uint32_t *out_in_flight) {
    *out_in_flight = 0;
    if (count == 0) return 0;
    uint32_t submitted = 0;
    bool failed = false;
    while (submitted < count) {
        long r = syscall(__NR_io_uring_enter, u->ring_fd, count - submitted,
                         count - submitted, IORING_ENTER_GETEVENTS, NULL, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            failed = true;
            break;
        }
        submitted += (uint32_t)r;
    }
    uint32_t reaped = 0;
    uint32_t head = atomic_load_explicit((_Atomic uint32_t *)u->cq_head, memory_order_relaxed);
    while (reaped < submitted) {
        uint32_t tail = atomic_load_explicit((_Atomic uint32_t *)u->cq_tail, memory_order_acquire);
        if (head == tail) {
            long r = syscall(__NR_io_uring_enter, u->ring_fd, 0, submitted - reaped,
                             IORING_ENTER_GETEVENTS, NULL, 0);
            if (r < 0 && errno != EINTR) {
                failed = true;
                break;
            }
            continue;
        }
        while (head != tail && reaped < submitted) {
            struct io_uring_cqe *cqe = &u->cqes[head & *u->cq_mask];
            if (cqe->user_data < max_idx) {
                out_res[cqe->user_data] = cqe->res;
            }
            head++;
            reaped++;
        }
        atomic_store_explicit((_Atomic uint32_t *)u->cq_head, head, memory_order_release);
    }
    *out_in_flight = submitted - reaped;
    return failed ? -1 : 0;
}
#endif


/* ==========================================================================
 * Section 2: IEEE CRC32 (PCLMULQDQ / Slicing-by-8)
 * ========================================================================== */




/* Slicing-by-8 IEEE CRC32 tables (8 KB total, fits in L1d cache). */
static uint32_t crc32_tables[8][256];
static int crc32_initialized = 0;

static void crc32_build_tables(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int j = 0; j < 8; j++) {
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        }
        crc32_tables[0][i] = c;
    }
    for (int t = 1; t < 8; t++) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = crc32_tables[t - 1][i];
            crc32_tables[t][i] = (c >> 8) ^ crc32_tables[0][c & 0xFFU];
        }
    }
    crc32_initialized = 1;
}

#if CBTREE_HAVE_PCLMUL
static inline __m128i fold_vec(__m128i x, __m128i k) {
    __m128i lo = _mm_clmulepi64_si128(x, k, 0x00);
    __m128i hi = _mm_clmulepi64_si128(x, k, 0x11);
    return _mm_xor_si128(lo, hi);
}

/*
 * Intel PCLMULQDQ 4-way 128-bit folding IEEE CRC32 (reflected polynomial 0xEDB88320).
 * Processes 64 bytes/iteration (~0.12 cycles/byte on Zen 5).
 * Requires len >= 64.
 */
static uint32_t crc32_pclmul(uint32_t crc, const uint8_t *p, size_t len) {
    const __m128i k1k2 = _mm_set_epi64x((long long)0x1c6e41596ULL, (long long)0x154442bd4ULL);
    const __m128i k3k4 = _mm_set_epi64x((long long)0x0ccaa009eULL, (long long)0x1751997d0ULL);
    const __m128i k5k0 = _mm_set_epi64x(0, (long long)0x163cd6124ULL);
    const __m128i mu_p = _mm_set_epi64x((long long)0x1db710641ULL, (long long)0x1f7011641ULL);
    const __m128i mask32 = _mm_set_epi32(0, 0, 0, (int)0xFFFFFFFFU);

    __m128i x3;
#if CBTREE_HAVE_VPCLMUL
    if (len >= 256) {
        /* AVX-512 VPCLMULQDQ: four 64-byte accumulators fold 256 bytes per iteration, then reduce
         * to one 128-bit lane and finish below exactly like the 128-bit path (same CRC). Folding
         * constants are bit-reflected x^(D+32) mod P (low) and x^(D-32) mod P (high), shifted <<1. */
        const __m512i k2048 = _mm512_broadcast_i32x4(
            _mm_set_epi64x((long long)0x1322d1430ULL, (long long)0x11542778aULL));
        const __m512i k512 = _mm512_broadcast_i32x4(k1k2);
        const __m128i k384 = _mm_set_epi64x((long long)0x174359406ULL, (long long)0x03db1ecdcULL);
        const __m128i k256 = _mm_set_epi64x((long long)0x15a546366ULL, (long long)0x0f1da05aaULL);
#define CBTREE_FOLD512(x, k, d) \
    _mm512_ternarylogic_epi64(_mm512_clmulepi64_epi128((x), (k), 0x00), \
                              _mm512_clmulepi64_epi128((x), (k), 0x11), (d), 0x96)
        __m512i z0 = _mm512_loadu_si512((const void *)(p + 0));
        __m512i z1 = _mm512_loadu_si512((const void *)(p + 64));
        __m512i z2 = _mm512_loadu_si512((const void *)(p + 128));
        __m512i z3 = _mm512_loadu_si512((const void *)(p + 192));
        z0 = _mm512_xor_si512(z0, _mm512_inserti32x4(_mm512_setzero_si512(), _mm_cvtsi32_si128((int)crc), 0));
        p += 256;
        len -= 256;
        while (len >= 256) {
            z0 = CBTREE_FOLD512(z0, k2048, _mm512_loadu_si512((const void *)(p + 0)));
            z1 = CBTREE_FOLD512(z1, k2048, _mm512_loadu_si512((const void *)(p + 64)));
            z2 = CBTREE_FOLD512(z2, k2048, _mm512_loadu_si512((const void *)(p + 128)));
            z3 = CBTREE_FOLD512(z3, k2048, _mm512_loadu_si512((const void *)(p + 192)));
            p += 256;
            len -= 256;
        }
        z1 = CBTREE_FOLD512(z0, k512, z1);
        z2 = CBTREE_FOLD512(z1, k512, z2);
        z3 = CBTREE_FOLD512(z2, k512, z3);
        while (len >= 64) {
            z3 = CBTREE_FOLD512(z3, k512, _mm512_loadu_si512((const void *)p));
            p += 64;
            len -= 64;
        }
#undef CBTREE_FOLD512
        __m128i l0 = _mm512_extracti32x4_epi32(z3, 0);
        __m128i l1 = _mm512_extracti32x4_epi32(z3, 1);
        __m128i l2 = _mm512_extracti32x4_epi32(z3, 2);
        x3 = _mm512_extracti32x4_epi32(z3, 3);
        x3 = _mm_xor_si128(x3, fold_vec(l0, k384));
        x3 = _mm_xor_si128(x3, fold_vec(l1, k256));
        x3 = _mm_xor_si128(x3, fold_vec(l2, k3k4));
    } else
#endif
    {
    __m128i x0 = _mm_loadu_si128((const __m128i *)(p + 0));
    __m128i x1 = _mm_loadu_si128((const __m128i *)(p + 16));
    __m128i x2 = _mm_loadu_si128((const __m128i *)(p + 32));
    x3 = _mm_loadu_si128((const __m128i *)(p + 48));

    x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128((int)crc));
    p += 64;
    len -= 64;

    /* 4-way parallel 64-byte folding loop */
    while (len >= 64) {
        x0 = _mm_xor_si128(fold_vec(x0, k1k2), _mm_loadu_si128((const __m128i *)(p + 0)));
        x1 = _mm_xor_si128(fold_vec(x1, k1k2), _mm_loadu_si128((const __m128i *)(p + 16)));
        x2 = _mm_xor_si128(fold_vec(x2, k1k2), _mm_loadu_si128((const __m128i *)(p + 32)));
        x3 = _mm_xor_si128(fold_vec(x3, k1k2), _mm_loadu_si128((const __m128i *)(p + 48)));
        p += 64;
        len -= 64;
    }

    /* Fold 4 vectors -> 1 vector */
    x1 = _mm_xor_si128(x1, fold_vec(x0, k3k4));
    x2 = _mm_xor_si128(x2, fold_vec(x1, k3k4));
    x3 = _mm_xor_si128(x3, fold_vec(x2, k3k4));
    }

    /* Fold remaining 16-byte chunks */
    while (len >= 16) {
        x3 = _mm_xor_si128(fold_vec(x3, k3k4), _mm_loadu_si128((const __m128i *)p));
        p += 16;
        len -= 16;
    }

    /* Fold 128-bit -> 64-bit */
    __m128i t = _mm_clmulepi64_si128(x3, k3k4, 0x10); /* low64(x3) * k4 */
    x3 = _mm_xor_si128(_mm_srli_si128(x3, 8), t);
    t = _mm_clmulepi64_si128(_mm_and_si128(x3, mask32), k5k0, 0x00);
    x3 = _mm_xor_si128(_mm_srli_si128(x3, 4), t);

    /* Barrett reduction 64-bit -> 32-bit */
    __m128i q = _mm_clmulepi64_si128(_mm_and_si128(x3, mask32), mu_p, 0x00);
    __m128i r = _mm_clmulepi64_si128(_mm_and_si128(q, mask32), mu_p, 0x10);
    x3 = _mm_xor_si128(x3, r);
    crc = (uint32_t)_mm_extract_epi32(x3, 1);

    /* Finish trailing < 16 bytes with table */
    while (len > 0) {
        crc = crc32_tables[0][(crc ^ *p++) & 0xFFU] ^ (crc >> 8);
        len--;
    }
    return crc;
}
#endif

static uint32_t bt_crc32_init(void) {
    if (!crc32_initialized) {
        crc32_build_tables();
    }
    return 0xFFFFFFFFU;
}

static uint32_t bt_crc32_update(uint32_t crc, const void *data, size_t len) {
    if (!crc32_initialized) {
        crc32_build_tables();
    }
    const uint8_t *p = (const uint8_t *)data;

#if CBTREE_HAVE_PCLMUL
    if (len >= 64) {
        return crc32_pclmul(crc, p, len);
    }
#endif

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    while (len >= 8) {
        uint32_t w0, w1;
        memcpy(&w0, p, 4);
        memcpy(&w1, p + 4, 4);
        w0 ^= crc;
        crc = crc32_tables[7][w0 & 0xFFU] ^
              crc32_tables[6][(w0 >> 8) & 0xFFU] ^
              crc32_tables[5][(w0 >> 16) & 0xFFU] ^
              crc32_tables[4][w0 >> 24] ^
              crc32_tables[3][w1 & 0xFFU] ^
              crc32_tables[2][(w1 >> 8) & 0xFFU] ^
              crc32_tables[1][(w1 >> 16) & 0xFFU] ^
              crc32_tables[0][w1 >> 24];
        p += 8;
        len -= 8;
    }
#endif

    while (len > 0) {
        crc = crc32_tables[0][(crc ^ *p++) & 0xFFU] ^ (crc >> 8);
        len--;
    }
    return crc;
}

static uint32_t bt_crc32_final(uint32_t crc) {
    return crc ^ 0xFFFFFFFFU;
}

uint32_t cbtree_crc32(const void *data, size_t len) {
    if (!data || len == 0) return 0;
    uint32_t c = bt_crc32_init();
    c = bt_crc32_update(c, data, len);
    return bt_crc32_final(c);
}

/* ==========================================================================
 * Section 3: 3-Epoch Memory Reclamation (EBR)
 * ========================================================================== */



#define CBTREE_EBR_MAX_SLOTS 256
#define CBTREE_EBR_INACTIVE UINT64_MAX

typedef void (*BtEbrFreeFn)(void *ctx, void *ptr);
typedef void (*BtEbrDrainFn)(void *ctx, int bucket);

/* Each reader thread owns its own 64B cacheline to eliminate cross-core false sharing. */
typedef struct {
    alignas(64) _Atomic uint64_t epoch;
    uint8_t _pad[56];
} BtEbrSlot;
_Static_assert(sizeof(BtEbrSlot) == 64, "BtEbrSlot must occupy one 64B cacheline");

typedef struct {
    void **items;
    size_t len;
    size_t cap;
} BtEbrBucket;

typedef struct {
    alignas(64) _Atomic uint64_t global_epoch;
    BtEbrFreeFn free_fn;
    BtEbrDrainFn drain_fn;
    void *free_ctx;
    size_t reclaim_threshold;
    BtEbrSlot slots[CBTREE_EBR_MAX_SLOTS];
    /* Retired pointer arrays indexed by (epoch % 3), zero per-retire malloc. */
    BtEbrBucket retired[3];
    size_t retired_count;
    /* Readers that could not claim a private slot (> CBTREE_EBR_MAX_SLOTS live threads):
     * while non-zero the epoch never advances, so nothing they may hold can be reclaimed. */
    alignas(64) _Atomic uint32_t overflow_readers;
} BtEbr;

/* Slot index handed to threads beyond CBTREE_EBR_MAX_SLOTS (tracked via overflow_readers). */
#define CBTREE_EBR_OVERFLOW_SLOT CBTREE_EBR_MAX_SLOTS

static void bt_ebr_init(BtEbr *ebr, BtEbrFreeFn free_fn, void *free_ctx, size_t reclaim_threshold);
/* Destroys EBR and frees all remaining retired objects (call only when no readers active). */
static void bt_ebr_destroy(BtEbr *ebr);

static inline int bt_ebr_enter(BtEbr *ebr);
static inline void bt_ebr_exit(BtEbr *ebr, int slot_idx);

/* Writer/reclaimer API (caller must hold cache/write lock). */
static void bt_ebr_retire(BtEbr *ebr, void *ptr);
static void bt_ebr_try_reclaim(BtEbr *ebr);

static _Atomic bool g_ebr_slot_used[CBTREE_EBR_MAX_SLOTS];
static _Atomic int g_ebr_high_water = 0;
static pthread_key_t g_ebr_tls_key;
static pthread_once_t g_ebr_tls_once = PTHREAD_ONCE_INIT;
#if CBTREE_HAVE_MEMBARRIER
static pthread_once_t g_ebr_mb_once = PTHREAD_ONCE_INIT;
static bool g_ebr_use_membarrier = false;
static void ebr_mb_init(void) {
    if (syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0, 0) == 0) {
        g_ebr_use_membarrier = true;
    }
}
#endif

static _Thread_local int tls_slot = -1;
static _Thread_local BtEbr *tls_ebr_stack[8];
static _Thread_local uint32_t tls_ebr_depth[8];
static _Thread_local int tls_ebr_n = 0;

static void ebr_tls_destructor(void *val) {
    uintptr_t enc = (uintptr_t)val;
    if (enc > 0 && enc <= CBTREE_EBR_MAX_SLOTS) {
        int s = (int)(enc - 1);
        atomic_store_explicit(&g_ebr_slot_used[s], false, memory_order_release);
    }
}

static void ebr_tls_key_init(void) {
    (void)pthread_key_create(&g_ebr_tls_key, ebr_tls_destructor);
}

static inline int get_thread_slot(void) {
    int s = tls_slot;
    if (CBTREE_UNLIKELY(s < 0)) {
        pthread_once(&g_ebr_tls_once, ebr_tls_key_init);
        /* Claim the lowest free slot (recycled automatically on thread exit via pthread_key). */
        for (int i = 0; i < CBTREE_EBR_MAX_SLOTS; i++) {
            bool expected = false;
            if (atomic_compare_exchange_strong_explicit(&g_ebr_slot_used[i], &expected, true,
                                                        memory_order_acq_rel, memory_order_relaxed)) {
                s = i;
                break;
            }
        }
        if (s < 0) {
            /* More than CBTREE_EBR_MAX_SLOTS live threads: never share a slot (an exit would
             * clear another reader's epoch); count this thread in overflow_readers instead. */
            tls_slot = CBTREE_EBR_OVERFLOW_SLOT;
            return CBTREE_EBR_OVERFLOW_SLOT;
        }
        (void)pthread_setspecific(g_ebr_tls_key, (void *)(uintptr_t)(s + 1));
        tls_slot = s;
        int cur = atomic_load_explicit(&g_ebr_high_water, memory_order_relaxed);
        while (s + 1 > cur &&
               !atomic_compare_exchange_weak_explicit(&g_ebr_high_water, &cur, s + 1,
                                                      memory_order_release, memory_order_relaxed)) {}
    }
    return s;
}

static void bt_ebr_init(BtEbr *ebr, BtEbrFreeFn free_fn, void *free_ctx, size_t reclaim_threshold) {
#if CBTREE_HAVE_MEMBARRIER
    pthread_once(&g_ebr_mb_once, ebr_mb_init);
#endif
    memset(ebr, 0, sizeof(*ebr));
    atomic_init(&ebr->global_epoch, 1);
    ebr->free_fn = free_fn;
    ebr->free_ctx = free_ctx;
    ebr->reclaim_threshold = reclaim_threshold > 0 ? reclaim_threshold : 32;
    for (int i = 0; i < CBTREE_EBR_MAX_SLOTS; i++) {
        atomic_init(&ebr->slots[i].epoch, CBTREE_EBR_INACTIVE);
    }
}

static void drain_bucket(BtEbr *ebr, int b) {
    BtEbrBucket *bk = &ebr->retired[b];
    for (size_t i = 0; i < bk->len; i++) {
        if (ebr->free_fn && bk->items[i]) {
            ebr->free_fn(ebr->free_ctx, bk->items[i]);
        }
    }
    if (ebr->retired_count >= bk->len) ebr->retired_count -= bk->len;
    else ebr->retired_count = 0;
    bk->len = 0;
    if (ebr->drain_fn) {
        ebr->drain_fn(ebr->free_ctx, b);
    }
}

static void bt_ebr_destroy(BtEbr *ebr) {
    if (!ebr) return;
    for (int i = 0; i < 3; i++) {
        drain_bucket(ebr, i);
        free(ebr->retired[i].items);
        ebr->retired[i].items = NULL;
        ebr->retired[i].cap = 0;
    }
}

static inline int bt_ebr_enter(BtEbr *ebr) {
    int idx = get_thread_slot();
    /* Support safe nesting (e.g., calling cbtree_get inside a cbtree_scan callback). */
    if (CBTREE_LIKELY(tls_ebr_n == 0)) {
        tls_ebr_stack[0] = ebr;
        tls_ebr_depth[0] = 1;
        tls_ebr_n = 1;
    } else {
        for (int i = 0; i < tls_ebr_n; i++) {
            if (tls_ebr_stack[i] == ebr) {
                tls_ebr_depth[i]++;
                return idx;
            }
        }
        if (CBTREE_LIKELY(tls_ebr_n < 8)) {
            tls_ebr_stack[tls_ebr_n] = ebr;
            tls_ebr_depth[tls_ebr_n] = 1;
            tls_ebr_n++;
        }
    }
    if (CBTREE_UNLIKELY(idx == CBTREE_EBR_OVERFLOW_SLOT)) {
        atomic_fetch_add_explicit(&ebr->overflow_readers, 1, memory_order_seq_cst);
        return idx;
    }
    uint64_t g = atomic_load_explicit(&ebr->global_epoch, memory_order_acquire);
#if CBTREE_HAVE_MEMBARRIER
    if (CBTREE_LIKELY(g_ebr_use_membarrier)) {
        /* Asymmetric EBR: plain store + compiler barrier on the hot reader path, paired with
         * sys_membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED) in bt_ebr_try_reclaim(). */
        atomic_store_explicit(&ebr->slots[idx].epoch, g, memory_order_relaxed);
        atomic_signal_fence(memory_order_seq_cst);
    } else
#endif
    {
        atomic_store_explicit(&ebr->slots[idx].epoch, g, memory_order_seq_cst);
    }
    return idx;
}

static inline void bt_ebr_exit(BtEbr *ebr, int slot_idx) {
    if (CBTREE_LIKELY(tls_ebr_n == 1 && tls_ebr_stack[0] == ebr)) {
        if (--tls_ebr_depth[0] > 0) return;
        tls_ebr_n = 0;
    } else {
        for (int i = tls_ebr_n - 1; i >= 0; i--) {
            if (tls_ebr_stack[i] == ebr) {
                if (--tls_ebr_depth[i] > 0) return;
                tls_ebr_n--;
                if (i < tls_ebr_n) {
                    tls_ebr_stack[i] = tls_ebr_stack[tls_ebr_n];
                    tls_ebr_depth[i] = tls_ebr_depth[tls_ebr_n];
                }
                break;
            }
        }
    }
    if (CBTREE_UNLIKELY(slot_idx == CBTREE_EBR_OVERFLOW_SLOT)) {
        atomic_fetch_sub_explicit(&ebr->overflow_readers, 1, memory_order_release);
        return;
    }
    atomic_store_explicit(&ebr->slots[slot_idx].epoch, CBTREE_EBR_INACTIVE, memory_order_release);
}

static void bt_ebr_retire(BtEbr *ebr, void *ptr) {
    if (!ptr) return;
    uint64_t g = atomic_load_explicit(&ebr->global_epoch, memory_order_relaxed);
    BtEbrBucket *bk = &ebr->retired[(int)(g % 3ULL)];
    if (CBTREE_UNLIKELY(bk->len == bk->cap)) {
        size_t ncap = bk->cap == 0 ? 64 : bk->cap * 2;
        void **ni = realloc(bk->items, ncap * sizeof(void *));
        if (!ni) {
            if (ebr->free_fn) ebr->free_fn(ebr->free_ctx, ptr);
            return;
        }
        bk->items = ni;
        bk->cap = ncap;
    }
    bk->items[bk->len++] = ptr;
    ebr->retired_count++;

    size_t mask = 63U;
#if CBTREE_HAVE_MEMBARRIER
    if (g_ebr_use_membarrier && ebr->reclaim_threshold >= 32) mask = 255U;
#endif
    if (ebr->retired_count >= ebr->reclaim_threshold && (ebr->retired_count & mask) == 0) {
        bt_ebr_try_reclaim(ebr);
    }
}

static void bt_ebr_try_reclaim(BtEbr *ebr) {
    if (atomic_load_explicit(&ebr->overflow_readers, memory_order_acquire) != 0) return;
    uint64_t g = atomic_load_explicit(&ebr->global_epoch, memory_order_acquire);
    int limit = atomic_load_explicit(&g_ebr_high_water, memory_order_acquire);
    if (limit > CBTREE_EBR_MAX_SLOTS) limit = CBTREE_EBR_MAX_SLOTS;
#if CBTREE_HAVE_MEMBARRIER
    if (CBTREE_LIKELY(g_ebr_use_membarrier)) {
        /* Pre-check before issuing the IPI: if an active reader is already visibly behind, bail. */
        for (int i = 0; i < limit; i++) {
            if (atomic_load_explicit(&ebr->slots[i].epoch, memory_order_relaxed) < g) return;
        }
        if (syscall(SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0, 0) != 0) {
            atomic_thread_fence(memory_order_seq_cst);
        }
    } else
#endif
    {
        /* Full seq_cst fence pairs with readers' seq_cst store in bt_ebr_enter (required on ARM64 / C11). */
        atomic_thread_fence(memory_order_seq_cst);
    }
    if (atomic_load_explicit(&ebr->overflow_readers, memory_order_acquire) != 0) return;
    limit = atomic_load_explicit(&g_ebr_high_water, memory_order_acquire);
    if (limit > CBTREE_EBR_MAX_SLOTS) limit = CBTREE_EBR_MAX_SLOTS;
    for (int i = 0; i < limit; i++) {
        uint64_t ep = atomic_load_explicit(&ebr->slots[i].epoch, memory_order_acquire);
        if (ep < g) {
            return;
        }
    }
    uint64_t next_g = g + 1;
    atomic_store_explicit(&ebr->global_epoch, next_g, memory_order_seq_cst);
    int safe_bucket = (int)((next_g + 1ULL) % 3ULL);
    drain_bucket(ebr, safe_bucket);
}

/* ==========================================================================
 * Section 4: Physical Page-Image Write-Ahead Log (WAL)
 * ========================================================================== */



/* Engine-wide observability & fail-stop diagnostic metrics (updated only on slow/cold paths). */
typedef struct {
    _Atomic uint64_t cache_evictions;
    _Atomic uint64_t tinylfu_rejects;
    _Atomic uint64_t wal_sync_count;
    _Atomic uint64_t wal_sync_total_ns;
    _Atomic uint64_t wal_sync_max_ns;
    _Atomic uint64_t wal_sync_ewma_ns;
    _Atomic uint64_t wal_bytes_written;
    _Atomic uint64_t ckpt_count;
    _Atomic uint64_t ckpt_bg_count;
    _Atomic uint64_t ckpt_total_ns;
    _Atomic uint64_t compact_count;
    _Atomic int last_bg_error;
    _Atomic int last_bg_errno;
    _Atomic bool poisoned;
    CbtreeLogFn log_fn;
    void *log_user_data;
} BtMetrics;

static inline void metrics_record_error(BtMetrics *m, CbtreeStatus st, int err_no, const char *ctx) {
    if (!m || st == CBTREE_OK) return;
    int expected = (int)CBTREE_OK;
    if (atomic_compare_exchange_strong_explicit(&m->last_bg_error, &expected, (int)st,
                                              memory_order_acq_rel, memory_order_acquire)) {
        atomic_store_explicit(&m->last_bg_errno, err_no, memory_order_release);
    }
    if (m->log_fn) {
        char buf[256];
        if (err_no != 0) {
            snprintf(buf, sizeof(buf), "%s: %s (errno=%d: %s)",
                     ctx ? ctx : "cbtree", cbtree_status_str(st), err_no, strerror(err_no));
        } else {
            snprintf(buf, sizeof(buf), "%s: %s", ctx ? ctx : "cbtree", cbtree_status_str(st));
        }
        m->log_fn(CBTREE_LOG_ERROR, buf, m->log_user_data);
    }
}

static inline void metrics_record_sync(BtMetrics *m, uint64_t lat_ns, uint64_t ewma_ns) {
    if (!m) return;
    atomic_fetch_add_explicit(&m->wal_sync_count, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&m->wal_sync_total_ns, lat_ns, memory_order_relaxed);
    if (ewma_ns > 0) atomic_store_explicit(&m->wal_sync_ewma_ns, ewma_ns, memory_order_relaxed);
    uint64_t cur = atomic_load_explicit(&m->wal_sync_max_ns, memory_order_relaxed);
    while (lat_ns > cur && !atomic_compare_exchange_weak_explicit(
                               &m->wal_sync_max_ns, &cur, lat_ns,
                               memory_order_relaxed, memory_order_relaxed)) {}
}

#define CBTREE_WAL_HEADER_SIZE 32U
#define CBTREE_WAL_FRAME_HEADER_SIZE 48U
#define CBTREE_WAL_FRAME_MAGIC 0x57414C46U   /* "WALF" - physical page frame */
#define CBTREE_WAL_LOGICAL_MAGIC 0x57414C4CU /* "WALL" - compact logical batch */
#define CBTREE_WAL_LOGICAL_HDR_SIZE 32U
#define CBTREE_WAL_FLAG_COMMIT 0x01U

typedef struct {
    int64_t payload_off;
    uint32_t payload_len;
    uint32_t rec_count;
    uint64_t lsn;
} BtWALLogicalBatch;

typedef struct {
    CbtreePageID page_id;
    const uint8_t *data;
} BtWALFrameInput;

/* 16 bytes exact: 4 slots fit in one 64B cacheline with zero cross-line splits. */
typedef struct {
    CbtreePageID page_id;
    int64_t payload_offset; /* -1 indicates an empty slot */
} BtWALIndexSlot;
_Static_assert(sizeof(BtWALIndexSlot) == 16, "BtWALIndexSlot must be 16 bytes");

/* Internal WAL transaction summary with inline small-page array (0 malloc for <= 4 pages). */
typedef struct {
    uint64_t lsn;
    CbtreeOpType op;
    int64_t offset;
    uint32_t page_count;
    CbtreePageID inline_pages[4];
    CbtreePageID *heap_pages;
} BtWALTxnEntry;

static uint32_t bt_gen_db_id(uint32_t avoid) {
    static _Atomic uint64_t g_id_seq = 0;
    for (;;) {
        uint32_t v = 0;
#if defined(__linux__) && defined(SYS_getrandom)
        if (syscall(SYS_getrandom, &v, sizeof(v), 0) != (long)sizeof(v)) v = 0;
#endif
        if (v == 0) {
            int fd = open("/dev/urandom", O_RDONLY);
            if (fd >= 0) {
                ssize_t r = read(fd, &v, sizeof(v));
                close(fd);
                if (r != (ssize_t)sizeof(v)) v = 0;
            }
        }
        if (v == 0) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            uint64_t x = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^
                         ((uint64_t)getpid() << 16) ^
                         atomic_fetch_add_explicit(&g_id_seq, 1, memory_order_relaxed);
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            v = (uint32_t)(x ^ (x >> 31));
        }
        if (v != 0 && v != avoid) return v;
    }
}

/* Matches when either side is a legacy file (db_id == 0) or both carry the same identity. */
static inline bool bt_db_id_matches(uint32_t db_id, uint32_t other_id) {
    return db_id == 0 || other_id == 0 || db_id == other_id;
}

typedef struct {
    char path[512];
    int fd;
    uint32_t page_size;
    uint32_t db_id;
    uint64_t salt;
    int64_t valid_end;
    uint64_t last_lsn;
    uint32_t committed_frames;

    BtWALIndexSlot *index_slots;
    size_t index_cap;
    size_t index_count;

    BtWALTxnEntry *txns;
    uint32_t txn_count;
    uint32_t txn_cap;

    BtWALLogicalBatch *logical_batches;
    uint32_t logical_batch_count;
    uint32_t logical_batch_cap;

    uint8_t *write_buf;     /* Reusable 64B-aligned WAL frame assembly buffer */
    size_t write_buf_cap;
    int64_t prealloc_end;   /* Preallocated extent boundary (fallocate) */
    uint32_t prealloc_chunk;/* >0 => fixed-i_size overwrite mode for NVMe RWF_DSYNC */
    bool no_sync;           /* disable_sync: zero-filled chunks are not fsynced */
    bool prealloc_failed;   /* fallocate unsupported or failing: stop retrying on every append */

    /* Group commit synchronization (allows concurrent writers to share one fdatasync) */
    _Atomic uint64_t written_lsn;
    _Atomic uint32_t active_sync_threads;
    _Atomic uint32_t inflight_batches; /* durable put_batch callers between entry and durability */
    pthread_mutex_t sync_mu;
    pthread_cond_t sync_cv;
    uint64_t durable_lsn;
    bool sync_in_progress;
    _Atomic uint64_t fsync_ewma_ns; /* Smoothed group-commit fdatasync latency */
    bool read_only;
    _Atomic bool io_failed; /* Poisoned on fdatasync failure (fsyncgate protection) */
    uint64_t reset_seq;     /* Bumped whenever the index is cleared (frame offsets may be reused) */
    bool stale_tail;        /* Tail past valid_end may hold current-salt frames */
    BtMetrics *metrics;     /* Borrowed pointer to parent BtPager::metrics (NULL in standalone unit calls) */
    BtWALIndexSlot *old_slots[48]; /* Arrays replaced by growth: optimistic probes may still read them */
    int n_old_slots;
} BtWAL;

static CbtreeStatus bt_wal_open(const char *path, bool read_only, BtWAL **out_wal);
static void bt_wal_close(BtWAL *w);

/* Scans and recovers committed transactions. Sets *out_has_header. */
static CbtreeStatus bt_wal_recover(BtWAL *w, uint32_t expected_page_size, uint32_t expected_db_id, bool *out_has_header);

/* Rewrites WAL header with new salt and truncates all frames. */
static CbtreeStatus bt_wal_reset(BtWAL *w, uint32_t page_size, uint64_t new_salt, uint32_t db_id, bool do_sync);

/* Appends all dirty pages of one transaction atomically to WAL. */

/*
 * Zero-copy WAL transaction assembly:
 * 1. Call bt_wal_prepare_txn(w, frame_count, &base, &frame_stride).
 * 2. Encode page `i` directly into `base + i * frame_stride + CBTREE_WAL_FRAME_HEADER_SIZE`.
 * 3. Call bt_wal_write_txn(...) to fill headers and CRC32s and pwrite (and fsync) the frames,
 *    WITHOUT cache_mu.
 * 4. Under cache_mu, call bt_wal_index_txn(...) (cannot fail) and publish the pages.
 */
static CbtreeStatus bt_wal_prepare_txn_bytes(BtWAL *w, size_t total_bytes, uint8_t **out_buf);
static CbtreeStatus bt_wal_write_txn(BtWAL *w, uint64_t lsn, CbtreeOpType op,
                                     const CbtreePageID *page_ids, const uint32_t *payload_lens,
                                     const uint64_t *payload_states,
                                     size_t frame_count, bool do_sync, pthread_mutex_t *index_mu, _Atomic uint64_t *index_seq,
                                     int64_t *out_start);
static void bt_wal_index_txn(BtWAL *w, const CbtreePageID *page_ids, const uint32_t *payload_lens,
                             size_t frame_count, int64_t start);

/* Reads latest committed page image from WAL if present. */
static CbtreeStatus bt_wal_read_page(const BtWAL *w, CbtreePageID id, uint8_t *out_buf, bool *out_found);

/* Collects all unique page IDs present in the WAL index (caller frees *out_ids). */
static CbtreeStatus bt_wal_dirty_page_ids(const BtWAL *w, CbtreePageID **out_ids, size_t *out_count);

static int64_t bt_wal_file_size(const BtWAL *w);
static CbtreeStatus bt_wal_sync(BtWAL *w);

/* Fail-stop (fsyncgate): after any failed fsync/dsync the kernel may have dropped dirty pages and
 * a later fsync can falsely succeed, so the handle refuses all further writes and checkpoints. */
static inline void wal_poison_with(BtWAL *w, int err_no, const char *ctx) {
    atomic_store_explicit(&w->io_failed, true, memory_order_release);
    if (w->metrics) {
        atomic_store_explicit(&w->metrics->poisoned, true, memory_order_release);
        metrics_record_error(w->metrics, CBTREE_ERR_IO, err_no, ctx);
    }
}

static inline void wal_poison(BtWAL *w) {
    wal_poison_with(w, errno, "wal fail-stop");
}

static inline bool wal_poisoned(const BtWAL *w) {
    return atomic_load_explicit(&w->io_failed, memory_order_acquire);
}
static CbtreeStatus bt_wal_get_info(const BtWAL *w, CbtreeWALInfo *out_info);




static const uint8_t WAL_MAGIC[8] = {'B', 'T', 'R', 'E', 'E', 'W', 'A', 'L'};

static inline size_t hash_page_id(CbtreePageID x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (size_t)x;
}

/* In-memory WAL index location: 47-bit payload offset | 16-bit compact length << 47 (0 = full
 * page). Bit 63 stays clear, because a negative value marks an empty index slot: with lengths
 * >= 32768 (32/64KB pages) the previous `<< 48` layout made such frames invisible. */
#define CBTREE_WAL_OFF_MASK 0x00007FFFFFFFFFFFULL
static inline int64_t wal_pack_loc(int64_t payload_off, uint32_t payload_len, uint32_t page_size) {
    uint64_t enc_len = (payload_len == page_size) ? 0ULL : (uint64_t)(payload_len & 0xFFFFU);
    return (int64_t)((enc_len << 47) | ((uint64_t)payload_off & CBTREE_WAL_OFF_MASK));
}

static inline int64_t wal_unpack_off(int64_t packed) {
    return (int64_t)((uint64_t)packed & CBTREE_WAL_OFF_MASK);
}

static inline uint32_t wal_unpack_len(int64_t packed, uint32_t page_size) {
    uint32_t l = (uint32_t)(((uint64_t)packed >> 47) & 0xFFFFULL);
    return l == 0 ? page_size : l;
}

/* Index slot fields are also read without cache_mu by optimistic point reads (validated by the
 * pager's cache_seq), so every store to a live array is atomic. Each array is allocated with one
 * extra leading slot holding its capacity: a racy reader takes the capacity from the array it
 * loaded, never from a separate field that may belong to another array. */
static inline void wal_slot_store(BtWALIndexSlot *sl, CbtreePageID id, int64_t off) {
    __atomic_store_n(&sl->page_id, id, __ATOMIC_RELEASE);
    __atomic_store_n(&sl->payload_offset, off, __ATOMIC_RELEASE);
}

static void wal_slots_free(BtWALIndexSlot *slots) {
    if (slots) free(slots - 1);
}

static void wal_clear_mem(BtWAL *w) {
    w->reset_seq++;
    if (w->index_slots) {
        for (size_t i = 0; i < w->index_cap; i++) {
            __atomic_store_n(&w->index_slots[i].payload_offset, (int64_t)-1, __ATOMIC_RELEASE);
        }
    }
    __atomic_store_n(&w->index_count, (size_t)0, __ATOMIC_RELEASE);

    for (uint32_t i = 0; i < w->txn_count; i++) {
        free(w->txns[i].heap_pages);
    }
    w->txn_count = 0;
    w->logical_batch_count = 0;
    w->committed_frames = 0;
}

static CbtreeStatus wal_index_grow(BtWAL *w, size_t new_cap) {
    if (w->index_slots && w->n_old_slots == (int)(sizeof(w->old_slots) / sizeof(w->old_slots[0]))) {
        return CBTREE_ERR_NOMEM; /* unreachable: capacity doubles on every growth */
    }
    BtWALIndexSlot *base = bt_alloc_aligned64((new_cap + 1) * sizeof(BtWALIndexSlot));
    if (!base) return CBTREE_ERR_NOMEM;
    base[0].page_id = new_cap;
    base[0].payload_offset = -1;
    BtWALIndexSlot *ns = base + 1;
    for (size_t i = 0; i < new_cap; i++) {
        ns[i].page_id = 0;
        ns[i].payload_offset = -1;
    }

    size_t mask = new_cap - 1;
    for (size_t i = 0; i < w->index_cap; i++) {
        if (w->index_slots[i].payload_offset >= 0) {
            size_t pos = hash_page_id(w->index_slots[i].page_id) & mask;
            while (ns[pos].payload_offset >= 0) {
                pos = (pos + 1) & mask;
            }
            ns[pos] = w->index_slots[i];
        }
    }
    if (w->index_slots) w->old_slots[w->n_old_slots++] = w->index_slots;
    __atomic_store_n(&w->index_slots, ns, __ATOMIC_RELEASE);
    w->index_cap = new_cap;
    return CBTREE_OK;
}

static CbtreeStatus wal_index_set(BtWAL *w, CbtreePageID id, int64_t payload_offset) {
    if (w->index_cap == 0) {
        CbtreeStatus st = wal_index_grow(w, 64);
        if (st != CBTREE_OK) return st;
    } else if ((w->index_count + 1) * 10 >= w->index_cap * 6) {
        CbtreeStatus st = wal_index_grow(w, w->index_cap * 2);
        if (st != CBTREE_OK) return st;
    }

    size_t mask = w->index_cap - 1;
    size_t pos = hash_page_id(id) & mask;
    while (w->index_slots[pos].payload_offset >= 0) {
        if (w->index_slots[pos].page_id == id) {
            __atomic_store_n(&w->index_slots[pos].payload_offset, payload_offset, __ATOMIC_RELEASE);
            return CBTREE_OK;
        }
        pos = (pos + 1) & mask;
    }
    wal_slot_store(&w->index_slots[pos], id, payload_offset);
    __atomic_store_n(&w->index_count, w->index_count + 1, __ATOMIC_RELEASE);
    return CBTREE_OK;
}

/* wal_index_get() for optimistic readers (no cache_mu; the caller validates cache_seq): any value
 * may be torn or stale, but every access stays inside the array it read. */
static bool wal_index_get_racy(const BtWAL *w, CbtreePageID id, int64_t *out_offset) {
    if (__atomic_load_n(&w->index_count, __ATOMIC_ACQUIRE) == 0) return false;
    BtWALIndexSlot *slots = __atomic_load_n(&w->index_slots, __ATOMIC_ACQUIRE);
    if (!slots) return false;
    size_t cap = (size_t)slots[-1].page_id;
    size_t mask = cap - 1;
    size_t pos = hash_page_id(id) & mask;
    for (size_t step = 0; step < cap; step++) {
        int64_t off = __atomic_load_n(&slots[pos].payload_offset, __ATOMIC_ACQUIRE);
        if (off < 0) return false;
        if (__atomic_load_n(&slots[pos].page_id, __ATOMIC_ACQUIRE) == id) {
            *out_offset = off;
            return true;
        }
        pos = (pos + 1) & mask;
    }
    return false;
}

static bool wal_index_get(const BtWAL *w, CbtreePageID id, int64_t *out_offset) {
    if (w->index_cap == 0 || w->index_count == 0) return false;
    size_t mask = w->index_cap - 1;
    size_t pos = hash_page_id(id) & mask;
    while (w->index_slots[pos].payload_offset >= 0) {
        if (w->index_slots[pos].page_id == id) {
            *out_offset = w->index_slots[pos].payload_offset;
            return true;
        }
        pos = (pos + 1) & mask;
    }
    return false;
}

static CbtreeStatus wal_record_txn_summary(BtWAL *w, uint64_t lsn, CbtreeOpType op,
                                       int64_t start_offset,
                                       const CbtreePageID *pages, uint32_t page_count) {
    if (CBTREE_UNLIKELY(w->txn_count == w->txn_cap)) {
        uint32_t new_cap = w->txn_cap == 0 ? 64 : w->txn_cap * 2;
        BtWALTxnEntry *nt = realloc(w->txns, new_cap * sizeof(BtWALTxnEntry));
        if (!nt) return CBTREE_ERR_NOMEM;
        w->txns = nt;
        w->txn_cap = new_cap;
    }
    BtWALTxnEntry *e = &w->txns[w->txn_count++];
    e->lsn = lsn;
    e->op = op;
    e->offset = start_offset;
    e->page_count = page_count;
    if (CBTREE_LIKELY(page_count <= 4)) {
        e->heap_pages = NULL;
        memcpy(e->inline_pages, pages, page_count * sizeof(CbtreePageID));
    } else {
        CbtreePageID *pcopy = malloc(page_count * sizeof(CbtreePageID));
        if (!pcopy) {
            w->txn_count--;
            return CBTREE_ERR_NOMEM;
        }
        memcpy(pcopy, pages, page_count * sizeof(CbtreePageID));
        e->heap_pages = pcopy;
    }
    return CBTREE_OK;
}

/* Undoes the last wal_record_txn_summary() when its record could not be written. */
static void wal_drop_last_txn_summary(BtWAL *w) {
    w->txn_count--;
    free(w->txns[w->txn_count].heap_pages);
}

static void encode_wal_header(uint8_t out[CBTREE_WAL_HEADER_SIZE], uint32_t page_size,
                              uint64_t salt, uint32_t db_id) {
    memset(out, 0, CBTREE_WAL_HEADER_SIZE);
    memcpy(out, WAL_MAGIC, 8);
    bt_put_u32(out + 8, CBTREE_FORMAT_VERSION);
    bt_put_u32(out + 12, page_size);
    bt_put_u64(out + 16, salt);
    bt_put_u32(out + 24, db_id);
    uint32_t sum = cbtree_crc32(out, 28);
    bt_put_u32(out + 28, sum);
}

static bool decode_wal_header(const uint8_t buf[CBTREE_WAL_HEADER_SIZE],
                              uint32_t *out_page_size, uint64_t *out_salt, uint32_t *out_db_id) {
    if (memcmp(buf, WAL_MAGIC, 8) != 0) return false;
    uint32_t want = bt_get_u32(buf + 28);
    uint32_t got = cbtree_crc32(buf, 28);
    if (want != got) return false;
    uint32_t ver = bt_get_u32(buf + 8);
    if (ver != CBTREE_FORMAT_VERSION) return false;
    uint32_t ps = bt_get_u32(buf + 12);
    if (ps < CBTREE_MIN_PAGE_SIZE || ps > CBTREE_MAX_PAGE_SIZE) return false;
    *out_page_size = ps;
    *out_salt = bt_get_u64(buf + 16);
    if (out_db_id) *out_db_id = bt_get_u32(buf + 24);
    return true;
}

static uint32_t wal_frame_checksum(const uint8_t *hdr, const uint8_t *payload, uint32_t page_size) {
    uint32_t c = bt_crc32_init();
    c = bt_crc32_update(c, hdr, 44);
    c = bt_crc32_update(c, payload, page_size);
    return bt_crc32_final(c);
}

static CbtreeStatus bt_wal_open(const char *path, bool read_only, BtWAL **out_wal) {
    int fd = -1;
    if (read_only) {
        fd = open(path, O_RDONLY);
        if (fd < 0 && errno != ENOENT) return CBTREE_ERR_IO;
    } else {
        fd = open(path, O_CREAT | O_RDWR, 0644);
        if (fd < 0) return CBTREE_ERR_IO;
    }

    BtWAL *w = calloc(1, sizeof(BtWAL));
    if (!w) {
        if (fd >= 0) close(fd);
        return CBTREE_ERR_NOMEM;
    }
    snprintf(w->path, sizeof(w->path), "%s", path);
    w->fd = fd;
    w->read_only = read_only;
    atomic_init(&w->written_lsn, 0);
    atomic_init(&w->active_sync_threads, 0);
    atomic_init(&w->inflight_batches, 0);
    pthread_mutex_init(&w->sync_mu, NULL);
    pthread_cond_init(&w->sync_cv, NULL);
    *out_wal = w;
    return CBTREE_OK;
}

static void bt_wal_close(BtWAL *w) {
    if (!w) return;
    wal_clear_mem(w);
    wal_slots_free(w->index_slots);
    for (int i = 0; i < w->n_old_slots; i++) wal_slots_free(w->old_slots[i]);
    free(w->txns);
    free(w->logical_batches);
    free(w->write_buf);
    pthread_cond_destroy(&w->sync_cv);
    pthread_mutex_destroy(&w->sync_mu);
    if (w->fd >= 0) {
        close(w->fd);
        w->fd = -1;
    }
    free(w);
}

/*
 * Adaptive Group-Commit barrier: guarantees all WAL frames up to `target_lsn`
 * are physically flushed to NVMe via fdatasync before returning CBTREE_OK.
 * Under multi-writer contention, the leader yields a short coalescing window so
 * sibling threads finishing their ~2us pwrite join the same NVMe FLUSH. The window
 * is a quarter of the measured fdatasync latency, capped at 60us (150us with 4+
 * writers): on fast devices waiting longer than the flush itself only adds latency.
 * Under single-threaded writes, zero coalescing delay is added.
 */
static CbtreeStatus bt_wal_wait_durable(BtWAL *w, uint64_t target_lsn) {
    if (target_lsn == 0) return CBTREE_OK;
    if (CBTREE_UNLIKELY(atomic_load_explicit(&w->io_failed, memory_order_acquire))) {
        return CBTREE_ERR_IO;
    }
    uint32_t conc = atomic_fetch_add_explicit(&w->active_sync_threads, 1, memory_order_acq_rel) + 1;
    pthread_mutex_lock(&w->sync_mu);
    while (w->durable_lsn < target_lsn) {
        if (CBTREE_UNLIKELY(atomic_load_explicit(&w->io_failed, memory_order_acquire))) {
            pthread_mutex_unlock(&w->sync_mu);
            atomic_fetch_sub_explicit(&w->active_sync_threads, 1, memory_order_acq_rel);
            return CBTREE_ERR_IO;
        }
        if (w->sync_in_progress) {
            pthread_cond_wait(&w->sync_cv, &w->sync_mu);
            continue;
        }
        w->sync_in_progress = true;
        int fd = w->fd; /* swapped by WAL rotation, which waits for the leader to finish */
        pthread_mutex_unlock(&w->sync_mu);

        /* Adaptive micro-coalescing when multiple writers are concurrently active. */
        uint32_t cur_conc = atomic_load_explicit(&w->active_sync_threads, memory_order_relaxed);
        uint32_t infl = atomic_load_explicit(&w->inflight_batches, memory_order_relaxed);
        if (infl > cur_conc) cur_conc = infl;
        if (conc > 1 || cur_conc > 1) {
            long wait_ns = (conc >= 4 || cur_conc >= 4) ? 150000L : 60000L;
            uint64_t ewma = atomic_load_explicit(&w->fsync_ewma_ns, memory_order_relaxed);
            if (ewma > 0 && (long)(ewma / 4) < wait_ns) {
                wait_ns = (long)(ewma / 4);
            }
            if (wait_ns >= 1000) {
                struct timespec ts = {.tv_sec = 0, .tv_nsec = wait_ns};
                nanosleep(&ts, NULL);
            }
        }

        uint64_t flush_lsn = atomic_load_explicit(&w->written_lsn, memory_order_acquire);
        if (flush_lsn < target_lsn) flush_lsn = target_lsn;

        struct timespec f0, f1;
        clock_gettime(CLOCK_MONOTONIC, &f0);
        int err = fdatasync(fd);
        int saved_errno = err != 0 ? errno : 0;
        clock_gettime(CLOCK_MONOTONIC, &f1);
        uint64_t lat = (uint64_t)(f1.tv_sec - f0.tv_sec) * 1000000000ULL + (uint64_t)f1.tv_nsec - (uint64_t)f0.tv_nsec;
        uint64_t prev_ewma = atomic_load_explicit(&w->fsync_ewma_ns, memory_order_relaxed);
        uint64_t new_ewma = prev_ewma ? (prev_ewma * 7 + lat) / 8 : lat;
        atomic_store_explicit(&w->fsync_ewma_ns, new_ewma, memory_order_relaxed);
        if (err == 0) metrics_record_sync(w->metrics, lat, new_ewma);

        pthread_mutex_lock(&w->sync_mu);
        w->sync_in_progress = false;
        if (err == 0 && flush_lsn > w->durable_lsn) {
            w->durable_lsn = flush_lsn;
        } else if (err != 0) {
            /* Poison WAL on fsync error so followers never falsely advance durable_lsn (fsyncgate). */
            wal_poison_with(w, saved_errno, "group-commit wal fdatasync failed");
        }
        pthread_cond_broadcast(&w->sync_cv);
        if (err != 0) {
            pthread_mutex_unlock(&w->sync_mu);
            atomic_fetch_sub_explicit(&w->active_sync_threads, 1, memory_order_acq_rel);
            return CBTREE_ERR_IO;
        }
    }
    pthread_mutex_unlock(&w->sync_mu);
    atomic_fetch_sub_explicit(&w->active_sync_threads, 1, memory_order_acq_rel);
    return CBTREE_OK;
}

static CbtreeStatus bt_wal_recover(BtWAL *w, uint32_t expected_page_size, uint32_t expected_db_id, bool *out_has_header) {
    *out_has_header = false;
    wal_clear_mem(w);
    w->last_lsn = 0;
    w->valid_end = 0;
    w->stale_tail = false;
    w->db_id = 0;
    if (w->fd < 0) return CBTREE_OK;

    struct stat st;
    if (fstat(w->fd, &st) != 0) return CBTREE_ERR_IO;
    int64_t file_size = (int64_t)st.st_size;
    if (file_size < (int64_t)CBTREE_WAL_HEADER_SIZE) {
        return CBTREE_OK;
    }

    uint8_t hdr[CBTREE_WAL_HEADER_SIZE];
    ssize_t n = bt_pread_full(w->fd, hdr, CBTREE_WAL_HEADER_SIZE, 0);
    if (n < (ssize_t)CBTREE_WAL_HEADER_SIZE) {
        return n < 0 ? CBTREE_ERR_IO : CBTREE_OK;
    }

    uint32_t ps = 0;
    uint64_t salt = 0;
    uint32_t hdr_db_id = 0;
    if (!decode_wal_header(hdr, &ps, &salt, &hdr_db_id)) {
        return CBTREE_OK;
    }
    w->db_id = hdr_db_id;
    /* A WAL carrying a different database identity belongs to another DB / backup timeline:
     * ignore its frames completely (caller truncates it on read-write open). */
    if (!bt_db_id_matches(expected_db_id, hdr_db_id)) {
        return CBTREE_OK;
    }
    if (expected_page_size != 0 && ps != expected_page_size) {
        return CBTREE_ERR_PAGE_SIZE_MISMATCH;
    }

    *out_has_header = true;
    w->page_size = ps;
    w->salt = salt;
    w->valid_end = (int64_t)CBTREE_WAL_HEADER_SIZE;

    size_t max_frame_size = (size_t)CBTREE_WAL_FRAME_HEADER_SIZE + (size_t)ps;
    uint8_t *frame_buf = malloc(max_frame_size);
    if (!frame_buf) return CBTREE_ERR_NOMEM;

    typedef struct {
        CbtreePageID page_id;
        int64_t packed_loc;
    } PendingEntry;

    PendingEntry *pending = NULL;
    size_t pending_len = 0, pending_cap = 0;
    uint64_t pending_lsn = 0;
    uint32_t pending_total = 0;
    CbtreeOpType pending_op = CBTREE_OP_PUT;
    int64_t pending_start = 0;

    CbtreeStatus ret = CBTREE_OK;
    int64_t offset = (int64_t)CBTREE_WAL_HEADER_SIZE;

    while (offset + (int64_t)CBTREE_WAL_LOGICAL_HDR_SIZE <= file_size) {
        uint8_t magic_buf[4];
        ssize_t mn = bt_pread_full(w->fd, magic_buf, 4, (off_t)offset);
        if (mn < 4) {
            if (mn < 0) ret = CBTREE_ERR_IO;
            break;
        }
        uint32_t f_magic = bt_get_u32(magic_buf);

        /* Handle compact Logical Batch WAL record ("WALL") */
        if (f_magic == CBTREE_WAL_LOGICAL_MAGIC) {
            if (pending_len != 0) break; /* Cannot interleave inside uncommitted physical txn */
            uint8_t lhdr[CBTREE_WAL_LOGICAL_HDR_SIZE];
            ssize_t ln = bt_pread_full(w->fd, lhdr, CBTREE_WAL_LOGICAL_HDR_SIZE, (off_t)offset);
            if (ln < (ssize_t)CBTREE_WAL_LOGICAL_HDR_SIZE) {
                if (ln < 0) ret = CBTREE_ERR_IO;
                break;
            }
            uint64_t l_salt = bt_get_u64(lhdr + 4);
            uint64_t l_lsn = bt_get_u64(lhdr + 12);
            uint32_t l_cnt = bt_get_u32(lhdr + 20);
            uint32_t l_plen = bt_get_u32(lhdr + 24);
            uint32_t l_sum = bt_get_u32(lhdr + 28);

            if (l_salt != salt || l_cnt == 0 ||
                (w->last_lsn > 0 && l_lsn <= w->last_lsn) ||
                offset + (int64_t)CBTREE_WAL_LOGICAL_HDR_SIZE + (int64_t)l_plen > file_size) {
                break;
            }
            uint8_t *lpay = malloc(l_plen > 0 ? l_plen : 1);
            if (!lpay) {
                ret = CBTREE_ERR_NOMEM;
                break;
            }
            ssize_t pn = bt_pread_full(w->fd, lpay, l_plen,
                                       (off_t)(offset + (int64_t)CBTREE_WAL_LOGICAL_HDR_SIZE));
            if (pn < (ssize_t)l_plen) {
                free(lpay);
                if (pn < 0) ret = CBTREE_ERR_IO;
                break;
            }
            uint32_t c = bt_crc32_init();
            c = bt_crc32_update(c, lhdr, 28);
            c = bt_crc32_update(c, lpay, l_plen);
            uint32_t got_sum = bt_crc32_final(c);
            free(lpay);
            if (got_sum != l_sum) break;

            if (w->logical_batch_count == w->logical_batch_cap) {
                uint32_t ncap = w->logical_batch_cap == 0 ? 16 : w->logical_batch_cap * 2;
                BtWALLogicalBatch *nb = realloc(w->logical_batches, ncap * sizeof(BtWALLogicalBatch));
                if (!nb) {
                    ret = CBTREE_ERR_NOMEM;
                    break;
                }
                w->logical_batches = nb;
                w->logical_batch_cap = ncap;
            }
            w->logical_batches[w->logical_batch_count++] = (BtWALLogicalBatch){
                .payload_off = offset + (int64_t)CBTREE_WAL_LOGICAL_HDR_SIZE,
                .payload_len = l_plen,
                .rec_count = l_cnt,
                .lsn = l_lsn,
            };
            CbtreePageID dummy_pid = CBTREE_META_PAGE_ID;
            ret = wal_record_txn_summary(w, l_lsn, CBTREE_OP_BATCH, offset, &dummy_pid, 1);
            if (ret != CBTREE_OK) break;

            w->committed_frames++;
            w->last_lsn = l_lsn;
            offset += (int64_t)CBTREE_WAL_LOGICAL_HDR_SIZE + (int64_t)l_plen;
            w->valid_end = offset;
            continue;
        }

        if (offset + (int64_t)CBTREE_WAL_FRAME_HEADER_SIZE > file_size) break;
        ssize_t hn = bt_pread_full(w->fd, frame_buf, CBTREE_WAL_FRAME_HEADER_SIZE, (off_t)offset);
        if (hn < 0) {
            ret = CBTREE_ERR_IO;
            break;
        }
        if ((size_t)hn < CBTREE_WAL_FRAME_HEADER_SIZE) break;

        f_magic = bt_get_u32(frame_buf + 0);
        uint64_t f_salt = bt_get_u64(frame_buf + 4);
        uint64_t f_lsn = bt_get_u64(frame_buf + 12);
        CbtreePageID f_page_id = bt_get_u64(frame_buf + 20);
        uint32_t f_seq = bt_get_u32(frame_buf + 28);
        uint32_t f_total = bt_get_u32(frame_buf + 32);
        CbtreeOpType f_op = (CbtreeOpType)frame_buf[36];
        uint8_t f_flags = frame_buf[37];
        uint16_t f_plen_raw = bt_get_u16(frame_buf + 38);
        uint32_t f_ps = bt_get_u32(frame_buf + 40);
        uint32_t f_sum = bt_get_u32(frame_buf + 44);

        uint32_t f_plen = (f_plen_raw == 0) ? ps : (uint32_t)f_plen_raw;
        if (f_magic != CBTREE_WAL_FRAME_MAGIC || f_salt != salt || f_ps != ps ||
            f_total == 0 || f_seq >= f_total || f_plen > ps) {
            break;
        }
        size_t this_frame_size = (size_t)CBTREE_WAL_FRAME_HEADER_SIZE + (size_t)f_plen;
        if (offset + (int64_t)this_frame_size > file_size) {
            break;
        }

        uint8_t *payload = frame_buf + CBTREE_WAL_FRAME_HEADER_SIZE;
        ssize_t pn = bt_pread_full(w->fd, payload, f_plen, (off_t)(offset + (int64_t)CBTREE_WAL_FRAME_HEADER_SIZE));
        if (pn < 0) {
            ret = CBTREE_ERR_IO;
            break;
        }
        if ((uint32_t)pn < f_plen) break;

        if (wal_frame_checksum(frame_buf, payload, f_plen) != f_sum) {
            break;
        }

        bool is_commit = (f_flags & CBTREE_WAL_FLAG_COMMIT) != 0;
        bool is_last = (f_seq == f_total - 1);
        if (is_commit != is_last) {
            break;
        }

        if (pending_len == 0) {
            if (f_seq != 0) break;
            if (w->last_lsn > 0 && f_lsn <= w->last_lsn) break;
            pending_lsn = f_lsn;
            pending_total = f_total;
            pending_op = f_op;
            pending_start = offset;
        } else {
            if (f_lsn != pending_lsn || f_total != pending_total ||
                f_op != pending_op || f_seq != (uint32_t)pending_len) {
                break;
            }
        }

        if (pending_len == pending_cap) {
            size_t ncap = pending_cap == 0 ? 16 : pending_cap * 2;
            PendingEntry *np = realloc(pending, ncap * sizeof(PendingEntry));
            if (!np) {
                ret = CBTREE_ERR_NOMEM;
                break;
            }
            pending = np;
            pending_cap = ncap;
        }
        int64_t pay_off = offset + (int64_t)CBTREE_WAL_FRAME_HEADER_SIZE;
        pending[pending_len++] = (PendingEntry){
            .page_id = f_page_id,
            .packed_loc = wal_pack_loc(pay_off, f_plen, ps),
        };
        offset += (int64_t)this_frame_size;

        if (is_last) {
            CbtreePageID *page_ids = malloc(pending_len * sizeof(CbtreePageID));
            if (!page_ids) {
                ret = CBTREE_ERR_NOMEM;
                break;
            }
            for (size_t i = 0; i < pending_len; i++) {
                ret = wal_index_set(w, pending[i].page_id, pending[i].packed_loc);
                if (ret != CBTREE_OK) break;
                page_ids[i] = pending[i].page_id;
            }
            if (ret == CBTREE_OK) {
                ret = wal_record_txn_summary(w, pending_lsn, pending_op,
                                             pending_start, page_ids, (uint32_t)pending_len);
            }
            free(page_ids);
            if (ret != CBTREE_OK) break;

            w->committed_frames += (uint32_t)pending_len;
            w->last_lsn = pending_lsn;
            w->valid_end = offset;
            pending_len = 0;
        }
    }

    free(pending);
    free(frame_buf);

    if (ret != CBTREE_OK) return ret;

    /* Record existing file size as preallocated boundary so recovery never overwrites live frames. */
    if (w->prealloc_chunk > 0 && file_size > w->prealloc_end) {
        w->prealloc_end = file_size;
    }

    /* Defer truncation until recovery has checked both WAL salts against Page 0. */
    w->stale_tail = !w->read_only && file_size > w->valid_end;
    return CBTREE_OK;
}

/* A preallocated tail may hold frames with the current salt that later appends could make
 * reachable again. Rather than zeroing it, cbtree_open() checkpoints once to change salt. */
static CbtreeStatus wal_trim_recovered_tail(BtWAL *w) {
    if (w->stale_tail && w->prealloc_chunk == 0) {
        if (ftruncate(w->fd, (off_t)w->valid_end) != 0) return CBTREE_ERR_IO;
        if (fsync(w->fd) != 0) return CBTREE_ERR_IO;
        w->stale_tail = false;
    }
    return CBTREE_OK;
}

static void wal_ensure_prealloc(BtWAL *w, int64_t need_end) {
#if CBTREE_HAVE_LINUX_NVME
    if (need_end <= w->prealloc_end) return;
    if (w->prealloc_chunk > 0) {
        int64_t chunk = (int64_t)w->prealloc_chunk;
        int64_t target = ((need_end + chunk - 1) / chunk) * chunk;
        int64_t old_end = w->prealloc_end;
        if (w->prealloc_failed) return;
        if (fallocate(w->fd, 0, 0, (off_t)target) == 0) {
            /* Zero-filling turns the unwritten extents into written ones, so a later fdatasync over
             * them commits no extent conversion. It is done even without durability (disable_sync):
             * recovery never zero-fills, so extents left unwritten would slow every later durable
             * session of these files. Only the fsync is skipped then. */
            /* Materialize written extents ONLY past max(old_end, valid_end): never overwrite live WAL! */
            int64_t zoff = old_end > w->valid_end ? old_end : w->valid_end;
            if (zoff < (int64_t)CBTREE_WAL_HEADER_SIZE) zoff = (int64_t)CBTREE_WAL_HEADER_SIZE;
            size_t zcap = 1024U * 1024U;
            uint8_t *zbuf = calloc(1, zcap);
            const uint8_t *zsrc = zbuf ? zbuf : g_zero_page;
            if (!zbuf) zcap = sizeof(g_zero_page);
            bool ok = true;
            while (zoff < target) {
                size_t len = (size_t)(target - zoff);
                if (len > zcap) len = zcap;
                if (bt_pwrite_full(w->fd, zsrc, len, (off_t)zoff) != 0) {
                    ok = false;
                    break;
                }
                zoff += (int64_t)len;
            }
            free(zbuf);
            /* This fsync also flushes earlier, not yet durable frames of the file: a failure may
             * have consumed the error a later fdatasync of theirs would report (fsyncgate). */
            if (ok && !w->no_sync && fsync(w->fd) != 0) ok = false;
            if (!ok) {
                wal_poison(w);
                return;
            }
            w->prealloc_end = target;
        } else if (errno == EOPNOTSUPP || errno == ENOSYS) {
            w->prealloc_failed = true; /* transient errors (ENOSPC, EINTR) retry on the next append */
        }
    } else {
        int64_t chunk = 1024 * 1024;
        int64_t target = ((need_end + chunk - 1) / chunk) * chunk;
        if (fallocate(w->fd, FALLOC_FL_KEEP_SIZE, 0, (off_t)target) == 0) {
            w->prealloc_end = target;
        }
    }
#else
    (void)w;
    (void)need_end;
#endif
}

/* In-memory half of a WAL reset: forget every frame (readers stop resolving pages to the WAL). */
static void wal_reset_mem(BtWAL *w, uint32_t page_size, uint64_t new_salt, uint32_t db_id) {
    if (new_salt != w->salt) w->stale_tail = false; /* old-salt frames are never replayed */
    wal_clear_mem(w);
    w->page_size = page_size;
    w->db_id = db_id;
    w->salt = new_salt;
    w->valid_end = (int64_t)CBTREE_WAL_HEADER_SIZE;
}

/* On-disk half of a WAL reset: new header with `new_salt`, then truncate (or keep the
 * preallocated extent) and sync. Touches only writer-side state, so it can run without cache_mu
 * once wal_reset_mem() has run under it. */
static CbtreeStatus wal_reset_file(BtWAL *w, uint32_t page_size, uint64_t new_salt, uint32_t db_id, bool do_sync) {
    uint8_t hdr[CBTREE_WAL_HEADER_SIZE];
    encode_wal_header(hdr, page_size, new_salt, db_id);
    if (bt_pwrite_full(w->fd, hdr, CBTREE_WAL_HEADER_SIZE, 0) != 0) return CBTREE_ERR_IO;
    if (w->prealloc_chunk > 0 && !w->prealloc_failed) {
        wal_ensure_prealloc(w, (int64_t)w->prealloc_chunk);
        if (wal_poisoned(w)) return CBTREE_ERR_IO;
        if (do_sync && fdatasync(w->fd) != 0) {
            wal_poison(w);
            return CBTREE_ERR_IO;
        }
    } else {
        /* Appending WAL, or one whose filesystem cannot preallocate: truncate, so it cannot grow
         * without bound. */
        if (ftruncate(w->fd, (off_t)CBTREE_WAL_HEADER_SIZE) != 0) return CBTREE_ERR_IO;
        w->prealloc_end = 0;
        if (do_sync && fsync(w->fd) != 0) {
            wal_poison(w);
            return CBTREE_ERR_IO;
        }
    }
    if (do_sync) {
        uint64_t wlsn = atomic_load_explicit(&w->written_lsn, memory_order_acquire);
        pthread_mutex_lock(&w->sync_mu);
        if (wlsn > w->durable_lsn) w->durable_lsn = wlsn;
        pthread_cond_broadcast(&w->sync_cv);
        pthread_mutex_unlock(&w->sync_mu);
    }
    return CBTREE_OK;
}

static CbtreeStatus bt_wal_reset(BtWAL *w, uint32_t page_size, uint64_t new_salt, uint32_t db_id, bool do_sync) {
    CbtreeStatus st = wal_reset_file(w, page_size, new_salt, db_id, do_sync);
    if (st != CBTREE_OK) return st;
    wal_reset_mem(w, page_size, new_salt, db_id);
    return CBTREE_OK;
}

/* Swaps the per-file state (fd, path, salt, index, frame bookkeeping) of two WAL handles, keeping
 * each handle's group-commit state. Used by WAL rotation: `p->wal` stays the active handle (writers
 * and group-commit waiters keep using the same pointer) while its file becomes the frozen one. */
static void wal_swap_files(BtWAL *a, BtWAL *b) {
#define WAL_SWAP_FIELD(f) do { __typeof__(a->f) t_ = a->f; a->f = b->f; b->f = t_; } while (0)
    char tpath[sizeof(a->path)];
    memcpy(tpath, a->path, sizeof(tpath));
    memcpy(a->path, b->path, sizeof(tpath));
    memcpy(b->path, tpath, sizeof(tpath));
    { int tfd = a->fd; __atomic_store_n(&a->fd, b->fd, __ATOMIC_RELEASE); __atomic_store_n(&b->fd, tfd, __ATOMIC_RELEASE); }
    WAL_SWAP_FIELD(page_size);
    WAL_SWAP_FIELD(db_id);
    WAL_SWAP_FIELD(salt);
    WAL_SWAP_FIELD(valid_end);
    WAL_SWAP_FIELD(last_lsn);
    WAL_SWAP_FIELD(committed_frames);
    { BtWALIndexSlot *t = a->index_slots;
      __atomic_store_n(&a->index_slots, b->index_slots, __ATOMIC_RELEASE);
      __atomic_store_n(&b->index_slots, t, __ATOMIC_RELEASE); }
    WAL_SWAP_FIELD(index_cap);
    { size_t tc = a->index_count;
      __atomic_store_n(&a->index_count, b->index_count, __ATOMIC_RELEASE);
      __atomic_store_n(&b->index_count, tc, __ATOMIC_RELEASE); }
    WAL_SWAP_FIELD(txns);
    WAL_SWAP_FIELD(txn_count);
    WAL_SWAP_FIELD(txn_cap);
    WAL_SWAP_FIELD(logical_batches);
    WAL_SWAP_FIELD(logical_batch_count);
    WAL_SWAP_FIELD(logical_batch_cap);
    WAL_SWAP_FIELD(prealloc_end);
    WAL_SWAP_FIELD(stale_tail);
#undef WAL_SWAP_FIELD
    /* Cold loads validate a WAL frame location against reset_seq: invalidate both. */
    a->reset_seq++;
    b->reset_seq++;
}

static CbtreeStatus bt_wal_prepare_txn_bytes(BtWAL *w, size_t total_bytes, uint8_t **out_buf) {
    if (total_bytes > w->write_buf_cap) {
        uint8_t *nb = bt_alloc_aligned64(total_bytes);
        if (!nb) return CBTREE_ERR_NOMEM;
        free(w->write_buf);
        w->write_buf = nb;
        w->write_buf_cap = total_bytes;
    }
    *out_buf = w->write_buf;
    return CBTREE_OK;
}

/* Grows the index (under `index_mu`: readers probe it under cache_mu) so `extra` more pages fit
 * without wal_index_set() growing it. */
static CbtreeStatus wal_index_reserve(BtWAL *w, size_t extra, pthread_mutex_t *index_mu,
                                     _Atomic uint64_t *index_seq) {
    size_t ncap = w->index_cap == 0 ? 64 : w->index_cap;
    while ((w->index_count + extra) * 10 >= ncap * 6) ncap *= 2;
    if (ncap == w->index_cap) return CBTREE_OK;
    pthread_mutex_lock(index_mu);
    cache_seq_enter(index_seq);
    CbtreeStatus st = wal_index_grow(w, ncap);
    cache_seq_exit(index_seq);
    pthread_mutex_unlock(index_mu);
    return st;
}

/* Writes a prepared transaction (caller holds write_mu, NOT cache_mu): frame headers, checksums,
 * pwrite (RWF_DSYNC with `do_sync`). Readers keep resolving pages to the previous images until
 * bt_wal_index_txn() runs, so the syscall stays out of cache_mu. Everything that could fail is done
 * here, before or instead of the write: a frame on disk past an error could be replayed later. */
static inline uint32_t crc32_append_zeros(uint32_t crc_state, uint32_t zero_len);

/* wal_frame_checksum() of a page frame, derived from `page_state`: the raw CRC state of its
 * payload with the page-checksum field (bytes 4..7) read as zeros, which encoding computed
 * anyway (bt_node_encode_state). The CRC is affine in its input, so with A_n = appending n zero
 * bytes and r_h the state after the 44-byte header:
 *   state(hdr || payload) = A_plen(r_h ^ init) ^ page_state ^ A_(plen-8)(crc_0(0000 || cksum))
 * which costs two zero extensions instead of hashing the payload a second time. */
static uint32_t wal_frame_checksum_derived(const uint8_t *hdr, const uint8_t *payload, uint32_t plen,
                                           uint32_t page_state) {
    uint32_t rh = bt_crc32_update(bt_crc32_init(), hdr, 44);
    uint32_t a = crc32_append_zeros(rh ^ 0xFFFFFFFFU, plen);
    const uint8_t d[8] = {0, 0, 0, 0, payload[4], payload[5], payload[6], payload[7]};
    uint32_t b = crc32_append_zeros(bt_crc32_update(0, d, 8), plen - 8);
    return bt_crc32_final(a ^ page_state ^ b);
}

/* payload_states: NULL, or per frame (1 << 32 | state) for a page encoded by
 * bt_node_encode_state (frames with 0 are hashed in full). */
static CbtreeStatus bt_wal_write_txn(BtWAL *w, uint64_t lsn, CbtreeOpType op,
                                     const CbtreePageID *page_ids, const uint32_t *payload_lens,
                                     const uint64_t *payload_states,
                                     size_t frame_count, bool do_sync, pthread_mutex_t *index_mu, _Atomic uint64_t *index_seq,
                                     int64_t *out_start) {
    if (wal_poisoned(w)) return CBTREE_ERR_IO;
    *out_start = w->valid_end;
    if (frame_count == 0) return CBTREE_OK;

    CbtreeStatus st = wal_index_reserve(w, frame_count, index_mu, index_seq);
    if (st != CBTREE_OK) return st;
    int64_t start_offset = w->valid_end;
    st = wal_record_txn_summary(w, lsn, op, start_offset, page_ids, (uint32_t)frame_count);
    if (st != CBTREE_OK) return st;

    uint8_t *buf = w->write_buf;
    size_t pos = 0;

    for (size_t i = 0; i < frame_count; i++) {
        uint32_t plen = payload_lens[i];
        uint16_t enc_plen = (plen == w->page_size) ? 0U : (uint16_t)plen;
        uint8_t *hdr = buf + pos;
        const uint8_t *payload = hdr + CBTREE_WAL_FRAME_HEADER_SIZE;

        uint8_t flags = (i == frame_count - 1) ? CBTREE_WAL_FLAG_COMMIT : 0;
        bt_put_u32(hdr + 0, CBTREE_WAL_FRAME_MAGIC);
        bt_put_u64(hdr + 4, w->salt);
        bt_put_u64(hdr + 12, lsn);
        bt_put_u64(hdr + 20, page_ids[i]);
        bt_put_u32(hdr + 28, (uint32_t)i);
        bt_put_u32(hdr + 32, (uint32_t)frame_count);
        hdr[36] = (uint8_t)op;
        hdr[37] = flags;
        bt_put_u16(hdr + 38, enc_plen);
        bt_put_u32(hdr + 40, w->page_size);
        uint32_t sum = payload_states && (payload_states[i] >> 32) && plen >= CBTREE_PAGE_HEADER_SIZE
                           ? wal_frame_checksum_derived(hdr, payload, plen, (uint32_t)payload_states[i])
                           : wal_frame_checksum(hdr, payload, plen);
        bt_put_u32(hdr + 44, sum);

        pos += (size_t)CBTREE_WAL_FRAME_HEADER_SIZE + (size_t)plen;
    }

    wal_ensure_prealloc(w, start_offset + (int64_t)pos);
    if (CBTREE_UNLIKELY(wal_poisoned(w))) {
        wal_drop_last_txn_summary(w);
        return CBTREE_ERR_IO;
    }

    struct timespec f0, f1;
    if (do_sync) clock_gettime(CLOCK_MONOTONIC, &f0);
    int werr = do_sync ? bt_pwrite_dsync(w->fd, buf, pos, (off_t)start_offset)
                       : bt_pwrite_full(w->fd, buf, pos, (off_t)start_offset);
    if (werr != 0) {
        int saved_errno = errno;
        wal_drop_last_txn_summary(w);
        if (do_sync) wal_poison_with(w, saved_errno, "wal physical write_dsync failed");
        if (w->prealloc_chunk == 0) {
            if (ftruncate(w->fd, (off_t)start_offset) != 0) {
                /* Best-effort cleanup after write failure. */
            }
        }
        return CBTREE_ERR_IO;
    }
    if (do_sync) {
        clock_gettime(CLOCK_MONOTONIC, &f1);
        uint64_t lat = (uint64_t)(f1.tv_sec - f0.tv_sec) * 1000000000ULL + (uint64_t)f1.tv_nsec - (uint64_t)f0.tv_nsec;
        metrics_record_sync(w->metrics, lat, atomic_load_explicit(&w->fsync_ewma_ns, memory_order_relaxed));
    }
    if (w->metrics) atomic_fetch_add_explicit(&w->metrics->wal_bytes_written, (uint64_t)pos, memory_order_relaxed);

    w->valid_end = start_offset + (int64_t)pos;
    w->committed_frames += (uint32_t)frame_count;
    w->last_lsn = lsn;
    atomic_store_explicit(&w->written_lsn, lsn, memory_order_release);
    if (do_sync) {
        pthread_mutex_lock(&w->sync_mu);
        if (lsn > w->durable_lsn) w->durable_lsn = lsn;
        pthread_mutex_unlock(&w->sync_mu);
    }
    return CBTREE_OK;
}

/* Makes a transaction written by bt_wal_write_txn() at `start` visible to readers (caller holds
 * cache_mu, in the same section that publishes the pages). Capacity was reserved: cannot fail. */
static void bt_wal_index_txn(BtWAL *w, const CbtreePageID *page_ids, const uint32_t *payload_lens,
                             size_t frame_count, int64_t start) {
    int64_t off = start;
    for (size_t i = 0; i < frame_count; i++) {
        uint32_t plen = payload_lens[i];
        int64_t pay_off = off + (int64_t)CBTREE_WAL_FRAME_HEADER_SIZE;
        (void)wal_index_set(w, page_ids[i], wal_pack_loc(pay_off, plen, w->page_size));
        off += (int64_t)CBTREE_WAL_FRAME_HEADER_SIZE + (int64_t)plen;
    }
}

static CbtreeStatus bt_wal_append_logical_prepacked(BtWAL *w, uint64_t lsn, size_t count,
                                                    uint8_t *buf, size_t payload_len,
                                                    uint32_t pay_crc0, bool do_sync) {
    if (wal_poisoned(w)) return CBTREE_ERR_IO;
    if (count == 0) return CBTREE_OK;
    size_t total_bytes = (size_t)CBTREE_WAL_LOGICAL_HDR_SIZE + payload_len;

    bt_put_u32(buf + 0, CBTREE_WAL_LOGICAL_MAGIC);
    bt_put_u64(buf + 4, w->salt);
    bt_put_u64(buf + 12, lsn);
    bt_put_u32(buf + 20, (uint32_t)count);
    bt_put_u32(buf + 24, (uint32_t)payload_len);
    uint32_t hc = bt_crc32_update(bt_crc32_init(), buf, 28);
    size_t rem = payload_len;
    while (rem >= (1U << 19)) {
        hc = crc32_append_zeros(hc, 1U << 19);
        rem -= (1U << 19);
    }
    if (rem > 0) hc = crc32_append_zeros(hc, (uint32_t)rem);
    bt_put_u32(buf + 28, bt_crc32_final(hc ^ pay_crc0));

    int64_t start_offset = w->valid_end;
    CbtreePageID dummy_pid = CBTREE_META_PAGE_ID;
    CbtreeStatus st = wal_record_txn_summary(w, lsn, CBTREE_OP_BATCH, start_offset, &dummy_pid, 1);
    if (st != CBTREE_OK) return st;
    wal_ensure_prealloc(w, start_offset + (int64_t)total_bytes);
    if (CBTREE_UNLIKELY(wal_poisoned(w))) {
        wal_drop_last_txn_summary(w);
        return CBTREE_ERR_IO;
    }

    struct timespec f0, f1;
    if (do_sync) clock_gettime(CLOCK_MONOTONIC, &f0);
    int werr = do_sync ? bt_pwrite_dsync(w->fd, buf, total_bytes, (off_t)start_offset)
                       : bt_pwrite_full(w->fd, buf, total_bytes, (off_t)start_offset);
    if (werr != 0) {
        int saved_errno = errno;
        wal_drop_last_txn_summary(w);
        if (do_sync) wal_poison_with(w, saved_errno, "wal logical write_dsync failed");
        if (w->prealloc_chunk == 0) {
            if (ftruncate(w->fd, (off_t)start_offset) != 0) {}
        }
        return CBTREE_ERR_IO;
    }
    if (do_sync) {
        clock_gettime(CLOCK_MONOTONIC, &f1);
        uint64_t lat = (uint64_t)(f1.tv_sec - f0.tv_sec) * 1000000000ULL + (uint64_t)f1.tv_nsec - (uint64_t)f0.tv_nsec;
        metrics_record_sync(w->metrics, lat, atomic_load_explicit(&w->fsync_ewma_ns, memory_order_relaxed));
    }

    w->valid_end = start_offset + (int64_t)total_bytes;
    w->committed_frames++;
    w->last_lsn = lsn;
    if (w->metrics) {
        atomic_fetch_add_explicit(&w->metrics->wal_bytes_written, (uint64_t)total_bytes, memory_order_relaxed);
    }
    atomic_store_explicit(&w->written_lsn, lsn, memory_order_release);
    if (do_sync) {
        pthread_mutex_lock(&w->sync_mu);
        if (lsn > w->durable_lsn) w->durable_lsn = lsn;
        pthread_mutex_unlock(&w->sync_mu);
    }
    return CBTREE_OK;
}

static CbtreeStatus bt_wal_append_logical_batch(BtWAL *w, uint64_t lsn,
                                                const void *const *keys, const size_t *key_lens,
                                                const void *const *vals, const size_t *val_lens,
                                                size_t count, bool do_sync) {
    if (wal_poisoned(w)) return CBTREE_ERR_IO;
    if (count == 0) return CBTREE_OK;
    size_t payload_len = 0;
    for (size_t i = 0; i < count; i++) {
        payload_len += 7U + key_lens[i] + val_lens[i]; /* op(1) + klen(2) + vlen(4) + k + v */
    }
    size_t total_bytes = (size_t)CBTREE_WAL_LOGICAL_HDR_SIZE + payload_len;
    uint8_t *buf = NULL;
    CbtreeStatus st = bt_wal_prepare_txn_bytes(w, total_bytes, &buf);
    if (st != CBTREE_OK) return st;

    uint8_t *hdr = buf;
    uint8_t *pay = buf + CBTREE_WAL_LOGICAL_HDR_SIZE;
    size_t off = 0;
    for (size_t i = 0; i < count; i++) {
        pay[off++] = 1; /* PUT */
        bt_put_u16(pay + off, (uint16_t)key_lens[i]);
        off += 2;
        bt_put_u32(pay + off, (uint32_t)val_lens[i]);
        off += 4;
        if (key_lens[i] > 0) {
            memcpy(pay + off, keys[i], key_lens[i]);
            off += key_lens[i];
        }
        if (val_lens[i] > 0) {
            memcpy(pay + off, vals[i], val_lens[i]);
            off += val_lens[i];
        }
    }

    bt_put_u32(hdr + 0, CBTREE_WAL_LOGICAL_MAGIC);
    bt_put_u64(hdr + 4, w->salt);
    bt_put_u64(hdr + 12, lsn);
    bt_put_u32(hdr + 20, (uint32_t)count);
    bt_put_u32(hdr + 24, (uint32_t)payload_len);
    uint32_t c = bt_crc32_init();
    c = bt_crc32_update(c, hdr, 28);
    c = bt_crc32_update(c, pay, payload_len);
    bt_put_u32(hdr + 28, bt_crc32_final(c));

    /* Record the summary first: an OOM after the write would leave a replayable record behind. */
    int64_t start_offset = w->valid_end;
    CbtreePageID dummy_pid = CBTREE_META_PAGE_ID;
    st = wal_record_txn_summary(w, lsn, CBTREE_OP_BATCH, start_offset, &dummy_pid, 1);
    if (st != CBTREE_OK) return st;
    wal_ensure_prealloc(w, start_offset + (int64_t)total_bytes);
    if (CBTREE_UNLIKELY(wal_poisoned(w))) {
        wal_drop_last_txn_summary(w);
        return CBTREE_ERR_IO;
    }

    struct timespec f0, f1;
    if (do_sync) clock_gettime(CLOCK_MONOTONIC, &f0);
    int werr = do_sync ? bt_pwrite_dsync(w->fd, buf, total_bytes, (off_t)start_offset)
                       : bt_pwrite_full(w->fd, buf, total_bytes, (off_t)start_offset);
    if (werr != 0) {
        int saved_errno = errno;
        wal_drop_last_txn_summary(w);
        if (do_sync) wal_poison_with(w, saved_errno, "wal logical write_dsync failed");
        if (w->prealloc_chunk == 0) {
            if (ftruncate(w->fd, (off_t)start_offset) != 0) {}
        }
        return CBTREE_ERR_IO;
    }
    if (do_sync) {
        clock_gettime(CLOCK_MONOTONIC, &f1);
        uint64_t lat = (uint64_t)(f1.tv_sec - f0.tv_sec) * 1000000000ULL + (uint64_t)f1.tv_nsec - (uint64_t)f0.tv_nsec;
        metrics_record_sync(w->metrics, lat, atomic_load_explicit(&w->fsync_ewma_ns, memory_order_relaxed));
    }

    w->valid_end = start_offset + (int64_t)total_bytes;
    w->committed_frames++;
    w->last_lsn = lsn;
    if (w->metrics) {
        atomic_fetch_add_explicit(&w->metrics->wal_bytes_written, (uint64_t)total_bytes, memory_order_relaxed);
    }
    atomic_store_explicit(&w->written_lsn, lsn, memory_order_release);
    if (do_sync) {
        pthread_mutex_lock(&w->sync_mu);
        if (lsn > w->durable_lsn) w->durable_lsn = lsn;
        pthread_mutex_unlock(&w->sync_mu);
    }
    return CBTREE_OK;
}

static CbtreeStatus bt_wal_read_page(const BtWAL *w, CbtreePageID id, uint8_t *out_buf, bool *out_found) {
    int64_t packed = 0;
    if (!wal_index_get(w, id, &packed)) {
        *out_found = false;
        return CBTREE_OK;
    }
    int64_t off = wal_unpack_off(packed);
    uint32_t plen = wal_unpack_len(packed, w->page_size);
    ssize_t n = bt_pread_full(w->fd, out_buf, plen, (off_t)off);
    if (n < (ssize_t)plen) return CBTREE_ERR_IO;
    if (plen < w->page_size) {
        memset(out_buf + plen, 0, w->page_size - plen);
    }
    *out_found = true;
    return CBTREE_OK;
}

static CbtreeStatus bt_wal_dirty_page_ids(const BtWAL *w, CbtreePageID **out_ids, size_t *out_count) {
    *out_ids = NULL;
    *out_count = 0;
    if (w->index_count == 0) return CBTREE_OK;

    CbtreePageID *ids = malloc(w->index_count * sizeof(CbtreePageID));
    if (!ids) return CBTREE_ERR_NOMEM;
    size_t k = 0;
    for (size_t i = 0; i < w->index_cap; i++) {
        if (w->index_slots[i].payload_offset >= 0) {
            ids[k++] = w->index_slots[i].page_id;
        }
    }
    *out_ids = ids;
    *out_count = k;
    return CBTREE_OK;
}

static int64_t bt_wal_file_size(const BtWAL *w) {
    if (!w || w->fd < 0) return 0;
    struct stat st;
    if (fstat(w->fd, &st) != 0) return w->valid_end;
    return (int64_t)st.st_size;
}

static CbtreeStatus bt_wal_sync(BtWAL *w) {
    if (!w || w->fd < 0) return CBTREE_OK;
    struct timespec f0, f1;
    clock_gettime(CLOCK_MONOTONIC, &f0);
    if (fdatasync(w->fd) == 0) {
        clock_gettime(CLOCK_MONOTONIC, &f1);
        uint64_t lat = (uint64_t)(f1.tv_sec - f0.tv_sec) * 1000000000ULL + (uint64_t)f1.tv_nsec - (uint64_t)f0.tv_nsec;
        metrics_record_sync(w->metrics, lat, atomic_load_explicit(&w->fsync_ewma_ns, memory_order_relaxed));
        return CBTREE_OK;
    }
    wal_poison_with(w, errno, "bt_wal_sync fdatasync failed");
    return CBTREE_ERR_IO;
}

static CbtreeStatus bt_wal_get_info(const BtWAL *w, CbtreeWALInfo *out_info) {
    memset(out_info, 0, sizeof(*out_info));
    snprintf(out_info->path, sizeof(out_info->path), "%s", w->path);
    out_info->file_size = bt_wal_file_size(w);
    out_info->valid_end_offset = w->valid_end;
    out_info->salt = w->salt;
    out_info->page_size = w->page_size;
    out_info->committed_txns = w->txn_count;
    out_info->committed_frames = w->committed_frames;
    out_info->dirty_page_count = (uint32_t)w->index_count;

    if (w->txn_count > 0) {
        out_info->txns = calloc(w->txn_count, sizeof(CbtreeWALRecordSummary));
        if (!out_info->txns) return CBTREE_ERR_NOMEM;
        out_info->txn_count = w->txn_count;
        for (uint32_t i = 0; i < w->txn_count; i++) {
            const BtWALTxnEntry *src_e = &w->txns[i];
            out_info->txns[i].lsn = src_e->lsn;
            out_info->txns[i].op = src_e->op;
            out_info->txns[i].offset = src_e->offset;
            out_info->txns[i].page_count = src_e->page_count;
            if (src_e->page_count > 0) {
                CbtreePageID *pc = malloc(src_e->page_count * sizeof(CbtreePageID));
                if (!pc) {
                    cbtree_wal_info_free(out_info);
                    return CBTREE_ERR_NOMEM;
                }
                const CbtreePageID *src_p = src_e->page_count <= 4 ? src_e->inline_pages : src_e->heap_pages;
                memcpy(pc, src_p, src_e->page_count * sizeof(CbtreePageID));
                out_info->txns[i].pages = pc;
            }
        }
    }
    return CBTREE_OK;
}

/* ==========================================================================
 * Section 5: Pager, Flat SoA Nodes, LRU Cache & Transaction Pool
 * ========================================================================== */




#define CBTREE_META_LEGACY_SIZE  84U
#define CBTREE_META_ENCODED_SIZE 92U
#define CBTREE_LEAF_REC_HDR_SIZE 4U
#define CBTREE_INT_REC_HDR_SIZE 10U
#define CBTREE_VAL_OVERFLOW_FLAG 0x8000U
#define CBTREE_VAL_LEN_MASK 0x7FFFU
#define CBTREE_OVERFLOW_STUB_SIZE 12U

static inline bool bt_val_is_overflow(uint16_t raw_vlen) {
    return (raw_vlen & CBTREE_VAL_OVERFLOW_FLAG) != 0;
}

static inline uint16_t bt_val_inline_len(uint16_t raw_vlen) {
    return (uint16_t)(raw_vlen & CBTREE_VAL_LEN_MASK);
}

typedef enum {
    CBTREE_PAGE_INVALID = 0,
    CBTREE_PAGE_LEAF = 1,
    CBTREE_PAGE_INTERNAL = 2,
    CBTREE_PAGE_FREE = 3,
    CBTREE_PAGE_OVERFLOW = 4
} BtPageType;

typedef struct {
    uint32_t version;
    uint32_t page_size;
    CbtreePageID root_page_id;
    uint64_t page_count;
    CbtreePageID free_list_head;
    uint64_t free_page_count;
    uint64_t entry_count;
    uint64_t last_lsn;
    uint64_t checkpoint_lsn;
    uint64_t checkpoint_epoch;
    uint32_t db_id; /* non-zero random DB identity (0 = legacy format) */
} BtMetaPage;

/*
 * Cacheline-optimized Structure-of-Arrays (SoA) B+Tree Node:
 * - Cacheline 0 (bytes 0..63): All hot lookup fields (id, key_prefixes, keys,
 *   key_lens, children, count, cap, flags, vals).
 * - Cacheline 1 (bytes 64..127): Cold / scan / arena management fields.
 *
 * `key_prefixes[i]` stores the big-endian first 8 bytes of key[i]:
 *   8 keys fit into a single 64B cacheline so binary search avoids pointer chasing.
 *
 * When `uses_arena == 1` (all read-only nodes in LRU cache), every key and value
 * payload lives contiguously inside one 64B-aligned `arena` slab (all keys packed
 * first, then all values) for optimal sequential scan & L1/L2 locality.
 */
/* Compact 8-byte leaf entry metadata: fetches key/val offsets & lengths in ONE 64-bit load. */
typedef struct {
    uint16_t k_off;    /* byte offset into leaf->arena */
    uint16_t k_len;
    uint16_t v_off;    /* byte offset into leaf->arena */
    uint16_t raw_vlen; /* includes CBTREE_VAL_OVERFLOW_FLAG */
} BtLeafSlot;
_Static_assert(sizeof(BtLeafSlot) == 8, "BtLeafSlot must be 8 bytes");

typedef struct BtNode {
    /* --- Cacheline 0 (64 bytes exact): 100% of hot read-only lookup fields --- */
    uint32_t *key_prefixes;               /*  0..7  (16 keys per 64B cacheline!) */
    union {
        BtLeafSlot *slots;                /*  8..15 (LEAF: 8B compact slot table) */
        struct BtNode *_Atomic *swizzled; /*  8..15 (INTERNAL: atomic direct child pointers) */
    };
    uint8_t *arena;                       /* 16..23 (contiguous 64B-aligned key/val slab) */
    uint8_t **keys;                       /* 24..31 */
    uint16_t *key_lens;                   /* 32..39 */
    uint16_t count;                       /* 40..41 (num_entries for LEAF, num_keys for INTERNAL) */
    uint16_t cap;                         /* 42..43 */
    uint16_t prefix_len;                  /* 44..45 (per-node common key prefix length) */
    uint16_t swizzle_parent_idx;          /* 46..47 (slot index in swizzle_parent->swizzled[]) */
    uint8_t type;                         /* 48     (BtPageType) */
    uint8_t is_dirty;                     /* 49     (used by BtTxState) */
    uint8_t uses_arena;                   /* 50     (1 => has contiguous `arena`) */
    uint8_t has_heap_ptrs;                /* 51     (count of heap-allocated mutations) */
    uint8_t is_flat;                      /* 52     (1 => single-allocation flat slab) */
    _Atomic uint8_t ref;                  /* 53     (CLOCK reference bit, set by lock-free hits) */
    _Atomic uint16_t file_gen;            /* 54..55 (page-file generation when cached; 0 = tx-private;
                                           *         CBTREE_GEN_SUPERSEDED / _EVICTED once out of the cache) */
    uint8_t **vals;                       /* 56..63 (LEAF mutable/scan) */

    /* --- Cacheline 1 (64 bytes exact): Cold / link / page ID / swizzle back-link --- */
    CbtreePageID id;                          /* 64..71  */
    union {
        CbtreePageID *children;               /* 72..79  (INTERNAL only: persistent child page IDs) */
        struct BtNode *_Atomic swizzled_next; /* 72..79  (LEAF only: atomic direct next-leaf pointer!) */
    };
    uint16_t *val_lens;                   /* 80..87  (LEAF only) */
    uint8_t *hash_tags;                   /* 88..95  (LEAF only: 1B hash tag per key) */
    CbtreePageID prev_page;               /* 96..103 */
    CbtreePageID next_page;               /* 104..111 */
    uint32_t arena_size;                  /* 112..115 */
    uint32_t arena_cap;                   /* 116..119 */
    union {
        struct BtNode *swizzle_parent;    /* 120..127 (while cached) */
        _Atomic uint64_t evict_seq;       /* 120..127 (publish_seq at eviction, file_gen == CBTREE_GEN_EVICTED) */
    };
} BtNode;

_Static_assert(offsetof(BtNode, id) == 64, "BtNode hot read fields must pack into cacheline 0 (64 bytes)");
_Static_assert(sizeof(BtNode) == 128, "BtNode must be exactly 128 bytes (2 cachelines)");

/* Stamp of a cached node that a commit replaced with a newer version. Its child / next / prev IDs
 * now resolve to pages that may cover different key ranges (after a split, merge or rebalance),
 * so no ID may be resolved from it: every such load retries from the current root. File
 * generations never take this value (nor 0). */
#define CBTREE_GEN_SUPERSEDED 0xFFFFu
/* Stamp of a node evicted while current (clean). It stays valid until the next publish, which may
 * rewrite its page: evict_seq records publish_seq at eviction. */
#define CBTREE_GEN_EVICTED 0xFFFEu

/* Node lifecycle & helpers */
static BtNode *bt_node_new(CbtreePageID id, BtPageType type);
/* Hybrid-arena mutable clone: copies arena in one memcpy; new mutations allocate individually. */
static BtNode *bt_node_clone_mutable(const BtNode *src);
/* Compact read-only clone (uses_arena == 1, has_heap_ptrs == 0) for LRU cache. */
static BtNode *bt_node_clone_compact_ex(const BtNode *src, uint32_t slot_headroom, uint32_t arena_headroom);
static void bt_node_free(BtNode *n);

static inline bool bt_ptr_in_arena(const BtNode *n, const void *ptr) {
    if (!n->arena || !ptr) return false;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t base = (uintptr_t)n->arena;
    return p >= base && (p - base) < n->arena_size;
}

static inline void bt_node_free_ptr(const BtNode *n, void *ptr) {
    if (ptr && !bt_ptr_in_arena(n, ptr)) {
        free(ptr);
    }
}

/* Bump-allocates `len` bytes inside `n->arena` if space remains, else falls back to malloc. */
static uint8_t *bt_node_alloc_bytes(BtNode *n, const void *src, size_t len, bool *oom);

/* Detaches ownership of `ptr` from `src` when moving an entry to another node. */
static uint8_t *bt_node_take_ptr(const BtNode *src, uint8_t *ptr, uint16_t len, bool *oom);

static uint32_t bt_leaf_entry_size(uint16_t key_len, uint16_t val_len);
static uint32_t bt_internal_key_size(uint16_t key_len);
static uint32_t bt_node_payload_size(const BtNode *n);
static bool bt_node_fits(const BtNode *n, uint32_t page_size);

/* Recomputes node->prefix_len and refreshes key_prefixes[] from offset prefix_len. */
static void bt_node_recompute_prefix(BtNode *n);

/*
 * Finds the first index `i` in [0, n] with `pfxs[i] >= kpfx`.
 * Uses AVX2 8-way 32-bit SIMD scan for small nodes (n <= 64, <= 4 cachelines) and
 * branchless cmov binary search for larger nodes (zero branch mispredictions).
 */
static inline size_t bt_prefix_lower_bound(const uint32_t *pfxs, uint32_t n, uint32_t kpfx) {
    if (CBTREE_UNLIKELY(n == 0)) return 0;
#if defined(__AVX2__)
    if (n <= 64) {
        const __m256i sign = _mm256_set1_epi32((int)0x80000000U);
        const __m256i vkey = _mm256_xor_si256(_mm256_set1_epi32((int)kpfx), sign);
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256i vp = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(pfxs + i)), sign);
            __m256i lt = _mm256_cmpgt_epi32(vkey, vp);
            int mask = _mm256_movemask_ps(_mm256_castsi256_ps(lt));
            if (mask != 0xFF) {
                return (size_t)i + (size_t)__builtin_ctz((unsigned)(~mask & 0xFF));
            }
        }
        while (i < n && pfxs[i] < kpfx) i++;
        return i;
    }
    {
        /* Two-level search for large nodes: instead of ~log2(n) dependent loads (binary search),
         * count the 32-entry blocks whose last prefix is < kpfx with independent loads (they
         * issue in parallel), then count with SIMD inside the one block that holds the lower bound. */
        enum { S = 32 };
        const __m256i sign = _mm256_set1_epi32((int)0x80000000U);
        const __m256i vkey = _mm256_xor_si256(_mm256_set1_epi32((int)kpfx), sign);
        uint32_t nb = n / S;
        uint32_t blk = 0;
        for (uint32_t j = 0; j < nb; j++) blk += (uint32_t)(pfxs[j * S + (S - 1)] < kpfx);
        uint32_t start = blk * S;
        /* Sorted: the entries < kpfx are a prefix of the block, so counting them (branch-free,
         * no unpredictable early exit) gives the lower bound. */
        uint32_t lt = 0;
        if (CBTREE_LIKELY(start + S <= n)) {
            const uint32_t *b = pfxs + start;
            for (int v = 0; v < S / 8; v++) {
                __m256i vp = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(b + 8 * v)), sign);
                lt += (uint32_t)__builtin_popcount(
                    (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(vkey, vp))));
            }
        } else {
            for (uint32_t i = start; i < n; i++) lt += (uint32_t)(pfxs[i] < kpfx);
        }
        return (size_t)start + lt;
    }
#endif
    size_t base = 0;
    size_t len = n;
    while (len > 1) {
        size_t half = len >> 1;
        size_t mid = base + half;
        base = (pfxs[mid] < kpfx) ? mid : base;
        len -= half;
    }
    return base + (size_t)(pfxs[base] < kpfx);
}

static CBTREE_ALWAYS_INLINE const uint8_t *bt_leaf_key_at(const BtNode *leaf, size_t idx, size_t *out_len) {
    if (CBTREE_LIKELY(leaf->slots != NULL)) {
        BtLeafSlot sl = leaf->slots[idx];
        *out_len = sl.k_len;
        return leaf->arena + sl.k_off;
    }
    *out_len = leaf->key_lens[idx];
    return leaf->keys[idx];
}

/*
 * Inlined per-node prefix-stripped search in Leaf node with 1-byte hash-tag filtering.
 * Works on both slot-only flat leaves (`leaf->slots != NULL`) and mutable heap leaves.
 */
static inline size_t bt_node_find_leaf(const BtNode *leaf, const uint8_t *key, size_t key_len,
                                       uint32_t key_prefix0, bool *found) {
    uint32_t n = leaf->count;
    if (CBTREE_UNLIKELY(n == 0)) {
        if (found) *found = false;
        return 0;
    }

    uint16_t plen = leaf->prefix_len;
    uint32_t kpfx = key_prefix0;
    if (plen > 0) {
        size_t k0len = 0;
        const uint8_t *k0 = bt_leaf_key_at(leaf, 0, &k0len);
        size_t cmp_len = key_len < (size_t)plen ? key_len : (size_t)plen;
        int pc = cmp_len > 0 ? memcmp(key, k0, cmp_len) : 0;
        if (pc < 0 || (pc == 0 && key_len < (size_t)plen)) {
            if (found) *found = false;
            return 0;
        }
        if (pc > 0) {
            if (found) *found = false;
            return n;
        }
        kpfx = bt_key_prefix_at(key, key_len, plen);
    }

    const uint32_t *pfxs = leaf->key_prefixes;
    size_t lo = bt_prefix_lower_bound(pfxs, n, kpfx);
    if (lo >= n || pfxs[lo] != kpfx) {
        if (found) *found = false;
        return lo;
    }

    if (CBTREE_LIKELY(lo + 1 == n || pfxs[lo + 1] != kpfx)) {
        size_t lkl = 0;
        const uint8_t *lk = bt_leaf_key_at(leaf, lo, &lkl);
        int cmp = bt_bytes_cmp(lk + plen, lkl - plen, key + plen, key_len - plen);
        if (cmp == 0) {
            if (found) *found = true;
            return lo;
        }
        if (found) *found = false;
        return cmp < 0 ? lo + 1 : lo;
    }

    size_t hi = lo + 1;
    while (hi < n && pfxs[hi] == kpfx) hi++;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        size_t mkl = 0;
        const uint8_t *mk = bt_leaf_key_at(leaf, mid, &mkl);
        int cmp = bt_bytes_cmp(mk + plen, mkl - plen, key + plen, key_len - plen);
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    if (found) {
        size_t lkl = 0;
        const uint8_t *lk = lo < n ? bt_leaf_key_at(leaf, lo, &lkl) : NULL;
        *found = (lo < n && pfxs[lo] == kpfx &&
                  (!leaf->hash_tags || leaf->hash_tags[lo] == bt_key_hash_tag(key, key_len)) &&
                  bt_bytes_cmp(lk + plen, lkl - plen, key + plen, key_len - plen) == 0);
    }
    return lo;
}

/*
 * Ultra-fast read-only lookup for flat leaves using 4B key_prefixes (16 keys/cacheline)
 * and 8B BtLeafSlot: skips already-matched `plen + 4` prefix bytes.
 */
static inline bool bt_node_find_leaf_slot(const BtNode *leaf, const uint8_t *key, size_t key_len,
                                          uint32_t key_prefix0, BtLeafSlot *out_slot) {
    uint32_t n = leaf->count;
    if (CBTREE_UNLIKELY(n == 0)) return false;

    uint16_t plen = leaf->prefix_len;
    uint32_t kpfx = key_prefix0;
    const BtLeafSlot *slots = leaf->slots;
    const uint8_t *arena = leaf->arena;

    if (CBTREE_UNLIKELY(plen > 0)) {
        if (key_len < (size_t)plen || memcmp(key, arena + slots[0].k_off, plen) != 0) {
            return false;
        }
        kpfx = bt_key_prefix_at(key, key_len, plen);
    }

    const uint32_t *pfxs = leaf->key_prefixes;
    size_t lo = bt_prefix_lower_bound(pfxs, n, kpfx);
    if (lo >= n || pfxs[lo] != kpfx) return false;

    size_t skip = (size_t)plen + 4U;
    if (CBTREE_LIKELY(lo + 1 == n || pfxs[lo + 1] != kpfx)) {
        BtLeafSlot sl = slots[lo];
        if (sl.k_len != key_len) return false;
        if (key_len <= skip ||
            memcmp(arena + sl.k_off + skip, key + skip, key_len - skip) == 0) {
            *out_slot = sl;
            return true;
        }
        return false;
    }

    uint8_t tag = bt_key_hash_tag(key, key_len);
    const uint8_t *tags = leaf->hash_tags;
    for (size_t i = lo; i < n && pfxs[i] == kpfx; i++) {
        if (tags && tags[i] != tag) continue;
        BtLeafSlot sl = slots[i];
        if (sl.k_len == key_len &&
            (key_len <= skip ||
             memcmp(arena + sl.k_off + skip, key + skip, key_len - skip) == 0)) {
            *out_slot = sl;
            return true;
        }
    }
    return false;
}

/*
 * Fast-path read-only lookup for cbtree_get / cbtree_get_into (mutable tx leaves):
 */
static inline bool bt_node_find_leaf_exact(const BtNode *leaf, const uint8_t *key, size_t key_len,
                                           uint32_t key_prefix0, size_t *out_idx) {
    uint32_t n = leaf->count;
    if (CBTREE_UNLIKELY(n == 0)) return false;

    uint16_t plen = leaf->prefix_len;
    uint32_t kpfx = key_prefix0;
    if (plen > 0) {
        if (key_len < (size_t)plen || memcmp(key, leaf->keys[0], plen) != 0) {
            return false;
        }
        kpfx = bt_key_prefix_at(key, key_len, plen);
    }

    const uint32_t *pfxs = leaf->key_prefixes;
    size_t lo = bt_prefix_lower_bound(pfxs, n, kpfx);
    if (lo >= n || pfxs[lo] != kpfx) return false;

    size_t skip = (size_t)plen + 4U;
    if (CBTREE_LIKELY(lo + 1 == n || pfxs[lo + 1] != kpfx)) {
        if (leaf->key_lens[lo] == key_len &&
            (key_len <= skip || memcmp(leaf->keys[lo] + skip, key + skip, key_len - skip) == 0)) {
            *out_idx = lo;
            return true;
        }
        return false;
    }

    uint8_t tag = bt_key_hash_tag(key, key_len);
    const uint8_t *tags = leaf->hash_tags;
    for (size_t i = lo; i < n && pfxs[i] == kpfx; i++) {
        if (tags && tags[i] != tag) continue;
        if (leaf->key_lens[i] == key_len &&
            (key_len <= skip || memcmp(leaf->keys[i] + skip, key + skip, key_len - skip) == 0)) {
            *out_idx = i;
            return true;
        }
    }
    return false;
}

/*
 * Inlined per-node prefix-stripped search in Internal node (4B prefixes, 16 keys/cacheline).
 */
static inline size_t bt_node_find_child(const BtNode *internal, const uint8_t *key, size_t key_len,
                                        uint32_t key_prefix0) {
    uint32_t n = internal->count;
    if (CBTREE_UNLIKELY(n == 0)) return 0;

    uint16_t plen = internal->prefix_len;
    uint32_t kpfx = key_prefix0;
    if (CBTREE_UNLIKELY(plen > 0)) {
        size_t cmp_len = key_len < (size_t)plen ? key_len : (size_t)plen;
        int pc = cmp_len > 0 ? memcmp(key, internal->keys[0], cmp_len) : 0;
        if (pc < 0 || (pc == 0 && key_len < (size_t)plen)) return 0;
        if (pc > 0) return n;
        kpfx = bt_key_prefix_at(key, key_len, plen);
    }

    const uint32_t *pfxs = internal->key_prefixes;
    size_t lo = bt_prefix_lower_bound(pfxs, n, kpfx);
    if (lo >= n || pfxs[lo] != kpfx) return lo;

    while (lo < n && pfxs[lo] == kpfx) {
        if (bt_bytes_cmp(key + plen, key_len - plen,
                         internal->keys[lo] + plen, internal->key_lens[lo] - plen) < 0) {
            return lo;
        }
        lo++;
    }
    return lo;
}

static CbtreeStatus bt_leaf_ensure_cap(BtNode *leaf, size_t need);
static CbtreeStatus bt_internal_ensure_cap(BtNode *internal, size_t need_keys);

static CbtreeStatus bt_node_encode_ex(const BtNode *n, uint32_t page_size, uint8_t *out_buf, uint32_t *out_used_len);
static CbtreeStatus bt_node_encode_state(const BtNode *n, uint32_t page_size, uint8_t *out_buf, uint32_t *out_used_len,
                                         uint64_t *out_state);
static void bt_meta_encode_compact(const BtMetaPage *m, uint8_t out_buf[CBTREE_META_ENCODED_SIZE]);
static CbtreeStatus bt_node_decode_ex(CbtreePageID id, const uint8_t *buf, uint32_t page_size,
                           uint32_t slot_headroom, uint32_t arena_headroom, BtNode **out_node);

static void bt_meta_encode(const BtMetaPage *m, uint32_t page_size, uint8_t *out_buf);
static CbtreeStatus bt_meta_decode(const uint8_t *buf, size_t len, BtMetaPage *out_meta);

/* Pooled, 64B-aligned LRU Page Cache node (64 bytes exact = 1 cacheline per entry). */
typedef struct BtCacheNode {
    CbtreePageID id;
    BtNode *node;
    struct BtCacheNode *lru_prev;
    struct BtCacheNode *lru_next;
    struct BtCacheNode *hash_next;
    uint64_t _pad[3];
} BtCacheNode;
_Static_assert(sizeof(BtCacheNode) == 64, "BtCacheNode must fit in exactly one 64B cacheline");

typedef struct {
    uint32_t cap;
    uint32_t count;
    size_t num_buckets;
    BtCacheNode **buckets;
    BtCacheNode *pool;      /* Contiguous 64B-aligned array of `cap` cache nodes */
    BtCacheNode *free_head; /* Free list inside `pool` */
    BtCacheNode *head;
    BtCacheNode *tail;
} BtPageCache;

#define CBTREE_SLAB_POOL_CAP 512

typedef struct {
    void *ptrs[CBTREE_SLAB_POOL_CAP];
    size_t sizes[CBTREE_SLAB_POOL_CAP];
    size_t count;
} BtSlabPool;

/* Slabs taken from BtPager.slab_pool in one cache_mu round-trip, then popped without it. */
#define CBTREE_LOCAL_SLAB_CAP 32

typedef struct {
    void *ptrs[CBTREE_LOCAL_SLAB_CAP];
    size_t sizes[CBTREE_LOCAL_SLAB_CAP];
    size_t count;
} BtLocalSlabCache;

typedef struct {
    const uint8_t *base;
    size_t len;
} BtMap;

typedef struct {
    int fd;     /* -1 if none */
    BtMap *map; /* NULL if none */
} BtRetiredRes;

struct BtTxSlot;

typedef struct {
    char db_path[512];
    char wal_path[512];
    _Atomic int db_fd;            /* Swapped by compaction; lock-free overflow readers load it */
    BtWAL *wal;
    BtMetaPage meta;
    uint32_t page_size;
    CbtreeOptions opts;
    BtPageCache cache;
    uint8_t *io_buf;              /* Reusable 64B-aligned page-sized I/O scratch buffer */
    uint8_t *commit_buf;          /* Unused legacy field (kept zeroed) */
    size_t commit_buf_cap;
    pthread_mutex_t cache_mu;     /* Protects cache hash/LRU, cold disk loads, slab pool & EBR */
    BtEbr ebr;                    /* 3-epoch reclamation for lock-free RCU readers */
    BtSlabPool slab_pool;         /* Reusable 64B-aligned flat slab pool (zero malloc/free churn) */
    BtLocalSlabCache writer_slabs; /* Writer-owned slabs (under write_mu) for CoW leaf copies */
    /* Reusable scratch buffers for BtTxState under write_mu (zeroed per-slot on destroy). */
    struct BtTxSlot *tx_scratch_slots;
    size_t tx_scratch_cap;
    uint32_t *tx_scratch_used;
    size_t tx_scratch_used_cap;
    bool tx_scratch_in_use;
    BtMap *_Atomic db_map;        /* Read-only mmap of main DB file (zero pread syscall on reads); replaced
                                   * mappings are EBR-retired since cold loads read them without cache_mu */
    CbtreePageID *logical_dirty;  /* Open-addressed set of in-memory dirty pages from Logical WAL */
    uint8_t *logical_dirty_fz;    /* Per slot: 1 = dirty only in the frozen WAL a background checkpoint flushes */
    size_t logical_dirty_cap;
    /* Changed under cache_mu; the frozen part is dropped by the background checkpointer without
     * write_mu, while writers read both counts under write_mu only. */
    _Atomic size_t logical_dirty_count;
    _Atomic size_t logical_dirty_frozen;
    /* 3-epoch Page ID Quarantine: prevents reusing freed page IDs while EBR readers may reference them. */
    CbtreePageID *pid_quarantine[3];
    size_t pid_q_len[3];
    size_t pid_q_cap[3];
    bool pid_q_lost[3];           /* Bucket dropped an ID on OOM: block free-list reuse until drained */
    BtRetiredRes *res_quarantine[3]; /* Replaced db fds / mappings, released once their EBR bucket drains */
    size_t res_q_len[3];
    size_t res_q_cap[3];
#if CBTREE_HAVE_LINUX_NVME
    BtIoUring uring;              /* Native Linux io_uring for high-QD NVMe checkpoints */
#endif
    _Atomic CbtreePageID root_cache_id;
    struct BtNode *_Atomic root_cache_node;
    /* Bumped (under cache_mu) after every publish that may free pages; read by lock-free readers. */
    alignas(64) _Atomic uint64_t publish_seq;
    /* Page-file generation (never 0 in its low 16 bits): bumped by compaction, which renumbers every
     * page. A page ID read from a node stamped with an older generation must not be resolved. */
    _Atomic uint32_t file_gen;
    _Atomic uint64_t miss_seq;    /* Cold loads so far (updated under cache_mu) */
    _Atomic uint64_t contended_at;/* miss_seq + 1 when a reader last found cache_mu taken (0 = never) */

    /* Bumped BEFORE any stored page image (a db page or a WAL frame) can be overwritten in place:
     * checkpoint flushes, WAL resets/clears (the file is then reused), compaction. A point read that
     * copied a page without cache_mu re-checks it to know it saw the version it snapshotted. */
    alignas(64) _Atomic uint64_t src_seq;
    /* Seqlock over everything cache_mu protects (cache_lock / cache_unlock): odd while a thread
     * holds cache_mu. A point-read miss does its lookups without the lock and validates them. */
    alignas(64) _Atomic uint64_t cache_seq;
    _Atomic uint32_t admit_floor; /* sketch estimate of the last CLOCK victim (admission hint) */
    /* Admission filter for point-read leaf misses (see pager_admit_locked): count-min sketch of
     * miss frequencies, 4-bit counters halved every 10 * (freq_mask + 1) misses. */
    _Atomic uint8_t *freq;
    uint32_t freq_mask;
    _Atomic uint32_t freq_adds;

    /* WAL rotation (see bt_pager_checkpoint_background): `wal` is always the active WAL handle,
     * `wal_alt` the second WAL file (<db>.wal-old), which is either the spare or, while a
     * background checkpoint flushes it, frozen (`wal_frozen == wal_alt`, else NULL). Readers look
     * pages up in `wal`, then in `wal_frozen` (both under cache_mu). */
    char wal_alt_path[520];
    BtWAL *wal_alt;
    BtWAL *wal_frozen;
    /* Last completed checkpoint. p->meta's copies are refreshed from these under write_mu, since a
     * background checkpoint completes without write_mu. */
    _Atomic uint64_t ckpt_epoch;
    _Atomic uint64_t ckpt_lsn;
    /* Background checkpointer. ckpt_busy is set only while write_mu is held (at rotation), so a
     * write_mu holder may wait for it to clear: the thread needs no write_mu after rotating. */
    pthread_mutex_t *write_mu;
    pthread_t ckpt_thread;
    bool ckpt_thread_on;
    pthread_mutex_t ckpt_mu;
    pthread_cond_t ckpt_cv;
    _Atomic bool ckpt_req;
    _Atomic bool ckpt_lock_wait;  /* checkpointer waits for write_mu: new writers defer to it */
    bool ckpt_busy;
    bool ckpt_stop;
    BtMetrics metrics;            /* Wait-free observability & fail-stop diagnostic metrics */
} BtPager;

/* Every cache_mu section goes through these (or pager_lock_cache): they keep cache_seq odd while
 * the lock is held. */
static inline void cache_lock(BtPager *p) {
    pthread_mutex_lock(&p->cache_mu);
    cache_seq_enter(&p->cache_seq);
}

static inline void cache_unlock(BtPager *p) {
    cache_seq_exit(&p->cache_seq);
    pthread_mutex_unlock(&p->cache_mu);
}

static CbtreeStatus bt_pager_open(const char *db_path, const CbtreeOptions *raw_opts, BtPager **out_pager);
static void bt_pager_close(BtPager *p);

/*
 * Thread-safe zero-copy borrowed read. The caller must hold an EBR guard while it uses the node:
 * write_mu alone is not enough, since lock-free readers can evict and retire clean cached nodes.
 */
static CbtreeStatus bt_pager_pin_node(BtPager *p, CbtreePageID id, const BtNode **out_node);
static CbtreeStatus bt_pager_pin_node_mut(BtPager *p, CbtreePageID id, BtNode **out_node);
/*
 * Lock-free root fetch (falls back to cache_mu only on cold root).
 * Returns CBTREE_ERR_NOT_FOUND if tree is empty.
 */
static CbtreeStatus bt_pager_pin_root(BtPager *p, BtNode **out_root);
/*
 * Pointer-swizzled child pin: follows atomic `parent->swizzled[cidx]` lock-free;
 * on miss, acquires cache_mu, loads child, and atomically swizzles the parent slot.
 */
static CbtreeStatus bt_pager_pin_child_mut(BtPager *p, BtNode *parent, size_t cidx, BtNode **out_child);

/* Atomically publishes a newly constructed immutable flat node & updated meta into cache. */
static void pager_publish_node_locked(BtPager *p, CbtreePageID id, BtNode *new_node,
                                      BtNode *swizzle_parent, size_t swizzle_cidx,
                                      const BtMetaPage *new_meta);

/* Fast CoW clone of a flat leaf node reusing slabs from `lc` (refilled from the pager slab pool). */
static BtNode *bt_node_cow_flat_leaf_ex(BtPager *p, const BtNode *src, BtLocalSlabCache *lc);

/* Reads and CRC32-verifies one overflow page directly without polluting the index LRU cache. */
static CbtreeStatus bt_pager_read_overflow_page(BtPager *p, CbtreePageID id, const BtNode *src,
                                     uint8_t *out_buf, size_t buf_cap,
                                     uint16_t *out_len, CbtreePageID *out_next);

/* Returns caller-owned mutable cloned node from cache/WAL/DB. */
static CbtreeStatus bt_pager_read_node_mutable(BtPager *p, CbtreePageID id, BtNode **out_node);

static CbtreeStatus bt_pager_checkpoint(BtPager *p);
static int64_t bt_pager_db_file_size(const BtPager *p);

/*
 * Per-transaction staged page pool:
 * 16 bytes exact => 4 slots per 64B cacheline, zero cross-line splits.
 * Empty slot indicated by `node == NULL`; dirty flag lives in `node->is_dirty`.
 */
typedef struct BtTxSlot {
    CbtreePageID id;
    BtNode *node;
} BtTxSlot;
_Static_assert(sizeof(BtTxSlot) == 16, "BtTxSlot must be 16 bytes");

typedef struct {
    BtPager *pager;
    BtMetaPage meta;
    BtTxSlot *slots;
    size_t slot_cap;
    size_t slot_count;
    uint32_t *used_pos;        /* Compact list of occupied indices in `slots` (len == slot_count) */
    size_t used_cap;
    bool has_op;
    bool slots_on_heap;
    bool uses_pager_scratch;   /* Borrows pager->tx_scratch_* (zero memset / malloc per batch) */
    bool borrow_overflow_vals; /* Caller's val pointers outlive bt_tx_state_commit() (zero-copy ovf) */
    CbtreePageID *freed_ids;   /* Page IDs freed by this tx: never reused before publish + quarantine */
    size_t freed_len;
    size_t freed_cap;
    CbtreePageID blocked_free_head; /* free_list_head already known to be unusable in this tx */
    BtNode **logical_ready;    /* Cache-ready copies of non-flat dirty nodes only (NULL if all flat) */
    size_t logical_ready_len;
    BtTxSlot inline_slots[64]; /* Stack-backed hash table for small/medium batches (zero malloc!) */
    uint32_t inline_used[64];
} BtTxState;

static CbtreeStatus bt_tx_state_init(BtTxState *ts, BtPager *pager);
static void bt_tx_state_destroy(BtTxState *ts);

/* Returns zero-copy read-only view: checks staged tx pages first, else pins from LRU cache. */
static CbtreeStatus bt_tx_state_peek_node(BtTxState *ts, CbtreePageID id, const BtNode **out_node);

/* Returns borrowed mutable BtNode* owned by ts (never freed by caller). */
static CbtreeStatus bt_tx_state_get_node(BtTxState *ts, CbtreePageID id, BtNode **out_node);
static CbtreeStatus bt_tx_state_mark_dirty(BtTxState *ts, CbtreePageID id);
static CbtreeStatus bt_tx_state_alloc_page(BtTxState *ts, BtPageType type, BtNode **out_node);
static CbtreeStatus bt_tx_state_free_page(BtTxState *ts, CbtreePageID id);
static CbtreeStatus bt_tx_state_commit(BtTxState *ts, CbtreeOpType op, uint64_t *out_sync_lsn);




static const uint8_t META_MAGIC[8] = {'B', 'T', 'R', 'E', 'E', 'C', 'L', 'I'};

static inline size_t hash_u64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (size_t)x;
}

static uint8_t *dup_bytes(const uint8_t *src, size_t len) {
    if (len == 0) return NULL;
    uint8_t *p = malloc(len);
    if (!p) return NULL;
    memcpy(p, src, len);
    return p;
}


/* ==================== MetaPage ==================== */

static void bt_meta_encode_compact(const BtMetaPage *m, uint8_t out_buf[CBTREE_META_ENCODED_SIZE]) {
    memcpy(out_buf, META_MAGIC, 8);
    bt_put_u32(out_buf + 8, m->version);
    bt_put_u32(out_buf + 12, m->page_size);
    bt_put_u64(out_buf + 16, m->root_page_id);
    bt_put_u64(out_buf + 24, m->page_count);
    bt_put_u64(out_buf + 32, m->free_list_head);
    bt_put_u64(out_buf + 40, m->free_page_count);
    bt_put_u64(out_buf + 48, m->entry_count);
    bt_put_u64(out_buf + 56, m->last_lsn);
    bt_put_u64(out_buf + 64, m->checkpoint_lsn);
    bt_put_u64(out_buf + 72, m->checkpoint_epoch);
    uint32_t sum = cbtree_crc32(out_buf, 80);
    bt_put_u32(out_buf + 80, sum);
    if (m->db_id != 0) {
        bt_put_u32(out_buf + 84, m->db_id);
        bt_put_u32(out_buf + 88, cbtree_crc32(out_buf + 84, 4));
    } else {
        bt_put_u32(out_buf + 84, 0);
        bt_put_u32(out_buf + 88, 0);
    }
}

static void bt_meta_encode(const BtMetaPage *m, uint32_t page_size, uint8_t *out_buf) {
    bt_meta_encode_compact(m, out_buf);
    if (page_size > CBTREE_META_ENCODED_SIZE) {
        memset(out_buf + CBTREE_META_ENCODED_SIZE, 0, page_size - CBTREE_META_ENCODED_SIZE);
    }
}

static CbtreeStatus bt_meta_decode(const uint8_t *buf, size_t len, BtMetaPage *out_meta) {
    if (len < CBTREE_META_LEGACY_SIZE) return CBTREE_ERR_CORRUPT_META;
    if (memcmp(buf, META_MAGIC, 8) != 0) return CBTREE_ERR_CORRUPT_META;
    uint32_t want = bt_get_u32(buf + 80);
    uint32_t got = cbtree_crc32(buf, 80);
    if (want != got) return CBTREE_ERR_CORRUPT_META;

    BtMetaPage m;
    memset(&m, 0, sizeof(m));
    m.version = bt_get_u32(buf + 8);
    m.page_size = bt_get_u32(buf + 12);
    m.root_page_id = bt_get_u64(buf + 16);
    m.page_count = bt_get_u64(buf + 24);
    m.free_list_head = bt_get_u64(buf + 32);
    m.free_page_count = bt_get_u64(buf + 40);
    m.entry_count = bt_get_u64(buf + 48);
    m.last_lsn = bt_get_u64(buf + 56);
    m.checkpoint_lsn = bt_get_u64(buf + 64);
    m.checkpoint_epoch = bt_get_u64(buf + 72);
    if (len >= CBTREE_META_ENCODED_SIZE) {
        uint32_t did = bt_get_u32(buf + 84);
        uint32_t dsum = bt_get_u32(buf + 88);
        if (did != 0 && dsum == cbtree_crc32(buf + 84, 4)) {
            m.db_id = did;
        } else if (did != 0 || dsum != 0) {
            return CBTREE_ERR_CORRUPT_META;
        }
    }

    if (m.version != CBTREE_FORMAT_VERSION) return CBTREE_ERR_CORRUPT_META;
    if (m.page_size < CBTREE_MIN_PAGE_SIZE || m.page_size > CBTREE_MAX_PAGE_SIZE) return CBTREE_ERR_CORRUPT_META;
    if (m.page_count < 1) return CBTREE_ERR_CORRUPT_META;

    *out_meta = m;
    return CBTREE_OK;
}

/* ==================== SoA / Cacheline-Aligned Node ==================== */

static inline size_t align_up(size_t v, size_t align) {
    return (v + (align - 1U)) & ~(align - 1U);
}

/*
 * Called under cache_mu when retiring `n` from LRU cache.
 * Detaches parent->swizzled pointing to `n`, and clears children's swizzle_parent
 * back-links, WITHOUT clearing `n->swizzled[]` so concurrent readers still in an
 * older EBR epoch can safely finish traversing `n`.
 */
static inline BtCacheNode *cache_find(const BtPageCache *c, CbtreePageID id);

static void node_unswizzle_on_retire(BtPageCache *c, BtNode *n) {
    if (n->swizzle_parent) {
        BtNode *p = n->swizzle_parent;
        if (p->type == CBTREE_PAGE_INTERNAL && p->swizzled && n->swizzle_parent_idx <= p->cap) {
            BtNode *cur = atomic_load_explicit(&p->swizzled[n->swizzle_parent_idx], memory_order_relaxed);
            if (cur == n) {
                atomic_store_explicit(&p->swizzled[n->swizzle_parent_idx], NULL, memory_order_release);
            }
        }
        n->swizzle_parent = NULL;
        n->swizzle_parent_idx = 0;
    }
    if (n->type == CBTREE_PAGE_INTERNAL && n->swizzled) {
        size_t limit = (size_t)n->cap + 1;
        for (size_t i = 0; i < limit; i++) {
            BtNode *ch = atomic_load_explicit(&n->swizzled[i], memory_order_relaxed);
            if (ch && ch->swizzle_parent == n) {
                ch->swizzle_parent = NULL;
                ch->swizzle_parent_idx = 0;
            }
        }
    } else if (n->type == CBTREE_PAGE_LEAF && c && n->prev_page != 0) {
        /* Detach cached predecessor leaf's swizzled_next pointer pointing to `n`. */
        BtCacheNode *prev_cn = cache_find(c, n->prev_page);
        if (prev_cn && prev_cn->node && prev_cn->node->type == CBTREE_PAGE_LEAF) {
            BtNode *cur_next = atomic_load_explicit(&prev_cn->node->swizzled_next, memory_order_relaxed);
            if (cur_next == n) {
                atomic_store_explicit(&prev_cn->node->swizzled_next, NULL, memory_order_release);
            }
        }
    }
}

static size_t flat_leaf_slab_size(size_t alloc_cap, size_t arena_cap) {
    if (alloc_cap < 1) alloc_cap = 1;
    if (arena_cap > 65535U) arena_cap = 65535U;
    size_t off = sizeof(BtNode);
    off = align_up(off + alloc_cap * sizeof(uint32_t), 64);
    off = align_up(off + alloc_cap * sizeof(BtLeafSlot), 64);
    off = align_up(off + arena_cap, 64);
    return align_up(off + alloc_cap * sizeof(uint8_t), 64);
}

static void ebr_free_node_cb(void *ctx, void *ptr) {
    BtPager *p = (BtPager *)ctx;
    BtNode *n = (BtNode *)ptr;
    if (p && n && n->is_flat && n->type == CBTREE_PAGE_LEAF && !n->has_heap_ptrs &&
        p->slab_pool.count < CBTREE_SLAB_POOL_CAP) {
        size_t sz = flat_leaf_slab_size(n->cap, n->arena_cap);
        size_t idx = p->slab_pool.count++;
        p->slab_pool.ptrs[idx] = n;
        p->slab_pool.sizes[idx] = sz;
        return;
    }
    bt_node_free(n);
}

/* Allocates a single contiguous 64B-aligned slot-only flat leaf slab:
 *   [BtNode | key_prefixes | BtLeafSlot | arena | hash_tags]
 * Drops legacy keys[]/vals[]/key_lens[]/val_lens[] (~20B/slot saved, zero pointer-fixup on CoW). */
static BtNode *alloc_flat_leaf_with_mem(CbtreePageID id, size_t alloc_cap, size_t arena_cap, uint8_t *mem) {
    if (alloc_cap < 1) alloc_cap = 1;
    if (arena_cap > 65535U) arena_cap = 65535U; /* uint16_t slot offsets cover up to 64 KiB pages */
    size_t off = sizeof(BtNode); /* 128, 64B-aligned */
    size_t off_pfxs = off;
    off = align_up(off + alloc_cap * sizeof(uint32_t), 64);
    size_t off_slots = off;
    off = align_up(off + alloc_cap * sizeof(BtLeafSlot), 64);
    size_t off_arena = off;
    off = align_up(off + arena_cap, 64);
    size_t off_tags = off;
    size_t total = align_up(off + alloc_cap * sizeof(uint8_t), 64);

    if (!mem) {
        mem = bt_alloc_aligned64(total);
        if (!mem) return NULL;
    }
    memset(mem, 0, sizeof(BtNode));

    BtNode *n = (BtNode *)mem;
    n->id = id;
    n->type = CBTREE_PAGE_LEAF;
    n->cap = (uint16_t)alloc_cap;
    n->uses_arena = 1;
    n->is_flat = 1;
    n->key_prefixes = (uint32_t *)(mem + off_pfxs);
    n->slots = (BtLeafSlot *)(mem + off_slots);
    n->arena = arena_cap > 0 ? (mem + off_arena) : NULL;
    n->arena_cap = (uint32_t)arena_cap;
    n->hash_tags = (uint8_t *)(mem + off_tags);
    return n;
}

static BtNode *alloc_flat_leaf(CbtreePageID id, size_t alloc_cap, size_t arena_cap) {
    return alloc_flat_leaf_with_mem(id, alloc_cap, arena_cap, NULL);
}

static BtNode *alloc_flat_internal(CbtreePageID id, size_t alloc_cap, size_t arena_cap) {
    if (alloc_cap < 1) alloc_cap = 1;
    size_t off = sizeof(BtNode); /* 128, 64B-aligned */
    size_t off_pfxs = off;
    off = align_up(off + alloc_cap * sizeof(uint32_t), 64);
    size_t off_swiz = off;
    off = align_up(off + (alloc_cap + 1) * sizeof(BtNode *), 8);
    size_t off_children = off;
    off = align_up(off + (alloc_cap + 1) * sizeof(CbtreePageID), 8);
    size_t off_keys = off;
    off = align_up(off + alloc_cap * sizeof(uint8_t *), 2);
    size_t off_klens = off;
    off = align_up(off + alloc_cap * sizeof(uint16_t), 64);
    size_t off_arena = off;
    size_t total = off + arena_cap;

    uint8_t *mem = bt_alloc_aligned64(total);
    if (!mem) return NULL;
    memset(mem, 0, sizeof(BtNode));

    BtNode *n = (BtNode *)mem;
    n->id = id;
    n->type = CBTREE_PAGE_INTERNAL;
    n->cap = (uint32_t)alloc_cap;
    n->uses_arena = 1;
    n->is_flat = 1;
    n->key_prefixes = (uint32_t *)(mem + off_pfxs);
    n->swizzled = (BtNode *_Atomic *)(mem + off_swiz);
    for (size_t i = 0; i <= alloc_cap; i++) {
        atomic_init(&n->swizzled[i], NULL);
    }
    n->children = (CbtreePageID *)(mem + off_children);
    n->keys = (uint8_t **)(mem + off_keys);
    n->key_lens = (uint16_t *)(mem + off_klens);
    n->arena = arena_cap > 0 ? (mem + off_arena) : NULL;
    n->arena_cap = arena_cap;
    return n;
}

static BtNode *bt_node_new(CbtreePageID id, BtPageType type) {
    BtNode *n = bt_calloc_aligned64(sizeof(BtNode));
    if (!n) return NULL;
    n->id = id;
    n->type = (uint8_t)type;
    return n;
}

static void pager_release_res(BtRetiredRes *r, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (r[i].fd >= 0) close(r[i].fd);
        if (r[i].map) {
            munmap((void *)r[i].map->base, r[i].map->len);
            free(r[i].map);
        }
    }
}

static void ebr_drain_quarantine_cb(void *ctx, int bucket) {
    BtPager *p = (BtPager *)ctx;
    if (p && bucket >= 0 && bucket < 3) {
        p->pid_q_len[bucket] = 0;
        p->pid_q_lost[bucket] = false;
        pager_release_res(p->res_quarantine[bucket], p->res_q_len[bucket]);
        p->res_q_len[bucket] = 0;
    }
}

/* Defers closing a replaced db fd / unmapping a replaced mapping until lock-free readers that
 * may have loaded it have left their EBR guard (caller holds cache_mu). On OOM the resource is
 * leaked rather than released early. */
static void pager_retire_res_locked(BtPager *p, int fd, BtMap *map) {
    uint64_t g = atomic_load_explicit(&p->ebr.global_epoch, memory_order_relaxed);
    int b = (int)(g % 3ULL);
    if (p->res_q_len[b] == p->res_q_cap[b]) {
        size_t ncap = p->res_q_cap[b] == 0 ? 4 : p->res_q_cap[b] * 2;
        BtRetiredRes *nr = realloc(p->res_quarantine[b], ncap * sizeof(BtRetiredRes));
        if (!nr) return;
        p->res_quarantine[b] = nr;
        p->res_q_cap[b] = ncap;
    }
    p->res_quarantine[b][p->res_q_len[b]++] = (BtRetiredRes){.fd = fd, .map = map};
}

/* Quarantines a freed page ID in the CURRENT epoch bucket (caller holds cache_mu). Must run
 * after the nodes referencing `id` were unpublished, so the ID shares their EBR grace period. */
static void pager_quarantine_pid_locked(BtPager *p, CbtreePageID id) {
    if (id == CBTREE_META_PAGE_ID) return;
    uint64_t g = atomic_load_explicit(&p->ebr.global_epoch, memory_order_relaxed);
    int b = (int)(g % 3ULL);
    if (p->pid_q_len[b] == p->pid_q_cap[b]) {
        size_t ncap = p->pid_q_cap[b] == 0 ? 64 : p->pid_q_cap[b] * 2;
        CbtreePageID *np = realloc(p->pid_quarantine[b], ncap * sizeof(CbtreePageID));
        if (!np) {
            /* Cannot record the ID: block ALL free-list reuse until this bucket drains. */
            p->pid_q_lost[b] = true;
            return;
        }
        p->pid_quarantine[b] = np;
        p->pid_q_cap[b] = ncap;
    }
    p->pid_quarantine[b][p->pid_q_len[b]++] = id;
}

static bool pager_pid_in_quarantine_locked(const BtPager *p, CbtreePageID id) {
    for (int b = 0; b < 3; b++) {
        if (p->pid_q_lost[b]) return true;
        for (size_t i = 0; i < p->pid_q_len[b]; i++) {
            if (p->pid_quarantine[b][i] == id) return true;
        }
    }
    return false;
}

static bool pager_pid_is_quarantined(BtPager *p, CbtreePageID id) {
    if (id == CBTREE_META_PAGE_ID) return false;
    cache_lock(p);
    bool found = pager_pid_in_quarantine_locked(p, id);
    /* IDs are quarantined only after their referencing nodes were unpublished, so advancing the
     * epoch here is safe: it succeeds only once every active reader has moved past it. Two
     * advances drain the oldest bucket. */
    for (int attempt = 0; found && attempt < 2; attempt++) {
        bt_ebr_try_reclaim(&p->ebr);
        found = pager_pid_in_quarantine_locked(p, id);
    }
    cache_unlock(p);
    return found;
}

/* Finishes a publish (caller holds cache_mu): quarantines the page IDs freed by `ts` now that
 * the old nodes are unpublished, then bumps publish_seq so lock-free readers that hit a freed
 * page know a concurrent publish happened and re-descend instead of reporting corruption. */
static void pager_publish_done_locked(BtPager *p, BtTxState *ts) {
    for (size_t i = 0; i < ts->freed_len; i++) {
        pager_quarantine_pid_locked(p, ts->freed_ids[i]);
    }
    ts->freed_len = 0;
    atomic_fetch_add_explicit(&p->publish_seq, 1, memory_order_release);
    if (p->ebr.retired_count >= p->ebr.reclaim_threshold ||
        p->pid_q_len[0] + p->pid_q_len[1] + p->pid_q_len[2] > 0 ||
        p->res_q_len[0] + p->res_q_len[1] + p->res_q_len[2] > 0) {
        bt_ebr_try_reclaim(&p->ebr);
    }
}

static void bt_node_free(BtNode *n) {
    if (!n) return;
    if (n->has_heap_ptrs) {
        if (n->type == CBTREE_PAGE_LEAF) {
            for (uint32_t i = 0; i < n->count; i++) {
                bt_node_free_ptr(n, n->keys[i]);
                bt_node_free_ptr(n, n->vals[i]);
            }
        } else if (n->type == CBTREE_PAGE_INTERNAL) {
            for (uint32_t i = 0; i < n->count; i++) {
                bt_node_free_ptr(n, n->keys[i]);
            }
        }
    }
    if (n->is_flat) {
        free(n);
        return;
    }
    free(n->arena);
    free(n->key_prefixes);
    free(n->keys);
    free(n->key_lens);
    if (n->type == CBTREE_PAGE_LEAF) {
        free(n->vals);
        free(n->val_lens);
        free(n->hash_tags);
    } else if (n->type == CBTREE_PAGE_INTERNAL) {
        free((void *)n->swizzled);
        free(n->children);
    }
    free(n);
}

static void local_slab_cache_flush(BtPager *p, BtLocalSlabCache *lc) {
    if (!lc || lc->count == 0) return;
    if (p) {
        cache_lock(p);
        while (lc->count > 0 && p->slab_pool.count < CBTREE_SLAB_POOL_CAP) {
            size_t li = --lc->count;
            size_t pi = p->slab_pool.count++;
            p->slab_pool.ptrs[pi] = lc->ptrs[li];
            p->slab_pool.sizes[pi] = lc->sizes[li];
        }
        cache_unlock(p);
    }
    while (lc->count > 0) {
        free(lc->ptrs[--lc->count]);
    }
}

static uint8_t *local_slab_pop(BtPager *p, BtLocalSlabCache *lc, size_t need) {
    if (lc) {
        for (size_t i = lc->count; i > 0; i--) {
            size_t idx = i - 1;
            if (lc->sizes[idx] >= need && lc->sizes[idx] <= need + 2048) {
                uint8_t *reused = (uint8_t *)lc->ptrs[idx];
                lc->count--;
                if (idx < lc->count) {
                    lc->ptrs[idx] = lc->ptrs[lc->count];
                    lc->sizes[idx] = lc->sizes[lc->count];
                }
                return reused;
            }
        }
        /* Batch-refill up to 32 slabs from p->slab_pool under ONE cache_mu acquisition. */
        if (p) {
            uint8_t *direct = NULL;
            cache_lock(p);
            for (size_t i = p->slab_pool.count; i > 0; i--) {
                size_t idx = i - 1;
                if (p->slab_pool.sizes[idx] >= need && p->slab_pool.sizes[idx] <= need + 2048) {
                    void *ptr = p->slab_pool.ptrs[idx];
                    size_t sz = p->slab_pool.sizes[idx];
                    p->slab_pool.count--;
                    if (idx < p->slab_pool.count) {
                        p->slab_pool.ptrs[idx] = p->slab_pool.ptrs[p->slab_pool.count];
                        p->slab_pool.sizes[idx] = p->slab_pool.sizes[p->slab_pool.count];
                    }
                    if (!direct) {
                        direct = (uint8_t *)ptr;
                    } else if (lc->count < CBTREE_LOCAL_SLAB_CAP) {
                        lc->ptrs[lc->count] = ptr;
                        lc->sizes[lc->count] = sz;
                        lc->count++;
                    }
                    if (direct && lc->count >= CBTREE_LOCAL_SLAB_CAP) break;
                }
            }
            cache_unlock(p);
            return direct;
        }
        return NULL;
    }

    uint8_t *reused = NULL;
    if (p) {
        cache_lock(p);
        for (size_t i = p->slab_pool.count; i > 0; i--) {
            size_t idx = i - 1;
            if (p->slab_pool.sizes[idx] >= need && p->slab_pool.sizes[idx] <= need + 2048) {
                reused = (uint8_t *)p->slab_pool.ptrs[idx];
                p->slab_pool.count--;
                if (idx < p->slab_pool.count) {
                    p->slab_pool.ptrs[idx] = p->slab_pool.ptrs[p->slab_pool.count];
                    p->slab_pool.sizes[idx] = p->slab_pool.sizes[p->slab_pool.count];
                }
                break;
            }
        }
        cache_unlock(p);
    }
    return reused;
}

static BtNode *bt_node_cow_flat_leaf_ex(BtPager *p, const BtNode *src, BtLocalSlabCache *lc) {
    size_t need = flat_leaf_slab_size(src->cap, src->arena_cap);
    uint8_t *reused = local_slab_pop(p, lc, need);

    BtNode *dst = alloc_flat_leaf_with_mem(src->id, src->cap, src->arena_cap, reused);
    if (!dst) {
        free(reused);
        return NULL;
    }
    dst->prev_page = src->prev_page;
    dst->next_page = src->next_page;
    dst->count = src->count;
    dst->prefix_len = src->prefix_len;
    dst->arena_size = src->arena_size;

    if (src->arena && src->arena_size > 0) {
        memcpy(dst->arena, src->arena, src->arena_size);
    }
    if (src->count > 0) {
        memcpy(dst->key_prefixes, src->key_prefixes, src->count * sizeof(uint32_t));
        memcpy(dst->slots, src->slots, src->count * sizeof(BtLeafSlot));
        if (src->hash_tags) {
            memcpy(dst->hash_tags, src->hash_tags, src->count * sizeof(uint8_t));
        }
    }
    return dst;
}

static void bt_node_recompute_prefix(BtNode *n) {
    if (!n || (n->type != CBTREE_PAGE_LEAF && n->type != CBTREE_PAGE_INTERNAL)) return;
    if (n->type == CBTREE_PAGE_LEAF && n->slots != NULL) {
        const uint8_t *arena = n->arena;
        const BtLeafSlot *slots = n->slots;
        if (n->hash_tags) {
            for (uint32_t i = 0; i < n->count; i++) {
                n->hash_tags[i] = bt_key_hash_tag(arena + slots[i].k_off, slots[i].k_len);
            }
        }
        if (n->count < 2) {
            n->prefix_len = 0;
            if (n->count == 1) {
                n->key_prefixes[0] = bt_key_prefix(arena + slots[0].k_off, slots[0].k_len);
            }
            return;
        }
        uint16_t plen = bt_common_prefix_len(arena + slots[0].k_off, slots[0].k_len,
                                             arena + slots[n->count - 1].k_off, slots[n->count - 1].k_len);
        n->prefix_len = plen;
        for (uint32_t i = 0; i < n->count; i++) {
            n->key_prefixes[i] = bt_key_prefix_at(arena + slots[i].k_off, slots[i].k_len, plen);
        }
        return;
    }

    if (n->type == CBTREE_PAGE_LEAF && n->hash_tags) {
        for (uint32_t i = 0; i < n->count; i++) {
            n->hash_tags[i] = bt_key_hash_tag(n->keys[i], n->key_lens[i]);
        }
    }
    if (n->count < 2) {
        n->prefix_len = 0;
        if (n->count == 1) {
            n->key_prefixes[0] = bt_key_prefix(n->keys[0], n->key_lens[0]);
        }
        return;
    }
    uint16_t plen = bt_common_prefix_len(n->keys[0], n->key_lens[0],
                                         n->keys[n->count - 1], n->key_lens[n->count - 1]);
    n->prefix_len = plen;
    for (uint32_t i = 0; i < n->count; i++) {
        n->key_prefixes[i] = bt_key_prefix_at(n->keys[i], n->key_lens[i], plen);
    }
}

static uint8_t *bt_node_alloc_bytes(BtNode *n, const void *src, size_t len, bool *oom) {
    if (len == 0) return NULL;
    if (n->arena && n->arena_size + len <= n->arena_cap) {
        uint8_t *dst = n->arena + n->arena_size;
        memcpy(dst, src, len);
        n->arena_size += len;
        return dst;
    }
    uint8_t *p = dup_bytes((const uint8_t *)src, len);
    if (!p) {
        if (oom) *oom = true;
        return NULL;
    }
    if (n->has_heap_ptrs < 255) n->has_heap_ptrs++;
    return p;
}

static uint8_t *bt_node_take_ptr(const BtNode *src, uint8_t *ptr, uint16_t len, bool *oom) {
    if (!ptr || len == 0) return NULL;
    if (bt_ptr_in_arena(src, ptr)) {
        uint8_t *copy = dup_bytes(ptr, len);
        if (!copy && oom) *oom = true;
        return copy;
    }
    return ptr;
}

static CbtreeStatus bt_leaf_ensure_cap(BtNode *leaf, size_t need) {
    if (need <= leaf->cap) return CBTREE_OK;
    size_t ncap = leaf->cap == 0 ? 16 : (size_t)leaf->cap;
    while (ncap < need) ncap *= 2;

    uint32_t *np = bt_alloc_aligned64(ncap * sizeof(uint32_t));
    if (!np) return CBTREE_ERR_NOMEM;
    if (leaf->key_prefixes && leaf->count > 0) {
        memcpy(np, leaf->key_prefixes, leaf->count * sizeof(uint32_t));
    }
    free(leaf->key_prefixes);
    leaf->key_prefixes = np;

    uint8_t **nk = realloc(leaf->keys, ncap * sizeof(uint8_t *));
    if (!nk) return CBTREE_ERR_NOMEM;
    leaf->keys = nk;

    uint16_t *nkl = realloc(leaf->key_lens, ncap * sizeof(uint16_t));
    if (!nkl) return CBTREE_ERR_NOMEM;
    leaf->key_lens = nkl;

    uint8_t **nv = realloc(leaf->vals, ncap * sizeof(uint8_t *));
    if (!nv) return CBTREE_ERR_NOMEM;
    leaf->vals = nv;

    uint16_t *nvl = realloc(leaf->val_lens, ncap * sizeof(uint16_t));
    if (!nvl) return CBTREE_ERR_NOMEM;
    leaf->val_lens = nvl;

    uint8_t *nt = realloc(leaf->hash_tags, ncap * sizeof(uint8_t));
    if (!nt) return CBTREE_ERR_NOMEM;
    leaf->hash_tags = nt;

    leaf->cap = (uint32_t)ncap;
    return CBTREE_OK;
}

static CbtreeStatus bt_internal_ensure_cap(BtNode *internal, size_t need_keys) {
    if (need_keys <= internal->cap && internal->children != NULL) return CBTREE_OK;
    size_t ncap = internal->cap == 0 ? 16 : (size_t)internal->cap;
    while (ncap < need_keys) ncap *= 2;
    if (ncap < 1) ncap = 1;

    uint32_t *np = bt_alloc_aligned64(ncap * sizeof(uint32_t));
    if (!np) return CBTREE_ERR_NOMEM;
    if (internal->key_prefixes && internal->count > 0) {
        memcpy(np, internal->key_prefixes, internal->count * sizeof(uint32_t));
    }
    free(internal->key_prefixes);
    internal->key_prefixes = np;

    uint8_t **nk = realloc(internal->keys, ncap * sizeof(uint8_t *));
    if (!nk) return CBTREE_ERR_NOMEM;
    internal->keys = nk;

    uint16_t *nkl = realloc(internal->key_lens, ncap * sizeof(uint16_t));
    if (!nkl) return CBTREE_ERR_NOMEM;
    internal->key_lens = nkl;

    CbtreePageID *nc = bt_alloc_aligned64((ncap + 1) * sizeof(CbtreePageID));
    if (!nc) return CBTREE_ERR_NOMEM;
    if (internal->children) {
        memcpy(nc, internal->children, ((size_t)internal->count + 1) * sizeof(CbtreePageID));
    }
    free(internal->children);
    internal->children = nc;

    internal->cap = (uint32_t)ncap;
    return CBTREE_OK;
}

/*
 * Hybrid-arena mutable clone: copies `src->arena` in ONE memcpy and relocates
 * arena-backed pointers by offset; only individually duplicates the small number
 * of pointers (if any) living outside the arena.
 */
static BtNode *bt_node_clone_mutable(const BtNode *src) {
    BtNode *dst = bt_node_new(src->id, (BtPageType)src->type);
    if (!dst) return NULL;
    dst->prev_page = src->prev_page;
    dst->next_page = src->next_page;
    dst->prefix_len = src->prefix_len;

    if (src->uses_arena) {
        size_t want_cap = src->arena_cap;
        if (want_cap < src->arena_size + 256) {
            want_cap = src->arena_size + 512;
        }
        uint8_t *na = bt_alloc_aligned64(want_cap);
        if (!na) {
            bt_node_free(dst);
            return NULL;
        }
        if (src->arena && src->arena_size > 0) {
            memcpy(na, src->arena, src->arena_size);
        }
        dst->arena = na;
        dst->arena_size = src->arena_size;
        dst->arena_cap = want_cap;
        dst->uses_arena = 1;
        dst->has_heap_ptrs = src->has_heap_ptrs;

        if (src->type == CBTREE_PAGE_LEAF && src->count > 0) {
            if (bt_leaf_ensure_cap(dst, (size_t)src->count + 4) != CBTREE_OK) {
                bt_node_free(dst);
                return NULL;
            }
            memcpy(dst->key_prefixes, src->key_prefixes, src->count * sizeof(uint32_t));
            if (src->hash_tags) {
                memcpy(dst->hash_tags, src->hash_tags, src->count * sizeof(uint8_t));
            }
            if (src->slots != NULL) {
                /* Slot-only flat leaf: reconstruct mutable pointer/length arrays directly from slots. */
                for (uint32_t i = 0; i < src->count; i++) {
                    BtLeafSlot sl = src->slots[i];
                    dst->key_lens[i] = sl.k_len;
                    dst->val_lens[i] = sl.raw_vlen;
                    dst->keys[i] = sl.k_len > 0 ? (dst->arena + sl.k_off) : NULL;
                    uint16_t ivl = bt_val_inline_len(sl.raw_vlen);
                    dst->vals[i] = ivl > 0 ? (dst->arena + sl.v_off) : NULL;
                    dst->count++;
                }
            } else {
                memcpy(dst->key_lens, src->key_lens, src->count * sizeof(uint16_t));
                memcpy(dst->val_lens, src->val_lens, src->count * sizeof(uint16_t));
                for (uint32_t i = 0; i < src->count; i++) {
                    if (!src->keys[i]) {
                        dst->keys[i] = NULL;
                    } else if (bt_ptr_in_arena(src, src->keys[i])) {
                        dst->keys[i] = dst->arena + (src->keys[i] - src->arena);
                    } else {
                        dst->keys[i] = dup_bytes(src->keys[i], src->key_lens[i]);
                        if (!dst->keys[i]) {
                            bt_node_free(dst);
                            return NULL;
                        }
                    }
                    if (!src->vals[i]) {
                        dst->vals[i] = NULL;
                    } else if (bt_ptr_in_arena(src, src->vals[i])) {
                        dst->vals[i] = dst->arena + (src->vals[i] - src->arena);
                    } else {
                        dst->vals[i] = dup_bytes(src->vals[i], bt_val_inline_len(src->val_lens[i]));
                        if (!dst->vals[i]) {
                            bt_node_free(dst);
                            return NULL;
                        }
                    }
                    dst->count++;
                }
            }
        } else if (src->type == CBTREE_PAGE_INTERNAL) {
            size_t need = src->count > 0 ? (size_t)src->count + 2 : 1;
            if (bt_internal_ensure_cap(dst, need) != CBTREE_OK) {
                bt_node_free(dst);
                return NULL;
            }
            if (src->children) {
                memcpy(dst->children, src->children, ((size_t)src->count + 1) * sizeof(CbtreePageID));
            }
            if (src->count > 0) {
                memcpy(dst->key_prefixes, src->key_prefixes, src->count * sizeof(uint32_t));
                memcpy(dst->key_lens, src->key_lens, src->count * sizeof(uint16_t));
                for (uint32_t i = 0; i < src->count; i++) {
                    if (!src->keys[i]) {
                        dst->keys[i] = NULL;
                    } else if (bt_ptr_in_arena(src, src->keys[i])) {
                        dst->keys[i] = dst->arena + (src->keys[i] - src->arena);
                    } else {
                        dst->keys[i] = dup_bytes(src->keys[i], src->key_lens[i]);
                        if (!dst->keys[i]) {
                            bt_node_free(dst);
                            return NULL;
                        }
                    }
                    dst->count++;
                }
            }
        }
        return dst;
    }

    /* Fallback for non-arena source nodes. */
    dst->has_heap_ptrs = 1;
    if (src->type == CBTREE_PAGE_LEAF && src->count > 0) {
        if (bt_leaf_ensure_cap(dst, src->count) != CBTREE_OK) {
            bt_node_free(dst);
            return NULL;
        }
        memcpy(dst->key_prefixes, src->key_prefixes, src->count * sizeof(uint32_t));
        memcpy(dst->key_lens, src->key_lens, src->count * sizeof(uint16_t));
        memcpy(dst->val_lens, src->val_lens, src->count * sizeof(uint16_t));
        for (uint32_t i = 0; i < src->count; i++) {
            uint8_t *k = dup_bytes(src->keys[i], src->key_lens[i]);
            if (src->key_lens[i] > 0 && !k) {
                bt_node_free(dst);
                return NULL;
            }
            uint16_t ivl = bt_val_inline_len(src->val_lens[i]);
            uint8_t *v = dup_bytes(src->vals[i], ivl);
            if (ivl > 0 && !v) {
                free(k);
                bt_node_free(dst);
                return NULL;
            }
            dst->keys[i] = k;
            dst->vals[i] = v;
            dst->count++;
        }
    } else if (src->type == CBTREE_PAGE_INTERNAL) {
        size_t need = src->count > 0 ? src->count : 1;
        if (bt_internal_ensure_cap(dst, need) != CBTREE_OK) {
            bt_node_free(dst);
            return NULL;
        }
        if (src->children) {
            memcpy(dst->children, src->children, ((size_t)src->count + 1) * sizeof(CbtreePageID));
        }
        if (src->count > 0) {
            memcpy(dst->key_prefixes, src->key_prefixes, src->count * sizeof(uint32_t));
            memcpy(dst->key_lens, src->key_lens, src->count * sizeof(uint16_t));
        }
        for (uint32_t i = 0; i < src->count; i++) {
            uint8_t *k = dup_bytes(src->keys[i], src->key_lens[i]);
            if (src->key_lens[i] > 0 && !k) {
                bt_node_free(dst);
                return NULL;
            }
            dst->keys[i] = k;
            dst->count++;
        }
    }
    return dst;
}

/*
 * Builds a single-allocation flat read-only/in-place node (`is_flat == 1`) with
 * header, 64B-aligned SoA arrays, swizzle table, and contiguous arena all inside
 * ONE 64B-aligned memory block for minimal TLB & DRAM cache misses.
 */
static BtNode *bt_node_clone_compact_ex(const BtNode *src, uint32_t slot_headroom, uint32_t arena_headroom) {
    if (src->type == CBTREE_PAGE_LEAF && src->count > 0) {
        size_t kbytes = 0, vbytes = 0;
        if (src->slots != NULL) {
            for (uint32_t i = 0; i < src->count; i++) {
                kbytes += src->slots[i].k_len;
                vbytes += bt_val_inline_len(src->slots[i].raw_vlen);
            }
        } else {
            for (uint32_t i = 0; i < src->count; i++) {
                kbytes += src->key_lens[i];
                vbytes += bt_val_inline_len(src->val_lens[i]);
            }
        }
        size_t total_bytes = kbytes + vbytes;
        size_t arena_cap = total_bytes + (size_t)arena_headroom;
        if (arena_cap > 65535U) arena_cap = 65535U;
        size_t alloc_cap = (size_t)src->count + (size_t)slot_headroom;

        BtNode *dst = alloc_flat_leaf(src->id, alloc_cap, arena_cap);
        if (!dst) return NULL;
        dst->prev_page = src->prev_page;
        dst->next_page = src->next_page;
        dst->count = src->count;
        dst->arena_size = (uint32_t)total_bytes;

        /* Interleave [key][val] adjacent in arena and populate 8B BtLeafSlot table (slot-only flat leaf). */
        uint8_t *arena = dst->arena;
        size_t aoff = 0;
        if (src->slots != NULL) {
            const uint8_t *sarena = src->arena;
            for (uint32_t i = 0; i < src->count; i++) {
                BtLeafSlot sl = src->slots[i];
                uint16_t kl = sl.k_len;
                uint16_t k_off = (uint16_t)aoff;
                if (kl > 0) {
                    memcpy(arena + aoff, sarena + sl.k_off, kl);
                    aoff += kl;
                }
                uint16_t raw_vl = sl.raw_vlen;
                uint16_t vl = bt_val_inline_len(raw_vl);
                uint16_t v_off = (uint16_t)aoff;
                if (vl > 0) {
                    memcpy(arena + aoff, sarena + sl.v_off, vl);
                    aoff += vl;
                }
                dst->slots[i] = (BtLeafSlot){.k_off = k_off, .k_len = kl, .v_off = v_off, .raw_vlen = raw_vl};
            }
        } else {
            for (uint32_t i = 0; i < src->count; i++) {
                uint16_t kl = src->key_lens[i];
                uint16_t k_off = (uint16_t)aoff;
                if (kl > 0) {
                    memcpy(arena + aoff, src->keys[i], kl);
                    aoff += kl;
                }
                uint16_t raw_vl = src->val_lens[i];
                uint16_t vl = bt_val_inline_len(raw_vl);
                uint16_t v_off = (uint16_t)aoff;
                if (vl > 0) {
                    memcpy(arena + aoff, src->vals[i], vl);
                    aoff += vl;
                }
                dst->slots[i] = (BtLeafSlot){.k_off = k_off, .k_len = kl, .v_off = v_off, .raw_vlen = raw_vl};
            }
        }
        bt_node_recompute_prefix(dst);
        return dst;
    }

    if (src->type == CBTREE_PAGE_INTERNAL) {
        size_t kbytes = 0;
        for (uint32_t i = 0; i < src->count; i++) {
            kbytes += src->key_lens[i];
        }
        size_t n = src->count > 0 ? src->count : 1;
        BtNode *dst = alloc_flat_internal(src->id, n, kbytes);
        if (!dst) return NULL;
        dst->prev_page = src->prev_page;
        dst->next_page = src->next_page;
        dst->count = src->count;
        dst->arena_size = kbytes;

        if (src->children) {
            memcpy(dst->children, src->children, ((size_t)src->count + 1) * sizeof(CbtreePageID));
        }
        if (src->count > 0) {
            memcpy(dst->key_lens, src->key_lens, src->count * sizeof(uint16_t));
        }
        uint8_t *arena = dst->arena;
        size_t koff = 0;
        for (uint32_t i = 0; i < src->count; i++) {
            uint16_t kl = src->key_lens[i];
            if (kl > 0) {
                memcpy(arena + koff, src->keys[i], kl);
                dst->keys[i] = arena + koff;
                koff += kl;
            } else {
                dst->keys[i] = NULL;
            }
        }
        bt_node_recompute_prefix(dst);
        return dst;
    }

    if (src->type == CBTREE_PAGE_OVERFLOW) {
        BtNode *dst = bt_node_new(src->id, CBTREE_PAGE_OVERFLOW);
        if (!dst) return NULL;
        dst->next_page = src->next_page;
        dst->uses_arena = 1;
        if (src->arena && src->arena_size > 0) {
            dst->arena = bt_alloc_aligned64(src->arena_size);
            if (!dst->arena) {
                bt_node_free(dst);
                return NULL;
            }
            memcpy(dst->arena, src->arena, src->arena_size);
            dst->arena_size = src->arena_size;
            dst->arena_cap = src->arena_size;
        }
        return dst;
    }

    /* Empty leaf or FREE page */
    BtNode *dst = bt_node_new(src->id, (BtPageType)src->type);
    if (!dst) return NULL;
    dst->prev_page = src->prev_page;
    dst->next_page = src->next_page;
    dst->uses_arena = 1;
    return dst;
}


static uint32_t bt_leaf_entry_size(uint16_t key_len, uint16_t raw_val_len) {
    return CBTREE_LEAF_REC_HDR_SIZE + (uint32_t)key_len + (uint32_t)bt_val_inline_len(raw_val_len);
}

static uint32_t bt_internal_key_size(uint16_t key_len) {
    return CBTREE_INT_REC_HDR_SIZE + (uint32_t)key_len;
}

static uint32_t bt_node_payload_size(const BtNode *n) {
    uint32_t total = 0;
    if (n->type == CBTREE_PAGE_LEAF) {
        if (CBTREE_LIKELY(n->slots != NULL)) {
            const BtLeafSlot *slots = n->slots;
            for (uint32_t i = 0; i < n->count; i++) {
                total += bt_leaf_entry_size(slots[i].k_len, slots[i].raw_vlen);
            }
        } else {
            for (uint32_t i = 0; i < n->count; i++) {
                total += bt_leaf_entry_size(n->key_lens[i], n->val_lens[i]);
            }
        }
    } else if (n->type == CBTREE_PAGE_INTERNAL) {
        for (uint32_t i = 0; i < n->count; i++) {
            total += bt_internal_key_size(n->key_lens[i]);
        }
    } else if (n->type == CBTREE_PAGE_OVERFLOW) {
        return n->arena_size;
    }
    return total;
}

static bool bt_node_fits(const BtNode *n, uint32_t page_size) {
    return CBTREE_PAGE_HEADER_SIZE + bt_node_payload_size(n) <= page_size;
}

/* GF(2) CRC32-IEEE zero-extension: advances raw (un-inverted) CRC state `crc` by `zero_len`
 * zero bytes in O(log zero_len) matrix multiplications (~10 ns instead of hashing 4-64 KiB of 0s). */
static uint32_t crc32_gf2_mat_vec(const uint32_t mat[32], uint32_t vec) {
    uint32_t sum = 0;
    int i = 0;
    while (vec) {
        if (vec & 1U) sum ^= mat[i];
        vec >>= 1;
        i++;
    }
    return sum;
}

static void crc32_gf2_mat_sq(uint32_t sq[32], const uint32_t mat[32]) {
    for (int n = 0; n < 32; n++) sq[n] = crc32_gf2_mat_vec(mat, mat[n]);
}

static uint32_t g_crc32_zero_pow[20][32];
#if CBTREE_HAVE_PCLMUL
/* Appending n zero bytes multiplies the raw CRC state by x^(8n) mod P: g_crc32_zero_mul[k] is
 * x^(8 * 2^k) mod P (bit-reflected), and one product is a carry-less multiply plus the Barrett
 * reduction of bt_crc32_update. No tables to keep in cache (readers verify a page per miss). */
static uint32_t g_crc32_zero_mul[20];
#else
/* g_crc32_zero_tab[k][j][b] = g_crc32_zero_pow[k] applied to byte b at byte position j of the
 * state: one matrix-vector product becomes 4 lookups instead of a 32-step loop. */
static uint32_t g_crc32_zero_tab[20][4][256];
#endif
static pthread_once_t g_crc32_zero_once = PTHREAD_ONCE_INIT;

static void crc32_zero_tables_init(void) {
    uint32_t odd[32], even[32];
    odd[0] = 0xEDB88320U; /* IEEE CRC32 polynomial */
    for (int n = 1; n < 32; n++) odd[n] = 1U << (n - 1);
    /* Square 3 times: 1 bit -> 2 bits -> 4 bits -> 8 bits (1 zero byte). */
    crc32_gf2_mat_sq(even, odd);
    crc32_gf2_mat_sq(odd, even);
    crc32_gf2_mat_sq(g_crc32_zero_pow[0], odd);
    for (int k = 1; k < 20; k++) {
        crc32_gf2_mat_sq(g_crc32_zero_pow[k], g_crc32_zero_pow[k - 1]);
    }
#if CBTREE_HAVE_PCLMUL
    for (int k = 0; k < 20; k++) g_crc32_zero_mul[k] = crc32_gf2_mat_vec(g_crc32_zero_pow[k], 0x80000000U);
#else
    for (int k = 0; k < 20; k++) {
        for (int j = 0; j < 4; j++) {
            for (uint32_t b = 0; b < 256; b++) {
                g_crc32_zero_tab[k][j][b] = crc32_gf2_mat_vec(g_crc32_zero_pow[k], b << (8 * j));
            }
        }
    }
#endif
}

#if CBTREE_HAVE_PCLMUL
/* a * b mod P on bit-reflected CRC values (the product's bit order is one off from the
 * reflected 64-bit layout the Barrett step of bt_crc32_update expects, hence the shift). */
static inline uint32_t crc32_mulmod(uint32_t a, uint32_t b) {
    __m128i t = _mm_clmulepi64_si128(_mm_cvtsi32_si128((int)a), _mm_cvtsi32_si128((int)b), 0x00);
    t = _mm_slli_epi64(t, 1);
    const __m128i mu_p = _mm_set_epi64x((long long)0x1db710641ULL, (long long)0x1f7011641ULL);
    const __m128i mask32 = _mm_set_epi32(0, 0, 0, (int)0xFFFFFFFFU);
    __m128i q = _mm_clmulepi64_si128(_mm_and_si128(t, mask32), mu_p, 0x00);
    __m128i r = _mm_clmulepi64_si128(_mm_and_si128(q, mask32), mu_p, 0x10);
    return (uint32_t)_mm_extract_epi32(_mm_xor_si128(t, r), 1);
}
#endif

static inline uint32_t crc32_append_zeros(uint32_t crc_state, uint32_t zero_len) {
    if (zero_len == 0) return crc_state;
    pthread_once(&g_crc32_zero_once, crc32_zero_tables_init);
    /* Raw CRC32 shift-register step for 0x00 bytes is strictly linear over GF(2) on crc_state. */
    uint32_t v = crc_state;
    int bit = 0;
    while (zero_len > 0 && bit < 20) {
        if (zero_len & 1U) {
#if CBTREE_HAVE_PCLMUL
            v = crc32_mulmod(v, g_crc32_zero_mul[bit]);
#else
            const uint32_t (*t)[256] = g_crc32_zero_tab[bit];
            v = t[0][v & 0xFFU] ^ t[1][(v >> 8) & 0xFFU] ^ t[2][(v >> 16) & 0xFFU] ^ t[3][v >> 24];
#endif
        }
        zero_len >>= 1;
        bit++;
    }
    return v;
}

static uint32_t page_checksum_compact(const uint8_t *buf, uint32_t used_len, uint32_t page_size) {
    uint32_t c = bt_crc32_init();
    c = bt_crc32_update(c, buf, 4);
    c = bt_crc32_update(c, g_zero_page, 4);
    if (used_len > 8) {
        c = bt_crc32_update(c, buf + 8, used_len - 8);
    }
    if (page_size > used_len) {
        c = crc32_append_zeros(c, page_size - used_len);
    }
    return bt_crc32_final(c);
}

static uint32_t page_checksum(const uint8_t *buf, uint32_t page_size) {
    return page_checksum_compact(buf, page_size, page_size);
}

/* Bytes of a page image its encoder wrote (header + records), from its own (unverified)
 * header: bounds-checked, 0 if the image does not parse. */
static uint32_t page_used_len(const uint8_t *buf, uint32_t page_size) {
    uint32_t n = bt_get_u16(buf + 2);
    size_t off = CBTREE_PAGE_HEADER_SIZE;
    switch ((BtPageType)buf[0]) {
        case CBTREE_PAGE_LEAF:
            for (uint32_t i = 0; i < n; i++) {
                if (off + 4 > page_size) return 0;
                off += 4 + (size_t)bt_get_u16(buf + off) + bt_val_inline_len(bt_get_u16(buf + off + 2));
            }
            break;
        case CBTREE_PAGE_INTERNAL:
            for (uint32_t i = 0; i < n; i++) {
                if (off + 10 > page_size) return 0;
                off += 10 + (size_t)bt_get_u16(buf + off);
            }
            break;
        case CBTREE_PAGE_OVERFLOW:
            off += n; /* payload bytes */
            break;
        case CBTREE_PAGE_FREE:
            break;
        default:
            return 0;
    }
    return off <= page_size ? (uint32_t)off : 0;
}

/* Verifies a page image's checksum and optionally outputs the verified used byte length.
 * LEAF/INTERNAL encoders store `used` in header bytes 24..27 (backward compatible: legacy pages
 * hold 0 and fall back to page_used_len()), skipping the dependent record-header walk and
 * avoiding prefetching unused zero tail bytes. A mismatch falls back to the full-page check. */
static bool page_verify_ex(const uint8_t *buf, uint32_t page_size, uint32_t *out_used) {
    uint32_t want = bt_get_u32(buf + 4);
    BtPageType type = (BtPageType)buf[0];
    if (CBTREE_LIKELY(type == CBTREE_PAGE_LEAF || type == CBTREE_PAGE_INTERNAL)) {
        uint32_t hint = bt_get_u32(buf + 24);
        if (CBTREE_LIKELY(hint >= CBTREE_PAGE_HEADER_SIZE && hint <= page_size)) {
            if (CBTREE_LIKELY(page_checksum_compact(buf, hint, page_size) == want)) {
                if (out_used) *out_used = hint;
                return true;
            }
        }
        for (uint32_t i = 0; i < page_size; i += 64) CBTREE_PREFETCH_R(buf + i);
        uint32_t used = page_used_len(buf, page_size);
        if (used >= 8 && used < page_size && page_checksum_compact(buf, used, page_size) == want) {
            if (out_used) *out_used = used;
            return true;
        }
        if (page_checksum(buf, page_size) == want) {
            if (out_used) *out_used = page_size;
            return true;
        }
        return false;
    }
    if (type == CBTREE_PAGE_OVERFLOW) {
        uint32_t used = CBTREE_PAGE_HEADER_SIZE + (uint32_t)bt_get_u16(buf + 2);
        if (used <= page_size && page_checksum_compact(buf, used, page_size) == want) {
            if (out_used) *out_used = used;
            return true;
        }
        if (page_checksum(buf, page_size) == want) {
            if (out_used) *out_used = page_size;
            return true;
        }
        return false;
    }
    if (type == CBTREE_PAGE_FREE) {
        if (page_checksum_compact(buf, CBTREE_PAGE_HEADER_SIZE, page_size) == want) {
            if (out_used) *out_used = CBTREE_PAGE_HEADER_SIZE;
            return true;
        }
    }
    if (page_checksum(buf, page_size) == want) {
        if (out_used) *out_used = page_size;
        return true;
    }
    return false;
}

static inline bool page_verify(const uint8_t *buf, uint32_t page_size) {
    return page_verify_ex(buf, page_size, NULL);
}

static CbtreeStatus bt_node_encode_ex(const BtNode *n, uint32_t page_size, uint8_t *out_buf, uint32_t *out_used_len) {
    return bt_node_encode_state(n, page_size, out_buf, out_used_len, NULL);
}

/* bt_node_encode_ex(), also returning (1 << 32 | raw CRC state of the used bytes with the
 * checksum field read as zeros) for wal_frame_checksum_derived(). */
static CbtreeStatus bt_node_encode_state(const BtNode *n, uint32_t page_size, uint8_t *out_buf, uint32_t *out_used_len,
                                         uint64_t *out_state) {
    if (!bt_node_fits(n, page_size)) return CBTREE_ERR_CORRUPT_PAGE;
    memset(out_buf, 0, CBTREE_PAGE_HEADER_SIZE);
    out_buf[0] = n->type;
    out_buf[1] = 0;

    size_t off = CBTREE_PAGE_HEADER_SIZE;
    if (n->type == CBTREE_PAGE_LEAF) {
        bt_put_u16(out_buf + 2, n->count);
        bt_put_u64(out_buf + 8, n->prev_page);
        bt_put_u64(out_buf + 16, n->next_page);
        if (CBTREE_LIKELY(n->slots != NULL && n->arena_cap <= 65535U)) {
            const uint8_t *arena = n->arena;
            const BtLeafSlot *slots = n->slots;
            for (uint32_t i = 0; i < n->count; i++) {
                BtLeafSlot sl = slots[i];
                uint16_t kl = sl.k_len;
                uint16_t vl = bt_val_inline_len(sl.raw_vlen);
                bt_put_u16(out_buf + off, kl);
                bt_put_u16(out_buf + off + 2, sl.raw_vlen);
                off += 4;
                if (CBTREE_LIKELY((uint32_t)sl.v_off == (uint32_t)sl.k_off + kl)) {
                    /* Decoded records and fast-path inserts keep the value right after its key
                     * in the arena: one copy for both. */
                    if ((size_t)kl + vl > 0) {
                        memcpy(out_buf + off, arena + sl.k_off, (size_t)kl + vl);
                        off += (size_t)kl + vl;
                    }
                    continue;
                }
                if (kl > 0) {
                    memcpy(out_buf + off, arena + sl.k_off, kl);
                    off += kl;
                }
                if (vl > 0) {
                    memcpy(out_buf + off, arena + sl.v_off, vl);
                    off += vl;
                }
            }
        } else {
            for (uint32_t i = 0; i < n->count; i++) {
                uint16_t kl = n->key_lens[i];
                uint16_t raw_vl = n->val_lens[i];
                uint16_t vl = bt_val_inline_len(raw_vl);
                bt_put_u16(out_buf + off, kl);
                bt_put_u16(out_buf + off + 2, raw_vl);
                off += 4;
                if (kl > 0) {
                    memcpy(out_buf + off, n->keys[i], kl);
                    off += kl;
                }
                if (vl > 0) {
                    memcpy(out_buf + off, n->vals[i], vl);
                    off += vl;
                }
            }
        }
    } else if (n->type == CBTREE_PAGE_INTERNAL) {
        if (!n->children) return CBTREE_ERR_CORRUPT_PAGE;
        bt_put_u16(out_buf + 2, n->count);
        bt_put_u64(out_buf + 8, n->children[0]);
        for (uint32_t i = 0; i < n->count; i++) {
            uint16_t kl = n->key_lens[i];
            bt_put_u16(out_buf + off, kl);
            bt_put_u64(out_buf + off + 2, n->children[i + 1]);
            off += 10;
            if (kl > 0) {
                memcpy(out_buf + off, n->keys[i], kl);
                off += kl;
            }
        }
    } else if (n->type == CBTREE_PAGE_FREE) {
        bt_put_u16(out_buf + 2, 0);
        bt_put_u64(out_buf + 8, n->prev_page);
    } else if (n->type == CBTREE_PAGE_OVERFLOW) {
        if (n->arena_size > page_size - CBTREE_PAGE_HEADER_SIZE) return CBTREE_ERR_CORRUPT_PAGE;
        bt_put_u16(out_buf + 2, (uint16_t)n->arena_size);
        bt_put_u64(out_buf + 8, n->next_page);
        /* Self-identifying page ID (reserved bytes 24..31) lets lock-free overflow readers reject
         * a WAL offset that was reused by another page after a checkpoint reset (0 = legacy). */
        bt_put_u64(out_buf + 24, n->id);
        if (n->arena_size > 0) {
            memcpy(out_buf + off, n->arena, n->arena_size);
            off += n->arena_size;
        }
    } else {
        return CBTREE_ERR_CORRUPT_PAGE;
    }

    uint32_t used = (uint32_t)off;
    /* Store `used` as an O(1) verification/copy hint in header bytes 24..27 for LEAF/INTERNAL
     * (backward compatible: legacy images have 0 here, and CRC covers these bytes). */
    if (n->type == CBTREE_PAGE_LEAF || n->type == CBTREE_PAGE_INTERNAL) {
        bt_put_u32(out_buf + 24, used);
    }
    /* page_checksum_compact(), keeping the payload state (bytes 4..7 are still zero here). */
    uint32_t state = bt_crc32_update(bt_crc32_init(), out_buf, used);
    uint32_t sum = bt_crc32_final(crc32_append_zeros(state, page_size - used));
    if (out_state) *out_state = (1ULL << 32) | state;
    bt_put_u32(out_buf + 4, sum);
    if (out_used_len) {
        *out_used_len = used;
    } else if (used < page_size) {
        memset(out_buf + used, 0, page_size - used);
    }
    return CBTREE_OK;
}

/*
 * Decodes a page directly into a single-allocation flat BtNode (`is_flat == 1`)
 * with precomputed per-node prefix_len and 64B-aligned hot arrays.
 */
static CbtreeStatus bt_node_decode_impl(CbtreePageID id, const uint8_t *buf, uint32_t page_size,
                                        uint32_t slot_headroom, uint32_t arena_headroom, bool verify,
                                        BtNode **out_node);

static CbtreeStatus bt_node_decode_ex(CbtreePageID id, const uint8_t *buf, uint32_t page_size,
                           uint32_t slot_headroom, uint32_t arena_headroom, BtNode **out_node) {
    return bt_node_decode_impl(id, buf, page_size, slot_headroom, arena_headroom, true, out_node);
}

/* `verify` false: the caller already verified the image's checksum (bt_pager_peek_child). */
static CbtreeStatus bt_node_decode_impl(CbtreePageID id, const uint8_t *buf, uint32_t page_size,
                                        uint32_t slot_headroom, uint32_t arena_headroom, bool verify,
                                        BtNode **out_node) {
    if (page_size < CBTREE_PAGE_HEADER_SIZE) return CBTREE_ERR_CORRUPT_PAGE;
    if (verify && !page_verify(buf, page_size)) return CBTREE_ERR_CORRUPT_PAGE;

    BtPageType type = (BtPageType)buf[0];
    uint16_t num_keys = bt_get_u16(buf + 2);

    if (type == CBTREE_PAGE_LEAF) {
        CbtreePageID prev_p = bt_get_u64(buf + 8);
        CbtreePageID next_p = bt_get_u64(buf + 16);
        if (num_keys == 0) {
            BtNode *n = bt_node_new(id, CBTREE_PAGE_LEAF);
            if (!n) return CBTREE_ERR_NOMEM;
            n->prev_page = prev_p;
            n->next_page = next_p;
            n->uses_arena = 1;
            *out_node = n;
            return CBTREE_OK;
        }

        size_t off = CBTREE_PAGE_HEADER_SIZE;
        size_t kbytes = 0, vbytes = 0;
        for (uint16_t i = 0; i < num_keys; i++) {
            if (off + 4 > page_size) return CBTREE_ERR_CORRUPT_PAGE;
            uint16_t kl = bt_get_u16(buf + off);
            uint16_t raw_vl = bt_get_u16(buf + off + 2);
            uint16_t vl = bt_val_inline_len(raw_vl);
            off += 4;
            if (off + kl + vl > page_size) return CBTREE_ERR_CORRUPT_PAGE;
            kbytes += kl;
            vbytes += vl;
            off += kl + vl;
        }

        size_t total_bytes = kbytes + vbytes;
        BtNode *n = alloc_flat_leaf(id, (size_t)num_keys + (size_t)slot_headroom,
                                    total_bytes + (size_t)arena_headroom);
        if (!n) return CBTREE_ERR_NOMEM;
        n->prev_page = prev_p;
        n->next_page = next_p;
        n->count = num_keys;
        n->arena_size = total_bytes;

        /* Interleave [key][val] adjacent in arena and populate 8B BtLeafSlot table (slot-only flat leaf). */
        uint8_t *arena = n->arena;
        off = CBTREE_PAGE_HEADER_SIZE;
        size_t aoff = 0;
        for (uint16_t i = 0; i < num_keys; i++) {
            uint16_t kl = bt_get_u16(buf + off);
            uint16_t raw_vl = bt_get_u16(buf + off + 2);
            uint16_t vl = bt_val_inline_len(raw_vl);
            off += 4;
            uint16_t k_off = (uint16_t)aoff;
            uint16_t v_off = (uint16_t)(aoff + kl);
            /* Key and value are adjacent in the page and stay adjacent in the arena: one copy. */
            if ((size_t)kl + vl > 0) {
                memcpy(arena + aoff, buf + off, (size_t)kl + vl);
                aoff += (size_t)kl + vl;
                off += (size_t)kl + vl;
            }
            n->slots[i] = (BtLeafSlot){
                .k_off = k_off,
                .k_len = kl,
                .v_off = v_off,
                .raw_vlen = raw_vl,
            };
        }
        bt_node_recompute_prefix(n);
        *out_node = n;
        return CBTREE_OK;
    }

    if (type == CBTREE_PAGE_INTERNAL) {
        size_t off = CBTREE_PAGE_HEADER_SIZE;
        size_t kbytes = 0;
        for (uint16_t i = 0; i < num_keys; i++) {
            if (off + 10 > page_size) return CBTREE_ERR_CORRUPT_PAGE;
            uint16_t kl = bt_get_u16(buf + off);
            off += 10;
            if (off + kl > page_size) return CBTREE_ERR_CORRUPT_PAGE;
            kbytes += kl;
            off += kl;
        }

        size_t alloc_n = num_keys > 0 ? num_keys : 1;
        BtNode *n = alloc_flat_internal(id, alloc_n, kbytes);
        if (!n) return CBTREE_ERR_NOMEM;
        n->count = num_keys;
        n->arena_size = kbytes;
        n->children[0] = bt_get_u64(buf + 8);

        uint8_t *arena = n->arena;
        off = CBTREE_PAGE_HEADER_SIZE;
        size_t koff = 0;
        for (uint16_t i = 0; i < num_keys; i++) {
            uint16_t kl = bt_get_u16(buf + off);
            CbtreePageID child = bt_get_u64(buf + off + 2);
            off += 10;
            n->key_lens[i] = kl;
            n->children[i + 1] = child;
            if (kl > 0) {
                memcpy(arena + koff, buf + off, kl);
                n->keys[i] = arena + koff;
                koff += kl;
            } else {
                n->keys[i] = NULL;
            }
            off += kl;
        }
        bt_node_recompute_prefix(n);
        *out_node = n;
        return CBTREE_OK;
    }

    if (type == CBTREE_PAGE_OVERFLOW) {
        if ((uint32_t)num_keys > page_size - CBTREE_PAGE_HEADER_SIZE) return CBTREE_ERR_CORRUPT_PAGE;
        BtNode *n = bt_node_new(id, CBTREE_PAGE_OVERFLOW);
        if (!n) return CBTREE_ERR_NOMEM;
        n->next_page = bt_get_u64(buf + 8);
        n->uses_arena = 1;
        if (num_keys > 0) {
            n->arena = bt_alloc_aligned64(num_keys);
            if (!n->arena) {
                bt_node_free(n);
                return CBTREE_ERR_NOMEM;
            }
            memcpy(n->arena, buf + CBTREE_PAGE_HEADER_SIZE, num_keys);
            n->arena_size = num_keys;
            n->arena_cap = num_keys;
        }
        *out_node = n;
        return CBTREE_OK;
    }

    if (type == CBTREE_PAGE_FREE) {
        BtNode *n = bt_node_new(id, CBTREE_PAGE_FREE);
        if (!n) return CBTREE_ERR_NOMEM;
        n->prev_page = bt_get_u64(buf + 8);
        n->uses_arena = 1;
        *out_node = n;
        return CBTREE_OK;
    }

    return CBTREE_ERR_CORRUPT_PAGE;
}


/* ==================== Pooled 64B-Aligned LRU Page Cache ==================== */

static CbtreeStatus cache_init(BtPageCache *c, uint32_t capacity) {
    if (capacity < 1) capacity = CBTREE_DEFAULT_CACHE_SIZE;
    size_t buckets = 16;
    while (buckets < (size_t)capacity * 2) buckets *= 2;

    c->buckets = bt_calloc_aligned64(buckets * sizeof(BtCacheNode *));
    c->pool = bt_calloc_aligned64((size_t)capacity * sizeof(BtCacheNode));
    if (!c->buckets || !c->pool) {
        free(c->buckets);
        free(c->pool);
        memset(c, 0, sizeof(*c));
        return CBTREE_ERR_NOMEM;
    }

    /* Link pool entries into an intrusive free list (zero runtime mallocs). */
    for (uint32_t i = 0; i + 1 < capacity; i++) {
        c->pool[i].hash_next = &c->pool[i + 1];
    }
    c->pool[capacity - 1].hash_next = NULL;

    c->cap = capacity;
    c->count = 0;
    c->num_buckets = buckets;
    c->free_head = &c->pool[0];
    c->head = NULL;
    c->tail = NULL;
    return CBTREE_OK;
}

/* True if `cn` lives in the fixed pool (vs. an over-commit entry allocated beyond `cap`). */
static inline bool cache_node_in_pool(const BtPageCache *c, const BtCacheNode *cn) {
    return cn >= c->pool && cn < c->pool + c->cap;
}

static void cache_destroy(BtPageCache *c) {
    BtCacheNode *cur = c->head;
    while (cur) {
        BtCacheNode *next = cur->lru_next;
        bt_node_free(cur->node);
        if (!cache_node_in_pool(c, cur)) free(cur);
        cur = next;
    }
    cur = c->free_head;
    while (cur) {
        BtCacheNode *next = cur->hash_next;
        if (!cache_node_in_pool(c, cur)) free(cur);
        cur = next;
    }
    free(c->pool);
    free(c->buckets);
    memset(c, 0, sizeof(*c));
}

static inline void cache_lru_detach(BtPageCache *c, BtCacheNode *cn) {
    if (cn->lru_prev) cn->lru_prev->lru_next = cn->lru_next;
    else c->head = cn->lru_next;
    if (cn->lru_next) cn->lru_next->lru_prev = cn->lru_prev;
    else c->tail = cn->lru_prev;
    cn->lru_prev = cn->lru_next = NULL;
}

static inline void cache_lru_push_front(BtPageCache *c, BtCacheNode *cn) {
    cn->lru_prev = NULL;
    cn->lru_next = c->head;
    if (c->head) c->head->lru_prev = cn;
    else c->tail = cn;
    c->head = cn;
}

static inline BtCacheNode *cache_find(const BtPageCache *c, CbtreePageID id) {
    size_t b = hash_u64(id) & (c->num_buckets - 1);
    for (BtCacheNode *cn = c->buckets[b]; cn; cn = cn->hash_next) {
        if (CBTREE_LIKELY(cn->id == id)) return cn;
    }
    return NULL;
}

/* cache_find() for optimistic readers (no cache_mu; the caller validates cache_seq). Entries are
 * never freed while the cache exists, so a walk that strays onto the free list or another chain
 * stays in valid memory; the bound stops it either way. */
static bool cache_contains_racy(const BtPageCache *c, CbtreePageID id) {
    size_t b = hash_u64(id) & (c->num_buckets - 1);
    BtCacheNode *cn = __atomic_load_n(&c->buckets[b], __ATOMIC_ACQUIRE);
    for (int steps = 0; cn && steps < 64; steps++) {
        if (__atomic_load_n(&cn->id, __ATOMIC_ACQUIRE) == id) return true;
        cn = __atomic_load_n(&cn->hash_next, __ATOMIC_ACQUIRE);
    }
    return cn != NULL; /* gave up: report "maybe cached" so the caller takes the locked path */
}

static inline BtNode *cache_pin(BtPageCache *c, CbtreePageID id) {
    BtCacheNode *cn = cache_find(c, id);
    if (!cn) return NULL;
    /* Only update LRU list when cache is full (eviction matters) and not already at head. */
    if (CBTREE_UNLIKELY(c->count >= c->cap && c->head != cn)) {
        cache_lru_detach(c, cn);
        cache_lru_push_front(c, cn);
    }
    return cn->node;
}

/* Stamps a node leaving the cache (caller holds cache_mu, after node_unswizzle_on_retire, which
 * frees swizzle_parent for evict_seq). Lock-free readers may still hold it: see node_ids_stale(). */
static inline void node_stamp_detached_locked(BtPager *p, BtNode *n, bool superseded) {
    if (!n) return;
    if (superseded) {
        atomic_store_explicit(&n->file_gen, CBTREE_GEN_SUPERSEDED, memory_order_release);
        return;
    }
    if (atomic_load_explicit(&n->file_gen, memory_order_relaxed) == CBTREE_GEN_SUPERSEDED) return;
    atomic_store_explicit(&n->evict_seq, atomic_load_explicit(&p->publish_seq, memory_order_relaxed),
                          memory_order_relaxed);
    atomic_store_explicit(&n->file_gen, CBTREE_GEN_EVICTED, memory_order_release);
}

/* Drops the cached version of `id` because its page is being replaced (new image, FREE page, or a
 * renumbered file): the node is stamped superseded, never merely evicted. */
static void cache_evict_if_present(BtPager *p, CbtreePageID id) {
    BtPageCache *c = &p->cache;
    size_t b = hash_u64(id) & (c->num_buckets - 1);
    BtCacheNode **pp = &c->buckets[b];
    while (*pp) {
        BtCacheNode *cn = *pp;
        if (cn->id == id) {
            __atomic_store_n(pp, cn->hash_next, __ATOMIC_RELEASE);
            cache_lru_detach(c, cn);
            BtNode *old = cn->node;
            __atomic_store_n(&cn->node, (BtNode *)NULL, __ATOMIC_RELEASE);
            __atomic_store_n(&cn->id, (CbtreePageID)0, __ATOMIC_RELEASE);
            __atomic_store_n(&cn->hash_next, c->free_head, __ATOMIC_RELEASE);
            c->free_head = cn;
            __atomic_store_n(&c->count, c->count - 1, __ATOMIC_RELEASE);
            node_unswizzle_on_retire(c, old);
            node_stamp_detached_locked(p, old, true);
            bt_ebr_retire(&p->ebr, old);
            return;
        }
        pp = &cn->hash_next;
    }
}

static bool logical_dirty_has(const BtPager *p, CbtreePageID id);

/* Oldest evictable entry from the LRU tail (never `keep`). Uncheckpointed logical-dirty pages
 * (No-Steal) and pages referenced since they last reached the tail (CLOCK bit: lock-free hits
 * bypass the LRU list) are rotated to the head instead of being skipped in place, so each costs
 * O(1) once per LRU cycle rather than on every miss. Returns NULL only if nothing is evictable. */
static BtCacheNode *cache_clean_victim(BtPager *p, const BtCacheNode *keep) {
    BtPageCache *c = &p->cache;
    /* Rotated entries land in front of the old head, so the walk towards the head meets each of
     * them once more (reference bit now clear) before it ends; the budget only caps that. */
    size_t budget = 2 * (size_t)c->count + 2;
    BtCacheNode *cand = c->tail;
    while (cand && budget-- > 0) {
        BtCacheNode *prev = cand->lru_prev;
        if (cand != keep) {
            bool dirty = p->logical_dirty_count > 0 && logical_dirty_has(p, cand->id);
            bool referenced = cand->node && atomic_load_explicit(&cand->node->ref, memory_order_relaxed);
            if (!dirty && !referenced) return cand;
            if (referenced) atomic_store_explicit(&cand->node->ref, 0, memory_order_relaxed);
            if (c->head != cand) {
                cache_lru_detach(c, cand);
                cache_lru_push_front(c, cand);
            }
        }
        cand = prev;
    }
    return NULL;
}

/* Unlinks `cn` from the LRU list and hash table and EBR-retires its node (entry stays allocated). */
static void cache_unlink_retire(BtPager *p, BtCacheNode *cn) {
    BtPageCache *c = &p->cache;
    cache_lru_detach(c, cn);
    size_t vb = hash_u64(cn->id) & (c->num_buckets - 1);
    BtCacheNode **pp = &c->buckets[vb];
    while (*pp && *pp != cn) {
        pp = &(*pp)->hash_next;
    }
    if (*pp == cn) __atomic_store_n(pp, cn->hash_next, __ATOMIC_RELEASE);
    BtNode *old = cn->node;
    if (atomic_load_explicit(&p->root_cache_node, memory_order_relaxed) == old) {
        atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
        atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
    }
    node_unswizzle_on_retire(c, old);
    node_stamp_detached_locked(p, old, false);
    bt_ebr_retire(&p->ebr, old);
    __atomic_store_n(&cn->node, (BtNode *)NULL, __ATOMIC_RELEASE);
    __atomic_store_n(&cn->id, (CbtreePageID)0, __ATOMIC_RELEASE);
    atomic_store_explicit(&p->metrics.cache_evictions,
                          atomic_load_explicit(&p->metrics.cache_evictions, memory_order_relaxed) + 1,
                          memory_order_relaxed);
}

/* Trims an over-committed cache back to `cap` by evicting clean pages (never `keep`). */
static void cache_shrink_locked(BtPager *p, const BtCacheNode *keep) {
    BtPageCache *c = &p->cache;
    while (c->count > c->cap) {
        BtCacheNode *victim = cache_clean_victim(p, keep);
        if (!victim) return;
        cache_unlink_retire(p, victim);
        __atomic_store_n(&c->count, c->count - 1, __ATOMIC_RELEASE);
        /* Over-commit entries too go back to the free list (freed by cache_destroy): an optimistic
         * lookup may still be walking through them. */
        __atomic_store_n(&victim->hash_next, c->free_head, __ATOMIC_RELEASE);
        c->free_head = victim;
    }
}

/* Takes ownership of `node`. Retires replaced/evicted old node via `ebr`.
 * `supersede`: true for general commits (stamps replaced `old` as CBTREE_GEN_SUPERSEDED);
 * false for single-leaf in-place rewrites where neighbours/overflow IDs stay valid (stamps
 * `old` as CBTREE_GEN_EVICTED BEFORE bt_ebr_retire, avoiding any post-retire touch on OOM).
 * Enforces No-Steal: never evicts a page still in `p->logical_dirty`. */
static BtNode *cache_put_owned_ex(BtPager *p, CbtreePageID id, BtNode *node, bool supersede,
                                  CbtreePageID *out_evicted) {
    BtPageCache *c = &p->cache;
    BtEbr *ebr = &p->ebr;
    if (out_evicted) *out_evicted = 0;
    atomic_store_explicit(&node->file_gen, (uint16_t)atomic_load_explicit(&p->file_gen, memory_order_relaxed),
                          memory_order_relaxed);
    BtCacheNode *cn = cache_find(c, id);
    if (cn) {
        BtNode *old = cn->node;
        __atomic_store_n(&cn->node, node, __ATOMIC_RELEASE);
        if (c->head != cn) {
            cache_lru_detach(c, cn);
            cache_lru_push_front(c, cn);
        }
        if (atomic_load_explicit(&p->root_cache_node, memory_order_relaxed) == old) {
            atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
            atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
        }
        node_unswizzle_on_retire(c, old);
        node_stamp_detached_locked(p, old, supersede);
        bt_ebr_retire(ebr, old);
        return node;
    }

    if (c->free_head && c->count < c->cap) {
        cn = c->free_head;
        c->free_head = cn->hash_next;
        __atomic_store_n(&c->count, c->count + 1, __ATOMIC_RELEASE);
    } else {
        /* Oldest CLEAN page (never evict uncheckpointed logical dirty pages!). */
        cn = cache_clean_victim(p, NULL);
        if (cn) {
            if (out_evicted) *out_evicted = cn->id;
            cache_unlink_retire(p, cn);
        } else {
            /* Every resident page is logically dirty: over-commit past `cap` instead of dropping
             * one (No-Steal). This happens when a WAL written with a larger cache is replayed, or
             * a batch dirtied more pages than expected; cache_shrink_locked() trims back later. */
            if (c->free_head) {
                cn = c->free_head;
                c->free_head = cn->hash_next;
            } else {
                cn = bt_calloc_aligned64(sizeof(BtCacheNode));
            }
            if (!cn) {
                /* Out of memory: last resort is the LRU tail, as before over-commit existed. */
                cn = c->tail;
                if (out_evicted) *out_evicted = cn->id;
                cache_unlink_retire(p, cn);
            } else {
                __atomic_store_n(&c->count, c->count + 1, __ATOMIC_RELEASE);
            }
        }
    }

    __atomic_store_n(&cn->id, id, __ATOMIC_RELEASE);
    __atomic_store_n(&cn->node, node, __ATOMIC_RELEASE);
    size_t b = hash_u64(id) & (c->num_buckets - 1);
    __atomic_store_n(&cn->hash_next, c->buckets[b], __ATOMIC_RELEASE);
    __atomic_store_n(&c->buckets[b], cn, __ATOMIC_RELEASE);
    cache_lru_push_front(c, cn);
    cache_shrink_locked(p, cn);
    return node;
}

static inline BtNode *cache_put_owned(BtPager *p, CbtreePageID id, BtNode *node, CbtreePageID *out_evicted) {
    return cache_put_owned_ex(p, id, node, true, out_evicted);
}

/* ==================== Pager ==================== */

static void sync_parent_dir(const char *path) {
    char dir[512];
    const char *slash = strrchr(path, '/');
    if (!slash) {
        snprintf(dir, sizeof(dir), ".");
    } else if (slash == path) {
        snprintf(dir, sizeof(dir), "/");
    } else {
        size_t len = (size_t)(slash - path);
        if (len >= sizeof(dir)) return;
        memcpy(dir, path, len);
        dir[len] = '\0';
    }
    int dfd = open(dir, O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
}

static CbtreeStatus normalize_options(const CbtreeOptions *raw, CbtreeOptions *out) {
    CbtreeOptions o;
    if (raw) {
        o = *raw;
    } else {
        memset(&o, 0, sizeof(o));
    }
    if (o.page_size == 0) o.page_size = CBTREE_DEFAULT_PAGE_SIZE;
    else if (o.page_size < CBTREE_MIN_PAGE_SIZE || o.page_size > CBTREE_MAX_PAGE_SIZE) return CBTREE_ERR_INVALID_ARG;

    if (o.cache_size == 0) o.cache_size = CBTREE_DEFAULT_CACHE_SIZE;
    if (o.auto_checkpoint_frames == 0) o.auto_checkpoint_frames = CBTREE_DEFAULT_AUTO_CHECKPOINT;

    if (o.underflow_divisor == 0) o.underflow_divisor = CBTREE_DEFAULT_UNDERFLOW_DIVISOR;
    else if (o.underflow_divisor < 2 || o.underflow_divisor > 16) return CBTREE_ERR_INVALID_ARG;

    if (o.leaf_slot_headroom == 0) o.leaf_slot_headroom = CBTREE_DEFAULT_LEAF_SLOT_HEADROOM;
    else if (o.leaf_slot_headroom == 0xFFFFFFFFU) o.leaf_slot_headroom = 0;
    else if (o.leaf_slot_headroom > 256) return CBTREE_ERR_INVALID_ARG;

    if (o.leaf_arena_headroom == 0) o.leaf_arena_headroom = CBTREE_DEFAULT_LEAF_ARENA_HEADROOM;
    else if (o.leaf_arena_headroom == 0xFFFFFFFFU) o.leaf_arena_headroom = 0;
    else if (o.leaf_arena_headroom > 16384) return CBTREE_ERR_INVALID_ARG;

    /* The WAL grows in preallocated, zero-filled chunks by default: appends then overwrite allocated
     * blocks within a fixed file size, so a durable commit's fdatasync flushes data only. A WAL grown
     * by appending changes the file size on every commit, and each fdatasync also commits that
     * metadata through the filesystem journal (about 4x the latency on ext4). */
#if CBTREE_HAVE_LINUX_NVME
    if (o.wal_prealloc_bytes == 0) o.wal_prealloc_bytes = CBTREE_DEFAULT_WAL_PREALLOC;
    else if (o.wal_prealloc_bytes == CBTREE_WAL_PREALLOC_NONE) o.wal_prealloc_bytes = 0;
#else
    o.wal_prealloc_bytes = 0; /* no fallocate: preallocation would only keep the WAL from shrinking */
#endif

    if (o.ebr_reclaim_threshold == 0) o.ebr_reclaim_threshold = CBTREE_DEFAULT_EBR_RECLAIM_THRESH;
    else if (o.ebr_reclaim_threshold > 4096) return CBTREE_ERR_INVALID_ARG;

    *out = o;
    return CBTREE_OK;
}

/* Finds page `id`'s latest WAL frame: in the active WAL, else in the frozen one a background
 * checkpoint is flushing (caller holds cache_mu, or is the only thread, as during open). */
static inline const BtWAL *pager_wal_lookup(const BtPager *p, CbtreePageID id, int64_t *packed) {
    if (wal_index_get(p->wal, id, packed)) return p->wal;
    if (CBTREE_UNLIKELY(p->wal_frozen != NULL) && wal_index_get(p->wal_frozen, id, packed)) {
        return p->wal_frozen;
    }
    return NULL;
}

/* pager_wal_lookup() without cache_mu (the caller validates cache_seq). Returns the frame's WAL
 * fd in *out_fd. */
static bool pager_wal_lookup_racy(const BtPager *p, CbtreePageID id, int64_t *packed, int *out_fd) {
    if (wal_index_get_racy(p->wal, id, packed)) {
        *out_fd = __atomic_load_n(&p->wal->fd, __ATOMIC_ACQUIRE);
        return true;
    }
    BtWAL *fz = __atomic_load_n(&p->wal_frozen, __ATOMIC_ACQUIRE);
    if (fz && wal_index_get_racy(fz, id, packed)) {
        *out_fd = __atomic_load_n(&fz->fd, __ATOMIC_ACQUIRE);
        return true;
    }
    return false;
}

static CbtreeStatus pager_wal_read_page(const BtPager *p, CbtreePageID id, uint8_t *out_buf, bool *out_found) {
    CbtreeStatus st = bt_wal_read_page(p->wal, id, out_buf, out_found);
    if (st == CBTREE_OK && !*out_found && p->wal_frozen) {
        st = bt_wal_read_page(p->wal_frozen, id, out_buf, out_found);
    }
    return st;
}

/* A crash during a background checkpoint leaves two live WAL files: the frozen one (salt E+1, being
 * flushed) and the active one (salt E+2), where E is the db file's checkpoint epoch. The rotation's
 * rename is not synced, so the files are told apart by salt, not by name. Afterwards p->wal is the
 * newest live WAL and p->wal_frozen the older one when both are live (the older is replayed
 * first: WALF never follows WALL in an epoch or in a later one while the earlier is unflushed). */
/* Recovery read the second WAL file but does not use it: in preallocation mode its body would
 * outlive the next rotation's header (which may pick a salt the body already holds), so drop it. */
static void pager_drop_unadopted_wal(BtPager *p, BtWAL *b) {
    wal_clear_mem(b);
    if (!p->opts.read_only && b->prealloc_chunk > 0 && ftruncate(b->fd, 0) == 0) {
        b->prealloc_end = 0;
        b->valid_end = 0;
        b->stale_tail = false;
    }
}

static CbtreeStatus pager_recover_wal_pair(BtPager *p, const BtMetaPage *db_meta, bool *has_wal,
                                           const uint8_t *meta_buf, size_t meta_len) {
    BtWAL *b = p->wal_alt;
    uint64_t e = db_meta ? db_meta->checkpoint_epoch : 0;
    uint8_t hdr[CBTREE_WAL_HEADER_SIZE];
    uint32_t ps = 0, alt_db_id = 0;
    uint64_t salt = 0;
    bool has_alt = false;
    if (b && b->fd >= 0 && db_meta) {
        ssize_t n = bt_pread_full(b->fd, hdr, sizeof(hdr), 0);
        has_alt = n == (ssize_t)sizeof(hdr) && decode_wal_header(hdr, &ps, &salt, &alt_db_id);
    }
    bool matching_alt = has_alt && bt_db_id_matches(db_meta->db_id, alt_db_id);

    /* After a failed Phase 4 writeback Linux can leave the new epoch cached but clean.
     * Re-dirty the exact metadata bytes we decoded: fdatasync alone can succeed without
     * writing them. Do this before changing either WAL, even trimming an unused tail. */
    if (meta_len && !p->opts.read_only && !p->opts.disable_sync &&
        ((*has_wal && p->wal->salt <= e) || (matching_alt && salt <= e))) {
        if (bt_pwrite_full(p->db_fd, meta_buf, meta_len, 0) != 0 || fdatasync(p->db_fd) != 0) {
            return CBTREE_ERR_IO;
        }
    }
    CbtreeStatus st = wal_trim_recovered_tail(p->wal);
    if (st != CBTREE_OK || !has_alt) return st;
    if (!matching_alt) {
        /* Foreign <db>.wal-old from another DB / backup timeline: ignore and truncate on RW open. */
        if (!p->opts.read_only && ftruncate(b->fd, 0) == 0) {
            b->prealloc_end = 0;
            b->valid_end = 0;
        }
        return CBTREE_OK;
    }
    if (salt != e + 1 && salt != e + 2) {
        return CBTREE_OK; /* the spare, or a WAL of a completed checkpoint */
    }
    bool alt_ok = false;
    st = bt_wal_recover(b, db_meta->page_size, db_meta->db_id, &alt_ok);
    if (st == CBTREE_OK) st = wal_trim_recovered_tail(b);
    if (st != CBTREE_OK) return st;
    bool a1 = *has_wal && p->wal->salt == e + 1;
    bool a2 = *has_wal && p->wal->salt == e + 2;
    if (alt_ok && b->salt == e + 1 && !a1) {
        if (!a2) {
            wal_swap_files(p->wal, b); /* the only live WAL */
            pager_drop_unadopted_wal(p, b);
            *has_wal = true;
        }
        p->wal_frozen = a2 ? b : NULL;
        return CBTREE_OK;
    }
    if (alt_ok && b->salt == e + 2 && a1) {
        wal_swap_files(p->wal, b);
        __atomic_store_n(&p->wal_frozen, b, __ATOMIC_RELEASE);
        return CBTREE_OK;
    }
    pager_drop_unadopted_wal(p, b);
    return CBTREE_OK;
}

/* bt_wal_reset() at open, after recovery decided the WAL is not live. A preallocated WAL keeps its
 * body across a reset, which is only safe if no frame in it can carry `new_salt` or a later salt
 * for this database: true when it matches `db_id` and its header's salt is below `new_salt`, not
 * when the header is unreadable, belongs to another `db_id`, or has `salt >= new_salt`. */
static CbtreeStatus pager_reset_wal_on_open(BtPager *p, uint32_t page_size, uint64_t new_salt, bool had_header) {
    BtWAL *w = p->wal;
    if (!had_header || w->salt >= new_salt || !bt_db_id_matches(p->meta.db_id, w->db_id)) {
        if (ftruncate(w->fd, 0) != 0) return CBTREE_ERR_IO;
        w->prealloc_end = 0;
        w->valid_end = 0;
        w->stale_tail = false;
    }
    return bt_wal_reset(w, page_size, new_salt, p->meta.db_id, !p->opts.disable_sync);
}

static CbtreeStatus pager_recover_doublewrite(BtPager *p, bool read_only, bool *meta_synced);

static CbtreeStatus pager_init_or_recover(BtPager *p, uint32_t explicit_page_size) {
    bool meta_synced;
    CbtreeStatus dst = pager_recover_doublewrite(p, p->opts.read_only, &meta_synced);
    if (dst != CBTREE_OK) return dst;

    struct stat st;
    if (fstat(p->db_fd, &st) != 0) return CBTREE_ERR_IO;

    if (st.st_size == 0) {
        /* A new database. Its Meta Page is written below before its WAL is ever used, so a WAL
         * next to an empty file was left by a deleted database (and with no Meta Page there is
         * no db_id to check it against): never replay it. */
        if (p->opts.read_only) return CBTREE_ERR_CORRUPT_META;
        if (p->wal_alt && p->wal_alt->fd >= 0 && ftruncate(p->wal_alt->fd, 0) != 0) {
            return CBTREE_ERR_IO;
        }
        uint32_t ps = p->opts.page_size;
        p->page_size = ps;
        memset(&p->meta, 0, sizeof(p->meta));
        p->meta.version = CBTREE_FORMAT_VERSION;
        p->meta.page_size = ps;
        p->meta.root_page_id = 0;
        p->meta.page_count = 1;
        p->meta.db_id = bt_gen_db_id(0);

        uint8_t *raw = bt_alloc_aligned64(ps);
        if (!raw) return CBTREE_ERR_NOMEM;
        bt_meta_encode(&p->meta, ps, raw);
        int werr = bt_pwrite_full(p->db_fd, raw, ps, 0);
        free(raw);
        if (werr != 0) return CBTREE_ERR_IO;
        if (!p->opts.disable_sync) {
            if (fsync(p->db_fd) != 0) return CBTREE_ERR_IO;
        }
        CbtreeStatus rst = pager_reset_wal_on_open(p, ps, p->meta.checkpoint_epoch + 1, false);
        if (rst == CBTREE_OK && !p->opts.disable_sync) {
            sync_parent_dir(p->db_path);
        }
        return rst;
    }

    uint8_t meta_buf[CBTREE_META_ENCODED_SIZE];
    ssize_t rn = bt_pread_full(p->db_fd, meta_buf, CBTREE_META_ENCODED_SIZE, 0);
    BtMetaPage db_meta;
    bool db_meta_ok = false;
    if (rn >= (ssize_t)CBTREE_META_LEGACY_SIZE) {
        if (bt_meta_decode(meta_buf, (size_t)rn, &db_meta) == CBTREE_OK) {
            db_meta_ok = true;
        }
    }

    uint32_t expected_ps = db_meta_ok ? db_meta.page_size : 0;
    uint32_t expected_db_id = db_meta_ok ? db_meta.db_id : 0;
    bool has_wal = false;
    CbtreeStatus wst = bt_wal_recover(p->wal, expected_ps, expected_db_id, &has_wal);
    if (wst != CBTREE_OK) return wst;
    /* No rewrite needed if doublewrite replay already wrote and synced Page 0. */
    size_t meta_len = db_meta_ok && !meta_synced ? (size_t)rn : 0;
    wst = pager_recover_wal_pair(p, db_meta_ok ? &db_meta : NULL, &has_wal, meta_buf, meta_len);
    if (wst != CBTREE_OK) return wst;
    const BtWAL *fz = p->wal_frozen;
    bool wal_has_frames = has_wal && (p->wal->index_count > 0 || p->wal->logical_batch_count > 0 ||
                                      (fz && (fz->index_count > 0 || fz->logical_batch_count > 0)));
    /* An active WAL >= 2 epochs ahead without the frozen E+1 WAL in between (e.g., lost frozen WAL
     * during background checkpoint, or a raw-copied older db file next to a later non-checkpointed
     * WAL of the same db_id): refuse to overlay mismatched frames onto the older DB! */
    if (db_meta_ok && has_wal && !fz && p->wal->salt >= db_meta.checkpoint_epoch + 2) {
        if (wal_has_frames) return CBTREE_ERR_CORRUPT_WAL;
        /* Empty WAL from another checkpointed epoch (salt >= E+2): fall through to reset/truncate. */
    }

    if (has_wal && (p->wal->index_count > 0 || (fz && fz->index_count > 0))) {
        if (db_meta_ok && p->wal->salt <= db_meta.checkpoint_epoch) {
            p->meta = db_meta;
            p->page_size = db_meta.page_size;
            if (!p->opts.read_only) {
                CbtreeStatus rst = pager_reset_wal_on_open(p, p->page_size, p->meta.checkpoint_epoch + 1, has_wal);
                if (rst != CBTREE_OK) return rst;
            } else {
                wal_clear_mem(p->wal); /* superseded epoch: neither overlay nor replay it */
            }
        } else {
            uint8_t *buf = bt_alloc_aligned64(p->wal->page_size);
            if (!buf) return CBTREE_ERR_NOMEM;
            bool found_meta = false;
            wst = pager_wal_read_page(p, CBTREE_META_PAGE_ID, buf, &found_meta);
            if (wst != CBTREE_OK) {
                free(buf);
                return wst;
            }
            if (found_meta) {
                BtMetaPage wm;
                wst = bt_meta_decode(buf, p->wal->page_size, &wm);
                free(buf);
                if (wst != CBTREE_OK) return wst;
                p->meta = wm;
                p->page_size = wm.page_size;
                if (db_meta_ok) {
                    /* WAL meta frames may carry an older checkpoint epoch (one written while a
                     * background checkpoint ran): the db file's is authoritative. */
                    p->meta.checkpoint_epoch = db_meta.checkpoint_epoch;
                    p->meta.checkpoint_lsn = db_meta.checkpoint_lsn;
                    if (p->meta.db_id == 0) p->meta.db_id = db_meta.db_id;
                }
            } else {
                free(buf);
                if (!db_meta_ok) return CBTREE_ERR_CORRUPT_META;
                p->meta = db_meta;
                p->page_size = db_meta.page_size;
            }
        }
    } else {
        if (!db_meta_ok) return CBTREE_ERR_CORRUPT_META;
        p->meta = db_meta;
        p->page_size = db_meta.page_size;
        if (!has_wal || p->wal->salt != p->meta.checkpoint_epoch + (fz ? 2 : 1)) {
            if (!p->opts.read_only) {
                CbtreeStatus rst = pager_reset_wal_on_open(p, p->page_size, p->meta.checkpoint_epoch + 1, has_wal);
                if (rst != CBTREE_OK) return rst;
            } else {
                wal_clear_mem(p->wal); /* e.g. stale logical batches of another epoch */
            }
        }
    }

    if (explicit_page_size != 0 && explicit_page_size != p->page_size) {
        return CBTREE_ERR_PAGE_SIZE_MISMATCH;
    }
    return CBTREE_OK;
}

static const uint8_t DW_MAGIC[8] = {'C', 'B', 'T', 'D', 'W', 'B', 'U', 'F'};

/* Re-inserts every entry of `ids`/`fz` (capacity `cap`) that is kept (`drop_frozen`: not frozen)
 * into fresh arrays of capacity `ncap`. */
static CbtreeStatus logical_dirty_rehash(BtPager *p, size_t ncap, bool drop_frozen) {
    CbtreePageID *ns = calloc(ncap, sizeof(CbtreePageID));
    uint8_t *nf = calloc(ncap, 1);
    if (!ns || !nf) {
        free(ns);
        free(nf);
        return CBTREE_ERR_NOMEM;
    }
    size_t mask = ncap - 1, kept = 0, frozen = 0;
    for (size_t i = 0; i < p->logical_dirty_cap; i++) {
        if (p->logical_dirty[i] == 0 || (drop_frozen && p->logical_dirty_fz[i])) continue;
        size_t pos = hash_u64(p->logical_dirty[i]) & mask;
        while (ns[pos] != 0) pos = (pos + 1) & mask;
        ns[pos] = p->logical_dirty[i];
        nf[pos] = p->logical_dirty_fz[i];
        kept++;
        frozen += nf[pos];
    }
    free(p->logical_dirty);
    free(p->logical_dirty_fz);
    p->logical_dirty = ns;
    p->logical_dirty_fz = nf;
    p->logical_dirty_cap = ncap;
    p->logical_dirty_count = kept;
    p->logical_dirty_frozen = frozen;
    return CBTREE_OK;
}

/* Grows the logical-dirty set so it can take `extra` more IDs without reallocating (caller holds
 * cache_mu: readers probe the set during eviction). */
static CbtreeStatus logical_dirty_reserve(BtPager *p, size_t extra) {
    size_t ncap = p->logical_dirty_cap == 0 ? 64 : p->logical_dirty_cap;
    while ((p->logical_dirty_count + extra + 1) * 10 >= ncap * 6) ncap *= 2;
    if (ncap == p->logical_dirty_cap) return CBTREE_OK;
    return logical_dirty_rehash(p, ncap, false);
}

/* Never allocates (so never fails) when capacity was reserved with logical_dirty_reserve(). A page
 * dirtied again while frozen becomes a current dirty page: the frozen checkpoint flushes its older
 * image, but it stays pinned until a later checkpoint. */
static CbtreeStatus logical_dirty_add(BtPager *p, CbtreePageID id) {
    if (id == CBTREE_META_PAGE_ID) return CBTREE_OK;
    CbtreeStatus st = logical_dirty_reserve(p, 1);
    if (st != CBTREE_OK) return st;
    size_t mask = p->logical_dirty_cap - 1;
    size_t pos = hash_u64(id) & mask;
    while (p->logical_dirty[pos] != 0) {
        if (p->logical_dirty[pos] == id) {
            if (p->logical_dirty_fz[pos]) {
                p->logical_dirty_fz[pos] = 0;
                p->logical_dirty_frozen--;
            }
            return CBTREE_OK;
        }
        pos = (pos + 1) & mask;
    }
    p->logical_dirty[pos] = id;
    p->logical_dirty_count++;
    return CBTREE_OK;
}

static bool logical_dirty_has(const BtPager *p, CbtreePageID id) {
    if (p->logical_dirty_count == 0 || id == 0) return false;
    size_t mask = p->logical_dirty_cap - 1;
    size_t pos = hash_u64(id) & mask;
    while (p->logical_dirty[pos] != 0) {
        if (p->logical_dirty[pos] == id) return true;
        pos = (pos + 1) & mask;
    }
    return false;
}

static void logical_dirty_clear(BtPager *p) {
    if (p->logical_dirty && p->logical_dirty_cap > 0) {
        memset(p->logical_dirty, 0, p->logical_dirty_cap * sizeof(CbtreePageID));
        memset(p->logical_dirty_fz, 0, p->logical_dirty_cap);
    }
    p->logical_dirty_count = 0;
    p->logical_dirty_frozen = 0;
}

/* WAL rotation: every current dirty page now belongs to the frozen WAL. */
static void logical_dirty_freeze(BtPager *p) {
    for (size_t i = 0; i < p->logical_dirty_cap; i++) {
        p->logical_dirty_fz[i] = p->logical_dirty[i] != 0;
    }
    p->logical_dirty_frozen = p->logical_dirty_count;
}

/* After the frozen WAL's checkpoint: its pages are clean unless dirtied again since. Without
 * memory for the smaller set they simply stay dirty (they are flushed again, never lost). */
static void logical_dirty_drop_frozen(BtPager *p) {
    if (p->logical_dirty_frozen == 0) return;
    if (logical_dirty_rehash(p, p->logical_dirty_cap, true) != CBTREE_OK) {
        memset(p->logical_dirty_fz, 0, p->logical_dirty_cap);
        p->logical_dirty_frozen = 0;
    }
}

/* Recovers torn pages from <db>.dw doublewrite file if a previous checkpoint crashed mid-flush. */
/* With `read_only`, nothing is written or unlinked: a valid doublewrite newer than the db meta
 * (an unfinished checkpoint, so the db may hold torn pages) fails the open instead. */
static CbtreeStatus pager_recover_doublewrite(BtPager *p, bool read_only, bool *meta_synced) {
    *meta_synced = false;
    char dw_path[520];
    snprintf(dw_path, sizeof(dw_path), "%s.dw", p->db_path);
    int dw_fd = open(dw_path, O_RDONLY);
    if (dw_fd < 0) return CBTREE_OK;

    struct stat st;
    if (fstat(dw_fd, &st) != 0 || st.st_size < 36) {
        close(dw_fd);
        if (!read_only) unlink(dw_path);
        return CBTREE_OK;
    }

    uint8_t hdr[32];
    if (bt_pread_full(dw_fd, hdr, 32, 0) != 32 ||
        memcmp(hdr, DW_MAGIC, 8) != 0 ||
        bt_get_u32(hdr + 28) != cbtree_crc32(hdr, 28)) {
        close(dw_fd);
        if (!read_only) unlink(dw_path);
        return CBTREE_OK;
    }

    uint32_t ps = bt_get_u32(hdr + 8);
    uint32_t count = bt_get_u32(hdr + 12);
    uint64_t dw_epoch = bt_get_u64(hdr + 16);
    uint32_t dw_db_id = bt_get_u32(hdr + 24);
    size_t entry_sz = 8U + (size_t)ps;
    size_t body_sz = (size_t)count * entry_sz;
    if (ps < CBTREE_MIN_PAGE_SIZE || ps > CBTREE_MAX_PAGE_SIZE ||
        (size_t)st.st_size != 32U + body_sz + 4U) {
        close(dw_fd);
        if (!read_only) unlink(dw_path);
        return CBTREE_OK;
    }

    /* Check DB identity and epoch monotonicity: never replay a foreign or strictly older .dw!
     * On read-write recovery, an equal-epoch matching .dw may remain after a failed post-Page-0
     * fdatasync (with Page 0 already updated in the OS page cache), so replay and sync it before
     * unlinking; read-only opens still treat dw_epoch == checkpoint_epoch as complete. */
    uint8_t meta_buf[CBTREE_META_ENCODED_SIZE];
    BtMetaPage db_meta;
    ssize_t mrn = bt_pread_full(p->db_fd, meta_buf, CBTREE_META_ENCODED_SIZE, 0);
    if (mrn >= (ssize_t)CBTREE_META_LEGACY_SIZE &&
        bt_meta_decode(meta_buf, (size_t)mrn, &db_meta) == CBTREE_OK &&
        (!bt_db_id_matches(db_meta.db_id, dw_db_id) ||
         dw_epoch < db_meta.checkpoint_epoch ||
         (read_only && dw_epoch == db_meta.checkpoint_epoch))) {
        close(dw_fd);
        if (!read_only) unlink(dw_path);
        if (!read_only && !p->opts.disable_sync) sync_parent_dir(dw_path);
        return CBTREE_OK;
    }

    uint8_t *body = malloc(body_sz + 4U);
    if (!body) {
        close(dw_fd);
        return CBTREE_ERR_NOMEM;
    }
    if (bt_pread_full(dw_fd, body, body_sz + 4U, 32) != (ssize_t)(body_sz + 4U)) {
        free(body);
        close(dw_fd);
        if (!read_only) unlink(dw_path);
        return CBTREE_OK;
    }
    uint32_t want_body_crc = bt_get_u32(body + body_sz);
    if (cbtree_crc32(body, body_sz) != want_body_crc) {
        free(body);
        close(dw_fd);
        if (!read_only) unlink(dw_path);
        return CBTREE_OK;
    }

    if (read_only) {
        free(body);
        close(dw_fd);
        return CBTREE_ERR_READ_ONLY;
    }

    /* Sync data pages before updating Page 0 so Page 0 never advances past unpersisted data. */
    const uint8_t *meta_page = NULL;
    bool wrote_data = false;
    for (uint32_t i = 0; i < count; i++) {
        const uint8_t *rec = body + (size_t)i * entry_sz;
        CbtreePageID pid = bt_get_u64(rec);
        const uint8_t *pdata = rec + 8;
        if (pid == CBTREE_META_PAGE_ID) {
            meta_page = pdata;
            continue;
        }
        if (bt_pwrite_full(p->db_fd, pdata, ps, (off_t)(pid * (uint64_t)ps)) != 0) goto io_error;
        wrote_data = true;
    }
    if (wrote_data && !p->opts.disable_sync && fdatasync(p->db_fd) != 0) goto io_error;
    if (meta_page) {
        if (bt_pwrite_full(p->db_fd, meta_page, ps, 0) != 0) goto io_error;
        if (!p->opts.disable_sync && fdatasync(p->db_fd) != 0) goto io_error;
        *meta_synced = !p->opts.disable_sync;
    }
    free(body);
    close(dw_fd);
    unlink(dw_path);
    if (!p->opts.disable_sync) sync_parent_dir(dw_path);
    return CBTREE_OK;

io_error:
    free(body);
    close(dw_fd);
    return CBTREE_ERR_IO;
}

/* Unpublishes the current mapping (caller holds cache_mu); it is unmapped after an EBR grace. */
static void pager_unmap_db_locked(BtPager *p) {
    BtMap *old = atomic_load_explicit(&p->db_map, memory_order_relaxed);
    if (!old) return;
    atomic_store_explicit(&p->db_map, NULL, memory_order_release);
    pager_retire_res_locked(p, -1, old);
}

static void pager_remap_db_locked(BtPager *p) {
    if (p->opts.disable_mmap || p->db_fd < 0) return;
    struct stat st;
    if (fstat(p->db_fd, &st) != 0 || st.st_size <= 0) return;
    size_t sz = (size_t)st.st_size;
    BtMap *cur = atomic_load_explicit(&p->db_map, memory_order_relaxed);
    if (cur && cur->len == sz) return;
    pager_unmap_db_locked(p);
    BtMap *nm = malloc(sizeof(BtMap));
    if (!nm) return;
    void *m = mmap(NULL, sz, PROT_READ, MAP_SHARED, p->db_fd, 0);
    if (m == MAP_FAILED) {
        free(nm);
        return;
    }
    (void)madvise(m, sz, MADV_RANDOM);
    nm->base = (const uint8_t *)m;
    nm->len = sz;
    atomic_store_explicit(&p->db_map, nm, memory_order_release);
}

/* Sets db_path and the WAL paths derived from it; false if they do not fit. */
static bool pager_set_paths(BtPager *p, const char *db_path) {
    int n1 = snprintf(p->db_path, sizeof(p->db_path), "%s", db_path);
    int n2 = snprintf(p->wal_path, sizeof(p->wal_path), "%s.wal", db_path);
    snprintf(p->wal_alt_path, sizeof(p->wal_alt_path), "%s.wal-old", db_path);
    return n1 >= 0 && (size_t)n1 < sizeof(p->db_path) && n2 >= 0 && (size_t)n2 < sizeof(p->wal_path);
}

static CbtreeStatus bt_pager_open(const char *db_path, const CbtreeOptions *raw_opts, BtPager **out_pager) {
    if (!db_path || db_path[0] == '\0') return CBTREE_ERR_INVALID_ARG;
    uint32_t explicit_ps = raw_opts ? raw_opts->page_size : 0;

    CbtreeOptions norm;
    CbtreeStatus ost = normalize_options(raw_opts, &norm);
    if (ost != CBTREE_OK) return ost;

    BtPager *p = bt_calloc_aligned64(sizeof(BtPager));
    if (!p) return CBTREE_ERR_NOMEM;
    p->db_fd = -1;
    p->opts = norm;
    atomic_init(&p->file_gen, 1);

    if (!pager_set_paths(p, db_path)) {
        free(p);
        return CBTREE_ERR_INVALID_ARG;
    }

    p->db_fd = norm.read_only ? open(p->db_path, O_RDONLY)
                              : open(p->db_path, O_CREAT | O_RDWR, 0644);
    if (p->db_fd < 0) {
        free(p);
        return CBTREE_ERR_IO;
    }
    /* Opened through a symlink: derive the WAL, .wal-old, .dw and compaction paths from the file
     * it points to, as any other name for the database does. Otherwise the symlink gets its own
     * WAL: it misses frames still in the file's WAL, and once a checkpoint through it advances the
     * epoch, the next open discards that WAL as stale. */
    struct stat lst;
    if (lstat(db_path, &lst) == 0 && S_ISLNK(lst.st_mode)) {
        char *real = realpath(db_path, NULL);
        struct stat rst, fst;
        bool same = real && stat(real, &rst) == 0 && fstat(p->db_fd, &fst) == 0 &&
                    rst.st_dev == fst.st_dev && rst.st_ino == fst.st_ino;
        bool fits = same && pager_set_paths(p, real);
        free(real);
        if (!fits) {
            close(p->db_fd);
            free(p);
            return same ? CBTREE_ERR_INVALID_ARG : CBTREE_ERR_IO;
        }
    }
    /* Cross-process lock: exclusive for read-write, shared for read-only. */
    if (flock(p->db_fd, (norm.read_only ? LOCK_SH : LOCK_EX) | LOCK_NB) != 0) {
        int e = errno;
        close(p->db_fd);
        free(p);
        return (e == EWOULDBLOCK || e == EAGAIN) ? CBTREE_ERR_LOCKED : CBTREE_ERR_IO;
    }
    /* NVMe hint: disable OS sequential readahead to eliminate random B+Tree read amplification. */
#if defined(POSIX_FADV_RANDOM)
    (void)posix_fadvise(p->db_fd, 0, 0, POSIX_FADV_RANDOM);
#endif

    pthread_mutex_init(&p->ckpt_mu, NULL);
    pthread_cond_init(&p->ckpt_cv, NULL);
    CbtreeStatus st = bt_wal_open(p->wal_path, norm.read_only, &p->wal);
    if (st != CBTREE_OK) {
        bt_pager_close(p);
        return st;
    }
    p->wal->prealloc_chunk = p->opts.wal_prealloc_bytes;
    p->wal->no_sync = p->opts.disable_sync;
    p->metrics.log_fn = norm.log_fn;
    p->metrics.log_user_data = norm.log_user_data;
    p->wal->metrics = &p->metrics;
    /* The second WAL file: needed for rotation, and for recovery when it exists. */
    bool want_alt = !norm.read_only && !norm.disable_background_checkpoint;
    if (want_alt || access(p->wal_alt_path, F_OK) == 0) {
        st = bt_wal_open(p->wal_alt_path, norm.read_only, &p->wal_alt);
        if (st != CBTREE_OK) {
            bt_pager_close(p);
            return st;
        }
        p->wal_alt->prealloc_chunk = p->opts.wal_prealloc_bytes;
        p->wal_alt->no_sync = p->opts.disable_sync;
        p->wal_alt->metrics = &p->metrics;
    }

    st = cache_init(&p->cache, p->opts.cache_size);
    if (st != CBTREE_OK) {
        bt_pager_close(p);
        return st;
    }

    st = pager_init_or_recover(p, explicit_ps);
    if (st != CBTREE_OK) {
        bt_pager_close(p);
        return st;
    }
    atomic_store_explicit(&p->ckpt_epoch, p->meta.checkpoint_epoch, memory_order_relaxed);
    atomic_store_explicit(&p->ckpt_lsn, p->meta.checkpoint_lsn, memory_order_relaxed);

    p->io_buf = bt_alloc_aligned64(p->page_size);
    if (!p->io_buf) {
        bt_pager_close(p);
        return CBTREE_ERR_NOMEM;
    }

    pthread_mutex_init(&p->cache_mu, NULL);
    bt_ebr_init(&p->ebr, ebr_free_node_cb, p, p->opts.ebr_reclaim_threshold);
    p->ebr.drain_fn = ebr_drain_quarantine_cb;
    atomic_init(&p->root_cache_id, 0);
    atomic_init(&p->root_cache_node, NULL);
    pager_remap_db_locked(p);
    /* Admission sketch: 8 counters per cached page (a NULL sketch admits every miss). */
    uint32_t fw = 1024;
    while (fw < 8U * p->opts.cache_size && fw < (1U << 24)) fw <<= 1;
    p->freq = calloc(fw, sizeof(*p->freq));
    p->freq_mask = p->freq ? fw - 1 : 0;
#if CBTREE_HAVE_LINUX_NVME
    (void)bt_uring_init(&p->uring, 64);
#endif

    *out_pager = p;
    return CBTREE_OK;
}

static void bt_pager_close(BtPager *p) {
    if (!p) return;
#if CBTREE_HAVE_LINUX_NVME
    bt_uring_destroy(&p->uring);
#endif
    BtMap *map = atomic_load_explicit(&p->db_map, memory_order_relaxed);
    if (map) {
        pager_release_res(&(BtRetiredRes){.fd = -1, .map = map}, 1);
        atomic_store_explicit(&p->db_map, NULL, memory_order_relaxed);
    }
    free(p->logical_dirty);
    free((void *)p->freq);
    free(p->logical_dirty_fz);
    free(p->tx_scratch_slots);
    free(p->tx_scratch_used);
    for (int b = 0; b < 3; b++) {
        free(p->pid_quarantine[b]);
        p->pid_quarantine[b] = NULL;
        p->pid_q_len[b] = 0;
        p->pid_q_cap[b] = 0;
        pager_release_res(p->res_quarantine[b], p->res_q_len[b]);
        free(p->res_quarantine[b]);
        p->res_quarantine[b] = NULL;
        p->res_q_len[b] = 0;
        p->res_q_cap[b] = 0;
    }
    free(p->io_buf);
    free(p->commit_buf);
    cache_destroy(&p->cache);
    bt_ebr_destroy(&p->ebr);
    local_slab_cache_flush(NULL, &p->writer_slabs);
    for (size_t i = 0; i < p->slab_pool.count; i++) {
        free(p->slab_pool.ptrs[i]);
    }
    p->slab_pool.count = 0;
    pthread_mutex_destroy(&p->cache_mu);
    if (p->wal) {
        bt_wal_close(p->wal);
        p->wal = NULL;
    }
    if (p->wal_alt) {
        bt_wal_close(p->wal_alt);
        p->wal_alt = NULL;
    }
    __atomic_store_n(&p->wal_frozen, (BtWAL *)NULL, __ATOMIC_RELEASE);
    pthread_cond_destroy(&p->ckpt_cv);
    pthread_mutex_destroy(&p->ckpt_mu);
    if (p->db_fd >= 0) {
        close(p->db_fd);
        p->db_fd = -1;
    }
    free(p);
}

/* Private status: a lock-free reader hit a page freed by a concurrent commit, or a page ID from a
 * file that compaction replaced, and must re-descend. Never returned to API callers (every
 * lock-free entry point retries or maps it). */
#define CBTREE_INTERNAL_RETRY 999

/* True iff page IDs stored in `src` (children, next/prev, overflow chains) may no longer resolve to
 * the pages `src` expects: a newer version of `src` was published (its neighbours may have been
 * split, merged or rebalanced), it was evicted and a publish happened since, or compaction
 * renumbered the file. Every such case bumped publish_seq, so the reader may retry. `src` NULL or
 * stamped 0 (tx-private, only seen by writers under write_mu) is never stale. Acted on under
 * cache_mu, or re-checked there. */
static inline bool node_ids_stale(const BtPager *p, const BtNode *src) {
    if (!src) return false;
    uint16_t g = atomic_load_explicit(&src->file_gen, memory_order_acquire);
    if (g == 0) return false;
    if (g == CBTREE_GEN_SUPERSEDED) return true;
    if (g == CBTREE_GEN_EVICTED) {
        return atomic_load_explicit(&src->evict_seq, memory_order_relaxed) !=
               atomic_load_explicit(&p->publish_seq, memory_order_acquire);
    }
    return g != (uint16_t)atomic_load_explicit(&p->file_gen, memory_order_acquire);
}

/* Marks a node hit without cache_mu (swizzled or root pointer) for CLOCK second chance. Writes
 * only when the bit is clear, so hot nodes' read-mostly cacheline stays shared between cores. */
static inline void node_touch(BtNode *n) {
    if (CBTREE_UNLIKELY(!atomic_load_explicit(&n->ref, memory_order_relaxed))) {
        atomic_store_explicit(&n->ref, 1, memory_order_relaxed);
    }
}

static CbtreeStatus pager_read_raw_page(const BtPager *p, CbtreePageID id, uint8_t *out_buf) {
    bool found = false;
    CbtreeStatus st = pager_wal_read_page(p, id, out_buf, &found);
    if (st != CBTREE_OK) return st;
    if (found) return CBTREE_OK;

    size_t offset = (size_t)(id * (uint64_t)p->page_size);
    const BtMap *map = atomic_load_explicit(&p->db_map, memory_order_relaxed);
    if (map && offset + (size_t)p->page_size <= map->len) {
        memcpy(out_buf, map->base + offset, p->page_size);
        return CBTREE_OK;
    }

    ssize_t n = bt_pread_full(p->db_fd, out_buf, p->page_size, (off_t)offset);
    if (n < 0) return CBTREE_ERR_IO;
    if ((uint32_t)n < p->page_size) return CBTREE_ERR_CORRUPT_PAGE;
    return CBTREE_OK;
}

/* Locks cache_mu for a reader path, remembering contention: cold loads only drop the lock for their
 * I/O when readers recently had to wait for it (otherwise the extra unlock/re-lock is pure cost). */
static inline void pager_lock_cache(BtPager *p) {
    if (CBTREE_UNLIKELY(pthread_mutex_trylock(&p->cache_mu) != 0)) {
        pthread_mutex_lock(&p->cache_mu);
        uint64_t ms = atomic_load_explicit(&p->miss_seq, memory_order_relaxed);
        atomic_store_explicit(&p->contended_at, ms + 1, memory_order_relaxed);
    }
    cache_seq_enter(&p->cache_seq);
}

/* Reads page `id` WITHOUT cache_mu from the source snapshotted under it (WAL frame `packed` of the
 * WAL file `wal_fd` if `in_wal`, else mapping `map` or the db fd). The caller is inside an EBR guard
 * or holds write_mu, so `map` and the db fd are not released meanwhile (see
 * pager_retire_res_locked); WAL fds stay open until close, though a rotation may reuse the file. */
static CbtreeStatus pager_read_raw_unlocked(BtPager *p, CbtreePageID id, bool in_wal, int wal_fd, int64_t packed,
                                            const BtMap *map, uint8_t *out_buf) {
    if (in_wal) {
        int64_t off = wal_unpack_off(packed);
        uint32_t plen = wal_unpack_len(packed, p->page_size);
        if (bt_pread_full(wal_fd, out_buf, plen, (off_t)off) < (ssize_t)plen) return CBTREE_ERR_IO;
        if (plen < p->page_size) memset(out_buf + plen, 0, p->page_size - plen);
        return CBTREE_OK;
    }
    size_t offset = (size_t)(id * (uint64_t)p->page_size);
    if (map && offset + (size_t)p->page_size <= map->len) {
        memcpy(out_buf, map->base + offset, p->page_size);
        return CBTREE_OK;
    }
    int fd = atomic_load_explicit(&p->db_fd, memory_order_acquire);
    ssize_t n = bt_pread_full(fd, out_buf, p->page_size, (off_t)offset);
    if (n < 0) return CBTREE_ERR_IO;
    if ((uint32_t)n < p->page_size) return CBTREE_ERR_CORRUPT_PAGE;
    return CBTREE_OK;
}

/* Publishes `n` (cached for `id`) as the root pointer if `id` is the current root. */
static inline void pager_note_root_locked(BtPager *p, CbtreePageID id, BtNode *n) {
    if (id == p->meta.root_page_id) {
        atomic_store_explicit(&p->root_cache_id, id, memory_order_relaxed);
        atomic_store_explicit(&p->root_cache_node, n, memory_order_release);
    }
}

/* Caller must hold p->cache_mu. On a miss under reader contention (see pager_lock_cache) the lock
 * is DROPPED while the page is read, verified and decoded, so cold loads run in parallel, and
 * re-acquired before returning. The load is kept only
 * if the page's source is unchanged after re-locking (same WAL index entry, no WAL reset, and no
 * stored image overwritten: src_seq, which checkpoint flushes, WAL resets and compaction bump) and
 * no other thread cached it meanwhile; otherwise it is redone under the lock. Without the src_seq
 * check, a page living only in the db file across a compaction (or a checkpoint that flushed a
 * newer version, reset the WAL and let it be evicted) was cached from the old image as current. `src` is the node `id`
 * was read from (NULL: meta / writer under write_mu), re-checked with node_ids_stale() after
 * re-locking since it may have been superseded or the file renumbered in between. */
static CbtreeStatus pager_pin_node_locked(BtPager *p, CbtreePageID id, const BtNode *src, BtNode **out_node) {
    if (CBTREE_UNLIKELY(id == CBTREE_META_PAGE_ID)) return CBTREE_ERR_CORRUPT_PAGE;

    BtNode *cached = cache_pin(&p->cache, id);
    if (CBTREE_LIKELY(cached != NULL)) {
        pager_note_root_locked(p, id, cached);
        *out_node = cached;
        return CBTREE_OK;
    }

    BtNode *decoded = NULL;
    CbtreeStatus st;
    uint64_t ms = atomic_load_explicit(&p->miss_seq, memory_order_relaxed) + 1;
    atomic_store_explicit(&p->miss_seq, ms, memory_order_relaxed);
    uint64_t ca = atomic_load_explicit(&p->contended_at, memory_order_relaxed);
    if (ca == 0 || ms - ca >= 256) {
        /* Uncontended: load under the lock (no second lock round-trip, no re-validation). */
        st = pager_read_raw_page(p, id, p->io_buf);
        if (st != CBTREE_OK) return st;
        st = bt_node_decode_ex(id, p->io_buf, p->page_size,
                               p->opts.leaf_slot_headroom, p->opts.leaf_arena_headroom, &decoded);
        if (st != CBTREE_OK) return st;
        goto insert;
    }

    int64_t packed = 0;
    const BtWAL *src_wal = pager_wal_lookup(p, id, &packed);
    bool in_wal = src_wal != NULL;
    uint64_t reset0 = in_wal ? src_wal->reset_seq : 0;
    int wal_fd = in_wal ? src_wal->fd : -1;
    const BtMap *map = atomic_load_explicit(&p->db_map, memory_order_relaxed);
    uint64_t src0 = atomic_load_explicit(&p->src_seq, memory_order_acquire);
    cache_unlock(p);

    alignas(64) uint8_t stack_raw[4096];
    uint8_t *raw = (p->page_size <= sizeof(stack_raw)) ? stack_raw : bt_alloc_aligned64(p->page_size);
    st = raw ? pager_read_raw_unlocked(p, id, in_wal, wal_fd, packed, map, raw) : CBTREE_ERR_NOMEM;
    if (st == CBTREE_OK) {
        st = bt_node_decode_ex(id, raw, p->page_size,
                               p->opts.leaf_slot_headroom, p->opts.leaf_arena_headroom, &decoded);
    }
    if (raw != stack_raw) free(raw);

    pager_lock_cache(p);
    if (CBTREE_UNLIKELY(node_ids_stale(p, src))) {
        bt_node_free(decoded);
        return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    }
    cached = cache_pin(&p->cache, id);
    if (cached) {
        bt_node_free(decoded);
        pager_note_root_locked(p, id, cached);
        *out_node = cached;
        return CBTREE_OK;
    }
    int64_t packed2 = 0;
    const BtWAL *src_wal2 = pager_wal_lookup(p, id, &packed2);
    if (CBTREE_UNLIKELY(st != CBTREE_OK || src_wal2 != src_wal ||
                        atomic_load_explicit(&p->src_seq, memory_order_acquire) != src0 ||
                        (in_wal && (src_wal2->reset_seq != reset0 || src_wal2->fd != wal_fd ||
                                    packed2 != packed)))) {
        /* Source changed meanwhile (or the unlocked read failed): reload under cache_mu. */
        bt_node_free(decoded);
        decoded = NULL;
        st = pager_read_raw_page(p, id, p->io_buf);
        if (st != CBTREE_OK) return st;
        st = bt_node_decode_ex(id, p->io_buf, p->page_size,
                               p->opts.leaf_slot_headroom, p->opts.leaf_arena_headroom, &decoded);
        if (st != CBTREE_OK) return st;
    }

insert:;
    CbtreePageID evicted = 0;
    BtNode *inserted = cache_put_owned(p, id, decoded, &evicted);
    if (evicted != 0 && evicted == atomic_load_explicit(&p->root_cache_id, memory_order_relaxed)) {
        atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
        atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
    }
    pager_note_root_locked(p, id, inserted);
    *out_node = inserted;
    return CBTREE_OK;
}

static CbtreeStatus bt_pager_pin_root(BtPager *p, BtNode **out_root) {
    BtNode *rn = atomic_load_explicit(&p->root_cache_node, memory_order_acquire);
    if (CBTREE_LIKELY(rn != NULL)) {
        node_touch(rn);
        *out_root = rn;
        return CBTREE_OK;
    }
    pager_lock_cache(p);
    CbtreeStatus st;
    for (;;) {
        CbtreePageID rid = p->meta.root_page_id;
        if (rid == 0) {
            st = CBTREE_ERR_NOT_FOUND;
            break;
        }
        st = pager_pin_node_locked(p, rid, NULL, out_root);
        /* cache_mu may have been dropped during a cold load: if a commit (or compaction) replaced
         * the root meanwhile, the load is moot, whatever its status. */
        if (rid == p->meta.root_page_id) break;
    }
    cache_unlock(p);
    return st;
}

/* The cached node of page `id` without cache_mu, or NULL (not cached, or the lookup raced with a
 * cache_mu holder: the caller then takes the lock). Validated by cache_seq like the optimistic
 * misses; the caller's EBR guard keeps the node alive after it leaves the cache. */
/* The hash walk of pager_cached_node_racy(); the result means nothing until the caller validated
 * cache_seq (and must not be dereferenced before). */
static inline BtNode *cache_node_walk_racy(const BtPageCache *c, CbtreePageID id) {
    size_t b = hash_u64(id) & (c->num_buckets - 1);
    BtCacheNode *cn = __atomic_load_n(&c->buckets[b], __ATOMIC_ACQUIRE);
    for (int steps = 0; cn && steps < 64; steps++) {
        if (__atomic_load_n(&cn->id, __ATOMIC_ACQUIRE) == id) return __atomic_load_n(&cn->node, __ATOMIC_ACQUIRE);
        cn = __atomic_load_n(&cn->hash_next, __ATOMIC_ACQUIRE);
    }
    return NULL;
}

static BtNode *pager_cached_node_racy(BtPager *p, CbtreePageID id) {
    for (int attempt = 0; attempt < 4; attempt++) {
        uint64_t s1 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
        if (s1 & 1) {
            CBTREE_CPU_RELAX();
            continue;
        }
        BtNode *n = cache_node_walk_racy(&p->cache, id);
        if (atomic_load_explicit(&p->cache_seq, memory_order_relaxed) == s1) return n;
    }
    return NULL;
}

static CbtreeStatus bt_pager_pin_node_mut(BtPager *p, CbtreePageID id, BtNode **out_node) {
    if (CBTREE_UNLIKELY(id == CBTREE_META_PAGE_ID)) return CBTREE_ERR_CORRUPT_PAGE;

    BtNode *rn = atomic_load_explicit(&p->root_cache_node, memory_order_acquire);
    if (rn != NULL && rn->id == id) {
        *out_node = rn;
        return CBTREE_OK;
    }
    rn = pager_cached_node_racy(p, id); /* writers' descents, iterator re-pins: usually cached */
    if (CBTREE_LIKELY(rn != NULL)) {
        node_touch(rn);
        *out_node = rn;
        return CBTREE_OK;
    }

    pager_lock_cache(p);
    CbtreeStatus st = pager_pin_node_locked(p, id, NULL, out_node);
    cache_unlock(p);
    return st;
}

static CbtreeStatus bt_pager_pin_node(BtPager *p, CbtreePageID id, const BtNode **out_node) {
    BtNode *n = NULL;
    CbtreeStatus st = bt_pager_pin_node_mut(p, id, &n);
    if (st == CBTREE_OK) *out_node = n;
    return st;
}

/* Pins page `id` read from node `src`, or returns CBTREE_INTERNAL_RETRY if `src` is stale
 * (node_ids_stale) or the page was freed meanwhile. */
static CbtreeStatus bt_pager_pin_node_from(BtPager *p, CbtreePageID id, const BtNode *src, const BtNode **out_node) {
    if (CBTREE_UNLIKELY(id == CBTREE_META_PAGE_ID)) return CBTREE_ERR_CORRUPT_PAGE;
    pager_lock_cache(p);
    if (CBTREE_UNLIKELY(node_ids_stale(p, src))) {
        cache_unlock(p);
        return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    }
    BtNode *n = NULL;
    CbtreeStatus st = pager_pin_node_locked(p, id, src, &n);
    cache_unlock(p);
    if (st == CBTREE_OK && CBTREE_UNLIKELY(n->type == CBTREE_PAGE_FREE)) return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    if (st == CBTREE_OK) *out_node = n;
    return st;
}

static CbtreeStatus pin_child_locked(BtPager *p, BtNode *parent, size_t cidx, BtNode **out_child);

static CbtreeStatus bt_pager_pin_child_mut(BtPager *p, BtNode *parent, size_t cidx, BtNode **out_child) {
    if (CBTREE_LIKELY(parent->swizzled != NULL)) {
        BtNode *sw = atomic_load_explicit(&parent->swizzled[cidx], memory_order_acquire);
        if (CBTREE_LIKELY(sw != NULL)) {
            node_touch(sw);
            *out_child = sw;
            return CBTREE_OK;
        }
    }

    pager_lock_cache(p);
    /* Re-check after acquiring lock in case another reader just swizzled it. */
    if (parent->swizzled != NULL) {
        BtNode *sw = atomic_load_explicit(&parent->swizzled[cidx], memory_order_acquire);
        if (sw != NULL) {
            cache_unlock(p);
            *out_child = sw;
            return CBTREE_OK;
        }
    }
    if (CBTREE_UNLIKELY(node_ids_stale(p, parent))) {
        cache_unlock(p);
        return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    }
    return pin_child_locked(p, parent, cidx, out_child);
}

/* Second half of bt_pager_pin_child_mut(): caller holds cache_mu (released here) and has checked
 * that `parent` is not stale and its slot is not swizzled. */
static CbtreeStatus pin_child_locked(BtPager *p, BtNode *parent, size_t cidx, BtNode **out_child) {
    /* Protect `parent` from eviction while loading `child`. */
    if (p->cache.cap >= 2 && p->cache.count >= p->cache.cap) {
        BtCacheNode *pcn = cache_find(&p->cache, parent->id);
        if (pcn && p->cache.head != pcn) {
            cache_lru_detach(&p->cache, pcn);
            cache_lru_push_front(&p->cache, pcn);
        }
    }

    CbtreePageID cid = parent->children[cidx];
    BtNode *child = NULL;
    CbtreeStatus st = pager_pin_node_locked(p, cid, parent, &child);
    /* `parent` may be an unpublished version whose child a concurrent merge freed. */
    if (st == CBTREE_OK && CBTREE_UNLIKELY(child->type == CBTREE_PAGE_FREE)) st = (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    if (st == CBTREE_OK && !p->opts.disable_pointer_swizzling &&
        p->cache.cap >= 2 && parent->swizzled != NULL &&
        child->swizzle_parent == NULL && child != parent) {
        /* Only swizzle if `parent` is still the live cached version for its page ID. */
        BtCacheNode *pcn = cache_find(&p->cache, parent->id);
        if (pcn && pcn->node == parent) {
            child->swizzle_parent = parent;
            child->swizzle_parent_idx = (uint32_t)cidx;
            atomic_store_explicit(&parent->swizzled[cidx], child, memory_order_release);
        }
    }
    cache_unlock(p);
    if (st == CBTREE_OK) *out_child = child;
    return st;
}

/* ---- Point-read leaf misses without caching (read-through) ----
 * Decoding a missed leaf into the cache costs an allocation, a copy of the page, a second cache_mu
 * section and an eviction; for a working set larger than the cache that work is wasted, and on
 * many cores the two cache_mu sections per miss serialize every reader. Point reads therefore
 * search the verified page image directly unless the admission filter (TinyLFU: the page missed
 * more often than the entry CLOCK would evict) wants it cached. Internal pages are always cached.
 *
 * Safety: the page's source (WAL frame or db page) and src_seq are snapshotted under cache_mu
 * while the parent is current, then read without it. The reader's EBR guard keeps the page ID from
 * being reused (quarantine) and the mapping / fd alive; a source overwritten meanwhile (checkpoint,
 * WAL reuse, compaction) bumped src_seq first, so the read is discarded and redone on the cached
 * path. Nothing is cached from it, so a successful read is just this call's snapshot. */

static inline void freq_slots(const BtPager *p, CbtreePageID id, uint32_t out[4]) {
    uint64_t h1 = hash_u64(id), h2 = hash_u64(id ^ 0x9E3779B97F4A7C15ULL) | 1;
    for (int r = 0; r < 4; r++) out[r] = (uint32_t)(h1 + (uint64_t)r * h2) & p->freq_mask;
}

static uint32_t freq_estimate(const BtPager *p, CbtreePageID id) {
    uint32_t sl[4];
    freq_slots(p, id, sl);
    uint32_t m = 15;
    for (int r = 0; r < 4; r++) {
        uint32_t v = atomic_load_explicit(&p->freq[sl[r]], memory_order_relaxed);
        if (v < m) m = v;
    }
    return m;
}

/* Counts a miss of `id` (racy increments may be lost: the sketch is approximate) and returns its
 * new estimate. Every 10 * width misses all counters are halved, so old popularity fades. (A
 * shorter period, e.g. TinyLFU's 10 * cache size, keeps estimates low and noisy: hot pages then
 * clear the admission margin on noise and churn the cache again.) */
static uint32_t freq_bump(BtPager *p, CbtreePageID id) {
    uint32_t sl[4];
    freq_slots(p, id, sl);
    uint32_t m = 15;
    for (int r = 0; r < 4; r++) {
        uint32_t v = atomic_load_explicit(&p->freq[sl[r]], memory_order_relaxed);
        if (v < 15) atomic_store_explicit(&p->freq[sl[r]], (uint8_t)(v + 1), memory_order_relaxed);
        if (v + (v < 15) < m) m = v + (v < 15);
    }
    uint32_t width = p->freq_mask + 1;
    uint32_t sample = 10U * width;
    /* The shared counter is bumped once per 64 misses of a thread: a per-miss atomic on one
     * cacheline would serialize every core taking misses. */
    static _Thread_local const BtPager *tl_pager;
    static _Thread_local uint32_t tl_adds;
    if (CBTREE_UNLIKELY(tl_pager != p)) {
        tl_pager = p;
        tl_adds = 0;
    }
    if (CBTREE_LIKELY(++tl_adds & 63U)) return m;
    uint32_t before = atomic_fetch_add_explicit(&p->freq_adds, 64, memory_order_relaxed);
    if (before < sample && before + 64 >= sample) {
        for (uint32_t i = 0; i < width; i++) {
            uint8_t v = atomic_load_explicit(&p->freq[i], memory_order_relaxed);
            atomic_store_explicit(&p->freq[i], (uint8_t)(v >> 1), memory_order_relaxed);
        }
        /* The floor is an estimate too: age it with them (see bt_pager_peek_child). */
        uint32_t fl = atomic_load_explicit(&p->admit_floor, memory_order_relaxed);
        atomic_store_explicit(&p->admit_floor, fl >> 1, memory_order_relaxed);
        atomic_store_explicit(&p->freq_adds, 0, memory_order_relaxed);
    }
    return m;
}

/* An admitted page must be this much hotter than the victim (sketch units): without the margin,
 * a hot set larger than the cache keeps evicting itself (equally hot pages differ by sketch noise),
 * paying a locked decode + eviction per miss for no gain in hit ratio. */
#define CBTREE_ADMIT_MARGIN 2U

/* Caller holds cache_mu: should missed page `id` be decoded into the cache? `f` is the miss's
 * sketch estimate if the caller already counted it, else 0 (counted here). */
static bool pager_admit_locked(BtPager *p, CbtreePageID id, uint32_t f) {
    if (!p->freq) return true;
    if (f == 0) f = freq_bump(p, id);
    if (p->cache.count < p->cache.cap) return true;
    BtCacheNode *victim = cache_clean_victim(p, NULL);
    if (!victim) return true;
    uint32_t fv = freq_estimate(p, victim->id);
    atomic_store_explicit(&p->admit_floor, fv, memory_order_relaxed);
    bool admit = f > fv + CBTREE_ADMIT_MARGIN;
    if (!admit) {
        atomic_store_explicit(&p->metrics.tinylfu_rejects,
                              atomic_load_explicit(&p->metrics.tinylfu_rejects, memory_order_relaxed) + 1,
                              memory_order_relaxed);
    }
    return admit;
}

typedef struct {
    const uint8_t *page; /* verified leaf image (db mapping, tl_point_page or `heap`), NULL if none */
    uint8_t *heap;
    uint64_t seq0;       /* src_seq when the source was snapshotted */
    uint64_t pub0;       /* publish_seq then: the image's next link is valid while it is unchanged */
    CbtreePageID id;     /* the page, and its snapshotted source (see iter_raw_current) */
    uint32_t used;       /* verified used byte length from page_verify_ex() */
    bool in_wal;
    int wal_fd;
    int64_t packed;
} PointRaw;

/* Copy target for images that are not mapped (WAL frames, pread): kept off the stack so the hot
 * point-read path does not carry a page-sized frame. A thread runs one point read at a time. */
static _Thread_local alignas(64) uint8_t tl_point_page[4096];

/* Releases `raw`; true iff no source was overwritten since its snapshot (the reads made from it,
 * which must all precede this call, saw the snapshotted version). */
static bool point_raw_done(BtPager *p, PointRaw *raw) {
    /* The image bytes are plain loads (mmap / pread buffer) the kernel may be overwriting: only a
     * fence keeps them ahead of the src_seq re-check. TSan does not model fences, but it does not
     * see those kernel writes either. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wtsan"
#endif
    atomic_thread_fence(memory_order_acquire);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    bool same = atomic_load_explicit(&p->src_seq, memory_order_relaxed) == raw->seq0;
    free(raw->heap);
    raw->heap = NULL;
    raw->page = NULL;
    return same;
}

/* Unlocked tail of a peek: reads page `id` from the snapshotted source and verifies it. Returns 1
 * with a leaf image in raw->page (validated later by point_raw_done), 0 for a FREE page (already
 * validated), -1 if the image is unusable here (internal page, changed, unreadable, corrupt: raw is
 * released and the caller falls back to the cached path). */
static int peek_read_page(BtPager *p, CbtreePageID id, bool in_wal, int wal_fd, int64_t packed,
                          const BtMap *map, bool want_internal, PointRaw *raw) {
    raw->id = id;
    raw->in_wal = in_wal;
    raw->wal_fd = wal_fd;
    raw->packed = packed;
    size_t ps = p->page_size;
    size_t off = (size_t)(id * (uint64_t)ps);
    const uint8_t *page = NULL;
    if (!in_wal && map && off + ps <= map->len) {
        page = map->base + off; /* no copy: point_raw_done() validates afterwards */
    } else {
        uint8_t *buf = ps <= sizeof(tl_point_page) ? tl_point_page : (raw->heap = bt_alloc_aligned64(ps));
        CbtreeStatus rst = buf ? pager_read_raw_unlocked(p, id, in_wal, wal_fd, packed, NULL, buf)
                               : CBTREE_ERR_NOMEM;
        if (rst == CBTREE_OK) page = buf;
    }
    uint32_t used = 0;
    if (page && page_verify_ex(page, (uint32_t)ps, &used)) {
        if ((BtPageType)page[0] == CBTREE_PAGE_LEAF || (want_internal && (BtPageType)page[0] == CBTREE_PAGE_INTERNAL)) {
            raw->page = page;
            raw->used = used;
            return 1;
        }
        if ((BtPageType)page[0] == CBTREE_PAGE_FREE && point_raw_done(p, raw)) return 0;
    }
    (void)point_raw_done(p, raw);
    return -1;
}

/* bt_pager_pin_child_mut() for point reads: on a miss the admission filter rejects, returns the
 * child's verified leaf image in `raw` (and *out_child = NULL) instead of caching it. */
static CbtreeStatus bt_pager_peek_child(BtPager *p, BtNode *parent, size_t cidx, BtNode **out_child,
                                        PointRaw *raw, bool want_internal) {
    raw->page = NULL;
    raw->heap = NULL;
    *out_child = NULL;
    if (CBTREE_LIKELY(parent->swizzled != NULL)) {
        BtNode *sw = atomic_load_explicit(&parent->swizzled[cidx], memory_order_acquire);
        if (CBTREE_LIKELY(sw != NULL)) {
            node_touch(sw);
            *out_child = sw;
            return CBTREE_OK;
        }
    }

    CbtreePageID cid = parent->children[cidx];
    int64_t packed = 0;
    bool in_wal = false;
    int wal_fd = -1;
    const BtMap *map = NULL;

    /* Optimistic first: the locked section's lookups without cache_mu, validated by cache_seq.
     * Only a miss the admission filter would reject anyway (sketch estimate not above the last
     * victim's) is served this way; anything else takes the lock. */
    uint32_t f = 0;
    /* Every 64th eligible miss of a thread takes the locked path anyway: that refreshes
     * admit_floor (sampled only there), so a floor that once saturated cannot shut admission. */
    static _Thread_local uint32_t tl_resample;
    if (p->freq && cid != CBTREE_META_PAGE_ID && (++tl_resample & 63U)) {
        /* Any cache_mu holder invalidates in-flight optimistic readers; falling back to the lock
         * right away would turn one holder into a convoy of readers, so retry (and wait out a
         * holder) like any seqlock reader, and take the lock only if that keeps failing. */
        for (int attempt = 0; attempt < 64; attempt++) {
            uint64_t s1 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
            if (s1 & 1) {
                CBTREE_CPU_RELAX();
                continue;
            }
            if (node_ids_stale(p, parent) ||
                __atomic_load_n(&p->cache.count, __ATOMIC_ACQUIRE) < p->cache.cap ||
                cache_contains_racy(&p->cache, cid)) {
                break; /* stale parent, cache filling up or maybe cached: the locked path decides */
            }
            if (f == 0) f = freq_bump(p, cid);
            if (f > atomic_load_explicit(&p->admit_floor, memory_order_relaxed) + CBTREE_ADMIT_MARGIN) {
                break; /* may be admitted */
            }
            in_wal = pager_wal_lookup_racy(p, cid, &packed, &wal_fd);
            map = atomic_load_explicit(&p->db_map, memory_order_acquire);
            raw->seq0 = atomic_load_explicit(&p->src_seq, memory_order_acquire);
            raw->pub0 = atomic_load_explicit(&p->publish_seq, memory_order_acquire);
            if (atomic_load_explicit(&p->cache_seq, memory_order_relaxed) == s1) goto read_page;
        }
    }

    pager_lock_cache(p);
    if (parent->swizzled != NULL) {
        BtNode *sw = atomic_load_explicit(&parent->swizzled[cidx], memory_order_acquire);
        if (sw != NULL) {
            cache_unlock(p);
            *out_child = sw;
            return CBTREE_OK;
        }
    }
    if (CBTREE_UNLIKELY(node_ids_stale(p, parent))) {
        cache_unlock(p);
        return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    }
    if (cid == CBTREE_META_PAGE_ID || cache_find(&p->cache, cid) || pager_admit_locked(p, cid, f)) {
        return pin_child_locked(p, parent, cidx, out_child);
    }
    {
        const BtWAL *w = pager_wal_lookup(p, cid, &packed);
        in_wal = w != NULL;
        wal_fd = w ? w->fd : -1;
    }
    map = atomic_load_explicit(&p->db_map, memory_order_relaxed);
    raw->seq0 = atomic_load_explicit(&p->src_seq, memory_order_relaxed);
    raw->pub0 = atomic_load_explicit(&p->publish_seq, memory_order_relaxed);
    cache_unlock(p);

read_page:;
    int r = peek_read_page(p, cid, in_wal, wal_fd, packed, map, want_internal, raw);
    if (r > 0) return CBTREE_OK;
    if (r == 0) return (CbtreeStatus)CBTREE_INTERNAL_RETRY; /* FREE: see bt_pager_pin_child_mut() */
    /* Internal page, changed under us, unreadable or corrupt: the cached path decides. */
    return bt_pager_pin_child_mut(p, parent, cidx, out_child);
}

static CbtreeStatus bt_pager_pin_next_leaf(BtPager *p, const BtNode *leaf, const BtNode **out_next);
static CbtreeStatus pin_next_leaf_locked(BtPager *p, const BtNode *leaf, const BtNode **out_next);

/* Like bt_pager_pin_next_leaf(), for lock-free scans: the right neighbour `next_id` of the current
 * leaf, which is either cached (`leaf`, stale once superseded) or a raw image (`leaf` NULL, read
 * when publish_seq was `src_pub`: its next link is stale once a publish may have moved keys between
 * leaves). On a miss the admission filter rejects, the neighbour's image is returned in `raw`
 * (*out_next = NULL) instead of being cached; `cached` forces the cached load (the image was
 * unusable). CBTREE_INTERNAL_RETRY: the link is stale (a publish happened since). */
static CbtreeStatus bt_pager_peek_next(BtPager *p, const BtNode *leaf, CbtreePageID next_id, uint64_t src_pub,
                                       bool cached, const BtNode **out_next, PointRaw *raw, bool want_internal) {
    raw->page = NULL;
    raw->heap = NULL;
    *out_next = NULL;
    if (leaf) {
        BtNode *sw = atomic_load_explicit(&((BtNode *)leaf)->swizzled_next, memory_order_acquire);
        if (CBTREE_LIKELY(sw != NULL)) {
            node_touch(sw);
            *out_next = sw;
            return CBTREE_OK;
        }
    }
    if (!leaf && next_id != CBTREE_META_PAGE_ID) {
        /* From a raw copy to a cached neighbour: no lock if publish_seq still validates the link. */
        for (int attempt = 0; attempt < 4; attempt++) {
            uint64_t s1 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
            if (s1 & 1) {
                CBTREE_CPU_RELAX();
                continue;
            }
            if (atomic_load_explicit(&p->publish_seq, memory_order_acquire) != src_pub) break;
            BtNode *cn = cache_node_walk_racy(&p->cache, next_id);
            if (atomic_load_explicit(&p->cache_seq, memory_order_relaxed) != s1) continue;
            if (cn && cn->type != CBTREE_PAGE_FREE) {
                node_touch(cn);
                *out_next = cn;
                return CBTREE_OK;
            }
            break;
        }
    }
    int64_t packed = 0;
    bool in_wal = false;
    int wal_fd = -1;
    const BtMap *map = NULL;
    uint32_t f = 0;
    static _Thread_local uint32_t tl_resample_next;
    if (!cached && p->freq && next_id != CBTREE_META_PAGE_ID && (++tl_resample_next & 63U)) {
        for (int attempt = 0; attempt < 64; attempt++) {
            uint64_t s1 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
            if (s1 & 1) {
                CBTREE_CPU_RELAX();
                continue;
            }
            bool stale = leaf ? node_ids_stale(p, leaf)
                              : atomic_load_explicit(&p->publish_seq, memory_order_acquire) != src_pub;
            if (stale || __atomic_load_n(&p->cache.count, __ATOMIC_ACQUIRE) < p->cache.cap ||
                cache_contains_racy(&p->cache, next_id)) {
                break;
            }
            if (f == 0) f = freq_bump(p, next_id);
            if (f > atomic_load_explicit(&p->admit_floor, memory_order_relaxed) + CBTREE_ADMIT_MARGIN) break;
            in_wal = pager_wal_lookup_racy(p, next_id, &packed, &wal_fd);
            map = atomic_load_explicit(&p->db_map, memory_order_acquire);
            raw->seq0 = atomic_load_explicit(&p->src_seq, memory_order_acquire);
            raw->pub0 = atomic_load_explicit(&p->publish_seq, memory_order_acquire);
            if (atomic_load_explicit(&p->cache_seq, memory_order_relaxed) == s1) goto read_page;
        }
    }

    pager_lock_cache(p);
    if (leaf ? node_ids_stale(p, leaf) : atomic_load_explicit(&p->publish_seq, memory_order_relaxed) != src_pub) {
        cache_unlock(p);
        return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    }
    if (cached || next_id == CBTREE_META_PAGE_ID || cache_find(&p->cache, next_id) ||
        pager_admit_locked(p, next_id, f)) {
        if (leaf) return pin_next_leaf_locked(p, leaf, out_next); /* caches and swizzles */
        BtNode *n = NULL;
        CbtreeStatus st = pager_pin_node_locked(p, next_id, NULL, &n);
        /* A cold load may drop cache_mu: the link must still be current afterwards.
         * Even a failed pin can be a stale page ID after compaction shrank the file. */
        if (atomic_load_explicit(&p->publish_seq, memory_order_relaxed) != src_pub) {
            st = (CbtreeStatus)CBTREE_INTERNAL_RETRY;
        }
        if (st == CBTREE_OK && n->type == CBTREE_PAGE_FREE) st = (CbtreeStatus)CBTREE_INTERNAL_RETRY;
        cache_unlock(p);
        if (st == CBTREE_OK) *out_next = n;
        return st;
    }
    {
        const BtWAL *w = pager_wal_lookup(p, next_id, &packed);
        in_wal = w != NULL;
        wal_fd = w ? w->fd : -1;
    }
    map = atomic_load_explicit(&p->db_map, memory_order_relaxed);
    raw->seq0 = atomic_load_explicit(&p->src_seq, memory_order_relaxed);
    raw->pub0 = atomic_load_explicit(&p->publish_seq, memory_order_relaxed);
    cache_unlock(p);

read_page:;
    int r = peek_read_page(p, next_id, in_wal, wal_fd, packed, map, want_internal, raw);
    if (r > 0) return CBTREE_OK;
    if (r == 0) return (CbtreeStatus)CBTREE_INTERNAL_RETRY; /* FREE: the neighbour was merged away */
    return bt_pager_peek_next(p, leaf, next_id, src_pub, true, out_next, raw, want_internal);
}

enum { RAW_ABSENT = 0, RAW_FOUND = 1, RAW_BAD = 2 };

/* Searches a verified leaf image (records sorted by key). Bounds-checked: the bytes may have been
 * overwritten after verification, which point_raw_done() then reports. */
static int raw_leaf_find(const uint8_t *page, uint32_t page_size, const uint8_t *key, size_t key_len,
                         const uint8_t **out_val, uint16_t *out_raw_vlen) {
    uint32_t n = bt_get_u16(page + 2);
    size_t off = CBTREE_PAGE_HEADER_SIZE;
    uint32_t kpfx = bt_key_prefix(key, key_len);
    for (uint32_t i = 0; i < n; i++) {
        if (off + 4 > page_size) return RAW_BAD;
        uint16_t kl = bt_get_u16(page + off);
        uint16_t raw_vl = bt_get_u16(page + off + 2);
        size_t vl = bt_val_inline_len(raw_vl);
        off += 4;
        if (off + kl + vl > page_size) return RAW_BAD;
        uint32_t rp = bt_key_prefix(page + off, kl);
        if (rp < kpfx) {
            off += kl + vl;
            continue;
        }
        if (rp > kpfx) return RAW_ABSENT;
        int c = (kl >= 4 && key_len >= 4)
                    ? bt_bytes_cmp(page + off + 4, (size_t)kl - 4, key + 4, key_len - 4)
                    : bt_bytes_cmp(page + off, kl, key, key_len);
        if (c == 0) {
            *out_val = page + off + kl;
            *out_raw_vlen = raw_vl;
            return RAW_FOUND;
        }
        if (c > 0) return RAW_ABSENT;
        off += kl + vl;
    }
    return RAW_ABSENT;
}

/* descend_swizzled_leaf() for point reads: ends either at a cached leaf (*out_leaf) or, for an
 * unadmitted leaf miss, with its image in `raw` (*out_leaf = NULL). */
static inline CbtreeStatus descend_swizzled_leaf(BtPager *p, const uint8_t *key, size_t key_len,
                                             uint32_t kpfx, BtNode **out_leaf,
                                             BtNode **out_parent, size_t *out_parent_cidx);

/* Child page of a verified internal image for `key` (the number of separator keys <= key selects
 * it, as bt_node_find_child does). Bounds-checked: false if the image does not parse. */
static bool raw_internal_find_child(const uint8_t *page, uint32_t page_size, const uint8_t *key, size_t key_len,
                                    CbtreePageID *out_child) {
    uint32_t n = bt_get_u16(page + 2);
    CbtreePageID child = bt_get_u64(page + 8);
    size_t off = CBTREE_PAGE_HEADER_SIZE;
    uint32_t kpfx = bt_key_prefix(key, key_len);
    for (uint32_t i = 0; i < n; i++) {
        if (off + 10 > page_size) return false;
        uint16_t kl = bt_get_u16(page + off);
        CbtreePageID c = bt_get_u64(page + off + 2);
        off += 10;
        if (off + kl > page_size) return false;
        uint32_t rp = bt_key_prefix(page + off, kl);
        if (kpfx < rp) break;
        if (kpfx == rp) {
            int cmp = (kl >= 4 && key_len >= 4)
                          ? bt_bytes_cmp(key + 4, key_len - 4, page + off + 4, (size_t)kl - 4)
                          : bt_bytes_cmp(key, key_len, page + off, kl);
            if (cmp < 0) break;
        }
        child = c;
        off += kl;
    }
    *out_child = child;
    return child != 0;
}

/* descend_swizzled_leaf() for point reads: ends either at a cached leaf (*out_leaf) or, for an
 * unadmitted leaf miss, with its image in `raw` (*out_leaf = NULL). Internal pages the cache does
 * not admit are read through too: the child is found in the verified image, and the next level
 * is peeked by page ID while publish_seq still equals the image's (bt_pager_peek_next), so a
 * working set whose internal nodes exceed the cache does not queue every descent on cache_mu. */
static CBTREE_ALWAYS_INLINE CbtreeStatus descend_point_read(BtPager *p, const uint8_t *key, size_t key_len,
                                                            uint32_t kpfx, BtNode **out_leaf, PointRaw *raw) {
    raw->page = NULL;
    raw->heap = NULL;
    BtNode *n = NULL;
    CbtreeStatus st = bt_pager_pin_root(p, &n);
    if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
    for (;;) {
        while (n->type == CBTREE_PAGE_INTERNAL) {
            size_t cidx = bt_node_find_child(n, key, key_len, kpfx);
            BtNode *sw = n->swizzled ? atomic_load_explicit(&n->swizzled[cidx], memory_order_acquire) : NULL;
            if (CBTREE_LIKELY(sw != NULL)) {
                node_touch(sw);
                n = sw;
                continue;
            }
            st = bt_pager_peek_child(p, n, cidx, &n, raw, true);
            if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
            if (!n) break;
        }
        if (n) break;
        /* A raw image: a leaf ends the descent, an internal page continues it by page ID. */
        while ((BtPageType)raw->page[0] == CBTREE_PAGE_INTERNAL) {
            CbtreePageID child = 0;
            bool ok = raw_internal_find_child(raw->page, p->page_size, key, key_len, &child);
            uint64_t pub = raw->pub0;
            if (!point_raw_done(p, raw) || !ok) {
                /* Changed under us or unparsable: the cached path decides. */
                return descend_swizzled_leaf(p, key, key_len, kpfx, out_leaf, NULL, NULL);
            }
            const BtNode *nx = NULL;
            st = bt_pager_peek_next(p, NULL, child, pub, false, &nx, raw, true);
            if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
            if (nx) {
                n = (BtNode *)nx;
                break;
            }
        }
        if (!n) {
            *out_leaf = NULL; /* raw leaf in `raw` */
            return CBTREE_OK;
        }
    }
    if (CBTREE_UNLIKELY(n->type != CBTREE_PAGE_LEAF)) return CBTREE_ERR_CORRUPT_PAGE;
    *out_leaf = n;
    return CBTREE_OK;
}

/* Lock-free leaf-to-leaf swizzled next step (zero mutex on hot sequential scans!). */
static CbtreeStatus bt_pager_pin_next_leaf(BtPager *p, const BtNode *leaf, const BtNode **out_next) {
    BtNode *mleaf = (BtNode *)leaf;
    BtNode *sw = atomic_load_explicit(&mleaf->swizzled_next, memory_order_acquire);
    if (CBTREE_LIKELY(sw != NULL)) {
        node_touch(sw);
        *out_next = sw;
        return CBTREE_OK;
    }

    pager_lock_cache(p);
    return pin_next_leaf_locked(p, leaf, out_next);
}

/* bt_pager_pin_next_leaf() with cache_mu held (released on return). */
static CbtreeStatus pin_next_leaf_locked(BtPager *p, const BtNode *leaf, const BtNode **out_next) {
    BtNode *mleaf = (BtNode *)leaf;
    CbtreePageID next_id = leaf->next_page;
    BtNode *sw = atomic_load_explicit(&mleaf->swizzled_next, memory_order_acquire);
    if (sw != NULL) {
        cache_unlock(p);
        *out_next = sw;
        return CBTREE_OK;
    }
    if (CBTREE_UNLIKELY(node_ids_stale(p, leaf))) {
        cache_unlock(p);
        return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    }
    if (p->cache.cap >= 2 && p->cache.count >= p->cache.cap) {
        BtCacheNode *lcn = cache_find(&p->cache, leaf->id);
        if (lcn && p->cache.head != lcn) {
            cache_lru_detach(&p->cache, lcn);
            cache_lru_push_front(&p->cache, lcn);
        }
    }
    BtNode *next_node = NULL;
    CbtreeStatus st = pager_pin_node_locked(p, next_id, leaf, &next_node);
    if (st == CBTREE_OK && CBTREE_UNLIKELY(next_node->type == CBTREE_PAGE_FREE)) st = (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    if (st == CBTREE_OK && !p->opts.disable_pointer_swizzling &&
        p->cache.cap >= 2 && next_node->type == CBTREE_PAGE_LEAF &&
        next_node->prev_page == leaf->id) {
        BtCacheNode *lcn = cache_find(&p->cache, leaf->id);
        if (lcn && lcn->node == leaf) {
            atomic_store_explicit(&mleaf->swizzled_next, next_node, memory_order_release);
        }
    }
    cache_unlock(p);
    if (st == CBTREE_OK) *out_next = next_node;
    return st;
}

/* Caller holds cache_mu, in the same critical section as the WAL append for `new_node`, so no
 * reader can observe (or evict) the page between the two. `new_node` must be an in-place rewrite
 * of a leaf (same page ID, same neighbours, no split or merge). */
static void pager_publish_node_locked(BtPager *p, CbtreePageID id, BtNode *new_node,
                                      BtNode *swizzle_parent, size_t swizzle_cidx,
                                      const BtMetaPage *new_meta) {
    p->meta = *new_meta;
    CbtreePageID new_root_id = new_meta->root_page_id;
    CbtreePageID evicted = 0;
    /* Callers only rewrite one leaf in place (no split / merge): stamp replaced `old` as EVICTED
     * before bt_ebr_retire() so its next/prev and overflow IDs stay valid and we never touch `old`
     * after retirement. */
    BtNode *inserted = cache_put_owned_ex(p, id, new_node, false, &evicted);
    if (evicted != 0 && evicted == atomic_load_explicit(&p->root_cache_id, memory_order_relaxed)) {
        atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
        atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
    }
    if (id == new_root_id) {
        atomic_store_explicit(&p->root_cache_id, id, memory_order_relaxed);
        atomic_store_explicit(&p->root_cache_node, inserted, memory_order_release);
    } else if (!p->opts.disable_pointer_swizzling && swizzle_parent && swizzle_parent->swizzled && p->cache.cap >= 2) {
        BtCacheNode *pcn = cache_find(&p->cache, swizzle_parent->id);
        if (pcn && pcn->node == swizzle_parent && inserted->swizzle_parent == NULL) {
            inserted->swizzle_parent = swizzle_parent;
            inserted->swizzle_parent_idx = (uint32_t)swizzle_cidx;
            atomic_store_explicit(&swizzle_parent->swizzled[swizzle_cidx], inserted, memory_order_release);
        }
    }
    if (p->ebr.retired_count >= p->ebr.reclaim_threshold ||
        p->pid_q_len[0] + p->pid_q_len[1] + p->pid_q_len[2] > 0 ||
        p->res_q_len[0] + p->res_q_len[1] + p->res_q_len[2] > 0) {
        bt_ebr_try_reclaim(&p->ebr);
    }
}

/* Samples publish_seq before a lock-free read attempt (acquire: orders all subsequent loads). */
static inline uint64_t read_attempt_begin(BtPager *p) {
    return atomic_load_explicit(&p->publish_seq, memory_order_acquire);
}

/* After an attempt returned CBTREE_INTERNAL_RETRY: retry iff some publish happened since `seq0`.
 * WAL index update + publish + seq bump share one cache_mu section, so a freed page observed while
 * publish_seq is unchanged means the published tree itself references a FREE page (corruption). */
static inline bool read_attempt_should_retry(BtPager *p, uint64_t seq0) {
    /* A reader can encounter INTERNAL_RETRY while a cache publish is still in progress,
     * before publish_seq is bumped at the end. Treat an unstable cache seqlock as transient too. */
    uint64_t cache0 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
    if (cache0 & 1) {
        sched_yield();
        return true;
    }
    uint64_t pub = atomic_load_explicit(&p->publish_seq, memory_order_acquire);
    uint64_t cache1 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
    if (cache0 != cache1 || (cache1 & 1) || pub != seq0) {
        sched_yield();
        return true;
    }
    return false;
}

/* Overflow pages written by this version carry their own page ID at offset 24 (0 = legacy page). */
static inline bool overflow_page_id_matches(const uint8_t *raw, CbtreePageID id) {
    CbtreePageID hid = bt_get_u64(raw + 24);
    return hid == 0 || hid == id;
}

static CbtreeStatus bt_pager_read_overflow_page(BtPager *p, CbtreePageID id, const BtNode *src,
                                     uint8_t *out_buf, size_t buf_cap,
                                     uint16_t *out_len, CbtreePageID *out_next) {
    if (id == CBTREE_META_PAGE_ID) return CBTREE_ERR_CORRUPT_PAGE;

    size_t ps = p->page_size;
    int64_t packed = 0;
    bool in_wal = false;
    int wal_fd = -1;
    const BtMap *map = NULL;
    uint64_t seq0 = 0;
    bool got_opt = false;

    /* Optimistic lock-free lookup under cache_seq (zero cache_mu contention!). */
    for (int attempt = 0; attempt < 16; attempt++) {
        uint64_t s1 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
        if (s1 & 1) {
            CBTREE_CPU_RELAX();
            continue;
        }
        if (CBTREE_UNLIKELY(node_ids_stale(p, src))) return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
        in_wal = pager_wal_lookup_racy(p, id, &packed, &wal_fd);
        map = atomic_load_explicit(&p->db_map, memory_order_acquire);
        seq0 = atomic_load_explicit(&p->src_seq, memory_order_acquire);
        if (atomic_load_explicit(&p->cache_seq, memory_order_relaxed) == s1) {
            got_opt = true;
            break;
        }
    }

    if (CBTREE_UNLIKELY(!got_opt)) {
        pager_lock_cache(p);
        if (CBTREE_UNLIKELY(node_ids_stale(p, src))) {
            cache_unlock(p);
            return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
        }
        const BtWAL *src_wal = pager_wal_lookup(p, id, &packed);
        in_wal = src_wal != NULL;
        wal_fd = in_wal ? src_wal->fd : -1;
        map = atomic_load_explicit(&p->db_map, memory_order_relaxed);
        seq0 = atomic_load_explicit(&p->src_seq, memory_order_relaxed);
        cache_unlock(p);
    }

    /* Zero-syscall mmap fast path when the page lives in the mapped DB file. */
    if (!in_wal && map && id < map->len / ps) {
        const uint8_t *pg = map->base + (size_t)(id * (uint64_t)ps);
        if ((BtPageType)pg[0] == CBTREE_PAGE_OVERFLOW && overflow_page_id_matches(pg, id) &&
            page_verify(pg, (uint32_t)ps)) {
            uint16_t dlen = bt_get_u16(pg + 2);
            if ((uint32_t)dlen <= ps - CBTREE_PAGE_HEADER_SIZE) {
                CbtreePageID next = bt_get_u64(pg + 8);
                if (out_buf && buf_cap > 0 && dlen > 0) {
                    size_t copy_n = dlen < buf_cap ? dlen : buf_cap;
                    memcpy(out_buf, pg + CBTREE_PAGE_HEADER_SIZE, copy_n);
                }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wtsan"
#endif
                atomic_thread_fence(memory_order_acquire);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
                if (CBTREE_LIKELY(atomic_load_explicit(&p->src_seq, memory_order_relaxed) == seq0 &&
                                  !node_ids_stale(p, src))) {
                    *out_next = next;
                    *out_len = dlen;
                    return CBTREE_OK;
                }
            }
        }
    }

    /* Use 64B-aligned stack buffer for <= 4KB pages (zero malloc) and run BOTH pread() and CRC32 OUTSIDE cache_mu! */
    alignas(64) uint8_t stack_raw[4096];
    uint8_t *raw = (ps <= sizeof(stack_raw)) ? stack_raw : bt_alloc_aligned64(ps);
    if (!raw) return CBTREE_ERR_NOMEM;

    bool ok = false;
    if (in_wal) {
        int64_t off = wal_unpack_off(packed);
        uint32_t plen = wal_unpack_len(packed, (uint32_t)ps);
        ssize_t n = bt_pread_full(wal_fd, raw, plen, (off_t)off);
        if (n == (ssize_t)plen) {
            if (plen < ps) memset(raw + plen, 0, ps - plen);
            if ((BtPageType)raw[0] == CBTREE_PAGE_OVERFLOW && overflow_page_id_matches(raw, id) &&
                page_verify(raw, (uint32_t)ps)) {
                ok = true;
            }
        }
    } else if (!map || id >= map->len / ps) {
        /* Compaction retires (not closes) the fd it replaces, so even a stale fd stays readable. */
        int fd = atomic_load_explicit(&p->db_fd, memory_order_acquire);
        off_t offset = (off_t)(id * (uint64_t)ps);
        ssize_t n = bt_pread_full(fd, raw, ps, offset);
        if (n == (ssize_t)ps) {
            if ((BtPageType)raw[0] == CBTREE_PAGE_OVERFLOW && overflow_page_id_matches(raw, id) &&
                page_verify(raw, (uint32_t)ps)) {
                ok = true;
            }
        }
    }

    /* The page was read without cache_mu: if compaction or a WAL reset/checkpoint happened meanwhile,
     * src_seq changed (or src became stale). The fallback re-checks under cache_mu. */
    if (ok && CBTREE_UNLIKELY(atomic_load_explicit(&p->src_seq, memory_order_acquire) != seq0 ||
                              node_ids_stale(p, src))) {
        ok = false;
    }

    if (CBTREE_UNLIKELY(!ok)) {
        /* Fallback under cache_mu (handles concurrent WAL checkpoint/truncation race cleanly). */
        pager_lock_cache(p);
        if (CBTREE_UNLIKELY(node_ids_stale(p, src))) {
            cache_unlock(p);
            if (raw != stack_raw) free(raw);
            return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
        }
        CbtreeStatus st = pager_read_raw_page(p, id, raw);
        cache_unlock(p);
        if (st != CBTREE_OK) {
            if (raw != stack_raw) free(raw);
            return st;
        }
        if (!page_verify(raw, p->page_size)) {
            if (raw != stack_raw) free(raw);
            return CBTREE_ERR_CORRUPT_PAGE;
        }
        if ((BtPageType)raw[0] == CBTREE_PAGE_FREE) {
            /* Overflow chain was concurrently freed by a writer; caller retries from fresh root. */
            if (raw != stack_raw) free(raw);
            return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
        }
        if ((BtPageType)raw[0] != CBTREE_PAGE_OVERFLOW || !overflow_page_id_matches(raw, id)) {
            if (raw != stack_raw) free(raw);
            return CBTREE_ERR_CORRUPT_PAGE;
        }
    }

    uint16_t dlen = bt_get_u16(raw + 2);
    if ((uint32_t)dlen > p->page_size - CBTREE_PAGE_HEADER_SIZE) {
        if (raw != stack_raw) free(raw);
        return CBTREE_ERR_CORRUPT_PAGE;
    }
    *out_next = bt_get_u64(raw + 8);
    *out_len = dlen;
    if (out_buf && buf_cap > 0 && dlen > 0) {
        size_t copy_n = dlen < buf_cap ? dlen : buf_cap;
        memcpy(out_buf, raw + CBTREE_PAGE_HEADER_SIZE, copy_n);
    }
    if (raw != stack_raw) free(raw);
    return CBTREE_OK;
}

static CbtreeStatus bt_pager_read_node_mutable(BtPager *p, CbtreePageID id, BtNode **out_node) {
    int ebr_slot = bt_ebr_enter(&p->ebr);
    const BtNode *pinned = NULL;
    CbtreeStatus st = bt_pager_pin_node(p, id, &pinned);
    if (st != CBTREE_OK) {
        bt_ebr_exit(&p->ebr, ebr_slot);
        return st;
    }
    BtNode *cloned = bt_node_clone_mutable(pinned);
    bt_ebr_exit(&p->ebr, ebr_slot);
    if (!cloned) return CBTREE_ERR_NOMEM;
    *out_node = cloned;
    return CBTREE_OK;
}

/* Helper to obtain full page_size image of dirty page `id` during checkpoint (caller holds cache_mu). */
/* Where a checkpoint takes one dirty page's image from: the cached node of a logical-dirty page
 * (No-Steal: never evicted, and only writers replace it) or its latest WAL frame. */
typedef struct {
    CbtreePageID id;
    const BtNode *node; /* logical-dirty cached node, else the image is WAL frame `packed` of `fd` */
    int fd;
    int64_t packed;
} CkptSrc;

/* One checkpoint: WALF-backed pages srcs[0..walf_count-1] followed by logical-dirty pages
 * srcs[walf_count..count-1] (each sorted by page ID), then the meta page. */
typedef struct {
    CkptSrc *srcs;
    size_t count;
    size_t walf_count;
    size_t logical_count;
    bool has_logical;
    BtMetaPage meta;
    uint8_t *dw_buf; /* logical-only doublewrite image (logical_count + 1 pages: L + new meta) */
    size_t dw_size;
    bool wrote_dw;
    bool background;
} CkptJob;

/* Test-only crash points (hidden: not exported from the shared library). The background
 * checkpointer calls the hook after rotating the WAL (1), before writing the meta page (2), and
 * after publishing (3), so a test can snapshot the files a crash there would leave. Batch writers
 * call it between counting their dirty pages and choosing the WAL record type (6). */
__attribute__((visibility("hidden"))) void (*_Atomic cbtree_test_ckpt_hook)(int stage);

static inline void ckpt_test_hook(int stage) {
    void (*fn)(int) = atomic_load_explicit(&cbtree_test_ckpt_hook, memory_order_acquire);
    if (CBTREE_UNLIKELY(fn != NULL)) fn(stage);
}

static int cmp_ckpt_src(const void *a, const void *b) {
    CbtreePageID pa = ((const CkptSrc *)a)->id;
    CbtreePageID pb = ((const CkptSrc *)b)->id;
    if (pa < pb) return -1;
    if (pa > pb) return 1;
    return 0;
}

/* Reads one dirty page image from its WAL frame, or encodes its cached node (only while the node
 * cannot be freed: under write_mu or an EBR guard). WAL files a job reads from stay unchanged until
 * the job is published. */
static CbtreeStatus checkpoint_image(const BtPager *p, const CkptSrc *s, uint8_t *out_buf) {
    if (s->node) return bt_node_encode_ex(s->node, p->page_size, out_buf, NULL);
    int64_t off = wal_unpack_off(s->packed);
    uint32_t plen = wal_unpack_len(s->packed, p->page_size);
    if (bt_pread_full(s->fd, out_buf, plen, (off_t)off) < (ssize_t)plen) return CBTREE_ERR_IO;
    if (plen < p->page_size) memset(out_buf + plen, 0, p->page_size - plen);
    return CBTREE_OK;
}

static CbtreeStatus checkpoint_add_wal_ids(const BtWAL *w, CkptSrc *srcs, size_t *n) {
    CbtreePageID *ids = NULL;
    size_t count = 0;
    CbtreeStatus st = bt_wal_dirty_page_ids(w, &ids, &count);
    if (st != CBTREE_OK) return st;
    for (size_t k = 0; k < count; k++) {
        if (ids[k] != CBTREE_META_PAGE_ID) srcs[(*n)++] = (CkptSrc){.id = ids[k]};
    }
    free(ids);
    return CBTREE_OK;
}

/* Snapshots the dirty set into `job` (caller holds cache_mu): every page with a frame in the active
 * or frozen WAL, or a logical-dirty cached node, sorted by page ID. A logical-dirty node wins over
 * WAL frames, and the active WAL over the frozen one. */
static CbtreeStatus checkpoint_collect_locked(BtPager *p, CkptJob *job) {
    const BtWAL *fz = p->wal_frozen;
    size_t max_ids = p->wal->index_count + (fz ? fz->index_count : 0) + p->logical_dirty_count;
    CkptSrc *srcs = max_ids > 0 ? malloc(max_ids * sizeof(CkptSrc)) : NULL;
    if (max_ids > 0 && !srcs) return CBTREE_ERR_NOMEM;
    size_t n = 0;
    CbtreeStatus st = checkpoint_add_wal_ids(p->wal, srcs, &n);
    if (st == CBTREE_OK && fz) st = checkpoint_add_wal_ids(fz, srcs, &n);
    if (st != CBTREE_OK) {
        free(srcs);
        return st;
    }
    for (size_t k = 0; k < p->logical_dirty_cap; k++) {
        if (p->logical_dirty[k] != 0) srcs[n++] = (CkptSrc){.id = p->logical_dirty[k]};
    }
    if (n > 1) qsort(srcs, n, sizeof(CkptSrc), cmp_ckpt_src);
    size_t u = 0;
    for (size_t k = 0; k < n; k++) {
        if (u > 0 && srcs[u - 1].id == srcs[k].id) continue;
        srcs[u++] = srcs[k];
    }
    n = u;
    size_t lcnt = 0;
    for (size_t k = 0; k < n; k++) {
        BtCacheNode *cn = logical_dirty_has(p, srcs[k].id) ? cache_find(&p->cache, srcs[k].id) : NULL;
        if (cn && cn->node) {
            srcs[k].node = cn->node;
            job->has_logical = true;
            lcnt++;
            continue;
        }
        const BtWAL *w = pager_wal_lookup(p, srcs[k].id, &srcs[k].packed);
        if (!w) {
            free(srcs);
            return CBTREE_ERR_IO;
        }
        srcs[k].fd = w->fd;
    }
    size_t wcnt = n - lcnt;
    /* Partition stably into [WALF-backed W (sorted) | logical-dirty L (sorted)] so Phase 1 can
     * flush W before Phase 2 persists the logical-only <db>.dw (Issue #24). */
    if (wcnt > 0 && lcnt > 0) {
        CkptSrc *part = malloc(n * sizeof(CkptSrc));
        if (!part) {
            free(srcs);
            return CBTREE_ERR_NOMEM;
        }
        size_t wi = 0, li = wcnt;
        for (size_t k = 0; k < n; k++) {
            if (srcs[k].node) part[li++] = srcs[k];
            else part[wi++] = srcs[k];
        }
        free(srcs);
        srcs = part;
    }
    job->srcs = srcs;
    job->count = n;
    job->walf_count = wcnt;
    job->logical_count = lcnt;
    return CBTREE_OK;
}

static void checkpoint_dw_path(const BtPager *p, char *out, size_t cap) {
    snprintf(out, cap, "%s.dw", p->db_path);
}

/* Encodes ONLY the logical-dirty pages (srcs[walf_count..count-1]) plus the new meta into
 * job->dw_buf while caller pins the cached nodes (write_mu or EBR guard). Persisting <db>.dw
 * happens later in checkpoint_flush() AFTER WALF-backed pages W are durable in <db> (Issue #24). */
static CbtreeStatus checkpoint_build_dw_buf(BtPager *p, CkptJob *job) {
    if (!job->has_logical || job->logical_count == 0) return CBTREE_OK;
    uint32_t total_dw_pages = (uint32_t)(job->logical_count + 1);
    size_t entry_sz = 8U + (size_t)p->page_size;
    size_t body_sz = (size_t)total_dw_pages * entry_sz;
    uint8_t *dw_buf = malloc(32U + body_sz + 4U);
    if (!dw_buf) return CBTREE_ERR_NOMEM;
    uint8_t *body = dw_buf + 32U;
    const CkptSrc *lsrcs = job->srcs + job->walf_count;
    for (size_t k = 0; k < job->logical_count; k++) {
        uint8_t *rec = body + k * entry_sz;
        bt_put_u64(rec, lsrcs[k].id);
        CbtreeStatus st = checkpoint_image(p, &lsrcs[k], rec + 8);
        if (st != CBTREE_OK) {
            free(dw_buf);
            return st;
        }
    }
    uint8_t *meta_rec = body + job->logical_count * entry_sz;
    bt_put_u64(meta_rec, CBTREE_META_PAGE_ID);
    bt_meta_encode(&job->meta, p->page_size, meta_rec + 8);

    memset(dw_buf, 0, 32);
    memcpy(dw_buf, DW_MAGIC, 8);
    bt_put_u32(dw_buf + 8, p->page_size);
    bt_put_u32(dw_buf + 12, total_dw_pages);
    bt_put_u64(dw_buf + 16, job->meta.checkpoint_epoch);
    bt_put_u32(dw_buf + 24, job->meta.db_id);
    bt_put_u32(dw_buf + 28, cbtree_crc32(dw_buf, 28));
    bt_put_u32(body + body_sz, cbtree_crc32(body, body_sz));
    job->dw_buf = dw_buf;
    job->dw_size = 32U + body_sz + 4U;
    return CBTREE_OK;
}

static CbtreeStatus checkpoint_persist_dw(BtPager *p, CkptJob *job) {
    if (!job->dw_buf || job->dw_size == 0) return CBTREE_OK;
    char dw_path[520];
    checkpoint_dw_path(p, dw_path, sizeof(dw_path));
    int dw_fd = open(dw_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (dw_fd < 0) return CBTREE_ERR_IO;
    int dw_err = p->opts.disable_sync
                     ? bt_pwrite_full(dw_fd, job->dw_buf, job->dw_size, 0)
                     : bt_pwrite_dsync(dw_fd, job->dw_buf, job->dw_size, 0);
    close(dw_fd);
    if (dw_err != 0) {
        if (!p->opts.disable_sync) wal_poison(p->wal);
        unlink(dw_path);
        return CBTREE_ERR_IO;
    }
    job->wrote_dw = true;
    if (!p->opts.disable_sync) sync_parent_dir(dw_path);
    return CBTREE_OK;
}

static CbtreeStatus checkpoint_range_page(const BtPager *p, const CkptJob *job, const CkptSrc *srcs,
                                          size_t idx, bool from_dw, uint8_t *out_buf) {
    if (from_dw) {
        memcpy(out_buf, job->dw_buf + 32U + idx * (8U + (size_t)p->page_size) + 8U, p->page_size);
        return CBTREE_OK;
    }
    return checkpoint_image(p, &srcs[idx], out_buf);
}

/* Flushes one sorted slice `srcs[0..id_count-1]` to `p->db_fd` via io_uring or coalesced pwrite,
 * then fdatasyncs `p->db_fd`. */
static CbtreeStatus checkpoint_flush_range(BtPager *p, const CkptJob *job, const CkptSrc *srcs,
                                           size_t id_count, bool from_dw, uint8_t *page_buf) {
    if (id_count == 0) return CBTREE_OK;
    CbtreeStatus st = CBTREE_OK;

#if CBTREE_HAVE_LINUX_NVME
    if (p->uring.ready && id_count >= 4) {
        const size_t max_batch = p->uring.entries > 2 ? (size_t)(p->uring.entries - 1) : 1;
        uint8_t *stage = bt_alloc_aligned64(max_batch * (size_t)p->page_size);
        if (stage) {
            size_t i = 0;
            bool ok = true;
            bool ring_err = false;
            uint32_t in_flight = 0;
            int err_no = 0;
            while (i < id_count && ok) {
                uint32_t sq_tail = atomic_load_explicit((_Atomic uint32_t *)p->uring.sq_tail, memory_order_relaxed);
                uint32_t sq_mask = *p->uring.sq_mask;
                uint32_t submitted = 0;
                size_t stage_idx = 0;

                while (i < id_count && stage_idx < max_batch) {
                    CbtreePageID start_id = srcs[i].id;
                    size_t run = 0;
                    while (i + run < id_count && stage_idx + run < max_batch &&
                           srcs[i + run].id == start_id + run) {
                        st = checkpoint_range_page(p, job, srcs, i + run, from_dw,
                                                   stage + (stage_idx + run) * (size_t)p->page_size);
                        if (st != CBTREE_OK) {
                            ok = false;
                            break;
                        }
                        run++;
                    }
                    if (!ok) break;
                    uint32_t slot = sq_tail & sq_mask;
                    struct io_uring_sqe *sqe = &p->uring.sqes[slot];
                    memset(sqe, 0, sizeof(*sqe));
                    sqe->opcode = IORING_OP_WRITE;
                    sqe->fd = p->db_fd;
                    sqe->off = (uint64_t)(start_id * (uint64_t)p->page_size);
                    sqe->addr = (uint64_t)(uintptr_t)(stage + stage_idx * (size_t)p->page_size);
                    sqe->len = (uint32_t)(run * (size_t)p->page_size);
                    sqe->user_data = (uint64_t)sqe->len;
                    p->uring.sq_array[slot] = slot;
                    sq_tail++;
                    submitted++;
                    stage_idx += run;
                    i += run;
                }
                if (ok && submitted > 0) {
                    atomic_store_explicit((_Atomic uint32_t *)p->uring.sq_tail, sq_tail, memory_order_release);
                    if (bt_uring_submit_and_wait(&p->uring, submitted, &in_flight, &ring_err) != 0) {
                        err_no = errno;
                        ok = false;
                    }
                }
            }
            /* On ring error drop the unusable ring (unsubmitted SQEs or unreaped CQEs may remain).
             * If any submitted write could not be reaped, abandon (leak) stage so heap reuse
             * cannot overwrite buffers still referenced by the kernel. */
            if (ring_err) bt_uring_destroy(&p->uring);
            if (in_flight == 0) free(stage);
            if (!ok) {
                if (st == CBTREE_OK) {
                    errno = err_no;
                    wal_poison(p->wal); /* DB write failed (not a page-load error) */
                    st = CBTREE_ERR_IO;
                }
                return st;
            }
            goto range_written;
        }
    }
#endif

    {
        const size_t max_run = 64;
        uint8_t *batch_buf = bt_alloc_aligned64(max_run * (size_t)p->page_size);
        size_t i = 0;
        while (i < id_count) {
            CbtreePageID start_id = srcs[i].id;
            size_t run = 0;
            uint8_t *buf = batch_buf ? batch_buf : page_buf;
            size_t lim = batch_buf ? max_run : 1;
            while (i + run < id_count && run < lim && srcs[i + run].id == start_id + run) {
                st = checkpoint_range_page(p, job, srcs, i + run, from_dw, buf + run * (size_t)p->page_size);
                if (st != CBTREE_OK) {
                    free(batch_buf);
                    return st;
                }
                run++;
            }
            off_t offset = (off_t)(start_id * (uint64_t)p->page_size);
            if (bt_pwrite_full(p->db_fd, buf, run * (size_t)p->page_size, offset) != 0) {
                wal_poison(p->wal);
                free(batch_buf);
                return CBTREE_ERR_IO;
            }
            i += run;
        }
        free(batch_buf);
    }

#if CBTREE_HAVE_LINUX_NVME
range_written:
#endif
    if (!p->opts.disable_sync) {
        if (fdatasync(p->db_fd) != 0) {
            wal_poison(p->wal);
            return CBTREE_ERR_IO;
        }
    }
    return CBTREE_OK;
}

/* 4-phase crash-safe checkpoint flush (Issue #24 logical-only doublewrite):
 *   Phase 1: Flush WALF-backed pages W to <db> + fdatasync (no <db>.dw exists yet; WALF frames
 *            cover every page of W if a crash tears one, and L is untouched in <db>).
 *   Phase 2: Persist logical-only <db>.dw (ONLY L + new meta) + fdatasync.
 *   Phase 3: Flush logical-dirty pages L from job->dw_buf to <db> + fdatasync (on crash, <db>.dw
 *            heals L + new meta while W is already durable from Phase 1).
 *   Phase 4: Write new Meta Page to Page 0 (RWF_DSYNC). */
static CbtreeStatus checkpoint_flush(BtPager *p, CkptJob *job) {
    CbtreeStatus st = CBTREE_OK;
    atomic_fetch_add_explicit(&p->src_seq, 1, memory_order_seq_cst); /* db pages get overwritten */
    uint8_t *page_buf = bt_alloc_aligned64(p->page_size);
    if (!page_buf) return CBTREE_ERR_NOMEM;

    if (job->walf_count > 0) {
        st = checkpoint_flush_range(p, job, job->srcs, job->walf_count, false, page_buf);
        if (st != CBTREE_OK) goto out;
        ckpt_test_hook(4); /* after Phase 1 (W durable in <db>, no <db>.dw yet) */
    }
    if (job->dw_buf) {
        st = checkpoint_persist_dw(p, job);
        if (st != CBTREE_OK) goto out;
        ckpt_test_hook(5); /* after Phase 2 (logical-only <db>.dw durable, L not flushed yet) */
        st = checkpoint_flush_range(p, job, job->srcs + job->walf_count, job->logical_count, true, page_buf);
        if (st != CBTREE_OK) goto out;
    }

    if (job->background) ckpt_test_hook(2);
    bt_meta_encode(&job->meta, p->page_size, page_buf);
    int merr = p->opts.disable_sync
                   ? bt_pwrite_full(p->db_fd, page_buf, p->page_size, 0)
                   : bt_pwrite_dsync(p->db_fd, page_buf, p->page_size, 0);
    if (merr != 0) {
        wal_poison(p->wal);
        st = CBTREE_ERR_IO;
    }

out:
    free(page_buf);
    return st;
}

/* After the job's meta is durable: the doublewrite file is no longer needed. */
static void checkpoint_finish(BtPager *p, CkptJob *job) {
    if (job->wrote_dw) {
        char dw_path[520];
        checkpoint_dw_path(p, dw_path, sizeof(dw_path));
        unlink(dw_path);
        if (!p->opts.disable_sync) sync_parent_dir(dw_path);
        job->wrote_dw = false;
    }
}

static void checkpoint_job_free(CkptJob *job) {
    free(job->srcs);
    free(job->dw_buf);
    job->srcs = NULL;
    job->dw_buf = NULL;
}

/* Caller holds write_mu. */
static inline bool pager_ckpt_busy(BtPager *p) {
    if (!p->ckpt_thread_on) return false;
    pthread_mutex_lock(&p->ckpt_mu);
    bool busy = p->ckpt_busy;
    pthread_mutex_unlock(&p->ckpt_mu);
    return busy;
}

/* Caller holds write_mu: waits until no background checkpoint is flushing. Cannot deadlock, since
 * the checkpointer only becomes busy while holding write_mu and then never takes it again. */
static void pager_ckpt_wait_idle(BtPager *p) {
    if (!p->ckpt_thread_on) return;
    pthread_mutex_lock(&p->ckpt_mu);
    while (p->ckpt_busy) pthread_cond_wait(&p->ckpt_cv, &p->ckpt_mu);
    pthread_mutex_unlock(&p->ckpt_mu);
}

/* Truncates the spare WAL file once the checkpoint that froze it is durable (its salt is then
 * stale, so recovery ignores it either way). A preallocated file keeps its extent. */
static void pager_recycle_spare(BtPager *p) {
    BtWAL *b = p->wal_alt;
    if (!b || b->fd < 0) return;
    if (b->prealloc_chunk > 0) {
        /* Keep the extent but drop the header, so the file never again looks like a live WAL
         * (e.g. next to a db file restored from an older backup). */
        (void)bt_pwrite_full(b->fd, g_zero_page, CBTREE_WAL_HEADER_SIZE, 0);
        return;
    }
    if (ftruncate(b->fd, 0) == 0) {
        b->prealloc_end = 0;
        b->valid_end = 0;
    }
}

/* Synchronous checkpoint (caller holds write_mu): waits for a background checkpoint to finish, then
 * flushes every dirty page (of the active WAL and of a frozen one a failed background checkpoint or
 * recovery left behind) and resets the active WAL in place. */
static CbtreeStatus bt_pager_checkpoint(BtPager *p) {
    pager_ckpt_wait_idle(p);
    if (wal_poisoned(p->wal)) return CBTREE_ERR_IO;
    CkptJob job = {0};
    cache_lock(p);
    p->meta.checkpoint_epoch = atomic_load_explicit(&p->ckpt_epoch, memory_order_relaxed);
    p->meta.checkpoint_lsn = atomic_load_explicit(&p->ckpt_lsn, memory_order_relaxed);
    BtWAL *fz = p->wal_frozen;
    if (!fz && p->wal->index_count == 0 && p->logical_dirty_count == 0 && p->wal->committed_frames == 0 &&
        !p->wal->stale_tail) {
        cache_unlock(p);
        return CBTREE_OK;
    }
    struct timespec ck0, ck1;
    clock_gettime(CLOCK_MONOTONIC, &ck0);
    CbtreeStatus st = checkpoint_collect_locked(p, &job);
    cache_unlock(p);
    if (st != CBTREE_OK) return st;

    if (!p->opts.disable_sync) {
        st = bt_wal_sync(p->wal);
        if (st != CBTREE_OK) goto out;
    }

    /* The checkpoint covers the active WAL, whose salt is the epoch it completes. */
    job.meta = p->meta;
    job.meta.checkpoint_epoch = p->wal->salt > p->meta.checkpoint_epoch ? p->wal->salt
                                                                        : p->meta.checkpoint_epoch + 1;
    job.meta.checkpoint_lsn = job.meta.last_lsn;

    st = checkpoint_build_dw_buf(p, &job);
    if (st == CBTREE_OK) st = checkpoint_flush(p, &job);
    if (st != CBTREE_OK) goto out;

    /* Publish: from here on readers resolve every page to the db file (or the cache). */
    cache_lock(p);
    p->meta = job.meta;
    atomic_store_explicit(&p->ckpt_epoch, job.meta.checkpoint_epoch, memory_order_relaxed);
    atomic_store_explicit(&p->ckpt_lsn, job.meta.checkpoint_lsn, memory_order_relaxed);
    pager_remap_db_locked(p);
    logical_dirty_clear(p);
    cache_shrink_locked(p, NULL); /* all pages are clean now: drop any No-Steal over-commit */
    atomic_fetch_add_explicit(&p->src_seq, 1, memory_order_seq_cst); /* WAL offsets get reused */
    wal_reset_mem(p->wal, p->page_size, job.meta.checkpoint_epoch + 1, job.meta.db_id);
    if (fz) {
        wal_clear_mem(fz);
        __atomic_store_n(&p->wal_frozen, (BtWAL *)NULL, __ATOMIC_RELEASE);
    }
    cache_unlock(p);

    st = wal_reset_file(p->wal, p->page_size, job.meta.checkpoint_epoch + 1, job.meta.db_id, !p->opts.disable_sync);
    if (st != CBTREE_OK) wal_poison_with(p->wal, errno, "checkpoint wal_reset_file failed"); /* in-memory WAL already reset: fail-stop */
    checkpoint_finish(p, &job);
    if (fz) pager_recycle_spare(p);
    if (st == CBTREE_OK) {
        clock_gettime(CLOCK_MONOTONIC, &ck1);
        uint64_t lat = (uint64_t)(ck1.tv_sec - ck0.tv_sec) * 1000000000ULL + (uint64_t)ck1.tv_nsec - (uint64_t)ck0.tv_nsec;
        atomic_fetch_add_explicit(&p->metrics.ckpt_count, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&p->metrics.ckpt_total_ns, lat, memory_order_relaxed);
    }

out:
    checkpoint_job_free(&job);
    return st;
}

/* WAL rotation (caller holds write_mu, inside an EBR guard that it keeps until the job's
 * doublewrite is built): snapshots the dirty set into `job`, freezes the active WAL file with it,
 * and switches writers to the spare file under the next salt. Readers keep finding frozen pages
 * (WAL lookups fall back to the frozen WAL; its logical-dirty pages stay pinned) until the
 * checkpoint is published. Recovery tells the two files apart by salt, so a crash at any point
 * leaves either one live WAL or the frozen + active pair (see pager_recover_wal_pair). */
static CbtreeStatus pager_rotate_wal_locked(BtPager *p, CkptJob *job) {
    BtWAL *a = p->wal, *b = p->wal_alt;
    uint64_t new_salt = a->salt + 1;

    /* Nothing below changes the dirty set or the WAL index: write_mu is held. */
    cache_lock(p);
    CbtreeStatus st = checkpoint_collect_locked(p, job);
    cache_unlock(p);
    if (st != CBTREE_OK) return st;
    job->meta = p->meta;
    job->meta.checkpoint_epoch = a->salt;
    job->meta.checkpoint_lsn = job->meta.last_lsn;

    /* A spare header with the next salt must not outlive a failed rotation (a later in-place reset
     * would give two files the same salt): any failure from here on is fail-stop. */
    uint8_t hdr[CBTREE_WAL_HEADER_SIZE];
    encode_wal_header(hdr, p->page_size, new_salt, p->meta.db_id);
    if (bt_pwrite_full(b->fd, hdr, CBTREE_WAL_HEADER_SIZE, 0) != 0 ||
        (!p->opts.disable_sync && fdatasync(b->fd) != 0)) {
        wal_poison(a);
        return CBTREE_ERR_IO;
    }

    /* Act as the group-commit leader so no fdatasync races the fd swap, and make the frozen file's
     * frames durable first: waiters for them are then satisfied without touching it again. */
    pthread_mutex_lock(&a->sync_mu);
    while (a->sync_in_progress) pthread_cond_wait(&a->sync_cv, &a->sync_mu);
    a->sync_in_progress = true;
    uint64_t durable = a->durable_lsn;
    pthread_mutex_unlock(&a->sync_mu);
    uint64_t written = atomic_load_explicit(&a->written_lsn, memory_order_acquire);
    if (!p->opts.disable_sync && written > durable && fdatasync(a->fd) != 0) {
        wal_poison(a);
        st = CBTREE_ERR_IO;
    }

    if (st == CBTREE_OK) {
        cache_lock(p);
        logical_dirty_freeze(p);
        wal_swap_files(a, b);
        wal_reset_mem(a, p->page_size, new_salt, p->meta.db_id);
        a->last_lsn = b->last_lsn;
        __atomic_store_n(&p->wal_frozen, b, __ATOMIC_RELEASE);
        cache_unlock(p);
    }

    pthread_mutex_lock(&a->sync_mu);
    a->sync_in_progress = false;
    if (st == CBTREE_OK && !p->opts.disable_sync && written > a->durable_lsn) a->durable_lsn = written;
    pthread_cond_broadcast(&a->sync_cv);
    pthread_mutex_unlock(&a->sync_mu);
    if (st != CBTREE_OK) return st;

#ifdef RENAME_EXCHANGE
    /* Keep <db>.wal the active file (not needed for recovery, which goes by salt). */
    if (renameat2(AT_FDCWD, a->path, AT_FDCWD, b->path, RENAME_EXCHANGE) == 0) {
        char tpath[sizeof(a->path)];
        memcpy(tpath, a->path, sizeof(tpath));
        memcpy(a->path, b->path, sizeof(tpath));
        memcpy(b->path, tpath, sizeof(tpath));
    }
#endif
    return CBTREE_OK;
}

/* True when the active WAL is due for a checkpoint (caller holds write_mu). */
static inline bool pager_ckpt_due(const BtPager *p) {
    int lim = p->opts.auto_checkpoint_frames;
    size_t fresh = p->logical_dirty_count - p->logical_dirty_frozen;
    return (lim > 0 && (int)p->wal->committed_frames >= lim) ||
           (fresh > 0 && fresh * 2 >= (size_t)p->cache.cap) || p->wal->stale_tail;
}

/* One background checkpoint (checkpointer thread). Holds write_mu only to rotate the WAL; the
 * frozen WAL is then flushed while writers append to the new one, and the result is published
 * under cache_mu alone. */
static CbtreeStatus bt_pager_checkpoint_background(BtPager *p) {
    BtWAL *b = p->wal_alt;
    cache_lock(p);
    bool frozen = p->wal_frozen != NULL;
    cache_unlock(p);
    /* Preallocate a fresh spare before taking write_mu (only this thread uses the spare). */
    if (!frozen && b->prealloc_chunk > 0 && b->prealloc_end < (int64_t)b->prealloc_chunk) {
        wal_ensure_prealloc(b, (int64_t)b->prealloc_chunk);
    }

    /* pthread mutexes are not fair: without this, a tight writer loop would keep re-taking
     * write_mu and starve the rotation (see db_write_lock). */
    atomic_store_explicit(&p->ckpt_lock_wait, true, memory_order_relaxed);
    pthread_mutex_lock(p->write_mu);
    pthread_mutex_lock(&p->ckpt_mu);
    atomic_store_explicit(&p->ckpt_lock_wait, false, memory_order_relaxed);
    pthread_cond_broadcast(&p->ckpt_cv);
    pthread_mutex_unlock(&p->ckpt_mu);
    if (wal_poisoned(p->wal)) {
        pthread_mutex_unlock(p->write_mu);
        return CBTREE_ERR_IO;
    }
    if (frozen) {
        /* A failed run left its frozen WAL: fold it into a synchronous checkpoint. */
        CbtreeStatus st = bt_pager_checkpoint(p);
        pthread_mutex_unlock(p->write_mu);
        return st;
    }
    if (!pager_ckpt_due(p)) {
        pthread_mutex_unlock(p->write_mu);
        return CBTREE_OK;
    }
    struct timespec ck0, ck1;
    clock_gettime(CLOCK_MONOTONIC, &ck0);
    CkptJob job = {.background = true};
    int ebr_slot = bt_ebr_enter(&p->ebr);
    CbtreeStatus st = pager_rotate_wal_locked(p, &job);
    if (st == CBTREE_OK) {
        pthread_mutex_lock(&p->ckpt_mu);
        p->ckpt_busy = true;
        pthread_mutex_unlock(&p->ckpt_mu);
    }
    pthread_mutex_unlock(p->write_mu);
    if (st != CBTREE_OK) {
        bt_ebr_exit(&p->ebr, ebr_slot);
        checkpoint_job_free(&job);
        metrics_record_error(&p->metrics, st, errno, "background checkpoint rotate");
        return st;
    }

    ckpt_test_hook(1);
    /* Frozen logical-dirty nodes may be replaced (and retired) by writers from now on: encode
     * ONLY those logical-dirty nodes into job.dw_buf while the guard keeps them alive, then exit
     * EBR immediately; checkpoint_flush() flushes WALF pages first before persisting <db>.dw. */
    st = checkpoint_build_dw_buf(p, &job);
    bt_ebr_exit(&p->ebr, ebr_slot);
    if (st == CBTREE_OK) st = checkpoint_flush(p, &job);
    if (st == CBTREE_OK) {
        cache_lock(p);
        atomic_store_explicit(&p->ckpt_epoch, job.meta.checkpoint_epoch, memory_order_relaxed);
        atomic_store_explicit(&p->ckpt_lsn, job.meta.checkpoint_lsn, memory_order_relaxed);
        pager_remap_db_locked(p);
        logical_dirty_drop_frozen(p);
        cache_shrink_locked(p, NULL);
        atomic_fetch_add_explicit(&p->src_seq, 1, memory_order_seq_cst); /* the frozen file is recycled */
        wal_clear_mem(b);
        __atomic_store_n(&p->wal_frozen, (BtWAL *)NULL, __ATOMIC_RELEASE);
        cache_unlock(p);
        ckpt_test_hook(3);
        checkpoint_finish(p, &job);
        pager_recycle_spare(p);
        clock_gettime(CLOCK_MONOTONIC, &ck1);
        uint64_t lat = (uint64_t)(ck1.tv_sec - ck0.tv_sec) * 1000000000ULL + (uint64_t)ck1.tv_nsec - (uint64_t)ck0.tv_nsec;
        atomic_fetch_add_explicit(&p->metrics.ckpt_count, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&p->metrics.ckpt_bg_count, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&p->metrics.ckpt_total_ns, lat, memory_order_relaxed);
    } else {
        metrics_record_error(&p->metrics, st, errno, "background checkpoint flush");
    }
    checkpoint_job_free(&job);

    pthread_mutex_lock(&p->ckpt_mu);
    p->ckpt_busy = false;
    pthread_cond_broadcast(&p->ckpt_cv);
    pthread_mutex_unlock(&p->ckpt_mu);
    return st;
}

static void *ckpt_thread_main(void *arg) {
    BtPager *p = (BtPager *)arg;
    pthread_mutex_lock(&p->ckpt_mu);
    for (;;) {
        while (!atomic_load_explicit(&p->ckpt_req, memory_order_relaxed) && !p->ckpt_stop) {
            pthread_cond_wait(&p->ckpt_cv, &p->ckpt_mu);
        }
        if (p->ckpt_stop) break;
        atomic_store_explicit(&p->ckpt_req, false, memory_order_relaxed);
        pthread_mutex_unlock(&p->ckpt_mu);
        CbtreeStatus bg_st = bt_pager_checkpoint_background(p);
        if (bg_st != CBTREE_OK) {
            metrics_record_error(&p->metrics, bg_st, errno, "background checkpoint");
        }
        pthread_mutex_lock(&p->ckpt_mu);
    }
    pthread_mutex_unlock(&p->ckpt_mu);
    return NULL;
}

static void pager_request_checkpoint(BtPager *p) {
    if (atomic_load_explicit(&p->ckpt_req, memory_order_relaxed)) return;
    pthread_mutex_lock(&p->ckpt_mu);
    atomic_store_explicit(&p->ckpt_req, true, memory_order_relaxed);
    pthread_cond_broadcast(&p->ckpt_cv);
    pthread_mutex_unlock(&p->ckpt_mu);
}

/* Auto-checkpoint after a commit (caller holds write_mu). Due checkpoints go to the background
 * checkpointer; one runs here (setting *out_done: the commit is then durable) only without that
 * thread, or as backpressure: the No-Steal dirty set reached 3/4 of the cache, or the WAL keeps
 * growing while the checkpointer is busy or cannot get write_mu. */
static CbtreeStatus pager_auto_checkpoint(BtPager *p, bool *out_done) {
    *out_done = false;
    int lim = p->opts.auto_checkpoint_frames;
    uint32_t frames = p->wal->committed_frames;
    size_t dirty = p->logical_dirty_count;
    size_t cap = p->cache.cap;
    bool frames_due = lim > 0 && (int)frames >= lim;
    if (CBTREE_LIKELY(!frames_due && dirty * 2 < cap)) return CBTREE_OK;
    bool dirty_full = dirty * 4 >= cap * 3;
    if (p->ckpt_thread_on && !dirty_full &&
        !(frames_due && (frames >= 4U * (uint32_t)lim || (frames >= 2U * (uint32_t)lim && pager_ckpt_busy(p))))) {
        if (pager_ckpt_due(p)) pager_request_checkpoint(p);
        return CBTREE_OK;
    }
    if (!frames_due && !dirty_full) return CBTREE_OK;
    *out_done = true;
    return bt_pager_checkpoint(p);
}

static int64_t bt_pager_db_file_size(const BtPager *p) {
    if (!p || p->db_fd < 0) return 0;
    struct stat st;
    if (fstat(p->db_fd, &st) != 0) return (int64_t)(p->meta.page_count * (uint64_t)p->page_size);
    return (int64_t)st.st_size;
}

/* ==================== 16B-Slot Transaction Page Pool ==================== */

static CbtreeStatus bt_tx_state_init(BtTxState *ts, BtPager *pager) {
    ts->pager = pager;
    ts->meta = pager->meta;
    if (pager && !pager->tx_scratch_in_use && pager->tx_scratch_slots != NULL) {
        pager->tx_scratch_in_use = true;
        ts->slots = pager->tx_scratch_slots;
        ts->slot_cap = pager->tx_scratch_cap;
        ts->used_pos = pager->tx_scratch_used;
        ts->used_cap = pager->tx_scratch_used_cap;
        ts->uses_pager_scratch = true;
    } else {
        memset(ts->inline_slots, 0, sizeof(ts->inline_slots));
        ts->slots = ts->inline_slots;
        ts->slot_cap = sizeof(ts->inline_slots) / sizeof(ts->inline_slots[0]);
        ts->used_pos = ts->inline_used;
        ts->used_cap = sizeof(ts->inline_used) / sizeof(ts->inline_used[0]);
        ts->uses_pager_scratch = false;
    }
    ts->slot_count = 0;
    ts->has_op = false;
    ts->slots_on_heap = false;
    ts->borrow_overflow_vals = false;
    ts->freed_ids = NULL;
    ts->freed_len = 0;
    ts->freed_cap = 0;
    ts->blocked_free_head = 0;
    ts->logical_ready = NULL;
    ts->logical_ready_len = 0;
    return CBTREE_OK;
}

static void bt_tx_state_destroy(BtTxState *ts) {
    if (!ts) return;
    for (size_t k = 0; k < ts->slot_count; k++) {
        uint32_t idx = ts->used_pos[k];
        if (ts->slots[idx].node) {
            bt_node_free(ts->slots[idx].node);
        }
        ts->slots[idx].id = 0;
        ts->slots[idx].node = NULL;
    }
    if (ts->uses_pager_scratch && ts->pager) {
        ts->pager->tx_scratch_in_use = false;
    } else if (ts->slots_on_heap) {
        free(ts->slots);
        free(ts->used_pos);
    }
    free(ts->freed_ids);
    ts->freed_ids = NULL;
    ts->freed_len = 0;
    ts->freed_cap = 0;
    for (size_t i = 0; i < ts->logical_ready_len; i++) bt_node_free(ts->logical_ready[i]);
    free(ts->logical_ready);
    ts->logical_ready = NULL;
    ts->logical_ready_len = 0;
    ts->slots = NULL;
    ts->used_pos = NULL;
    ts->slot_cap = 0;
    ts->used_cap = 0;
    ts->slot_count = 0;
    ts->has_op = false;
    ts->slots_on_heap = false;
    ts->uses_pager_scratch = false;
    ts->borrow_overflow_vals = false;
}

static CbtreeStatus tx_slots_grow(BtTxState *ts, size_t new_cap) {
    BtTxSlot *ns = bt_calloc_aligned64(new_cap * sizeof(BtTxSlot));
    if (!ns) return CBTREE_ERR_NOMEM;
    uint32_t *nu = malloc(new_cap * sizeof(uint32_t));
    if (!nu) {
        free(ns);
        return CBTREE_ERR_NOMEM;
    }
    size_t mask = new_cap - 1;
    size_t ncnt = 0;
    for (size_t k = 0; k < ts->slot_count; k++) {
        BtTxSlot s = ts->slots[ts->used_pos[k]];
        if (s.node) {
            size_t pos = hash_u64(s.id) & mask;
            while (ns[pos].node) pos = (pos + 1) & mask;
            ns[pos] = s;
            nu[ncnt++] = (uint32_t)pos;
        }
    }
    BtPager *p = ts->pager;
    if (p && new_cap <= 65536U && (ts->uses_pager_scratch || !p->tx_scratch_in_use)) {
        if (ts->uses_pager_scratch) {
            free(p->tx_scratch_slots);
            free(p->tx_scratch_used);
        } else if (ts->slots_on_heap) {
            free(ts->slots);
            free(ts->used_pos);
        } else {
            free(p->tx_scratch_slots);
            free(p->tx_scratch_used);
        }
        p->tx_scratch_slots = ns;
        p->tx_scratch_cap = new_cap;
        p->tx_scratch_used = nu;
        p->tx_scratch_used_cap = new_cap;
        p->tx_scratch_in_use = true;
        ts->uses_pager_scratch = true;
        ts->slots_on_heap = false;
    } else {
        if (ts->uses_pager_scratch && p) {
            /* Clear borrowed scratch slots before releasing it to heap-owned larger table. */
            for (size_t k = 0; k < ts->slot_count; k++) {
                uint32_t idx = ts->used_pos[k];
                ts->slots[idx].id = 0;
                ts->slots[idx].node = NULL;
            }
            p->tx_scratch_in_use = false;
            ts->uses_pager_scratch = false;
        } else if (ts->slots_on_heap) {
            free(ts->slots);
            free(ts->used_pos);
        }
        ts->slots_on_heap = true;
    }
    ts->slots = ns;
    ts->slot_cap = new_cap;
    ts->used_pos = nu;
    ts->used_cap = new_cap;
    ts->slot_count = ncnt;
    return CBTREE_OK;
}

static inline BtTxSlot *tx_slot_find(BtTxState *ts, CbtreePageID id) {
    if (ts->slot_cap == 0 || ts->slot_count == 0) return NULL;
    size_t mask = ts->slot_cap - 1;
    size_t pos = hash_u64(id) & mask;
    while (ts->slots[pos].node) {
        if (ts->slots[pos].id == id) return &ts->slots[pos];
        pos = (pos + 1) & mask;
    }
    return NULL;
}

static CbtreeStatus tx_slot_put(BtTxState *ts, CbtreePageID id, BtNode *node, bool dirty) {
    if (ts->slot_cap == 0) {
        CbtreeStatus st = tx_slots_grow(ts, 64);
        if (st != CBTREE_OK) {
            bt_node_free(node);
            return st;
        }
    } else if ((ts->slot_count + 1) * 10 >= ts->slot_cap * 6) {
        CbtreeStatus st = tx_slots_grow(ts, ts->slot_cap * 2);
        if (st != CBTREE_OK) {
            bt_node_free(node);
            return st;
        }
    }

    if (dirty) {
        node->is_dirty = 1;
        ts->has_op = true;
    }

    size_t mask = ts->slot_cap - 1;
    size_t pos = hash_u64(id) & mask;
    while (ts->slots[pos].node) {
        if (ts->slots[pos].id == id) {
            if (ts->slots[pos].node != node) {
                bt_node_free(ts->slots[pos].node);
                ts->slots[pos].node = node;
            }
            if (dirty) ts->slots[pos].node->is_dirty = 1;
            return CBTREE_OK;
        }
        pos = (pos + 1) & mask;
    }

    ts->slots[pos] = (BtTxSlot){.id = id, .node = node};
    ts->used_pos[ts->slot_count++] = (uint32_t)pos;
    return CBTREE_OK;
}

static CbtreeStatus bt_tx_state_peek_node(BtTxState *ts, CbtreePageID id, const BtNode **out_node) {
    BtTxSlot *slot = tx_slot_find(ts, id);
    if (slot) {
        *out_node = slot->node;
        return CBTREE_OK;
    }
    return bt_pager_pin_node(ts->pager, id, out_node);
}

static CbtreeStatus bt_tx_state_get_node(BtTxState *ts, CbtreePageID id, BtNode **out_node) {
    BtTxSlot *slot = tx_slot_find(ts, id);
    if (slot) {
        *out_node = slot->node;
        return CBTREE_OK;
    }
    BtNode *loaded = NULL;
    CbtreeStatus st = bt_pager_read_node_mutable(ts->pager, id, &loaded);
    if (st != CBTREE_OK) return st;

    st = tx_slot_put(ts, id, loaded, false);
    if (st != CBTREE_OK) return st;
    *out_node = loaded;
    return CBTREE_OK;
}

static CbtreeStatus bt_tx_state_mark_dirty(BtTxState *ts, CbtreePageID id) {
    BtTxSlot *slot = tx_slot_find(ts, id);
    if (!slot) return CBTREE_ERR_CORRUPT_PAGE;
    slot->node->is_dirty = 1;
    ts->has_op = true;
    return CBTREE_OK;
}

/* Reads `prev_page` of a CBTREE_PAGE_FREE page without decoding/inserting it into the hot LRU cache. */
static CbtreeStatus pager_read_free_prev(BtPager *p, CbtreePageID id, CbtreePageID *out_prev) {
    if (id == CBTREE_META_PAGE_ID) return CBTREE_ERR_CORRUPT_PAGE;
    size_t ps = p->page_size;
    int64_t packed = 0;
    cache_lock(p);
    /* Logical WAL deletes keep freed pages as logical-dirty FREE nodes in cache (no WALF frame). */
    BtCacheNode *cn = cache_find(&p->cache, id);
    if (cn && cn->node) {
        if (cn->node->type != CBTREE_PAGE_FREE) {
            cache_unlock(p);
            return CBTREE_ERR_CORRUPT_PAGE;
        }
        *out_prev = cn->node->prev_page;
        cache_unlock(p);
        return CBTREE_OK;
    }
    const BtWAL *src_wal = pager_wal_lookup(p, id, &packed);
    bool in_wal = src_wal != NULL;
    int wal_fd = in_wal ? src_wal->fd : -1;
    const BtMap *map = atomic_load_explicit(&p->db_map, memory_order_relaxed);
    uint64_t seq0 = atomic_load_explicit(&p->src_seq, memory_order_relaxed);
    cache_unlock(p);

    if (!in_wal && map && id < map->len / ps) {
        const uint8_t *pg = map->base + (size_t)(id * (uint64_t)ps);
        if ((BtPageType)pg[0] == CBTREE_PAGE_FREE && page_verify(pg, (uint32_t)ps)) {
            CbtreePageID prev = bt_get_u64(pg + 8);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wtsan"
#endif
            atomic_thread_fence(memory_order_acquire);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
            if (CBTREE_LIKELY(atomic_load_explicit(&p->src_seq, memory_order_relaxed) == seq0)) {
                *out_prev = prev;
                return CBTREE_OK;
            }
        }
    }

    alignas(64) uint8_t stack_raw[4096];
    uint8_t *raw = (ps <= sizeof(stack_raw)) ? stack_raw : bt_alloc_aligned64(ps);
    if (!raw) return CBTREE_ERR_NOMEM;
    bool ok = false;
    if (in_wal) {
        int64_t off = wal_unpack_off(packed);
        uint32_t plen = wal_unpack_len(packed, (uint32_t)ps);
        if (bt_pread_full(wal_fd, raw, plen, (off_t)off) == (ssize_t)plen) {
            if (plen < ps) memset(raw + plen, 0, ps - plen);
            if ((BtPageType)raw[0] == CBTREE_PAGE_FREE && page_verify(raw, (uint32_t)ps) &&
                atomic_load_explicit(&p->src_seq, memory_order_acquire) == seq0) {
                *out_prev = bt_get_u64(raw + 8);
                ok = true;
            }
        }
    }
    CbtreeStatus st = CBTREE_OK;
    if (!ok) {
        cache_lock(p);
        st = pager_read_raw_page(p, id, raw);
        cache_unlock(p);
        if (st == CBTREE_OK) {
            if (!page_verify(raw, (uint32_t)ps) || (BtPageType)raw[0] != CBTREE_PAGE_FREE) {
                st = CBTREE_ERR_CORRUPT_PAGE;
            } else {
                *out_prev = bt_get_u64(raw + 8);
            }
        }
    }
    if (raw != stack_raw) free(raw);
    return st;
}

static CbtreeStatus bt_tx_state_alloc_page_id(BtTxState *ts, CbtreePageID *out_id) {
    CbtreePageID id = 0;
    CbtreePageID head = ts->meta.free_list_head;
    if (head != 0 && head != ts->blocked_free_head) {
        /* Reuse the free-list head only if it was not freed by this tx (its old contents may still
         * be referenced by published nodes) and its quarantine grace period has elapsed. */
        bool freed_here = false;
        for (size_t i = 0; i < ts->freed_len; i++) {
            if (ts->freed_ids[i] == head) {
                freed_here = true;
                break;
            }
        }
        if (freed_here || pager_pid_is_quarantined(ts->pager, head)) {
            ts->blocked_free_head = head;
        }
    }
    if (head != 0 && head != ts->blocked_free_head) {
        id = head;
        BtTxSlot *staged = tx_slot_find(ts, id);
        if (staged && staged->node) {
            if (staged->node->type != CBTREE_PAGE_FREE) return CBTREE_ERR_CORRUPT_PAGE;
            ts->meta.free_list_head = staged->node->prev_page;
        } else {
            CbtreePageID next_free = 0;
            CbtreeStatus st = pager_read_free_prev(ts->pager, id, &next_free);
            if (st != CBTREE_OK) return st;
            ts->meta.free_list_head = next_free;
        }
        if (ts->meta.free_page_count > 0) ts->meta.free_page_count--;
    } else {
        id = ts->meta.page_count;
        ts->meta.page_count++;
    }
    *out_id = id;
    return CBTREE_OK;
}

static CbtreeStatus bt_tx_state_alloc_page(BtTxState *ts, BtPageType type, BtNode **out_node) {
    CbtreePageID id = 0;
    CbtreeStatus st = bt_tx_state_alloc_page_id(ts, &id);
    if (st != CBTREE_OK) return st;

    BtNode *n = bt_node_new(id, type);
    if (!n) return CBTREE_ERR_NOMEM;
    st = tx_slot_put(ts, id, n, true);
    if (st != CBTREE_OK) return st;
    *out_node = n;
    return CBTREE_OK;
}

static CbtreeStatus bt_tx_state_free_page(BtTxState *ts, CbtreePageID id) {
    /* Record the ID; it is quarantined for 3 EBR epochs only once the commit publishes (see
     * pager_publish_done_locked), so lock-free readers never observe ABA reuse. */
    if (ts->freed_len == ts->freed_cap) {
        size_t ncap = ts->freed_cap == 0 ? 16 : ts->freed_cap * 2;
        CbtreePageID *nf = realloc(ts->freed_ids, ncap * sizeof(CbtreePageID));
        if (!nf) return CBTREE_ERR_NOMEM;
        ts->freed_ids = nf;
        ts->freed_cap = ncap;
    }
    ts->freed_ids[ts->freed_len++] = id;
    BtNode *fn = bt_node_new(id, CBTREE_PAGE_FREE);
    if (!fn) return CBTREE_ERR_NOMEM;
    fn->prev_page = ts->meta.free_list_head;
    ts->meta.free_list_head = id;
    ts->meta.free_page_count++;
    return tx_slot_put(ts, id, fn, true);
}

static int cmp_tx_slot_ptr(const void *a, const void *b) {
    const BtTxSlot *sa = *(const BtTxSlot *const *)a;
    const BtTxSlot *sb = *(const BtTxSlot *const *)b;
    if (sa->id < sb->id) return -1;
    if (sa->id > sb->id) return 1;
    return 0;
}

static CbtreeStatus bt_tx_state_commit(BtTxState *ts, CbtreeOpType op, uint64_t *out_sync_lsn) {
    if (out_sync_lsn) *out_sync_lsn = 0;
    if (!ts->has_op) return CBTREE_OK;
    BtPager *p = ts->pager;

    size_t dirty_count = 0;
    for (size_t k = 0; k < ts->slot_count; k++) {
        BtTxSlot *s = &ts->slots[ts->used_pos[k]];
        if (s->node && s->node->is_dirty) dirty_count++;
    }

    BtTxSlot *stack_slots[16];
    BtTxSlot **dirty_slots = NULL;
    if (dirty_count > 0) {
        dirty_slots = dirty_count <= 16 ? stack_slots : malloc(dirty_count * sizeof(BtTxSlot *));
        if (!dirty_slots) return CBTREE_ERR_NOMEM;
        size_t j = 0;
        for (size_t k = 0; k < ts->slot_count; k++) {
            BtTxSlot *s = &ts->slots[ts->used_pos[k]];
            if (s->node && s->node->is_dirty) {
                dirty_slots[j++] = s;
            }
        }
        if (dirty_count > 1) {
            qsort(dirty_slots, dirty_count, sizeof(BtTxSlot *), cmp_tx_slot_ptr);
        }
    }

    size_t total_frames = dirty_count + 1;
    size_t max_bytes = dirty_count * ((size_t)CBTREE_WAL_FRAME_HEADER_SIZE + (size_t)p->page_size) +
                       (size_t)CBTREE_WAL_FRAME_HEADER_SIZE + (size_t)CBTREE_META_ENCODED_SIZE;
    uint8_t *wal_buf = NULL;
    CbtreeStatus st = bt_wal_prepare_txn_bytes(p->wal, max_bytes, &wal_buf);
    if (st != CBTREE_OK) {
        if (dirty_slots && dirty_slots != stack_slots) free(dirty_slots);
        return st;
    }

    CbtreePageID stack_pids[17];
    uint32_t stack_plens[17];
    uint64_t stack_pstates[17];
    CbtreePageID *page_ids = total_frames <= 17 ? stack_pids : malloc(total_frames * sizeof(CbtreePageID));
    uint32_t *payload_lens = total_frames <= 17 ? stack_plens : malloc(total_frames * sizeof(uint32_t));
    uint64_t *payload_states = total_frames <= 17 ? stack_pstates : malloc(total_frames * sizeof(uint64_t));
    if (!page_ids || !payload_lens || !payload_states) {
        if (page_ids && page_ids != stack_pids) free(page_ids);
        if (payload_lens && payload_lens != stack_plens) free(payload_lens);
        if (payload_states && payload_states != stack_pstates) free(payload_states);
        if (dirty_slots && dirty_slots != stack_slots) free(dirty_slots);
        return CBTREE_ERR_NOMEM;
    }

    /* Zero-copy compact encode directly into WAL buffer (no trailing zeros written!). */
    size_t wal_pos = 0;
    for (size_t i = 0; i < dirty_count; i++) {
        BtTxSlot *slot = dirty_slots[i];
        uint8_t *dest = wal_buf + wal_pos + CBTREE_WAL_FRAME_HEADER_SIZE;
        uint32_t used_len = 0;
        st = bt_node_encode_state(slot->node, p->page_size, dest, &used_len, &payload_states[i]);
        if (st != CBTREE_OK) break;
        page_ids[i] = slot->id;
        payload_lens[i] = used_len;
        wal_pos += (size_t)CBTREE_WAL_FRAME_HEADER_SIZE + (size_t)used_len;
    }

    if (st == CBTREE_OK) {
        ts->meta.last_lsn++;
        uint8_t *meta_dest = wal_buf + wal_pos + CBTREE_WAL_FRAME_HEADER_SIZE;
        bt_meta_encode_compact(&ts->meta, meta_dest);
        page_ids[dirty_count] = CBTREE_META_PAGE_ID;
        payload_lens[dirty_count] = CBTREE_META_ENCODED_SIZE;
        payload_states[dirty_count] = 0;

        /* The frames are written without cache_mu; the WAL index update and the cache publish
         * share ONE cache_mu critical section: lock-free readers must never observe freed pages
         * (FREE images in the WAL index) while the old leaf that references them is still the
         * published version. */
        /* Defer fdatasync outside write_mu for group commit (unless out_sync_lsn is NULL). */
        bool sync_now = (!p->opts.disable_sync && out_sync_lsn == NULL);
        int64_t wal_start = 0;
        st = bt_wal_write_txn(p->wal, ts->meta.last_lsn, op, page_ids, payload_lens, payload_states, total_frames,
                              sync_now, &p->cache_mu, &p->cache_seq, &wal_start);
        if (st == CBTREE_OK) {
            cache_lock(p);
            bt_wal_index_txn(p->wal, page_ids, payload_lens, total_frames, wal_start);
        }
    }

    if (page_ids != stack_pids) free(page_ids);
    if (payload_lens != stack_plens) free(payload_lens);
    if (payload_states != stack_pstates) free(payload_states);

    if (st != CBTREE_OK) {
        if (dirty_slots && dirty_slots != stack_slots) free(dirty_slots);
        return st;
    }

    /* Publish committed state into pager memory and LRU cache (still under cache_mu).
     * Replaced/evicted nodes are deferred via EBR for lock-free concurrent readers. */
    p->meta = ts->meta;
    if (atomic_load_explicit(&p->root_cache_id, memory_order_relaxed) != p->meta.root_page_id) {
        atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
        atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
    }
    for (size_t i = 0; i < dirty_count; i++) {
        BtTxSlot *slot = dirty_slots[i];
        CbtreePageID pid = slot->id;
        /* Overflow and FREE pages bypass the hot index LRU cache; evict any stale cached entry. */
        if (slot->node->type == CBTREE_PAGE_OVERFLOW || slot->node->type == CBTREE_PAGE_FREE) {
            cache_evict_if_present(p, pid);
            continue;
        }
        BtNode *to_cache = NULL;
        if (slot->node->is_flat && slot->node->uses_arena && slot->node->has_heap_ptrs == 0) {
            to_cache = slot->node;
            to_cache->is_dirty = 0;
            slot->node = NULL;
        } else {
            to_cache = bt_node_clone_compact_ex(slot->node,
                                                p->opts.leaf_slot_headroom,
                                                p->opts.leaf_arena_headroom);
        }
        if (to_cache) {
            /* The batch path may stash an integer parent-ID hint in swizzle_parent; a node
             * entering the cache never has a valid back-link yet. */
            to_cache->swizzle_parent = NULL;
            to_cache->swizzle_parent_idx = 0;
            CbtreePageID evicted = 0;
            BtNode *inserted = cache_put_owned(p, pid, to_cache, &evicted);
            if (evicted != 0 && evicted == atomic_load_explicit(&p->root_cache_id, memory_order_relaxed)) {
                atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
                atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
            }
            if (pid == p->meta.root_page_id) {
                atomic_store_explicit(&p->root_cache_id, pid, memory_order_relaxed);
                atomic_store_explicit(&p->root_cache_node, inserted, memory_order_release);
            }
        } else {
            /* OOM: the WAL already holds the new image, so drop the stale cached version and let
             * readers reload the page from the WAL. */
            if (atomic_load_explicit(&p->root_cache_id, memory_order_relaxed) == pid) {
                atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
                atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
            }
            cache_evict_if_present(p, pid);
        }
    }
    pager_publish_done_locked(p, ts);
    cache_unlock(p);
    if (dirty_slots && dirty_slots != stack_slots) free(dirty_slots);

    bool ckpt_done = false;
    st = pager_auto_checkpoint(p, &ckpt_done);
    if (st == CBTREE_OK && !ckpt_done && out_sync_lsn && !p->opts.disable_sync) {
        *out_sync_lsn = ts->meta.last_lsn;
    }
    return st;
}

static inline bool tx_node_cache_ready(const BtNode *n) {
    return n->is_flat && n->uses_arena && n->has_heap_ptrs == 0;
}

/* Does every allocation the logical publish needs BEFORE the WALL record is appended, so an OOM
 * fails the batch with nothing logged or published: cache-ready copies of non-flat dirty nodes,
 * logical_dirty capacity, and cache entries for a No-Steal over-commit.
 * When `lock_cache` is false, caller already holds cache_mu (e.g. merged with new_dirty check). */
static CbtreeStatus bt_tx_state_prepare_logical_ex(BtTxState *ts, bool lock_cache) {
    BtPager *p = ts->pager;
    size_t n = 0;
    size_t n_nonflat = 0;
    for (size_t k = 0; k < ts->slot_count; k++) {
        BtNode *node = ts->slots[ts->used_pos[k]].node;
        if (node && node->is_dirty) {
            n++;
            if (!tx_node_cache_ready(node)) n_nonflat++;
        }
    }
    if (n_nonflat > 0) {
        ts->logical_ready = calloc(n_nonflat, sizeof(BtNode *));
        if (!ts->logical_ready) return CBTREE_ERR_NOMEM;
        ts->logical_ready_len = n_nonflat;
        size_t j = 0;
        for (size_t k = 0; k < ts->slot_count; k++) {
            BtNode *node = ts->slots[ts->used_pos[k]].node;
            if (!node || !node->is_dirty || tx_node_cache_ready(node)) continue;
            ts->logical_ready[j] = bt_node_clone_compact_ex(node, p->opts.leaf_slot_headroom,
                                                            p->opts.leaf_arena_headroom);
            if (!ts->logical_ready[j]) return CBTREE_ERR_NOMEM;
            j++;
        }
    }

    if (lock_cache) cache_lock(p);
    CbtreeStatus st = logical_dirty_reserve(p, n);
    /* If every resident page could end up dirty, pre-allocate the over-commit entries too. */
    BtPageCache *c = &p->cache;
    size_t dirty_after = p->logical_dirty_count + n;
    /* The publish needs dirty_after - count free entries (the first cap - count of them just fill
     * the cache). Over-commit entries go back to the free list, so add only the shortfall: a long
     * over-committed stretch must not grow the list on every batch. */
    size_t extra = dirty_after > c->cap ? dirty_after - c->count : 0;
    for (BtCacheNode *fe = c->free_head; fe && extra > 0; fe = fe->hash_next) extra--;
    for (; st == CBTREE_OK && extra > 0; extra--) {
        BtCacheNode *cn = bt_calloc_aligned64(sizeof(BtCacheNode));
        if (!cn) {
            st = CBTREE_ERR_NOMEM;
            break;
        }
        cn->hash_next = c->free_head;
        c->free_head = cn;
    }
    if (lock_cache) cache_unlock(p);
    return st;
}

static CbtreeStatus bt_tx_state_prepare_logical(BtTxState *ts) {
    return bt_tx_state_prepare_logical_ex(ts, true);
}

/* Publishes dirty pages from a Logical WAL batch directly into LRU cache + logical_dirty set
 * and re-swizzles parent->swizzled[cidx] in O(1) when hinted via swizzle_parent. Requires a
 * successful bt_tx_state_prepare_logical() and then cannot fail. */
static CbtreeStatus bt_tx_state_publish_logical(BtTxState *ts, uint64_t lsn) {
    BtPager *p = ts->pager;
    ts->meta.last_lsn = lsn;
    size_t ready_idx = 0;

    cache_lock(p);
    p->meta = ts->meta;
    if (atomic_load_explicit(&p->root_cache_id, memory_order_relaxed) != p->meta.root_page_id) {
        atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
        atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
    }
    for (size_t k = 0; k < ts->slot_count; k++) {
        BtTxSlot *slot = &ts->slots[ts->used_pos[k]];
        if (!slot->node || !slot->node->is_dirty) continue;
        CbtreePageID pid = slot->id;
        CbtreePageID hint_parent_id = (CbtreePageID)(uintptr_t)slot->node->swizzle_parent;
        uint32_t hint_cidx = slot->node->swizzle_parent_idx;
        slot->node->swizzle_parent = NULL;
        slot->node->swizzle_parent_idx = 0;

        BtNode *to_cache = NULL;
        if (tx_node_cache_ready(slot->node)) {
            to_cache = slot->node;
            to_cache->is_dirty = 0;
            slot->node = NULL;
        } else if (ready_idx < ts->logical_ready_len) {
            to_cache = ts->logical_ready[ready_idx];
            ts->logical_ready[ready_idx] = NULL;
            ready_idx++;
        }
        if (to_cache) {
            CbtreePageID evicted = 0;
            BtNode *inserted = cache_put_owned(p, pid, to_cache, &evicted);
            if (pid == p->meta.root_page_id) {
                atomic_store_explicit(&p->root_cache_id, pid, memory_order_relaxed);
                atomic_store_explicit(&p->root_cache_node, inserted, memory_order_release);
            } else if (!p->opts.disable_pointer_swizzling && hint_parent_id != 0 &&
                       p->cache.cap >= 2 && inserted->swizzle_parent == NULL) {
                BtCacheNode *pcn = cache_find(&p->cache, hint_parent_id);
                if (pcn && pcn->node && pcn->node->swizzled &&
                    hint_cidx <= pcn->node->count && pcn->node->children[hint_cidx] == pid) {
                    inserted->swizzle_parent = pcn->node;
                    inserted->swizzle_parent_idx = hint_cidx;
                    atomic_store_explicit(&pcn->node->swizzled[hint_cidx],
                                          inserted, memory_order_release);
                }
            }
            (void)logical_dirty_add(p, pid); /* capacity reserved by prepare: cannot fail */
        }
    }
    pager_publish_done_locked(p, ts);
    cache_unlock(p);
    return CBTREE_OK;
}

/* ==================== Section 6: B+Tree Engine, Overflow Pages & Public API ==================== */



/* A cbtree_put waiting to be run by whichever writer holds write_mu (see cbtree_put). Lives on
 * the caller's stack until `done` is set. */
typedef struct PutReq {
    const void *key;
    size_t key_len;
    const void *val;
    size_t val_len;
    CbtreeStatus st;
    uint64_t sync_lsn;
    bool route_batch;
    _Atomic int done;
    struct PutReq *next;
} PutReq;

struct CbtreeDB {
    BtPager *pager;
    _Atomic bool tx_active;
    /* write_mu and put_q get cache lines of their own: waiting writers retry trylock / CAS on
     * them, which must not evict the fields the lock holder reads on every put. */
    alignas(64) pthread_mutex_t write_mu;
    alignas(64) _Atomic(PutReq *) put_q; /* durable puts queued for combining (LIFO stack) */
    alignas(64) char put_q_pad_end_;
    pthread_mutex_t put_mu;  /* parks waiters of queued puts (never held with write_mu waits) */
    pthread_cond_t put_cv;   /* broadcast after each combining round and unlock */
};

/* Takes write_mu for an API call, first deferring to a background checkpointer that is waiting for
 * it to rotate the WAL. */
static inline void db_write_lock(CbtreeDB *db) {
    BtPager *p = db->pager;
    if (CBTREE_UNLIKELY(atomic_load_explicit(&p->ckpt_lock_wait, memory_order_relaxed))) {
        pthread_mutex_lock(&p->ckpt_mu);
        while (atomic_load_explicit(&p->ckpt_lock_wait, memory_order_relaxed)) {
            pthread_cond_wait(&p->ckpt_cv, &p->ckpt_mu);
        }
        pthread_mutex_unlock(&p->ckpt_mu);
    }
    pthread_mutex_lock(&db->write_mu);
}

/* Entry check for every mutating API: read-only handles and fail-stopped (poisoned) handles. */
static inline CbtreeStatus db_check_writable(const CbtreeDB *db) {
    if (db->pager->opts.read_only) return CBTREE_ERR_READ_ONLY;
    if (wal_poisoned(db->pager->wal)) return CBTREE_ERR_IO;
    return CBTREE_OK;
}

struct CbtreeTx {
    CbtreeDB *db;
    BtTxState ts;
    bool finished;
    /* Logical-dirty pages existed at begin: the tx records its puts/deletes in `log` so commit can
     * append them as one logical WALL record instead of a checkpoint (physical WALF must not follow
     * WALL in one epoch). NULL otherwise, or once recording failed / was bypassed. */
    struct CbtreeWriteBatch *log;
    /* First error of a put/delete that may have changed the tx's staged pages partway (e.g. an
     * old overflow chain freed before an allocation failed): the tx can no longer commit. */
    CbtreeStatus failed;
    uint64_t writes; /* put/delete calls past argument checks (see tx_scan_run) */
};

typedef struct {
    CbtreePageID node_id;
    size_t child_idx;
} PathStep;

typedef struct {
    BtPager *pager;
    BtTxState *ts;
} ReadCtx;

static inline CbtreeStatus ctx_peek_node(ReadCtx *ctx, CbtreePageID id, const BtNode **out_node);

#define CBTREE_STR_HELPER(x) #x
#define CBTREE_STR(x) CBTREE_STR_HELPER(x)

const char *cbtree_version(void) {
    return CBTREE_STR(CBTREE_VERSION_MAJOR) "." CBTREE_STR(CBTREE_VERSION_MINOR) "." CBTREE_STR(CBTREE_VERSION_PATCH);
}

const char *cbtree_status_str(CbtreeStatus st) {
    switch (st) {
        case CBTREE_OK: return "ok";
        case CBTREE_ERR_NOT_FOUND: return "key not found";
        case CBTREE_ERR_KEY_EMPTY: return "key must not be empty";
        case CBTREE_ERR_KEY_TOO_LARGE: return "key exceeds maximum size for page";
        case CBTREE_ERR_VALUE_TOO_LARGE: return "key+value exceeds maximum entry size for page";
        case CBTREE_ERR_CORRUPT_META: return "meta page corrupted";
        case CBTREE_ERR_CORRUPT_PAGE: return "data page corrupted";
        case CBTREE_ERR_CORRUPT_WAL: return "wal corrupted";
        case CBTREE_ERR_PAGE_SIZE_MISMATCH: return "page size does not match existing database";
        case CBTREE_ERR_INVALID_ARG: return "invalid argument";
        case CBTREE_ERR_IO: return "I/O error";
        case CBTREE_ERR_NOMEM: return "out of memory";
        case CBTREE_ERR_TX_ACTIVE: return "transaction state conflict";
        case CBTREE_ERR_VERIFY: return "tree verification failed";
        case CBTREE_ERR_LOCKED: return "database file is locked by another process or handle";
        case CBTREE_ERR_READ_ONLY: return "database opened in read-only mode";
        case CBTREE_ERR_BUFFER_TOO_SMALL: return "output buffer too small for value";
        default: return "unknown error";
    }
}

CbtreeOptions cbtree_options_default(void) {
    CbtreeOptions o;
    memset(&o, 0, sizeof(o));
    o.page_size = 0; /* 4096 on create, auto-detect on reopen */
    o.cache_size = CBTREE_DEFAULT_CACHE_SIZE;
    o.auto_checkpoint_frames = CBTREE_DEFAULT_AUTO_CHECKPOINT;
    o.underflow_divisor = CBTREE_DEFAULT_UNDERFLOW_DIVISOR;
    o.leaf_slot_headroom = CBTREE_DEFAULT_LEAF_SLOT_HEADROOM;
    o.leaf_arena_headroom = CBTREE_DEFAULT_LEAF_ARENA_HEADROOM;
    o.ebr_reclaim_threshold = CBTREE_DEFAULT_EBR_RECLAIM_THRESH;
    return o;
}

const char *cbtree_op_str(CbtreeOpType op) {
    switch (op) {
        case CBTREE_OP_INIT: return "INIT";
        case CBTREE_OP_PUT: return "PUT";
        case CBTREE_OP_DELETE: return "DELETE";
        case CBTREE_OP_BATCH: return "BATCH";
        default: return "UNKNOWN";
    }
}

uint32_t cbtree_max_key_size(uint32_t page_size) {
    if (page_size <= CBTREE_PAGE_HEADER_SIZE) return 0;
    uint32_t p = page_size - CBTREE_PAGE_HEADER_SIZE;
    uint32_t limit = p / 4U;
    limit = limit > 16U ? limit - 16U : 1U;
    if (limit > CBTREE_MAX_KEY_LIMIT) limit = CBTREE_MAX_KEY_LIMIT;
    return limit;
}

uint32_t cbtree_max_leaf_record_size(uint32_t page_size) {
    if (page_size <= CBTREE_PAGE_HEADER_SIZE) return 0;
    return (page_size - CBTREE_PAGE_HEADER_SIZE) / 2U;
}

/* Validates key/value arguments for write paths. (NULL, 0) is accepted for empty values;
 * (NULL, >0) is rejected before any copy or WAL/tree mutation. */
static CbtreeStatus validate_kv(uint32_t page_size, const void *key, size_t key_len,
                                const void *val, size_t val_len) {
    if (!key || key_len == 0) return CBTREE_ERR_KEY_EMPTY;
    if (key_len > cbtree_max_key_size(page_size)) return CBTREE_ERR_KEY_TOO_LARGE;
    if (!val && val_len > 0) return CBTREE_ERR_INVALID_ARG;
    if (val_len > 0x3FFFFFFFU) return CBTREE_ERR_VALUE_TOO_LARGE; /* cap at 1 GiB */
    return CBTREE_OK;
}

static inline bool needs_overflow(uint32_t page_size, size_t key_len, size_t val_len) {
    return (CBTREE_LEAF_REC_HDR_SIZE + key_len + val_len > cbtree_max_leaf_record_size(page_size)) ||
           (val_len > CBTREE_VAL_LEN_MASK);
}

static CbtreeStatus alloc_overflow_chain(BtTxState *ts, const uint8_t *val, size_t val_len,
                                     uint8_t stub_out[CBTREE_OVERFLOW_STUB_SIZE]) {
    uint32_t chunk_cap = ts->pager->page_size - CBTREE_PAGE_HEADER_SIZE;
    CbtreePageID first_id = 0;
    BtNode *prev = NULL;
    size_t off = 0;

    while (off < val_len) {
        size_t take = val_len - off;
        if (take > chunk_cap) take = chunk_cap;

        CbtreePageID id = 0;
        CbtreeStatus st = bt_tx_state_alloc_page_id(ts, &id);
        if (st != CBTREE_OK) return st;

        BtNode *ov = NULL;
        if (ts->borrow_overflow_vals) {
            /* Caller guarantees `val` stays live until bt_tx_state_commit() finishes: zero copy! */
            ov = bt_calloc_aligned64(sizeof(BtNode));
            if (!ov) return CBTREE_ERR_NOMEM;
            ov->id = id;
            ov->type = CBTREE_PAGE_OVERFLOW;
            ov->is_flat = 1; /* bt_node_free() frees only `ov`, never touches borrowed `arena` */
            ov->arena = (uint8_t *)(val + off);
        } else {
            /* Single allocation for BtNode + payload (halves malloc/free churn). */
            ov = bt_alloc_aligned64(sizeof(BtNode) + take);
            if (!ov) return CBTREE_ERR_NOMEM;
            memset(ov, 0, sizeof(BtNode));
            ov->id = id;
            ov->type = CBTREE_PAGE_OVERFLOW;
            ov->is_flat = 1;
            ov->uses_arena = 1;
            ov->arena = (uint8_t *)(ov + 1);
            memcpy(ov->arena, val + off, take);
        }
        ov->arena_size = (uint32_t)take;
        ov->arena_cap = (uint32_t)take;
        ov->next_page = 0;

        st = tx_slot_put(ts, id, ov, true);
        if (st != CBTREE_OK) return st;

        if (!prev) {
            first_id = ov->id;
        } else {
            prev->next_page = ov->id;
        }
        prev = ov;
        off += take;
    }

    bt_put_u32(stub_out, (uint32_t)val_len);
    bt_put_u64(stub_out + 4, first_id);
    return CBTREE_OK;
}


/* Reads a physically contiguous run of an overflow chain (page k+1 follows page k on disk, none of
 * them in the WAL) with ONE lock-free pread and one cache_mu round-trip, instead of one of each per
 * page. Every page is verified exactly like bt_pager_read_overflow_page() does on its fast path.
 * Copies up to `out_cap` payload bytes into `out` (may be NULL) and returns the number of pages
 * consumed (0: nothing usable, the caller falls back to the per-page path, which also produces
 * the retry/corruption statuses), the payload bytes they hold, and the page that follows them. */
#define CBTREE_OVERFLOW_RUN_MAX 64
#define CBTREE_OVERFLOW_RUN_BYTES (256U * 1024U)
#define CBTREE_OVERFLOW_PAYLOAD(p) ((size_t)(p)->page_size - CBTREE_PAGE_HEADER_SIZE)
static size_t bt_pager_read_overflow_run(BtPager *p, CbtreePageID id, const BtNode *src, size_t max_pages,
                                         uint8_t *out, size_t out_cap,
                                         size_t *out_bytes, CbtreePageID *out_next) {
    size_t ps = p->page_size;
    size_t run_cap = CBTREE_OVERFLOW_RUN_BYTES / ps;
    if (run_cap > CBTREE_OVERFLOW_RUN_MAX) run_cap = CBTREE_OVERFLOW_RUN_MAX;
    if (max_pages > run_cap) max_pages = run_cap;
    if (max_pages < 2 || id == CBTREE_META_PAGE_ID) return 0;

    size_t n = 0;
    const BtMap *map = NULL;
    uint64_t seq0 = 0;
    bool got_opt = false;

    /* Optimistic lock-free lookup under cache_seq (zero cache_mu contention!). */
    for (int attempt = 0; attempt < 16; attempt++) {
        uint64_t s1 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
        if (s1 & 1) {
            CBTREE_CPU_RELAX();
            continue;
        }
        if (CBTREE_UNLIKELY(node_ids_stale(p, src))) return 0;
        size_t cnt = 0;
        if (__atomic_load_n(&p->wal->index_count, __ATOMIC_ACQUIRE) == 0 &&
            __atomic_load_n(&p->wal_frozen, __ATOMIC_ACQUIRE) == NULL) {
            cnt = max_pages;
        } else {
            int64_t packed = 0;
            int wfd = -1;
            while (cnt < max_pages && !pager_wal_lookup_racy(p, id + cnt, &packed, &wfd)) cnt++;
        }
        map = atomic_load_explicit(&p->db_map, memory_order_acquire);
        seq0 = atomic_load_explicit(&p->src_seq, memory_order_acquire);
        if (atomic_load_explicit(&p->cache_seq, memory_order_relaxed) == s1) {
            n = cnt;
            got_opt = true;
            break;
        }
    }

    if (CBTREE_UNLIKELY(!got_opt)) {
        pager_lock_cache(p);
        if (!node_ids_stale(p, src)) {
            int64_t packed = 0;
            while (n < max_pages && !pager_wal_lookup(p, id + n, &packed)) n++;
            map = atomic_load_explicit(&p->db_map, memory_order_relaxed);
            seq0 = atomic_load_explicit(&p->src_seq, memory_order_relaxed);
        }
        cache_unlock(p);
    }
    if (n < 2) return 0;

    /* Fast path: read contiguous run straight from db_map (zero pread syscall, zero malloc/free!). */
    if (map && id < map->len / ps) {
        size_t avail_pages = (map->len / ps) - (size_t)id;
        size_t m = n < avail_pages ? n : avail_pages;
        if (m >= 2) {
            const uint8_t *base = map->base + (size_t)(id * (uint64_t)ps);
            size_t used = 0, bytes = 0;
            CbtreePageID next = 0;
            while (used < m) {
                const uint8_t *pg = base + used * ps;
                uint16_t dlen = bt_get_u16(pg + 2);
                if ((BtPageType)pg[0] != CBTREE_PAGE_OVERFLOW || !overflow_page_id_matches(pg, id + used) ||
                    (uint32_t)dlen > ps - CBTREE_PAGE_HEADER_SIZE || !page_verify(pg, (uint32_t)ps)) {
                    break;
                }
                if (out && bytes < out_cap && dlen > 0) {
                    size_t copy_n = out_cap - bytes < dlen ? out_cap - bytes : dlen;
                    memcpy(out + bytes, pg + CBTREE_PAGE_HEADER_SIZE, copy_n);
                }
                bytes += dlen;
                next = bt_get_u64(pg + 8);
                used++;
                if (next != id + used) break; /* chain ends or leaves the contiguous run */
            }
            if (used > 0) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wtsan"
#endif
                atomic_thread_fence(memory_order_acquire);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
                if (CBTREE_LIKELY(atomic_load_explicit(&p->src_seq, memory_order_relaxed) == seq0 &&
                                  !node_ids_stale(p, src))) {
                    *out_bytes = bytes;
                    *out_next = next;
                    return used;
                }
            }
            return 0;
        }
    }

    /* Fallback (disable_mmap or past current map->len): stack buffer for small runs (<= 16 KiB). */
    alignas(64) uint8_t stack_raw[16384];
    size_t need_bytes = n * ps;
    uint8_t *raw = (need_bytes <= sizeof(stack_raw)) ? stack_raw : bt_alloc_aligned64(need_bytes);
    if (!raw) return 0;
    int fd = atomic_load_explicit(&p->db_fd, memory_order_acquire);
    ssize_t got = bt_pread_full(fd, raw, need_bytes, (off_t)(id * (uint64_t)ps));
    if (got < 0 || node_ids_stale(p, src)) {
        if (raw != stack_raw) free(raw);
        return 0;
    }
    if ((size_t)got < need_bytes) n = (size_t)got / ps;

    size_t used = 0, bytes = 0;
    CbtreePageID next = 0;
    while (used < n) {
        const uint8_t *pg = raw + used * ps;
        uint16_t dlen = bt_get_u16(pg + 2);
        if ((BtPageType)pg[0] != CBTREE_PAGE_OVERFLOW || !overflow_page_id_matches(pg, id + used) ||
            (uint32_t)dlen > ps - CBTREE_PAGE_HEADER_SIZE || !page_verify(pg, (uint32_t)ps)) {
            break;
        }
        if (out && bytes < out_cap && dlen > 0) {
            size_t copy_n = out_cap - bytes < dlen ? out_cap - bytes : dlen;
            memcpy(out + bytes, pg + CBTREE_PAGE_HEADER_SIZE, copy_n);
        }
        bytes += dlen;
        next = bt_get_u64(pg + 8);
        used++;
        if (next != id + used) break; /* chain ends or leaves the contiguous run */
    }
    if (raw != stack_raw) free(raw);
    if (used > 0 && CBTREE_UNLIKELY(atomic_load_explicit(&p->src_seq, memory_order_acquire) != seq0 ||
                                    node_ids_stale(p, src))) {
        return 0;
    }
    *out_bytes = bytes;
    *out_next = next;
    return used;
}

/* Frees the overflow chain of value stub `stub`. The pages are freed last to first, so the free
 * list hands them out first to last again: chains stay physically contiguous, and both reading
 * a value and freeing it later take one pread per contiguous run (bt_pager_read_overflow_run)
 * instead of a locked lookup, a pread and a CRC per page. */
static CbtreeStatus free_overflow_chain(BtTxState *ts, const uint8_t *stub) {
    BtPager *p = ts->pager;
    uint32_t total_len = bt_get_u32(stub);
    CbtreePageID cur = bt_get_u64(stub + 4);
    size_t chunk = CBTREE_OVERFLOW_PAYLOAD(p);
    size_t pages_left = ((size_t)total_len + chunk - 1) / chunk;
    const size_t pages_max = pages_left; /* alloc_overflow_chain writes exactly this many pages */
    CbtreePageID inline_ids[16];
    CbtreePageID *ids = inline_ids;
    size_t n = 0, cap = 16;
    CbtreeStatus st = CBTREE_OK;
    while (cur != 0) {
        CbtreePageID next = 0;
        size_t got = 0;
        BtTxSlot *staged = tx_slot_find(ts, cur);
        if (staged && staged->node) {
            if (staged->node->type != CBTREE_PAGE_OVERFLOW) {
                st = CBTREE_ERR_CORRUPT_PAGE;
                break;
            }
            next = staged->node->next_page;
        } else {
            size_t run_bytes = 0;
            got = bt_pager_read_overflow_run(p, cur, NULL, pages_left, NULL, 0, &run_bytes, &next);
            /* The run read db-file bytes: stop before any page this tx already staged (e.g. freed
             * it), whose db image is outdated; the walk then checks that page itself. */
            for (size_t k = 1; k < got; k++) {
                if (tx_slot_find(ts, cur + k)) {
                    got = k;
                    next = cur + k;
                    break;
                }
            }
            if (got == 0) {
                /* Read next_page via stack buffer without polluting the hot index LRU cache! */
                uint16_t dlen = 0;
                st = bt_pager_read_overflow_page(p, cur, NULL, NULL, 0, &dlen, &next);
                /* A FREE page in a chain we own (write_mu held) is corruption, not a reader retry. */
                if (st == (CbtreeStatus)CBTREE_INTERNAL_RETRY) st = CBTREE_ERR_CORRUPT_PAGE;
                if (st != CBTREE_OK) break;
            }
        }
        size_t take = got > 0 ? got : 1;
        if (n + take > pages_max) { /* longer than the stub says: a cycle or pages shared by values */
            st = CBTREE_ERR_CORRUPT_PAGE;
            break;
        }
        if (n + take > cap) {
            size_t ncap = cap * 2 > n + take ? cap * 2 : n + take;
            CbtreePageID *ni = malloc(ncap * sizeof(CbtreePageID));
            if (!ni) {
                st = CBTREE_ERR_NOMEM;
                break;
            }
            memcpy(ni, ids, n * sizeof(CbtreePageID));
            if (ids != inline_ids) free(ids);
            ids = ni;
            cap = ncap;
        }
        for (size_t k = 0; k < take; k++) ids[n++] = cur + k;
        pages_left = pages_left > take ? pages_left - take : 0;
        cur = next;
    }
    while (st == CBTREE_OK && n > 0) st = bt_tx_state_free_page(ts, ids[--n]);
    if (ids != inline_ids) free(ids);
    return st;
}

/* `src` is the leaf holding `stub` (see node_ids_stale). */
static CbtreeStatus read_overflow_alloc(ReadCtx *ctx, const uint8_t *stub, const BtNode *src,
                                    uint8_t **out_val, size_t *out_len) {
    uint32_t total_len = bt_get_u32(stub);
    CbtreePageID cur = bt_get_u64(stub + 4);

    uint8_t *buf = malloc((size_t)total_len + 1);
    if (!buf) return CBTREE_ERR_NOMEM;

    size_t off = 0;
    while (cur != 0) {
        if (ctx->ts) {
            const BtNode *ov = NULL;
            CbtreeStatus st = ctx_peek_node(ctx, cur, &ov);
            if (st != CBTREE_OK) {
                free(buf);
                return st;
            }
            if (ov->type != CBTREE_PAGE_OVERFLOW || off + ov->arena_size > total_len) {
                free(buf);
                return CBTREE_ERR_CORRUPT_PAGE;
            }
            if (ov->arena_size > 0) {
                memcpy(buf + off, ov->arena, ov->arena_size);
                off += ov->arena_size;
            }
            cur = ov->next_page;
        } else {
            size_t run_bytes = 0;
            CbtreePageID next = 0;
            size_t pages_left = (total_len - off + CBTREE_OVERFLOW_PAYLOAD(ctx->pager) - 1) /
                                CBTREE_OVERFLOW_PAYLOAD(ctx->pager);
            if (bt_pager_read_overflow_run(ctx->pager, cur, src, pages_left, buf + off, total_len - off,
                                           &run_bytes, &next) > 0) {
                if (off + run_bytes > total_len) {
                    free(buf);
                    return CBTREE_ERR_CORRUPT_PAGE;
                }
                off += run_bytes;
                cur = next;
                continue;
            }
            uint16_t dlen = 0;
            CbtreeStatus st = bt_pager_read_overflow_page(ctx->pager, cur, src,
                                                      buf + off, total_len - off,
                                                      &dlen, &next);
            if (st != CBTREE_OK) {
                free(buf);
                return st;
            }
            if (off + dlen > total_len) {
                free(buf);
                return CBTREE_ERR_CORRUPT_PAGE;
            }
            off += dlen;
            cur = next;
        }
    }
    if (off != total_len) {
        free(buf);
        return CBTREE_ERR_CORRUPT_PAGE;
    }
    buf[total_len] = '\0';
    *out_val = buf;
    if (out_len) *out_len = total_len;
    return CBTREE_OK;
}

static CbtreeStatus read_overflow_into(ReadCtx *ctx, const uint8_t *stub, const BtNode *src,
                                   uint8_t *buf, size_t buf_cap, size_t *out_len) {
    uint32_t total_len = bt_get_u32(stub);
    CbtreePageID cur = bt_get_u64(stub + 4);
    if (out_len) *out_len = total_len;

    size_t off = 0;
    while (cur != 0) {
        if (ctx->ts) {
            const BtNode *ov = NULL;
            CbtreeStatus st = ctx_peek_node(ctx, cur, &ov);
            if (st != CBTREE_OK) return st;
            if (ov->type != CBTREE_PAGE_OVERFLOW || off + ov->arena_size > total_len) {
                return CBTREE_ERR_CORRUPT_PAGE;
            }
            if (buf && off < buf_cap && ov->arena_size > 0) {
                size_t avail = buf_cap - off;
                size_t copy_n = ov->arena_size < avail ? ov->arena_size : avail;
                memcpy(buf + off, ov->arena, copy_n);
            }
            off += ov->arena_size;
            cur = ov->next_page;
        } else {
            CbtreePageID next = 0;
            uint8_t *dst = (buf && off < buf_cap) ? (buf + off) : NULL;
            size_t cap = (buf && off < buf_cap) ? (buf_cap - off) : 0;
            size_t run_bytes = 0;
            size_t pages_left = total_len > off ? (total_len - off + CBTREE_OVERFLOW_PAYLOAD(ctx->pager) - 1) /
                                                      CBTREE_OVERFLOW_PAYLOAD(ctx->pager)
                                                : 0;
            if (bt_pager_read_overflow_run(ctx->pager, cur, src, pages_left, dst, cap, &run_bytes, &next) > 0) {
                if (off + run_bytes > total_len) return CBTREE_ERR_CORRUPT_PAGE;
                off += run_bytes;
                cur = next;
                continue;
            }
            uint16_t dlen = 0;
            CbtreeStatus st = bt_pager_read_overflow_page(ctx->pager, cur, src, dst, cap, &dlen, &next);
            if (st != CBTREE_OK) return st;
            if (off + dlen > total_len) return CBTREE_ERR_CORRUPT_PAGE;
            off += dlen;
            cur = next;
        }
    }
    if (off != total_len) return CBTREE_ERR_CORRUPT_PAGE;
    if (buf && total_len < buf_cap) buf[total_len] = '\0';
    return (total_len > buf_cap) ? CBTREE_ERR_BUFFER_TOO_SMALL : CBTREE_OK;
}

static uint8_t *alloc_copy(const void *src, size_t len) {
    if (len == 0) return NULL;
    uint8_t *p = malloc(len);
    if (!p) return NULL;
    memcpy(p, src, len);
    return p;
}

/* Zero-copy borrowed node lookup for hot read paths. */
static inline CbtreeStatus ctx_peek_node(ReadCtx *ctx, CbtreePageID id, const BtNode **out_node) {
    if (ctx->ts) {
        return bt_tx_state_peek_node(ctx->ts, id, out_node);
    }
    return bt_pager_pin_node(ctx->pager, id, out_node);
}

static inline CbtreePageID ctx_root_id(const ReadCtx *ctx) {
    return ctx->ts ? ctx->ts->meta.root_page_id : ctx->pager->meta.root_page_id;
}

/* ==================== Zero-Copy Cacheline-Optimized Read Operations ==================== */

/*
 * Lock-free pointer-swizzled hot descent for concurrent readers (under EBR) and writers.
 * Records the immediate parent and child index if `out_parent` is non-NULL.
 */
static inline CbtreeStatus descend_swizzled_leaf(BtPager *p, const uint8_t *key, size_t key_len,
                                             uint32_t kpfx, BtNode **out_leaf,
                                             BtNode **out_parent, size_t *out_parent_cidx) {
    BtNode *n = NULL;
    CbtreeStatus st = bt_pager_pin_root(p, &n);
    if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;

    BtNode *parent = NULL;
    size_t parent_cidx = 0;

    while (n->type == CBTREE_PAGE_INTERNAL) {
        size_t cidx = bt_node_find_child(n, key, key_len, kpfx);
        BtNode *sw = n->swizzled ? atomic_load_explicit(&n->swizzled[cidx], memory_order_acquire) : NULL;
        parent = n;
        parent_cidx = cidx;
        if (CBTREE_LIKELY(sw != NULL)) {
            node_touch(sw);
            n = sw;
        } else {
            st = bt_pager_pin_child_mut(p, n, cidx, &n);
            if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
        }
    }
    if (CBTREE_UNLIKELY(n->type != CBTREE_PAGE_LEAF)) return CBTREE_ERR_CORRUPT_PAGE;
    *out_leaf = n;
    if (out_parent) *out_parent = parent;
    if (out_parent_cidx) *out_parent_cidx = parent_cidx;
    return CBTREE_OK;
}

static CbtreeStatus tree_get_into(ReadCtx *ctx, const uint8_t *key, size_t key_len,
                              uint8_t *buf, size_t buf_cap, size_t *out_len) {
    uint32_t kpfx = bt_key_prefix(key, key_len);
    const BtNode *leaf = NULL;

    if (CBTREE_LIKELY(ctx->ts == NULL)) {
        BtPager *p = ctx->pager;
        BtNode *mleaf = NULL;
        PointRaw raw;
        CbtreeStatus st = descend_point_read(p, key, key_len, kpfx, &mleaf, &raw);
        if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
        if (!mleaf) {
            const uint8_t *v = NULL;
            uint16_t rvl = 0;
            int r = raw_leaf_find(raw.page, p->page_size, key, key_len, &v, &rvl);
            bool done = (r == RAW_ABSENT || (r == RAW_FOUND && !bt_val_is_overflow(rvl)));
            /* Stage the value: `buf` and *out_len are written only once the image is validated. */
            uint8_t stage[512];
            size_t copy_n = (r == RAW_FOUND && done && buf) ? (rvl < buf_cap ? rvl : buf_cap) : 0;
            uint8_t *tmp = copy_n <= sizeof(stage) ? stage : malloc(copy_n);
            if (tmp && copy_n > 0) memcpy(tmp, v, copy_n);
            if (point_raw_done(p, &raw) && done && tmp) {
                if (r == RAW_ABSENT) return CBTREE_ERR_NOT_FOUND;
                if (out_len) *out_len = rvl;
                if (copy_n > 0) memcpy(buf, tmp, copy_n);
                if (buf && rvl < buf_cap) buf[rvl] = '\0';
                if (tmp != stage) free(tmp);
                return CBTREE_UNLIKELY(rvl > buf_cap) ? CBTREE_ERR_BUFFER_TOO_SMALL : CBTREE_OK;
            }
            if (tmp != stage) free(tmp);
            /* Source changed, overflow value or unparsable image: take the cached path. */
            st = descend_swizzled_leaf(p, key, key_len, kpfx, &mleaf, NULL, NULL);
            if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
        }
        leaf = mleaf;
    } else {
        CbtreePageID cur_id = ctx_root_id(ctx);
        if (CBTREE_UNLIKELY(cur_id == 0)) return CBTREE_ERR_NOT_FOUND;
        for (;;) {
            const BtNode *n = NULL;
            CbtreeStatus st = ctx_peek_node(ctx, cur_id, &n);
            if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
            if (n->type == CBTREE_PAGE_LEAF) {
                leaf = n;
                break;
            }
            if (CBTREE_UNLIKELY(n->type != CBTREE_PAGE_INTERNAL)) return CBTREE_ERR_CORRUPT_PAGE;
            cur_id = n->children[bt_node_find_child(n, key, key_len, kpfx)];
        }
    }

    if (CBTREE_LIKELY(leaf->slots != NULL && leaf->arena_cap <= 65535U)) {
        BtLeafSlot sl;
        if (!bt_node_find_leaf_slot(leaf, key, key_len, kpfx, &sl)) return CBTREE_ERR_NOT_FOUND;
        if (CBTREE_UNLIKELY(bt_val_is_overflow(sl.raw_vlen))) {
            return read_overflow_into(ctx, leaf->arena + sl.v_off, leaf, buf, buf_cap, out_len);
        }
        size_t vlen = sl.raw_vlen;
        if (out_len) *out_len = vlen;
        if (buf && buf_cap > 0) {
            size_t copy_n = vlen < buf_cap ? vlen : buf_cap;
            if (copy_n > 0) memcpy(buf, leaf->arena + sl.v_off, copy_n);
            if (vlen < buf_cap) buf[vlen] = '\0';
        }
        return CBTREE_UNLIKELY(vlen > buf_cap) ? CBTREE_ERR_BUFFER_TOO_SMALL : CBTREE_OK;
    }

    size_t idx = 0;
    if (!bt_node_find_leaf_exact(leaf, key, key_len, kpfx, &idx)) return CBTREE_ERR_NOT_FOUND;

    uint16_t raw_vlen = leaf->val_lens[idx];
    if (CBTREE_UNLIKELY(bt_val_is_overflow(raw_vlen))) {
        return read_overflow_into(ctx, leaf->vals[idx], leaf, buf, buf_cap, out_len);
    }

    size_t vlen = raw_vlen;
    if (out_len) *out_len = vlen;
    if (buf && buf_cap > 0) {
        size_t copy_n = vlen < buf_cap ? vlen : buf_cap;
        if (copy_n > 0) memcpy(buf, leaf->vals[idx], copy_n);
        if (vlen < buf_cap) buf[vlen] = '\0';
    }
    return CBTREE_UNLIKELY(vlen > buf_cap) ? CBTREE_ERR_BUFFER_TOO_SMALL : CBTREE_OK;
}

static CbtreeStatus tree_get(ReadCtx *ctx, const uint8_t *key, size_t key_len,
                         uint8_t **out_val, size_t *out_len) {
    uint32_t kpfx = bt_key_prefix(key, key_len);
    const BtNode *leaf = NULL;

    if (CBTREE_LIKELY(ctx->ts == NULL)) {
        BtPager *p = ctx->pager;
        BtNode *mleaf = NULL;
        PointRaw raw;
        CbtreeStatus st = descend_point_read(p, key, key_len, kpfx, &mleaf, &raw);
        if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
        if (!mleaf) {
            const uint8_t *v = NULL;
            uint16_t rvl = 0;
            int r = raw_leaf_find(raw.page, p->page_size, key, key_len, &v, &rvl);
            uint8_t *vcopy = NULL;
            CbtreeStatus res = CBTREE_ERR_NOT_FOUND;
            if (r == RAW_FOUND && !bt_val_is_overflow(rvl)) {
                vcopy = malloc((size_t)rvl + 1);
                if (vcopy) {
                    if (rvl > 0) memcpy(vcopy, v, rvl);
                    vcopy[rvl] = '\0';
                }
                res = vcopy ? CBTREE_OK : CBTREE_ERR_NOMEM;
            }
            bool done = (r == RAW_ABSENT || (r == RAW_FOUND && !bt_val_is_overflow(rvl)));
            if (point_raw_done(p, &raw) && done) {
                if (res == CBTREE_OK) {
                    *out_val = vcopy;
                    if (out_len) *out_len = rvl;
                }
                return res;
            }
            free(vcopy);
            /* Source changed, overflow value or unparsable image: take the cached path. */
            st = descend_swizzled_leaf(p, key, key_len, kpfx, &mleaf, NULL, NULL);
            if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
        }
        leaf = mleaf;
    } else {
        CbtreePageID cur_id = ctx_root_id(ctx);
        if (CBTREE_UNLIKELY(cur_id == 0)) return CBTREE_ERR_NOT_FOUND;
        for (;;) {
            const BtNode *n = NULL;
            CbtreeStatus st = ctx_peek_node(ctx, cur_id, &n);
            if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
            if (n->type == CBTREE_PAGE_LEAF) {
                leaf = n;
                break;
            }
            if (CBTREE_UNLIKELY(n->type != CBTREE_PAGE_INTERNAL)) return CBTREE_ERR_CORRUPT_PAGE;
            cur_id = n->children[bt_node_find_child(n, key, key_len, kpfx)];
        }
    }

    if (CBTREE_LIKELY(leaf->slots != NULL && leaf->arena_cap <= 65535U)) {
        BtLeafSlot sl;
        if (!bt_node_find_leaf_slot(leaf, key, key_len, kpfx, &sl)) return CBTREE_ERR_NOT_FOUND;
        if (CBTREE_UNLIKELY(bt_val_is_overflow(sl.raw_vlen))) {
            return read_overflow_alloc(ctx, leaf->arena + sl.v_off, leaf, out_val, out_len);
        }
        size_t vlen = sl.raw_vlen;
        uint8_t *vcopy = malloc(vlen + 1);
        if (CBTREE_UNLIKELY(!vcopy)) return CBTREE_ERR_NOMEM;
        if (vlen > 0) memcpy(vcopy, leaf->arena + sl.v_off, vlen);
        vcopy[vlen] = '\0';
        *out_val = vcopy;
        if (out_len) *out_len = vlen;
        return CBTREE_OK;
    }

    size_t idx = 0;
    if (!bt_node_find_leaf_exact(leaf, key, key_len, kpfx, &idx)) return CBTREE_ERR_NOT_FOUND;

    uint16_t raw_vlen = leaf->val_lens[idx];
    if (CBTREE_UNLIKELY(bt_val_is_overflow(raw_vlen))) {
        return read_overflow_alloc(ctx, leaf->vals[idx], leaf, out_val, out_len);
    }

    size_t vlen = raw_vlen;
    uint8_t *vcopy = malloc(vlen + 1);
    if (CBTREE_UNLIKELY(!vcopy)) return CBTREE_ERR_NOMEM;
    if (vlen > 0) memcpy(vcopy, leaf->vals[idx], vlen);
    vcopy[vlen] = '\0';
    *out_val = vcopy;
    if (out_len) *out_len = vlen;
    return CBTREE_OK;
}

/* Resume point for a lock-free scan that hit a concurrently freed overflow page: the key whose
 * value must be re-read (not yet delivered) and the number of entries already delivered. */
static const uint8_t *iter_leaf_key(const BtNode *leaf, size_t idx, size_t *out_len);

typedef struct {
    uint8_t *key;
    size_t len;
    size_t emitted;
    bool exclusive; /* resume strictly after `key` (it was already delivered or skipped) */
    bool no_raw;    /* retry on the cached path only (a raw leaf held an overflow value) */
    uint8_t *rbuf;  /* raw leaf copy (page_size) + its last key (CBTREE_MAX_KEY_LIMIT), lazily */
} ScanResume;

static CbtreeStatus scan_save_resume(ScanResume *rs, const uint8_t *key, size_t len, size_t emitted,
                                     bool exclusive) {
    if (!rs) return CBTREE_ERR_CORRUPT_PAGE;
    if (key == rs->key) { /* no progress past the saved resume point */
        rs->emitted = emitted;
        return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
    }
    rs->exclusive = exclusive;
    uint8_t *k = malloc(len > 0 ? len : 1);
    if (!k) return CBTREE_ERR_NOMEM;
    if (len > 0) memcpy(k, key, len);
    free(rs->key);
    rs->key = k;
    rs->len = len;
    rs->emitted = emitted;
    return (CbtreeStatus)CBTREE_INTERNAL_RETRY;
}

/* Copies a peeked raw leaf into the scan's private buffer (callbacks run while the scan holds it,
 * and the mapping may change) and validates the copy. */
static bool scan_take_raw(BtPager *p, PointRaw *pr, ScanResume *rs) {
    if (!rs->rbuf) rs->rbuf = bt_alloc_aligned64(p->page_size + CBTREE_MAX_KEY_LIMIT);
    if (rs->rbuf) {
        /* Only the used bytes are ever parsed (already computed by page_verify_ex()). */
        uint32_t used = (pr->used >= CBTREE_PAGE_HEADER_SIZE && pr->used <= p->page_size)
                            ? pr->used
                            : p->page_size;
        memcpy(rs->rbuf, pr->page, used);
    }
    return point_raw_done(p, pr) && rs->rbuf;
}

/* Delivers the records of a raw leaf copy (rs->rbuf) like the cached loop below. *raw_seek: skip
 * records before seek_key (first leaf only). Sets *done when the scan ends here. */
static CBTREE_NOINLINE CbtreeStatus scan_raw_leaf(size_t ps, ScanResume *rs, bool *raw_seek,
                                                  const uint8_t *seek_key, size_t seek_len,
                                                  const uint8_t *end, size_t end_len,
                                                  const uint8_t *prefix, size_t prefix_len, size_t limit,
                                                  CbtreeScanCallback cb, void *user_data, size_t *emitted,
                                                  const uint8_t **last_key, size_t *last_len, bool *done) {
    const uint8_t *rleaf = rs->rbuf;
    uint32_t rcnt = bt_get_u16(rleaf + 2);
    size_t off = CBTREE_PAGE_HEADER_SIZE;
    const uint8_t *lk = NULL;
    size_t lkl = 0;
    *done = true;
    for (uint32_t i = 0; i < rcnt; i++) {
        if (off + 4 > ps) return CBTREE_ERR_CORRUPT_PAGE;
        uint16_t kl = bt_get_u16(rleaf + off);
        uint16_t rvl = bt_get_u16(rleaf + off + 2);
        size_t vl = bt_val_inline_len(rvl);
        off += 4;
        if (off + kl + vl > ps || kl > CBTREE_MAX_KEY_LIMIT) return CBTREE_ERR_CORRUPT_PAGE;
        const uint8_t *kp = rleaf + off;
        off += kl + vl;
        if (*raw_seek) {
            int c = bt_bytes_cmp(kp, kl, seek_key, seek_len);
            if (c < 0 || (c == 0 && rs->key && rs->exclusive)) continue;
            *raw_seek = false;
        }
        lk = kp;
        lkl = kl;
        if (prefix && (kl < prefix_len || (prefix_len > 0 && memcmp(kp, prefix, prefix_len) != 0))) {
            return CBTREE_OK;
        }
        if (end && bt_bytes_cmp(kp, kl, end, end_len) > 0) return CBTREE_OK;
        if (CBTREE_UNLIKELY(bt_val_is_overflow(rvl))) {
            /* Overflow chains are read with stale-source checks on a cached leaf: redo this scan
             * from here on the cached path. */
            rs->no_raw = true;
            return scan_save_resume(rs, kp, kl, *emitted, false);
        }
        if (!cb(kp, kl, kp + kl, rvl, user_data)) return CBTREE_OK;
        ++*emitted;
        if (limit > 0 && *emitted >= limit) return CBTREE_OK;
    }
    *raw_seek = false;
    if (lk) { /* the copy is reused for the next leaf: keep the resume key apart */
        uint8_t *kb = rs->rbuf + ps;
        memcpy(kb, lk, lkl);
        *last_key = kb;
        *last_len = lkl;
    }
    *done = false;
    return CBTREE_OK;
}

static CbtreeStatus tree_scan_impl(ReadCtx *ctx,
                               const uint8_t *start, size_t start_len,
                               const uint8_t *end, size_t end_len,
                               const uint8_t *prefix, size_t prefix_len,
                               size_t limit,
                               CbtreeScanCallback cb, void *user_data,
                               ScanResume *rs) {
    if (start && end && bt_bytes_cmp(start, start_len, end, end_len) > 0) {
        return CBTREE_OK;
    }

    const uint8_t *seek_key = prefix ? prefix : start;
    size_t seek_len = prefix ? prefix_len : start_len;
    if (rs && rs->key) {
        seek_key = rs->key;
        seek_len = rs->len;
    }
    uint32_t seek_pfx = seek_key ? bt_key_prefix(seek_key, seek_len) : 0;

    /* Descend zero-copy to starting leaf (uses lock-free root pin when !ctx->ts). A lock-free scan
     * reads leaves the cache does not hold as raw images, like point reads (bt_pager_peek_child):
     * `rleaf` is then the scan's validated private copy, and `rpub` the publish_seq its next link
     * is valid under. */
    const BtNode *leaf = NULL;
    const uint8_t *rleaf = NULL;
    uint64_t rpub = 0;
    bool use_raw = ctx->ts == NULL && rs != NULL && !rs->no_raw;
    if (ctx->ts == NULL) {
        BtNode *n = NULL;
        CbtreeStatus st = bt_pager_pin_root(ctx->pager, &n);
        if (st == CBTREE_ERR_NOT_FOUND) return CBTREE_OK;
        if (st != CBTREE_OK) return st;
        while (n->type == CBTREE_PAGE_INTERNAL) {
            size_t cidx = seek_key ? bt_node_find_child(n, seek_key, seek_len, seek_pfx) : 0;
            BtNode *sw = n->swizzled ? atomic_load_explicit(&n->swizzled[cidx], memory_order_acquire) : NULL;
            if (CBTREE_LIKELY(sw != NULL)) {
                node_touch(sw);
                n = sw;
            } else if (use_raw) {
                PointRaw pr;
                BtNode *parent = n;
                st = bt_pager_peek_child(ctx->pager, parent, cidx, &n, &pr, false);
                if (st != CBTREE_OK) return st;
                if (!n) {
                    rpub = pr.pub0;
                    if (scan_take_raw(ctx->pager, &pr, rs)) { /* else: through the cache */
                        rleaf = rs->rbuf;
                        break;
                    }
                    st = bt_pager_pin_child_mut(ctx->pager, parent, cidx, &n);
                    if (st != CBTREE_OK) return st;
                }
            } else {
                st = bt_pager_pin_child_mut(ctx->pager, n, cidx, &n);
                if (st != CBTREE_OK) return st;
            }
        }
        if (!rleaf) {
            if (n->type != CBTREE_PAGE_LEAF) return CBTREE_ERR_CORRUPT_PAGE;
            leaf = n;
        }
    } else {
        CbtreePageID cur_id = ctx_root_id(ctx);
        if (cur_id == 0) return CBTREE_OK;
        for (;;) {
            const BtNode *n = NULL;
            CbtreeStatus st = ctx_peek_node(ctx, cur_id, &n);
            if (st != CBTREE_OK) return st;
            if (n->type == CBTREE_PAGE_LEAF) {
                leaf = n;
                break;
            }
            if (n->type != CBTREE_PAGE_INTERNAL) return CBTREE_ERR_CORRUPT_PAGE;
            if (seek_key) {
                cur_id = n->children[bt_node_find_child(n, seek_key, seek_len, seek_pfx)];
            } else {
                cur_id = n->children[0];
            }
        }
    }

    size_t start_idx = 0;
    bool raw_seek = rleaf != NULL && seek_key != NULL; /* first raw leaf: skip keys before seek_key */
    if (seek_key && leaf) {
        start_idx = bt_node_find_leaf(leaf, seek_key, seek_len, seek_pfx, NULL);
        if (rs && rs->key && rs->exclusive && start_idx < leaf->count) {
            size_t kl = 0;
            const uint8_t *k = iter_leaf_key(leaf, start_idx, &kl);
            if (bt_bytes_cmp(k, kl, rs->key, rs->len) == 0) start_idx++;
        }
    }

    size_t emitted = rs ? rs->emitted : 0;
    /* Largest key passed so far (delivered, or skipped as < seek_key): resume point if the scan
     * must restart at a leaf boundary. NULL means the original seek position still applies. */
    const uint8_t *last_key = (rs && rs->key) ? rs->key : NULL;
    size_t last_len = (rs && rs->key) ? rs->len : 0;
    while (leaf || rleaf) {
        CbtreePageID next_id;
        if (CBTREE_UNLIKELY(rleaf != NULL)) {
            next_id = bt_get_u64(rleaf + 16);
            bool done = false;
            CbtreeStatus rst = scan_raw_leaf(ctx->pager->page_size, rs, &raw_seek, seek_key, seek_len, end, end_len,
                                             prefix, prefix_len, limit, cb, user_data, &emitted, &last_key,
                                             &last_len, &done);
            if (rst != CBTREE_OK || done) return rst;
        } else {
        next_id = leaf->next_page;
        uint32_t cnt = leaf->count;

        if (CBTREE_LIKELY(leaf->slots != NULL && leaf->arena_cap <= 65535U)) {
            const BtLeafSlot *slots = leaf->slots;
            const uint8_t *arena = leaf->arena;
            for (size_t i = start_idx; i < cnt; i++) {
                BtLeafSlot sl = slots[i];
                const uint8_t *kp = arena + sl.k_off;
                if (prefix) {
                    if (sl.k_len < prefix_len ||
                        (prefix_len > 0 && memcmp(kp, prefix, prefix_len) != 0)) {
                        return CBTREE_OK;
                    }
                }
                if (end && bt_bytes_cmp(kp, sl.k_len, end, end_len) > 0) {
                    return CBTREE_OK;
                }
                if (CBTREE_UNLIKELY(bt_val_is_overflow(sl.raw_vlen))) {
                    uint8_t *ov_buf = NULL;
                    size_t ov_len = 0;
                    CbtreeStatus ost = read_overflow_alloc(ctx, arena + sl.v_off, leaf, &ov_buf, &ov_len);
                    if (ost == (CbtreeStatus)CBTREE_INTERNAL_RETRY) return scan_save_resume(rs, kp, sl.k_len, emitted, false);
                    if (ost != CBTREE_OK) return ost;
                    bool cont = cb(kp, sl.k_len, ov_buf, ov_len, user_data);
                    free(ov_buf);
                    if (!cont) return CBTREE_OK;
                } else {
                    if (!cb(kp, sl.k_len, arena + sl.v_off, sl.raw_vlen, user_data)) {
                        return CBTREE_OK;
                    }
                }
                emitted++;
                if (limit > 0 && emitted >= limit) {
                    return CBTREE_OK;
                }
            }
            if (cnt > start_idx) {
                last_key = arena + slots[cnt - 1].k_off;
                last_len = slots[cnt - 1].k_len;
            }
        } else {
            uint8_t *const *keys = leaf->keys;
            const uint16_t *klens = leaf->key_lens;
            uint8_t *const *vals = leaf->vals;
            const uint16_t *vlens = leaf->val_lens;

            for (size_t i = start_idx; i < cnt; i++) {
                if (prefix) {
                    if (klens[i] < prefix_len ||
                        (prefix_len > 0 && memcmp(keys[i], prefix, prefix_len) != 0)) {
                        return CBTREE_OK;
                    }
                }
                if (end && bt_bytes_cmp(keys[i], klens[i], end, end_len) > 0) {
                    return CBTREE_OK;
                }
                if (CBTREE_UNLIKELY(bt_val_is_overflow(vlens[i]))) {
                    uint8_t *ov_buf = NULL;
                    size_t ov_len = 0;
                    CbtreeStatus ost = read_overflow_alloc(ctx, vals[i], leaf, &ov_buf, &ov_len);
                    if (ost == (CbtreeStatus)CBTREE_INTERNAL_RETRY) return scan_save_resume(rs, keys[i], klens[i], emitted, false);
                    if (ost != CBTREE_OK) return ost;
                    bool cont = cb(keys[i], klens[i], ov_buf, ov_len, user_data);
                    free(ov_buf);
                    if (!cont) return CBTREE_OK;
                } else {
                    if (!cb(keys[i], klens[i], vals[i], vlens[i], user_data)) {
                        return CBTREE_OK;
                    }
                }
                emitted++;
                if (limit > 0 && emitted >= limit) {
                    return CBTREE_OK;
                }
            }
            if (cnt > start_idx) {
                last_key = keys[cnt - 1];
                last_len = klens[cnt - 1];
            }
        }
        }

        if (next_id == 0) break;
        CbtreeStatus st;
        if (CBTREE_LIKELY(ctx->ts == NULL)) {
            BtNode *sw = rleaf ? NULL : atomic_load_explicit(&((BtNode *)leaf)->swizzled_next, memory_order_acquire);
            if (CBTREE_LIKELY(sw != NULL)) { /* cached neighbour: same as bt_pager_pin_next_leaf() */
                node_touch(sw);
                leaf = sw;
                start_idx = 0;
                continue;
            }
            if (use_raw) {
                PointRaw pr;
                const BtNode *nx = NULL;
                const BtNode *cur = rleaf ? NULL : leaf;
                st = bt_pager_peek_next(ctx->pager, cur, next_id, rpub, false, &nx, &pr, false);
                if (st == CBTREE_OK && !nx) {
                    uint64_t pub = pr.pub0;
                    if (scan_take_raw(ctx->pager, &pr, rs)) {
                        rpub = pub;
                    } else { /* source overwritten under the copy: load it through the cache */
                        st = bt_pager_peek_next(ctx->pager, cur, next_id, rpub, true, &nx, &pr, false);
                    }
                }
                if (st == (CbtreeStatus)CBTREE_INTERNAL_RETRY) {
                    if (!last_key) return st;
                    return scan_save_resume(rs, last_key, last_len, emitted, true);
                }
                if (st != CBTREE_OK) return st;
                if (nx && nx->type != CBTREE_PAGE_LEAF) return CBTREE_ERR_CORRUPT_PAGE;
                leaf = nx;
                rleaf = nx ? NULL : rs->rbuf;
                start_idx = 0;
                continue;
            }
            st = bt_pager_pin_next_leaf(ctx->pager, leaf, &leaf);
            if (st == (CbtreeStatus)CBTREE_INTERNAL_RETRY) {
                if (!last_key) return st;
                return scan_save_resume(rs, last_key, last_len, emitted, true);
            }
        } else {
            st = ctx_peek_node(ctx, next_id, &leaf);
        }
        if (st != CBTREE_OK) return st;
        if (leaf->type != CBTREE_PAGE_LEAF) return CBTREE_ERR_CORRUPT_PAGE;
        start_idx = 0;
    }
    return CBTREE_OK;
}


/* ==================== Split Helpers ==================== */

static int choose_leaf_split_index(const BtNode *leaf, uint32_t max_payload) {
    uint32_t n = leaf->count;
    if (n < 2) return -1;

    uint32_t total = bt_node_payload_size(leaf);
    int best_idx = -1;
    uint32_t best_diff = total + 1;
    uint32_t left = 0;

    for (uint32_t i = 1; i < n; i++) {
        left += bt_leaf_entry_size(leaf->key_lens[i - 1], leaf->val_lens[i - 1]);
        uint32_t right = total - left;
        if (left <= max_payload && right <= max_payload) {
            uint32_t diff = left > right ? left - right : right - left;
            if (diff < best_diff) {
                best_diff = diff;
                best_idx = (int)i;
            }
        }
    }
    return best_idx;
}

static int choose_internal_split_index(const BtNode *node, uint32_t max_payload) {
    uint32_t n = node->count;
    if (n < 3) return -1;

    uint32_t total = bt_node_payload_size(node);
    int best_mid = -1;
    uint32_t best_diff = total + 1;
    uint32_t left = 0;

    for (uint32_t mid = 1; mid + 1 < n; mid++) {
        left += bt_internal_key_size(node->key_lens[mid - 1]);
        uint32_t mid_sz = bt_internal_key_size(node->key_lens[mid]);
        uint32_t right = total - left - mid_sz;
        if (left <= max_payload && right <= max_payload) {
            uint32_t diff = left > right ? left - right : right - left;
            if (diff < best_diff) {
                best_diff = diff;
                best_mid = (int)mid;
            }
        }
    }
    return best_mid;
}

/* Transfers `count` entries from `src[src_off..]` to the end of `dst`, detaching arena pointers. */
static CbtreeStatus leaf_append_from(BtNode *dst, BtNode *src, uint32_t src_off, uint32_t count) {
    if (count == 0) return CBTREE_OK;
    CbtreeStatus st = bt_leaf_ensure_cap(dst, (size_t)dst->count + count);
    if (st != CBTREE_OK) return st;

    uint32_t base = dst->count;
    memcpy(dst->key_prefixes + base, src->key_prefixes + src_off, count * sizeof(uint32_t));
    memcpy(dst->key_lens + base, src->key_lens + src_off, count * sizeof(uint16_t));
    memcpy(dst->val_lens + base, src->val_lens + src_off, count * sizeof(uint16_t));

    bool oom = false;
    for (uint32_t i = 0; i < count; i++) {
        dst->keys[base + i] = bt_node_take_ptr(src, src->keys[src_off + i], src->key_lens[src_off + i], &oom);
        dst->vals[base + i] = bt_node_take_ptr(src, src->vals[src_off + i],
                                               bt_val_inline_len(src->val_lens[src_off + i]), &oom);
        if (oom) return CBTREE_ERR_NOMEM;
    }
    dst->count += count;
    dst->has_heap_ptrs = 1;
    return CBTREE_OK;
}

static CbtreeStatus internal_append_keys_from(BtNode *dst, BtNode *src, uint32_t src_off, uint32_t count) {
    if (count == 0) return CBTREE_OK;
    uint32_t base = dst->count;
    memcpy(dst->key_prefixes + base, src->key_prefixes + src_off, count * sizeof(uint32_t));
    memcpy(dst->key_lens + base, src->key_lens + src_off, count * sizeof(uint16_t));
    bool oom = false;
    for (uint32_t i = 0; i < count; i++) {
        dst->keys[base + i] = bt_node_take_ptr(src, src->keys[src_off + i], src->key_lens[src_off + i], &oom);
        if (oom) return CBTREE_ERR_NOMEM;
    }
    dst->has_heap_ptrs = 1;
    return CBTREE_OK;
}

static CbtreeStatus split_and_propagate(BtTxState *ts, BtNode *cur, PathStep *path, size_t path_len) {
    uint32_t page_size = ts->pager->page_size;
    uint32_t max_payload = page_size - CBTREE_PAGE_HEADER_SIZE;

    while (!bt_node_fits(cur, page_size)) {
        uint8_t *sep_key = NULL;
        uint16_t sep_len = 0;
        CbtreePageID right_id = 0;

        if (cur->type == CBTREE_PAGE_LEAF) {
            int split_idx = choose_leaf_split_index(cur, max_payload);
            if (split_idx < 0) return CBTREE_ERR_CORRUPT_PAGE;

            BtNode *right = NULL;
            CbtreeStatus st = bt_tx_state_alloc_page(ts, CBTREE_PAGE_LEAF, &right);
            if (st != CBTREE_OK) return st;

            uint32_t rcount = cur->count - (uint32_t)split_idx;
            st = leaf_append_from(right, cur, (uint32_t)split_idx, rcount);
            if (st != CBTREE_OK) return st;
            cur->count = (uint32_t)split_idx;
            bt_node_recompute_prefix(cur);
            bt_node_recompute_prefix(right);

            /* Maintain doubly-linked leaf chain. */
            CbtreePageID old_next = cur->next_page;
            right->prev_page = cur->id;
            right->next_page = old_next;
            cur->next_page = right->id;
            if (old_next != 0) {
                BtNode *next_node = NULL;
                st = bt_tx_state_get_node(ts, old_next, &next_node);
                if (st != CBTREE_OK) return st;
                next_node->prev_page = right->id;
                st = bt_tx_state_mark_dirty(ts, next_node->id);
                if (st != CBTREE_OK) return st;
            }

            if ((st = bt_tx_state_mark_dirty(ts, cur->id)) != CBTREE_OK) return st;
            if ((st = bt_tx_state_mark_dirty(ts, right->id)) != CBTREE_OK) return st;

            sep_len = right->key_lens[0];
            sep_key = alloc_copy(right->keys[0], sep_len);
            if (sep_len > 0 && !sep_key) return CBTREE_ERR_NOMEM;
            right_id = right->id;
        } else if (cur->type == CBTREE_PAGE_INTERNAL) {
            int mid = choose_internal_split_index(cur, max_payload);
            if (mid < 0) return CBTREE_ERR_CORRUPT_PAGE;

            BtNode *right = NULL;
            CbtreeStatus st = bt_tx_state_alloc_page(ts, CBTREE_PAGE_INTERNAL, &right);
            if (st != CBTREE_OK) return st;

            uint32_t rkeys = cur->count - (uint32_t)mid - 1;
            st = bt_internal_ensure_cap(right, rkeys > 0 ? rkeys : 1);
            if (st != CBTREE_OK) return st;

            bool oom = false;
            sep_key = bt_node_take_ptr(cur, cur->keys[mid], cur->key_lens[mid], &oom);
            if (oom) return CBTREE_ERR_NOMEM;
            sep_len = cur->key_lens[mid];

            st = internal_append_keys_from(right, cur, (uint32_t)mid + 1, rkeys);
            if (st != CBTREE_OK) {
                free(sep_key);
                return st;
            }
            memcpy(right->children, cur->children + mid + 1, ((size_t)rkeys + 1) * sizeof(CbtreePageID));
            right->count = rkeys;
            cur->count = (uint32_t)mid;
            bt_node_recompute_prefix(cur);
            bt_node_recompute_prefix(right);

            if ((st = bt_tx_state_mark_dirty(ts, cur->id)) != CBTREE_OK) {
                free(sep_key);
                return st;
            }
            if ((st = bt_tx_state_mark_dirty(ts, right->id)) != CBTREE_OK) {
                free(sep_key);
                return st;
            }
            right_id = right->id;
        } else {
            return CBTREE_ERR_CORRUPT_PAGE;
        }

        /* Split reached the root: allocate a new internal root. */
        if (path_len == 0) {
            BtNode *new_root = NULL;
            CbtreeStatus st = bt_tx_state_alloc_page(ts, CBTREE_PAGE_INTERNAL, &new_root);
            if (st != CBTREE_OK) {
                free(sep_key);
                return st;
            }
            st = bt_internal_ensure_cap(new_root, 1);
            if (st != CBTREE_OK) {
                free(sep_key);
                return st;
            }
            new_root->key_prefixes[0] = bt_key_prefix(sep_key, sep_len);
            new_root->keys[0] = sep_key;
            new_root->key_lens[0] = sep_len;
            new_root->children[0] = cur->id;
            new_root->children[1] = right_id;
            new_root->count = 1;
            new_root->prefix_len = 0;
            new_root->has_heap_ptrs = 1;
            ts->meta.root_page_id = new_root->id;
            return bt_tx_state_mark_dirty(ts, new_root->id);
        }

        /* Insert (sep_key, right_id) into parent (fetched mutable on demand). */
        PathStep step = path[--path_len];
        BtNode *parent = NULL;
        CbtreeStatus st = bt_tx_state_get_node(ts, step.node_id, &parent);
        if (st != CBTREE_OK) {
            free(sep_key);
            return st;
        }
        st = bt_internal_ensure_cap(parent, (size_t)parent->count + 1);
        if (st != CBTREE_OK) {
            free(sep_key);
            return st;
        }

        size_t idx = step.child_idx;
        if (idx < parent->count) {
            size_t tail = parent->count - idx;
            memmove(parent->key_prefixes + idx + 1, parent->key_prefixes + idx, tail * sizeof(uint32_t));
            memmove(parent->keys + idx + 1, parent->keys + idx, tail * sizeof(uint8_t *));
            memmove(parent->key_lens + idx + 1, parent->key_lens + idx, tail * sizeof(uint16_t));
            memmove(parent->children + idx + 2, parent->children + idx + 1, tail * sizeof(CbtreePageID));
        }
        parent->key_prefixes[idx] = bt_key_prefix_at(sep_key, sep_len, parent->prefix_len);
        parent->keys[idx] = sep_key;
        parent->key_lens[idx] = sep_len;
        parent->children[idx + 1] = right_id;
        parent->count++;
        parent->has_heap_ptrs = 1;
        bt_node_recompute_prefix(parent);

        st = bt_tx_state_mark_dirty(ts, parent->id);
        if (st != CBTREE_OK) return st;

        cur = parent;
    }
    return CBTREE_OK;
}

/* ==================== Core Write Operations ==================== */

static CbtreeStatus tree_put_ex(BtTxState *ts, const uint8_t *key, size_t key_len,
                                const uint8_t *val, size_t val_len, BtNode **out_leaf) {
    if (out_leaf) *out_leaf = NULL;
    uint32_t page_size = ts->pager->page_size;
    CbtreeStatus st = validate_kv(page_size, key, key_len, val, val_len);
    if (st != CBTREE_OK) return st;

    uint32_t kpfx = bt_key_prefix(key, key_len);
    bool use_ovf = needs_overflow(page_size, key_len, val_len);
    uint8_t ovf_stub[CBTREE_OVERFLOW_STUB_SIZE];
    const uint8_t *store_val = val;
    size_t store_vlen = val_len;
    uint16_t raw_vlen = (uint16_t)val_len;

    if (use_ovf) {
        st = alloc_overflow_chain(ts, val, val_len, ovf_stub);
        if (st != CBTREE_OK) return st;
        store_val = ovf_stub;
        store_vlen = CBTREE_OVERFLOW_STUB_SIZE;
        raw_vlen = (uint16_t)(CBTREE_VAL_OVERFLOW_FLAG | CBTREE_OVERFLOW_STUB_SIZE);
    }

    if (ts->meta.root_page_id == 0) {
        BtNode *root = NULL;
        st = bt_tx_state_alloc_page(ts, CBTREE_PAGE_LEAF, &root);
        if (st != CBTREE_OK) return st;
        st = bt_leaf_ensure_cap(root, 1);
        if (st != CBTREE_OK) return st;

        bool oom = false;
        uint8_t *kcopy = bt_node_alloc_bytes(root, key, key_len, &oom);
        uint8_t *vcopy = bt_node_alloc_bytes(root, store_val, store_vlen, &oom);
        if (oom) {
            bt_node_free_ptr(root, kcopy);
            bt_node_free_ptr(root, vcopy);
            return CBTREE_ERR_NOMEM;
        }
        root->key_prefixes[0] = kpfx;
        root->keys[0] = kcopy;
        root->key_lens[0] = (uint16_t)key_len;
        root->vals[0] = vcopy;
        root->val_lens[0] = raw_vlen;
        if (root->hash_tags) root->hash_tags[0] = bt_key_hash_tag(kcopy, key_len);
        root->count = 1;
        ts->meta.root_page_id = root->id;
        ts->meta.entry_count = 1;
        return bt_tx_state_mark_dirty(ts, root->id);
    }

    /* Zero-copy descent through internal nodes; only clone the leaf (and parents if split). */
    PathStep path[64];
    size_t path_len = 0;
    CbtreePageID cur_id = ts->meta.root_page_id;

    for (;;) {
        const BtNode *n = NULL;
        st = bt_tx_state_peek_node(ts, cur_id, &n);
        if (st != CBTREE_OK) return st;
        if (n->type == CBTREE_PAGE_LEAF) break;
        if (n->type != CBTREE_PAGE_INTERNAL || path_len >= 64) return CBTREE_ERR_CORRUPT_PAGE;
        size_t cidx = bt_node_find_child(n, key, key_len, kpfx);
        path[path_len++] = (PathStep){.node_id = n->id, .child_idx = cidx};
        cur_id = n->children[cidx];
    }

    BtNode *leaf = NULL;
    st = bt_tx_state_get_node(ts, cur_id, &leaf);
    if (st != CBTREE_OK) return st;

    bool found = false;
    size_t idx = bt_node_find_leaf(leaf, key, key_len, kpfx, &found);
    if (found) {
        if (bt_val_is_overflow(leaf->val_lens[idx])) {
            st = free_overflow_chain(ts, leaf->vals[idx]);
            if (st != CBTREE_OK) return st;
        }
        bool oom = false;
        uint8_t *vcopy = bt_node_alloc_bytes(leaf, store_val, store_vlen, &oom);
        if (oom) return CBTREE_ERR_NOMEM;
        bt_node_free_ptr(leaf, leaf->vals[idx]);
        leaf->vals[idx] = vcopy;
        leaf->val_lens[idx] = raw_vlen;
    } else {
        st = bt_leaf_ensure_cap(leaf, (size_t)leaf->count + 1);
        if (st != CBTREE_OK) return st;

        bool oom = false;
        uint8_t *kcopy = bt_node_alloc_bytes(leaf, key, key_len, &oom);
        uint8_t *vcopy = bt_node_alloc_bytes(leaf, store_val, store_vlen, &oom);
        if (oom) {
            bt_node_free_ptr(leaf, kcopy);
            bt_node_free_ptr(leaf, vcopy);
            return CBTREE_ERR_NOMEM;
        }
        uint32_t old_count = leaf->count;
        if (idx < old_count) {
            size_t tail = old_count - idx;
            memmove(leaf->key_prefixes + idx + 1, leaf->key_prefixes + idx, tail * sizeof(uint32_t));
            memmove(leaf->keys + idx + 1, leaf->keys + idx, tail * sizeof(uint8_t *));
            memmove(leaf->key_lens + idx + 1, leaf->key_lens + idx, tail * sizeof(uint16_t));
            memmove(leaf->vals + idx + 1, leaf->vals + idx, tail * sizeof(uint8_t *));
            memmove(leaf->val_lens + idx + 1, leaf->val_lens + idx, tail * sizeof(uint16_t));
            if (leaf->hash_tags) {
                memmove(leaf->hash_tags + idx + 1, leaf->hash_tags + idx, tail * sizeof(uint8_t));
            }
        }
        leaf->keys[idx] = kcopy;
        leaf->key_lens[idx] = (uint16_t)key_len;
        leaf->vals[idx] = vcopy;
        leaf->val_lens[idx] = raw_vlen;
        if (leaf->hash_tags) leaf->hash_tags[idx] = bt_key_hash_tag(kcopy, key_len);
        leaf->count = old_count + 1;
        ts->meta.entry_count++;

        /* Keep per-node prefix_len & key_prefixes[] strictly consistent. */
        bool full_recompute = old_count == 1;
        if (!full_recompute && leaf->prefix_len > 0 && (idx == 0 || idx == old_count)) {
            /* A new first/last key can only shorten the common prefix (keys are sorted): when it
             * keeps it, the other keys' prefixes and hash tags are unchanged, so an ascending
             * load does not re-derive the whole leaf on every append. */
            uint32_t last = leaf->count - 1;
            full_recompute = bt_common_prefix_len(leaf->keys[0], leaf->key_lens[0], leaf->keys[last],
                                                  leaf->key_lens[last]) != leaf->prefix_len;
        }
        if (full_recompute) {
            bt_node_recompute_prefix(leaf);
        } else {
            leaf->key_prefixes[idx] = bt_key_prefix_at(kcopy, key_len, leaf->prefix_len);
        }
    }

    st = bt_tx_state_mark_dirty(ts, leaf->id);
    if (st != CBTREE_OK) return st;

    if (bt_node_fits(leaf, page_size)) {
        if (out_leaf) *out_leaf = leaf;
        return CBTREE_OK;
    }
    return split_and_propagate(ts, leaf, path, path_len);
}

static CbtreeStatus tree_put(BtTxState *ts, const uint8_t *key, size_t key_len,
                         const uint8_t *val, size_t val_len) {
    return tree_put_ex(ts, key, key_len, val, val_len, NULL);
}

static void remove_internal_entry(BtNode *n, size_t key_idx, size_t child_idx, bool free_key) {
    if (free_key) {
        bt_node_free_ptr(n, n->keys[key_idx]);
    }
    if (key_idx + 1 < n->count) {
        size_t tail = n->count - key_idx - 1;
        memmove(n->key_prefixes + key_idx, n->key_prefixes + key_idx + 1, tail * sizeof(uint32_t));
        memmove(n->keys + key_idx, n->keys + key_idx + 1, tail * sizeof(uint8_t *));
        memmove(n->key_lens + key_idx, n->key_lens + key_idx + 1, tail * sizeof(uint16_t));
    }
    size_t num_children = (size_t)n->count + 1;
    if (child_idx + 1 < num_children) {
        memmove(n->children + child_idx, n->children + child_idx + 1,
                (num_children - child_idx - 1) * sizeof(CbtreePageID));
    }
    n->count--;
}

static CbtreeStatus rebalance_after_delete(BtTxState *ts, BtNode *cur, PathStep *path, size_t path_len) {
    uint32_t page_size = ts->pager->page_size;
    uint32_t max_payload = page_size - CBTREE_PAGE_HEADER_SIZE;
    uint32_t divisor = ts->pager->opts.underflow_divisor;
    if (divisor < 2) divisor = CBTREE_DEFAULT_UNDERFLOW_DIVISOR;
    uint32_t min_payload = max_payload / divisor;

    for (;;) {
        if (path_len == 0) {
            if (cur->type == CBTREE_PAGE_INTERNAL && cur->count == 0) {
                CbtreePageID child_id = cur->children[0];
                ts->meta.root_page_id = child_id;
                return bt_tx_state_free_page(ts, cur->id);
            }
            return CBTREE_OK;
        }

        bool is_empty = (cur->count == 0);
        if (!is_empty && bt_node_payload_size(cur) >= min_payload) {
            return CBTREE_OK;
        }

        PathStep step = path[--path_len];
        BtNode *parent = NULL;
        CbtreeStatus st = bt_tx_state_get_node(ts, step.node_id, &parent);
        if (st != CBTREE_OK) return st;
        size_t idx = step.child_idx;

        /* 1. Try left sibling: merge if fits, else borrow last item. */
        if (idx > 0) {
            BtNode *left_sib = NULL;
            st = bt_tx_state_get_node(ts, parent->children[idx - 1], &left_sib);
            if (st != CBTREE_OK) return st;

            if (cur->type == CBTREE_PAGE_LEAF) {
                uint32_t left_sz = bt_node_payload_size(left_sib);
                uint32_t cur_sz = bt_node_payload_size(cur);
                if (left_sz + cur_sz <= max_payload) {
                    st = leaf_append_from(left_sib, cur, 0, cur->count);
                    if (st != CBTREE_OK) return st;
                    cur->count = 0; /* ownership transferred */
                    bt_node_recompute_prefix(left_sib);
                    left_sib->next_page = cur->next_page;
                    if (cur->next_page != 0) {
                        BtNode *next_leaf = NULL;
                        st = bt_tx_state_get_node(ts, cur->next_page, &next_leaf);
                        if (st != CBTREE_OK) return st;
                        next_leaf->prev_page = left_sib->id;
                        if ((st = bt_tx_state_mark_dirty(ts, next_leaf->id)) != CBTREE_OK) return st;
                    }
                    if ((st = bt_tx_state_mark_dirty(ts, left_sib->id)) != CBTREE_OK) return st;
                    remove_internal_entry(parent, idx - 1, idx, true);
                    bt_node_recompute_prefix(parent);
                    if ((st = bt_tx_state_mark_dirty(ts, parent->id)) != CBTREE_OK) return st;
                    if ((st = bt_tx_state_free_page(ts, cur->id)) != CBTREE_OK) return st;
                    cur = parent;
                    continue;
                }
                if (left_sib->count > 1) {
                    uint32_t li = left_sib->count - 1;
                    uint32_t bsz = bt_leaf_entry_size(left_sib->key_lens[li], left_sib->val_lens[li]);
                    if (cur_sz + bsz <= max_payload && left_sz - bsz > cur_sz) {
                        uint8_t *new_sep = alloc_copy(left_sib->keys[li], left_sib->key_lens[li]);
                        if (left_sib->key_lens[li] > 0 && !new_sep) return CBTREE_ERR_NOMEM;
                        bool oom = false;
                        uint8_t *bk = bt_node_take_ptr(left_sib, left_sib->keys[li], left_sib->key_lens[li], &oom);
                        uint8_t *bv = bt_node_take_ptr(left_sib, left_sib->vals[li],
                                                       bt_val_inline_len(left_sib->val_lens[li]), &oom);
                        if (oom) {
                            free(new_sep);
                            if (bk != left_sib->keys[li]) free(bk);
                            if (bv != left_sib->vals[li]) free(bv);
                            return CBTREE_ERR_NOMEM;
                        }
                        st = bt_leaf_ensure_cap(cur, (size_t)cur->count + 1);
                        if (st != CBTREE_OK) {
                            free(new_sep);
                            if (bk != left_sib->keys[li]) free(bk);
                            if (bv != left_sib->vals[li]) free(bv);
                            return st;
                        }
                        if (cur->count > 0) {
                            memmove(cur->key_prefixes + 1, cur->key_prefixes, cur->count * sizeof(uint32_t));
                            memmove(cur->keys + 1, cur->keys, cur->count * sizeof(uint8_t *));
                            memmove(cur->key_lens + 1, cur->key_lens, cur->count * sizeof(uint16_t));
                            memmove(cur->vals + 1, cur->vals, cur->count * sizeof(uint8_t *));
                            memmove(cur->val_lens + 1, cur->val_lens, cur->count * sizeof(uint16_t));
                        }
                        cur->keys[0] = bk;
                        cur->key_lens[0] = left_sib->key_lens[li];
                        cur->vals[0] = bv;
                        cur->val_lens[0] = left_sib->val_lens[li];
                        cur->count++;
                        cur->has_heap_ptrs = 1;
                        left_sib->count--;
                        bt_node_recompute_prefix(left_sib);
                        bt_node_recompute_prefix(cur);

                        bt_node_free_ptr(parent, parent->keys[idx - 1]);
                        parent->keys[idx - 1] = new_sep;
                        parent->key_lens[idx - 1] = cur->key_lens[0];
                        parent->has_heap_ptrs = 1;
                        bt_node_recompute_prefix(parent);

                        if ((st = bt_tx_state_mark_dirty(ts, left_sib->id)) != CBTREE_OK) return st;
                        if ((st = bt_tx_state_mark_dirty(ts, cur->id)) != CBTREE_OK) return st;
                        if ((st = bt_tx_state_mark_dirty(ts, parent->id)) != CBTREE_OK) return st;
                        if (!bt_node_fits(parent, page_size)) {
                            return split_and_propagate(ts, parent, path, path_len);
                        }
                        return CBTREE_OK;
                    }
                }
            } else { /* CBTREE_PAGE_INTERNAL */
                uint32_t left_sz = bt_node_payload_size(left_sib);
                uint32_t cur_sz = bt_node_payload_size(cur);
                uint32_t sep_sz = bt_internal_key_size(parent->key_lens[idx - 1]);

                if (left_sz + sep_sz + cur_sz <= max_payload) {
                    st = bt_internal_ensure_cap(left_sib, (size_t)left_sib->count + 1 + cur->count);
                    if (st != CBTREE_OK) return st;

                    bool oom = false;
                    uint8_t *down_k = bt_node_take_ptr(parent, parent->keys[idx - 1], parent->key_lens[idx - 1], &oom);
                    if (oom) return CBTREE_ERR_NOMEM;

                    left_sib->keys[left_sib->count] = down_k;
                    left_sib->key_lens[left_sib->count] = parent->key_lens[idx - 1];
                    left_sib->count++;
                    left_sib->has_heap_ptrs = 1;

                    st = internal_append_keys_from(left_sib, cur, 0, cur->count);
                    if (st != CBTREE_OK) return st;
                    memcpy(left_sib->children + left_sib->count, cur->children,
                           ((size_t)cur->count + 1) * sizeof(CbtreePageID));
                    left_sib->count += cur->count;
                    cur->count = 0; /* ownership transferred */
                    bt_node_recompute_prefix(left_sib);

                    if ((st = bt_tx_state_mark_dirty(ts, left_sib->id)) != CBTREE_OK) return st;
                    remove_internal_entry(parent, idx - 1, idx, false);
                    bt_node_recompute_prefix(parent);
                    if ((st = bt_tx_state_mark_dirty(ts, parent->id)) != CBTREE_OK) return st;
                    if ((st = bt_tx_state_free_page(ts, cur->id)) != CBTREE_OK) return st;
                    cur = parent;
                    continue;
                }
                if (((is_empty && left_sib->count >= 1) || left_sib->count > 1) &&
                    cur_sz + sep_sz <= max_payload) {
                    st = bt_internal_ensure_cap(cur, (size_t)cur->count + 1);
                    if (st != CBTREE_OK) return st;

                    uint32_t li = left_sib->count - 1;
                    bool oom = false;
                    uint8_t *up_key = bt_node_take_ptr(left_sib, left_sib->keys[li], left_sib->key_lens[li], &oom);
                    uint8_t *down_key = bt_node_take_ptr(parent, parent->keys[idx - 1], parent->key_lens[idx - 1], &oom);
                    if (oom) {
                        if (up_key != left_sib->keys[li]) free(up_key);
                        if (down_key != parent->keys[idx - 1]) free(down_key);
                        return CBTREE_ERR_NOMEM;
                    }
                    uint16_t up_len = left_sib->key_lens[li];
                    CbtreePageID moved_child = left_sib->children[left_sib->count];
                    left_sib->count--;

                    if (cur->count > 0) {
                        memmove(cur->key_prefixes + 1, cur->key_prefixes, cur->count * sizeof(uint32_t));
                        memmove(cur->keys + 1, cur->keys, cur->count * sizeof(uint8_t *));
                        memmove(cur->key_lens + 1, cur->key_lens, cur->count * sizeof(uint16_t));
                    }
                    memmove(cur->children + 1, cur->children, ((size_t)cur->count + 1) * sizeof(CbtreePageID));
                    cur->keys[0] = down_key;
                    cur->key_lens[0] = parent->key_lens[idx - 1];
                    cur->children[0] = moved_child;
                    cur->count++;
                    cur->has_heap_ptrs = 1;

                    parent->keys[idx - 1] = up_key;
                    parent->key_lens[idx - 1] = up_len;
                    parent->has_heap_ptrs = 1;

                    bt_node_recompute_prefix(left_sib);
                    bt_node_recompute_prefix(cur);
                    bt_node_recompute_prefix(parent);

                    if ((st = bt_tx_state_mark_dirty(ts, left_sib->id)) != CBTREE_OK) return st;
                    if ((st = bt_tx_state_mark_dirty(ts, cur->id)) != CBTREE_OK) return st;
                    if ((st = bt_tx_state_mark_dirty(ts, parent->id)) != CBTREE_OK) return st;
                    if (!bt_node_fits(parent, page_size)) {
                        return split_and_propagate(ts, parent, path, path_len);
                    }
                    return CBTREE_OK;
                }
            }
        }

        /* 2. Try right sibling: merge if fits, else borrow first item. */
        if (idx < parent->count) {
            BtNode *right_sib = NULL;
            st = bt_tx_state_get_node(ts, parent->children[idx + 1], &right_sib);
            if (st != CBTREE_OK) return st;

            if (cur->type == CBTREE_PAGE_LEAF) {
                uint32_t cur_sz = bt_node_payload_size(cur);
                uint32_t right_sz = bt_node_payload_size(right_sib);
                if (cur_sz + right_sz <= max_payload) {
                    st = leaf_append_from(cur, right_sib, 0, right_sib->count);
                    if (st != CBTREE_OK) return st;
                    right_sib->count = 0; /* ownership transferred */
                    bt_node_recompute_prefix(cur);
                    cur->next_page = right_sib->next_page;
                    if (right_sib->next_page != 0) {
                        BtNode *next_leaf = NULL;
                        st = bt_tx_state_get_node(ts, right_sib->next_page, &next_leaf);
                        if (st != CBTREE_OK) return st;
                        next_leaf->prev_page = cur->id;
                        if ((st = bt_tx_state_mark_dirty(ts, next_leaf->id)) != CBTREE_OK) return st;
                    }
                    if ((st = bt_tx_state_mark_dirty(ts, cur->id)) != CBTREE_OK) return st;
                    remove_internal_entry(parent, idx, idx + 1, true);
                    bt_node_recompute_prefix(parent);
                    if ((st = bt_tx_state_mark_dirty(ts, parent->id)) != CBTREE_OK) return st;
                    if ((st = bt_tx_state_free_page(ts, right_sib->id)) != CBTREE_OK) return st;
                    cur = parent;
                    continue;
                }
                if (right_sib->count > 1) {
                    uint32_t bsz = bt_leaf_entry_size(right_sib->key_lens[0], right_sib->val_lens[0]);
                    if (cur_sz + bsz <= max_payload && right_sz - bsz > cur_sz) {
                        uint8_t *new_sep = alloc_copy(right_sib->keys[1], right_sib->key_lens[1]);
                        if (right_sib->key_lens[1] > 0 && !new_sep) return CBTREE_ERR_NOMEM;
                        bool oom = false;
                        uint8_t *bk = bt_node_take_ptr(right_sib, right_sib->keys[0], right_sib->key_lens[0], &oom);
                        uint8_t *bv = bt_node_take_ptr(right_sib, right_sib->vals[0],
                                                       bt_val_inline_len(right_sib->val_lens[0]), &oom);
                        if (oom) {
                            free(new_sep);
                            if (bk != right_sib->keys[0]) free(bk);
                            if (bv != right_sib->vals[0]) free(bv);
                            return CBTREE_ERR_NOMEM;
                        }
                        st = bt_leaf_ensure_cap(cur, (size_t)cur->count + 1);
                        if (st != CBTREE_OK) {
                            free(new_sep);
                            if (bk != right_sib->keys[0]) free(bk);
                            if (bv != right_sib->vals[0]) free(bv);
                            return st;
                        }
                        cur->keys[cur->count] = bk;
                        cur->key_lens[cur->count] = right_sib->key_lens[0];
                        cur->vals[cur->count] = bv;
                        cur->val_lens[cur->count] = right_sib->val_lens[0];
                        cur->count++;
                        cur->has_heap_ptrs = 1;

                        uint32_t rrem = right_sib->count - 1;
                        memmove(right_sib->key_prefixes, right_sib->key_prefixes + 1, rrem * sizeof(uint32_t));
                        memmove(right_sib->keys, right_sib->keys + 1, rrem * sizeof(uint8_t *));
                        memmove(right_sib->key_lens, right_sib->key_lens + 1, rrem * sizeof(uint16_t));
                        memmove(right_sib->vals, right_sib->vals + 1, rrem * sizeof(uint8_t *));
                        memmove(right_sib->val_lens, right_sib->val_lens + 1, rrem * sizeof(uint16_t));
                        right_sib->count--;

                        bt_node_recompute_prefix(cur);
                        bt_node_recompute_prefix(right_sib);

                        bt_node_free_ptr(parent, parent->keys[idx]);
                        parent->keys[idx] = new_sep;
                        parent->key_lens[idx] = right_sib->key_lens[0];
                        parent->has_heap_ptrs = 1;
                        bt_node_recompute_prefix(parent);

                        if ((st = bt_tx_state_mark_dirty(ts, cur->id)) != CBTREE_OK) return st;
                        if ((st = bt_tx_state_mark_dirty(ts, right_sib->id)) != CBTREE_OK) return st;
                        if ((st = bt_tx_state_mark_dirty(ts, parent->id)) != CBTREE_OK) return st;
                        if (!bt_node_fits(parent, page_size)) {
                            return split_and_propagate(ts, parent, path, path_len);
                        }
                        return CBTREE_OK;
                    }
                }
            } else { /* CBTREE_PAGE_INTERNAL */
                uint32_t cur_sz = bt_node_payload_size(cur);
                uint32_t right_sz = bt_node_payload_size(right_sib);
                uint32_t sep_sz = bt_internal_key_size(parent->key_lens[idx]);

                if (cur_sz + sep_sz + right_sz <= max_payload) {
                    st = bt_internal_ensure_cap(cur, (size_t)cur->count + 1 + right_sib->count);
                    if (st != CBTREE_OK) return st;

                    bool oom = false;
                    uint8_t *down_k = bt_node_take_ptr(parent, parent->keys[idx], parent->key_lens[idx], &oom);
                    if (oom) return CBTREE_ERR_NOMEM;

                    cur->keys[cur->count] = down_k;
                    cur->key_lens[cur->count] = parent->key_lens[idx];
                    cur->count++;
                    cur->has_heap_ptrs = 1;

                    st = internal_append_keys_from(cur, right_sib, 0, right_sib->count);
                    if (st != CBTREE_OK) return st;
                    memcpy(cur->children + cur->count, right_sib->children,
                           ((size_t)right_sib->count + 1) * sizeof(CbtreePageID));
                    cur->count += right_sib->count;
                    right_sib->count = 0; /* ownership transferred */
                    bt_node_recompute_prefix(cur);

                    if ((st = bt_tx_state_mark_dirty(ts, cur->id)) != CBTREE_OK) return st;
                    remove_internal_entry(parent, idx, idx + 1, false);
                    bt_node_recompute_prefix(parent);
                    if ((st = bt_tx_state_mark_dirty(ts, parent->id)) != CBTREE_OK) return st;
                    if ((st = bt_tx_state_free_page(ts, right_sib->id)) != CBTREE_OK) return st;
                    cur = parent;
                    continue;
                }
                if (((is_empty && right_sib->count >= 1) || right_sib->count > 1) &&
                    cur_sz + sep_sz <= max_payload) {
                    st = bt_internal_ensure_cap(cur, (size_t)cur->count + 1);
                    if (st != CBTREE_OK) return st;

                    bool oom = false;
                    uint8_t *up_key = bt_node_take_ptr(right_sib, right_sib->keys[0], right_sib->key_lens[0], &oom);
                    uint8_t *down_key = bt_node_take_ptr(parent, parent->keys[idx], parent->key_lens[idx], &oom);
                    if (oom) {
                        if (up_key != right_sib->keys[0]) free(up_key);
                        if (down_key != parent->keys[idx]) free(down_key);
                        return CBTREE_ERR_NOMEM;
                    }
                    uint16_t up_len = right_sib->key_lens[0];
                    CbtreePageID moved_child = right_sib->children[0];

                    if (right_sib->count > 1) {
                        uint32_t rrem = right_sib->count - 1;
                        memmove(right_sib->key_prefixes, right_sib->key_prefixes + 1, rrem * sizeof(uint32_t));
                        memmove(right_sib->keys, right_sib->keys + 1, rrem * sizeof(uint8_t *));
                        memmove(right_sib->key_lens, right_sib->key_lens + 1, rrem * sizeof(uint16_t));
                    }
                    memmove(right_sib->children, right_sib->children + 1,
                            right_sib->count * sizeof(CbtreePageID));
                    right_sib->count--;

                    cur->keys[cur->count] = down_key;
                    cur->key_lens[cur->count] = parent->key_lens[idx];
                    cur->children[cur->count + 1] = moved_child;
                    cur->count++;
                    cur->has_heap_ptrs = 1;

                    parent->keys[idx] = up_key;
                    parent->key_lens[idx] = up_len;
                    parent->has_heap_ptrs = 1;

                    bt_node_recompute_prefix(cur);
                    bt_node_recompute_prefix(right_sib);
                    bt_node_recompute_prefix(parent);

                    if ((st = bt_tx_state_mark_dirty(ts, cur->id)) != CBTREE_OK) return st;
                    if ((st = bt_tx_state_mark_dirty(ts, right_sib->id)) != CBTREE_OK) return st;
                    if ((st = bt_tx_state_mark_dirty(ts, parent->id)) != CBTREE_OK) return st;
                    if (!bt_node_fits(parent, page_size)) {
                        return split_and_propagate(ts, parent, path, path_len);
                    }
                    return CBTREE_OK;
                }
            }
        }

        if (is_empty) return CBTREE_ERR_VERIFY;
        return CBTREE_OK;
    }
}

static CbtreeStatus tree_delete(BtTxState *ts, const uint8_t *key, size_t key_len, bool *out_deleted) {
    *out_deleted = false;
    if (!key || key_len == 0) return CBTREE_ERR_KEY_EMPTY;
    if (ts->meta.root_page_id == 0) return CBTREE_OK;

    uint32_t kpfx = bt_key_prefix(key, key_len);

    /* Zero-copy descent through internal nodes. */
    PathStep path[64];
    size_t path_len = 0;
    CbtreePageID cur_id = ts->meta.root_page_id;

    for (;;) {
        const BtNode *n = NULL;
        CbtreeStatus st = bt_tx_state_peek_node(ts, cur_id, &n);
        if (st != CBTREE_OK) return st;
        if (n->type == CBTREE_PAGE_LEAF) {
            /* Fast miss check without cloning leaf! */
            bool found = false;
            (void)bt_node_find_leaf(n, key, key_len, kpfx, &found);
            if (!found) return CBTREE_OK;
            break;
        }
        if (n->type != CBTREE_PAGE_INTERNAL || path_len >= 64) return CBTREE_ERR_CORRUPT_PAGE;
        size_t cidx = bt_node_find_child(n, key, key_len, kpfx);
        path[path_len++] = (PathStep){.node_id = n->id, .child_idx = cidx};
        cur_id = n->children[cidx];
    }

    BtNode *leaf = NULL;
    CbtreeStatus st = bt_tx_state_get_node(ts, cur_id, &leaf);
    if (st != CBTREE_OK) return st;

    bool found = false;
    size_t idx = bt_node_find_leaf(leaf, key, key_len, kpfx, &found);
    if (!found) return CBTREE_OK;

    if (bt_val_is_overflow(leaf->val_lens[idx])) {
        st = free_overflow_chain(ts, leaf->vals[idx]);
        if (st != CBTREE_OK) return st;
    }

    bt_node_free_ptr(leaf, leaf->keys[idx]);
    bt_node_free_ptr(leaf, leaf->vals[idx]);
    if (idx + 1 < leaf->count) {
        size_t tail = leaf->count - idx - 1;
        memmove(leaf->key_prefixes + idx, leaf->key_prefixes + idx + 1, tail * sizeof(uint32_t));
        memmove(leaf->keys + idx, leaf->keys + idx + 1, tail * sizeof(uint8_t *));
        memmove(leaf->key_lens + idx, leaf->key_lens + idx + 1, tail * sizeof(uint16_t));
        memmove(leaf->vals + idx, leaf->vals + idx + 1, tail * sizeof(uint8_t *));
        memmove(leaf->val_lens + idx, leaf->val_lens + idx + 1, tail * sizeof(uint16_t));
        if (leaf->hash_tags) {
            memmove(leaf->hash_tags + idx, leaf->hash_tags + idx + 1, tail * sizeof(uint8_t));
        }
    }
    leaf->count--;
    ts->meta.entry_count--;
    *out_deleted = true;
    if (leaf->count < 2 && leaf->prefix_len > 0) {
        bt_node_recompute_prefix(leaf);
    }

    st = bt_tx_state_mark_dirty(ts, leaf->id);
    if (st != CBTREE_OK) return st;

    if (path_len == 0) {
        if (leaf->count == 0) {
            ts->meta.root_page_id = 0;
            return bt_tx_state_free_page(ts, leaf->id);
        }
        return CBTREE_OK;
    }
    return rebalance_after_delete(ts, leaf, path, path_len);
}

/* ==================== Inspection & Verification ==================== */

static CbtreeStatus tree_height(BtPager *p, int *out_height) {
    *out_height = 0;
    CbtreePageID cur = p->meta.root_page_id;
    if (cur == 0) return CBTREE_OK;

    int h = 0;
    for (;;) {
        const BtNode *n = NULL;
        CbtreeStatus st = bt_pager_pin_node(p, cur, &n);
        if (st != CBTREE_OK) return st;
        h++;
        if (n->type == CBTREE_PAGE_LEAF) {
            *out_height = h;
            return CBTREE_OK;
        }
        if (n->type != CBTREE_PAGE_INTERNAL || !n->children) return CBTREE_ERR_CORRUPT_PAGE;
        cur = n->children[0];
    }
}

static void fprint_short_bytes(FILE *out, const uint8_t *b, size_t len) {
    fputc('"', out);
    size_t show = len > 20 ? 17 : len;
    for (size_t i = 0; i < show; i++) {
        uint8_t c = b[i];
        if (c == '"' || c == '\\') {
            fputc('\\', out);
            fputc((int)c, out);
        } else if (c >= 32 && c < 127) {
            fputc((int)c, out);
        } else {
            fprintf(out, "\\x%02x", c);
        }
    }
    if (len > 20) fputs("...", out);
    fputc('"', out);
}

static CbtreeStatus dump_walk(BtPager *p, CbtreePageID id, const char *prefix,
                          bool is_last, bool is_root, FILE *out) {
    BtNode *n = NULL;
    CbtreeStatus st = bt_pager_read_node_mutable(p, id, &n);
    if (st != CBTREE_OK) return st;

    const char *conn = is_root ? "" : (is_last ? "└── " : "├── ");
    if (n->type == CBTREE_PAGE_LEAF) {
        fprintf(out, "%s%sLEAF[page=%llu prev=%llu next=%llu n=%u]: [",
                prefix, conn,
                (unsigned long long)n->id,
                (unsigned long long)n->prev_page,
                (unsigned long long)n->next_page,
                n->count);
        for (uint32_t i = 0; i < n->count; i++) {
            if (i > 0) fputs(", ", out);
            fprint_short_bytes(out, n->keys[i], n->key_lens[i]);
            fputc('=', out);
            if (bt_val_is_overflow(n->val_lens[i])) {
                fprintf(out, "<overflow:%uB@page%llu>",
                        bt_get_u32(n->vals[i]), (unsigned long long)bt_get_u64(n->vals[i] + 4));
            } else {
                fprint_short_bytes(out, n->vals[i], n->val_lens[i]);
            }
        }
        fputs("]\n", out);
        bt_node_free(n);
        return CBTREE_OK;
    }

    fprintf(out, "%s%sINTERNAL[page=%llu n=%u]: keys=[",
            prefix, conn, (unsigned long long)n->id, n->count);
    for (uint32_t i = 0; i < n->count; i++) {
        if (i > 0) fputs(", ", out);
        fprint_short_bytes(out, n->keys[i], n->key_lens[i]);
    }
    fputs("]\n", out);

    size_t plen = strlen(prefix);
    char *child_prefix = malloc(plen + 16);
    if (!child_prefix) {
        bt_node_free(n);
        return CBTREE_ERR_NOMEM;
    }
    if (is_root) {
        child_prefix[0] = '\0';
    } else {
        snprintf(child_prefix, plen + 16, "%s%s", prefix, is_last ? "    " : "│   ");
    }

    size_t num_children = (size_t)n->count + 1;
    for (size_t i = 0; i < num_children; i++) {
        st = dump_walk(p, n->children[i], child_prefix, i + 1 == num_children, false, out);
        if (st != CBTREE_OK) break;
    }
    free(child_prefix);
    bt_node_free(n);
    return st;
}

typedef struct {
    BtPager *pager;
    uint8_t *seen;
    uint64_t page_count;
    int leaf_depth;
    CbtreePageID *leaf_order;
    size_t leaf_count;
    size_t leaf_cap;
    uint64_t entry_count;
    char *err_buf;
    size_t err_len;
} VerifyCtx;

static void set_verify_err(VerifyCtx *vc, const char *fmt, ...) {
    if (!vc->err_buf || vc->err_len == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(vc->err_buf, vc->err_len, fmt, ap);
    va_end(ap);
}

static CbtreeStatus verify_walk(VerifyCtx *vc, CbtreePageID id, int depth,
                            const uint8_t *min_k, size_t min_len,
                            const uint8_t *max_k, size_t max_len) {
    if (id == 0 || id >= vc->page_count) {
        set_verify_err(vc, "page ID %llu out of range [1, %llu)",
                       (unsigned long long)id, (unsigned long long)vc->page_count);
        return CBTREE_ERR_VERIFY;
    }
    if (vc->seen[id]) {
        set_verify_err(vc, "cycle or duplicate page reference at page %llu", (unsigned long long)id);
        return CBTREE_ERR_VERIFY;
    }
    vc->seen[id] = 1;

    BtNode *n = NULL;
    CbtreeStatus st = bt_pager_read_node_mutable(vc->pager, id, &n);
    if (st != CBTREE_OK) {
        set_verify_err(vc, "failed reading/decoding page %llu: %s",
                       (unsigned long long)id, cbtree_status_str(st));
        return st;
    }
    if (!bt_node_fits(n, vc->pager->page_size)) {
        set_verify_err(vc, "page %llu overflows page_size %u",
                       (unsigned long long)id, vc->pager->page_size);
        bt_node_free(n);
        return CBTREE_ERR_VERIFY;
    }

    if (n->type == CBTREE_PAGE_LEAF) {
        if (vc->leaf_depth == -1) {
            vc->leaf_depth = depth;
        } else if (depth != vc->leaf_depth) {
            set_verify_err(vc, "leaf %llu depth %d != expected %d",
                           (unsigned long long)id, depth, vc->leaf_depth);
            bt_node_free(n);
            return CBTREE_ERR_VERIFY;
        }
        if (depth > 0 && n->count == 0) {
            set_verify_err(vc, "non-root leaf %llu is empty", (unsigned long long)id);
            bt_node_free(n);
            return CBTREE_ERR_VERIFY;
        }
        for (uint32_t i = 0; i < n->count; i++) {
            if (n->key_prefixes[i] != bt_key_prefix_at(n->keys[i], n->key_lens[i], n->prefix_len)) {
                set_verify_err(vc, "leaf %llu key_prefix mismatch at %u (prefix_len=%u)",
                               (unsigned long long)id, i, n->prefix_len);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
            if (n->prefix_len > 0 &&
                (n->key_lens[i] < n->prefix_len || memcmp(n->keys[i], n->keys[0], n->prefix_len) != 0)) {
                set_verify_err(vc, "leaf %llu shared prefix violation at %u", (unsigned long long)id, i);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
            if (min_k && bt_bytes_cmp(n->keys[i], n->key_lens[i], min_k, min_len) < 0) {
                set_verify_err(vc, "leaf %llu key below lower bound", (unsigned long long)id);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
            if (max_k && bt_bytes_cmp(n->keys[i], n->key_lens[i], max_k, max_len) >= 0) {
                set_verify_err(vc, "leaf %llu key >= upper bound", (unsigned long long)id);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
            if (i > 0 && bt_bytes_cmp(n->keys[i - 1], n->key_lens[i - 1],
                                      n->keys[i], n->key_lens[i]) >= 0) {
                set_verify_err(vc, "leaf %llu keys out of order", (unsigned long long)id);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
            if (bt_val_is_overflow(n->val_lens[i])) {
                if (bt_val_inline_len(n->val_lens[i]) != CBTREE_OVERFLOW_STUB_SIZE) {
                    set_verify_err(vc, "leaf %llu bad overflow stub size", (unsigned long long)id);
                    bt_node_free(n);
                    return CBTREE_ERR_VERIFY;
                }
                uint32_t want_len = bt_get_u32(n->vals[i]);
                CbtreePageID oid = bt_get_u64(n->vals[i] + 4);
                uint64_t got_len = 0;
                while (oid != 0) {
                    if (oid >= vc->page_count) {
                        set_verify_err(vc, "overflow page %llu out of range", (unsigned long long)oid);
                        bt_node_free(n);
                        return CBTREE_ERR_VERIFY;
                    }
                    if (vc->seen[oid]) {
                        set_verify_err(vc, "overflow page %llu duplicate/cycle", (unsigned long long)oid);
                        bt_node_free(n);
                        return CBTREE_ERR_VERIFY;
                    }
                    vc->seen[oid] = 1;
                    BtNode *ov = NULL;
                    st = bt_pager_read_node_mutable(vc->pager, oid, &ov);
                    if (st != CBTREE_OK) {
                        set_verify_err(vc, "failed reading overflow page %llu", (unsigned long long)oid);
                        bt_node_free(n);
                        return st;
                    }
                    if (ov->type != CBTREE_PAGE_OVERFLOW) {
                        set_verify_err(vc, "overflow page %llu has type %d", (unsigned long long)oid, (int)ov->type);
                        bt_node_free(ov);
                        bt_node_free(n);
                        return CBTREE_ERR_VERIFY;
                    }
                    got_len += ov->arena_size;
                    oid = ov->next_page;
                    bt_node_free(ov);
                }
                if (got_len != want_len) {
                    set_verify_err(vc, "leaf %llu overflow len mismatch: got=%llu want=%u",
                                   (unsigned long long)id, (unsigned long long)got_len, want_len);
                    bt_node_free(n);
                    return CBTREE_ERR_VERIFY;
                }
            }
        }
        if (vc->leaf_count == vc->leaf_cap) {
            size_t ncap = vc->leaf_cap == 0 ? 32 : vc->leaf_cap * 2;
            CbtreePageID *nl = realloc(vc->leaf_order, ncap * sizeof(CbtreePageID));
            if (!nl) {
                bt_node_free(n);
                return CBTREE_ERR_NOMEM;
            }
            vc->leaf_order = nl;
            vc->leaf_cap = ncap;
        }
        vc->leaf_order[vc->leaf_count++] = id;
        vc->entry_count += n->count;
        bt_node_free(n);
        return CBTREE_OK;
    }

    if (n->type == CBTREE_PAGE_INTERNAL) {
        if (n->count == 0) {
            set_verify_err(vc, "internal page %llu has 0 keys", (unsigned long long)id);
            bt_node_free(n);
            return CBTREE_ERR_VERIFY;
        }
        for (uint32_t i = 0; i < n->count; i++) {
            if (n->key_prefixes[i] != bt_key_prefix_at(n->keys[i], n->key_lens[i], n->prefix_len)) {
                set_verify_err(vc, "internal %llu key_prefix mismatch at %u (prefix_len=%u)",
                               (unsigned long long)id, i, n->prefix_len);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
            if (n->prefix_len > 0 &&
                (n->key_lens[i] < n->prefix_len || memcmp(n->keys[i], n->keys[0], n->prefix_len) != 0)) {
                set_verify_err(vc, "internal %llu shared prefix violation at %u", (unsigned long long)id, i);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
            if (min_k && bt_bytes_cmp(n->keys[i], n->key_lens[i], min_k, min_len) < 0) {
                set_verify_err(vc, "internal %llu key below lower bound", (unsigned long long)id);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
            if (max_k && bt_bytes_cmp(n->keys[i], n->key_lens[i], max_k, max_len) >= 0) {
                set_verify_err(vc, "internal %llu key >= upper bound", (unsigned long long)id);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
            if (i > 0 && bt_bytes_cmp(n->keys[i - 1], n->key_lens[i - 1],
                                      n->keys[i], n->key_lens[i]) >= 0) {
                set_verify_err(vc, "internal %llu keys out of order", (unsigned long long)id);
                bt_node_free(n);
                return CBTREE_ERR_VERIFY;
            }
        }
        size_t num_children = (size_t)n->count + 1;
        for (size_t i = 0; i < num_children; i++) {
            const uint8_t *cmin = i > 0 ? n->keys[i - 1] : min_k;
            size_t cmin_len = i > 0 ? n->key_lens[i - 1] : min_len;
            const uint8_t *cmax = i < n->count ? n->keys[i] : max_k;
            size_t cmax_len = i < n->count ? n->key_lens[i] : max_len;
            st = verify_walk(vc, n->children[i], depth + 1, cmin, cmin_len, cmax, cmax_len);
            if (st != CBTREE_OK) {
                bt_node_free(n);
                return st;
            }
        }
        bt_node_free(n);
        return CBTREE_OK;
    }

    set_verify_err(vc, "unexpected page type %d in tree at page %llu", (int)n->type, (unsigned long long)id);
    bt_node_free(n);
    return CBTREE_ERR_VERIFY;
}

/* ==================== Public API ==================== */

/* Replays the logical batches of the frozen WAL (if recovery found one), then of the active WAL. */
static CbtreeStatus replay_logical_wal_batches(BtPager *p) {
    BtTxState ts;
    CbtreeStatus st = bt_tx_state_init(&ts, p);
    if (st != CBTREE_OK) return st;

    uint64_t max_lsn = p->meta.last_lsn;
    uint32_t nfz = p->wal_frozen ? p->wal_frozen->logical_batch_count : 0;
    for (uint32_t b = 0; b < nfz + p->wal->logical_batch_count; b++) {
        const BtWAL *w = b < nfz ? p->wal_frozen : p->wal;
        BtWALLogicalBatch lb = w->logical_batches[b < nfz ? b : b - nfz];
        uint8_t *pay = malloc(lb.payload_len > 0 ? lb.payload_len : 1);
        if (!pay) {
            bt_tx_state_destroy(&ts);
            return CBTREE_ERR_NOMEM;
        }
        if (bt_pread_full(w->fd, pay, lb.payload_len, (off_t)lb.payload_off) != (ssize_t)lb.payload_len) {
            free(pay);
            bt_tx_state_destroy(&ts);
            return CBTREE_ERR_IO;
        }
        size_t off = 0;
        for (uint32_t r = 0; r < lb.rec_count; r++) {
            if (off + 7U > lb.payload_len) {
                free(pay);
                bt_tx_state_destroy(&ts);
                return CBTREE_ERR_CORRUPT_WAL;
            }
            uint8_t op = pay[off++];
            uint16_t klen = bt_get_u16(pay + off);
            off += 2;
            uint32_t vlen = bt_get_u32(pay + off);
            off += 4;
            if (off + klen + vlen > lb.payload_len) {
                free(pay);
                bt_tx_state_destroy(&ts);
                return CBTREE_ERR_CORRUPT_WAL;
            }
            const uint8_t *k = pay + off;
            off += klen;
            const uint8_t *v = pay + off;
            off += vlen;
            if (op == 1) {
                st = tree_put(&ts, k, klen, v, vlen);
                if (st != CBTREE_OK) {
                    free(pay);
                    bt_tx_state_destroy(&ts);
                    return st;
                }
            } else if (op == 2) {
                bool deleted = false;
                st = tree_delete(&ts, k, klen, &deleted);
                if (st != CBTREE_OK) {
                    free(pay);
                    bt_tx_state_destroy(&ts);
                    return st;
                }
            }
        }
        free(pay);
        if (lb.lsn > max_lsn) max_lsn = lb.lsn;
    }

    st = bt_tx_state_prepare_logical(&ts);
    if (st == CBTREE_OK) st = bt_tx_state_publish_logical(&ts, max_lsn);
    bt_tx_state_destroy(&ts);
    if (st != CBTREE_OK) return st;

    /* Checkpoint immediately if dirty pages exceed half cache capacity to preserve No-Steal. */
    if (!p->opts.read_only && p->logical_dirty_count * 2 >= p->cache.cap) {
        return bt_pager_checkpoint(p);
    }
    return CBTREE_OK;
}

CbtreeStatus cbtree_open(const char *db_path, const CbtreeOptions *opts, CbtreeDB **out_db) {
    if (!out_db) return CBTREE_ERR_INVALID_ARG;
    *out_db = NULL;

    BtPager *pager = NULL;
    CbtreeStatus st = bt_pager_open(db_path, opts, &pager);
    if (st != CBTREE_OK) return st;

    if (pager->wal->logical_batch_count > 0 ||
        (pager->wal_frozen && pager->wal_frozen->logical_batch_count > 0)) {
        st = replay_logical_wal_batches(pager);
        if (st != CBTREE_OK) {
            bt_pager_close(pager);
            return st;
        }
    }
    /* A crash during a background checkpoint left two live WALs: fold both into the db file. A
     * stale preallocated tail needs a new salt (see bt_wal_recover()). */
    if ((pager->wal_frozen || pager->wal->stale_tail) && !pager->opts.read_only) {
        st = bt_pager_checkpoint(pager);
        if (st != CBTREE_OK) {
            bt_pager_close(pager);
            return st;
        }
    }

    CbtreeDB *db = bt_calloc_aligned64(sizeof(CbtreeDB));
    if (!db) {
        bt_pager_close(pager);
        return CBTREE_ERR_NOMEM;
    }
    db->pager = pager;
    pthread_mutex_init(&db->write_mu, NULL);
    pthread_mutex_init(&db->put_mu, NULL);
    pthread_cond_init(&db->put_cv, NULL);
    if (!pager->opts.read_only && !pager->opts.disable_background_checkpoint && pager->wal_alt &&
        pager->wal_alt->fd >= 0) {
        pager->write_mu = &db->write_mu;
        pager->ckpt_thread_on = pthread_create(&pager->ckpt_thread, NULL, ckpt_thread_main, pager) == 0;
    }
    *out_db = db;
    return CBTREE_OK;
}

/* Stops the background checkpointer, letting a running checkpoint finish (no write_mu held). */
static void db_stop_checkpointer(CbtreeDB *db) {
    BtPager *p = db->pager;
    if (!p->ckpt_thread_on) return;
    pthread_mutex_lock(&p->ckpt_mu);
    p->ckpt_stop = true;
    pthread_cond_broadcast(&p->ckpt_cv);
    pthread_mutex_unlock(&p->ckpt_mu);
    pthread_join(p->ckpt_thread, NULL);
    p->ckpt_thread_on = false;
}

CbtreeStatus cbtree_close(CbtreeDB *db) {
    if (!db) return CBTREE_OK;
    /* Check atomically before locking write_mu so calling cbtree_close() on the thread that holds
     * an active CbtreeTx returns CBTREE_ERR_TX_ACTIVE instead of self-deadlocking on write_mu. */
    if (atomic_load_explicit(&db->tx_active, memory_order_acquire)) {
        return CBTREE_ERR_TX_ACTIVE;
    }
    pthread_mutex_lock(&db->write_mu);
    if (atomic_load_explicit(&db->tx_active, memory_order_relaxed)) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    pthread_mutex_unlock(&db->write_mu);
    db_stop_checkpointer(db);
    pthread_mutex_destroy(&db->write_mu);
    pthread_cond_destroy(&db->put_cv);
    pthread_mutex_destroy(&db->put_mu);
    bt_pager_close(db->pager);
    free(db);
    return CBTREE_OK;
}

/*
 * RCU Copy-on-Write fast-path auto-commit put (caller holds db->write_mu):
 * Descends without a path stack; clones the target flat leaf in one ~5KB memcpy
 * so concurrent lock-free readers never see partial writes (100% TSan clean),
 * encodes directly into WAL buffer, and atomically publishes via EBR.
 */
/* descend_swizzled_leaf() for the put fast path (caller holds write_mu and an EBR guard): a
 * leaf the admission filter rejects is decoded from its verified image into a node the caller
 * owns (*out_owned), which the put then modifies and publishes as the new version. That skips
 * caching the old version (an insert and an eviction) and copying it. */
static CbtreeStatus descend_put_leaf(BtPager *p, const uint8_t *key, size_t key_len, uint32_t kpfx,
                                     BtNode **out_leaf, BtNode **out_parent, size_t *out_parent_cidx,
                                     bool *out_owned) {
    *out_owned = false;
    BtNode *n = NULL;
    CbtreeStatus st = bt_pager_pin_root(p, &n);
    if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
    BtNode *parent = NULL;
    size_t parent_cidx = 0;
    while (n->type == CBTREE_PAGE_INTERNAL) {
        size_t cidx = bt_node_find_child(n, key, key_len, kpfx);
        BtNode *sw = n->swizzled ? atomic_load_explicit(&n->swizzled[cidx], memory_order_acquire) : NULL;
        parent = n;
        parent_cidx = cidx;
        if (CBTREE_LIKELY(sw != NULL)) {
            node_touch(sw);
            n = sw;
            continue;
        }
        PointRaw pr;
        BtNode *child = NULL;
        st = bt_pager_peek_child(p, n, cidx, &child, &pr, false);
        if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
        if (child) {
            n = child;
            continue;
        }
        BtNode *own = NULL;
        CbtreeStatus dst = bt_node_decode_impl(pr.id, pr.page, p->page_size, p->opts.leaf_slot_headroom,
                                               p->opts.leaf_arena_headroom, false, &own);
        /* The image must still be the current version (see point_raw_done). */
        if (point_raw_done(p, &pr) && dst == CBTREE_OK) {
            n = own;
            *out_owned = true;
            break;
        }
        bt_node_free(own);
        st = bt_pager_pin_child_mut(p, parent, cidx, &n);
        if (CBTREE_UNLIKELY(st != CBTREE_OK)) return st;
    }
    if (CBTREE_UNLIKELY(n->type != CBTREE_PAGE_LEAF)) {
        if (*out_owned) bt_node_free(n);
        *out_owned = false;
        return CBTREE_ERR_CORRUPT_PAGE;
    }
    *out_leaf = n;
    *out_parent = parent;
    *out_parent_cidx = parent_cidx;
    return CBTREE_OK;
}

static CbtreeStatus bt_put_fast(BtPager *p, const uint8_t *key, size_t key_len,
                            const uint8_t *val, size_t val_len, bool *handled,
                            uint64_t *out_sync_lsn) {
    *handled = false;
    if (out_sync_lsn) *out_sync_lsn = 0;
    if (CBTREE_UNLIKELY(p->meta.root_page_id == 0)) return CBTREE_OK;

    uint32_t page_size = p->page_size;
    if (needs_overflow(page_size, key_len, val_len)) return CBTREE_OK;

    uint32_t max_payload = page_size - CBTREE_PAGE_HEADER_SIZE;
    uint32_t kpfx0 = bt_key_prefix(key, key_len);

    int ebr_slot = bt_ebr_enter(&p->ebr);
    BtNode *leaf = NULL;
    BtNode *parent = NULL;
    size_t parent_cidx = 0;
    bool owned = false; /* leaf decoded privately (descend_put_leaf): it becomes the new version */
    CbtreeStatus dst = descend_put_leaf(p, key, key_len, kpfx0, &leaf, &parent, &parent_cidx, &owned);
    if (dst != CBTREE_OK) {
        bt_ebr_exit(&p->ebr, ebr_slot);
        return dst;
    }

    if (!leaf->is_flat || !leaf->uses_arena || leaf->has_heap_ptrs != 0 || !leaf->arena || !leaf->slots) {
        if (owned) bt_node_free(leaf);
        bt_ebr_exit(&p->ebr, ebr_slot);
        return CBTREE_OK;
    }

    bool found = false;
    size_t idx = bt_node_find_leaf(leaf, key, key_len, kpfx0, &found);
    if (found && bt_val_is_overflow(leaf->slots[idx].raw_vlen)) {
        if (owned) bt_node_free(leaf);
        bt_ebr_exit(&p->ebr, ebr_slot);
        return CBTREE_OK;
    }

    uint32_t cur_payload = bt_node_payload_size(leaf);
    if (found) {
        uint16_t old_vl = leaf->slots[idx].raw_vlen;
        uint32_t new_payload = cur_payload - old_vl + (uint32_t)val_len;
        if (new_payload > max_payload ||
            (val_len > old_vl && leaf->arena_size + val_len > leaf->arena_cap)) {
            if (owned) bt_node_free(leaf);
            bt_ebr_exit(&p->ebr, ebr_slot);
            return CBTREE_OK;
        }
    } else {
        uint32_t add_sz = bt_leaf_entry_size((uint16_t)key_len, (uint16_t)val_len);
        if (leaf->count + 1 > leaf->cap ||
            cur_payload + add_sz > max_payload ||
            leaf->arena_size + key_len + val_len > leaf->arena_cap) {
            if (owned) bt_node_free(leaf);
            bt_ebr_exit(&p->ebr, ebr_slot);
            return CBTREE_OK;
        }
    }

    /* Copy-on-Write: build an immutable flat sibling leaf reusing pager slab pool. */
    BtNode *nleaf = owned ? leaf : bt_node_cow_flat_leaf_ex(p, leaf, &p->writer_slabs);
    if (!nleaf) {
        bt_ebr_exit(&p->ebr, ebr_slot);
        return CBTREE_ERR_NOMEM;
    }

    BtMetaPage new_meta = p->meta;
    new_meta.last_lsn++;

    if (found) {
        if (val_len <= nleaf->slots[idx].raw_vlen) {
            if (val_len > 0) memcpy(nleaf->arena + nleaf->slots[idx].v_off, val, val_len);
            nleaf->slots[idx].raw_vlen = (uint16_t)val_len;
        } else {
            uint16_t v_off = (uint16_t)nleaf->arena_size;
            if (val_len > 0) {
                memcpy(nleaf->arena + nleaf->arena_size, val, val_len);
                nleaf->arena_size += (uint32_t)val_len;
            }
            nleaf->slots[idx].v_off = v_off;
            nleaf->slots[idx].raw_vlen = (uint16_t)val_len;
        }
    } else {
        uint32_t old_count = nleaf->count;
        uint16_t old_plen = nleaf->prefix_len;

        uint16_t k_off = (uint16_t)nleaf->arena_size;
        uint8_t *kptr = nleaf->arena + nleaf->arena_size;
        memcpy(kptr, key, key_len);
        nleaf->arena_size += (uint32_t)key_len;

        uint16_t v_off = (uint16_t)nleaf->arena_size;
        if (val_len > 0) {
            memcpy(nleaf->arena + nleaf->arena_size, val, val_len);
            nleaf->arena_size += (uint32_t)val_len;
        }

        if (idx < old_count) {
            size_t tail = old_count - idx;
            memmove(nleaf->key_prefixes + idx + 1, nleaf->key_prefixes + idx, tail * sizeof(uint32_t));
            memmove(nleaf->slots + idx + 1, nleaf->slots + idx, tail * sizeof(BtLeafSlot));
            if (nleaf->hash_tags) {
                memmove(nleaf->hash_tags + idx + 1, nleaf->hash_tags + idx, tail * sizeof(uint8_t));
            }
        }
        nleaf->slots[idx] = (BtLeafSlot){
            .k_off = k_off,
            .k_len = (uint16_t)key_len,
            .v_off = v_off,
            .raw_vlen = (uint16_t)val_len,
        };
        if (nleaf->hash_tags) nleaf->hash_tags[idx] = bt_key_hash_tag(kptr, key_len);
        nleaf->count = (uint16_t)(old_count + 1);

        if (old_count == 1 || (old_plen > 0 && (idx == 0 || idx == old_count))) {
            bt_node_recompute_prefix(nleaf);
        } else {
            nleaf->key_prefixes[idx] = bt_key_prefix_at(kptr, key_len, old_plen);
        }
        new_meta.entry_count++;
    }

    uint8_t *wal_buf = NULL;
    size_t max_bytes = (size_t)CBTREE_WAL_FRAME_HEADER_SIZE + (size_t)page_size +
                       (size_t)CBTREE_WAL_FRAME_HEADER_SIZE + (size_t)CBTREE_META_ENCODED_SIZE;
    CbtreeStatus st = bt_wal_prepare_txn_bytes(p->wal, max_bytes, &wal_buf);
    uint32_t leaf_used = 0;
    uint64_t leaf_state = 0;
    if (st == CBTREE_OK) {
        st = bt_node_encode_state(nleaf, page_size, wal_buf + CBTREE_WAL_FRAME_HEADER_SIZE, &leaf_used, &leaf_state);
    }
    if (st == CBTREE_OK) {
        size_t meta_off = (size_t)CBTREE_WAL_FRAME_HEADER_SIZE + (size_t)leaf_used + (size_t)CBTREE_WAL_FRAME_HEADER_SIZE;
        bt_meta_encode_compact(&new_meta, wal_buf + meta_off);
        CbtreePageID pids[2] = {nleaf->id, CBTREE_META_PAGE_ID};
        uint32_t plens[2] = {leaf_used, CBTREE_META_ENCODED_SIZE};
        uint64_t pstates[2] = {leaf_state, 0};
        int64_t wal_start = 0;
        st = bt_wal_write_txn(p->wal, new_meta.last_lsn, CBTREE_OP_PUT, pids, plens, pstates, 2, false,
                              &p->cache_mu, &p->cache_seq, &wal_start);
        if (st == CBTREE_OK) {
            cache_lock(p);
            bt_wal_index_txn(p->wal, pids, plens, 2, wal_start);
            pager_publish_node_locked(p, nleaf->id, nleaf, parent, parent_cidx, &new_meta);
            cache_unlock(p);
        }
    }
    if (st != CBTREE_OK) {
        bt_ebr_exit(&p->ebr, ebr_slot);
        bt_node_free(nleaf);
        return st;
    }
    bt_ebr_exit(&p->ebr, ebr_slot);
    *handled = true;

    bool ckpt_done = false;
    st = pager_auto_checkpoint(p, &ckpt_done);
    if (st == CBTREE_OK && !ckpt_done && out_sync_lsn && !p->opts.disable_sync) {
        *out_sync_lsn = new_meta.last_lsn;
    }
    return st;
}

/* One put (caller holds write_mu). *route_batch: logical pages are dirty, so the caller must
 * retry through cbtree_put_batch() (physical frames must not follow logical ones in an epoch). */
static CbtreeStatus put_locked(CbtreeDB *db, const void *key, size_t key_len, const void *val, size_t val_len,
                               uint64_t *sync_lsn, bool *route_batch) {
    *sync_lsn = 0;
    *route_batch = false;
    if (db->tx_active) return CBTREE_ERR_TX_ACTIVE;
    if (CBTREE_UNLIKELY(db->pager->logical_dirty_count > 0)) {
        *route_batch = true;
        return CBTREE_OK;
    }
    if (!db->pager->opts.disable_fast_put) {
        bool handled = false;
        CbtreeStatus st = bt_put_fast(db->pager, (const uint8_t *)key, key_len,
                                      (const uint8_t *)val, val_len, &handled, sync_lsn);
        if (st != CBTREE_OK || handled) return st;
    }

    BtTxState ts;
    CbtreeStatus st = bt_tx_state_init(&ts, db->pager);
    if (st == CBTREE_OK) {
        ts.borrow_overflow_vals = true;
        /* write_mu does not stop readers from evicting (and EBR-retiring) cached nodes that
         * tree_put() borrows: hold a guard for the whole operation. */
        int ebr_slot = bt_ebr_enter(&db->pager->ebr);
        st = tree_put(&ts, (const uint8_t *)key, key_len, (const uint8_t *)val, val_len);
        bt_ebr_exit(&db->pager->ebr, ebr_slot); /* the commit publishes tx-owned nodes only */
        if (st == CBTREE_OK) {
            st = bt_tx_state_commit(&ts, CBTREE_OP_PUT, sync_lsn);
        }
        bt_tx_state_destroy(&ts);
    }
    return st;
}

/* Wakes every parked put waiter (some are done, the others may take write_mu now). */
static void put_wake_waiters(CbtreeDB *db) {
    pthread_mutex_lock(&db->put_mu);
    pthread_cond_broadcast(&db->put_cv);
    pthread_mutex_unlock(&db->put_mu);
}

/* Bounds on one coalesced transaction (its dirty set, and the WAL write buffer it grows). */
#define CBTREE_PUT_COALESCE_MAX 64
#define CBTREE_PUT_COALESCE_BYTES (256U * 1024U)

/* Caller holds write_mu: applies the requests from `fifo` (oldest first, up to
 * CBTREE_PUT_COALESCE_MAX) as ONE transaction: one WAL write and one publish for all of them, so
 * the round finishes sooner and more puts share each fdatasync. Nothing is visible before the
 * commit wrote it to the WAL; each put is acknowledged only once that commit is durable, and
 * same-key puts apply in queue order. Returns the first request not taken, or `fifo` itself if
 * the transaction failed (nothing was published: the caller runs the puts one by one, so a
 * failing put cannot fail the others). */
static PutReq *put_coalesce_locked(CbtreeDB *db, PutReq *fifo) {
    BtTxState ts;
    if (bt_tx_state_init(&ts, db->pager) != CBTREE_OK) return fifo;
    ts.borrow_overflow_vals = true;
    PutReq *end = fifo;
    CbtreeStatus st = CBTREE_OK;
    size_t bytes = 0;
    int ebr_slot = bt_ebr_enter(&db->pager->ebr); /* see put_locked() */
    for (int n = 0; end && n < CBTREE_PUT_COALESCE_MAX && st == CBTREE_OK; n++) {
        if (n > 0 && bytes + end->key_len + end->val_len > CBTREE_PUT_COALESCE_BYTES) break;
        bytes += end->key_len + end->val_len;
        st = tree_put(&ts, end->key, end->key_len, end->val, end->val_len);
        end = end->next;
        /* A transaction cannot reuse pages it freed (an overwritten value's overflow chain), so
         * any later allocation in it would extend the file: end the round here. */
        if (ts.freed_len > 0) break;
    }
    bt_ebr_exit(&db->pager->ebr, ebr_slot);
    uint64_t lsn = 0;
    uint64_t lsn0 = db->pager->meta.last_lsn;
    bool published = false;
    if (st == CBTREE_OK) {
        st = bt_tx_state_commit(&ts, CBTREE_OP_BATCH, &lsn);
        /* The commit publishes before its auto-checkpoint: if only that failed, the puts are
         * applied and must not run again; they report the error like a single put would. */
        published = db->pager->meta.last_lsn != lsn0;
    }
    bt_tx_state_destroy(&ts);
    if (st != CBTREE_OK && !published) return fifo; /* nothing applied: one by one */
    while (fifo != end) {
        PutReq *nx = fifo->next; /* read before `done`: its owner may return right after */
        fifo->st = st;
        fifo->sync_lsn = st == CBTREE_OK ? lsn : 0;
        fifo->route_batch = false;
        atomic_store_explicit(&fifo->done, 1, memory_order_release);
        fifo = nx;
    }
    return end;
}

/* Caller holds write_mu (and logical_dirty_count > 0): coalesces up to CBTREE_PUT_COALESCE_MAX
 * consecutive non-overflow puts from `fifo` into ONE compact WALL logical batch, avoiding the
 * route_batch unlock + re-lock storm when concurrent cbtree_put() follows a cbtree_put_batch().
 * Returns the first request not taken, or `fifo` itself if none can run logically (caller falls
 * back to put_locked / route_batch). */
static PutReq *put_coalesce_logical_locked(CbtreeDB *db, PutReq *fifo) {
    BtPager *p = db->pager;
    if (p->cache.cap < 4 || wal_poisoned(p->wal)) return fifo;

    const void *keys[CBTREE_PUT_COALESCE_MAX];
    const void *vals[CBTREE_PUT_COALESCE_MAX];
    size_t klens[CBTREE_PUT_COALESCE_MAX];
    size_t vlens[CBTREE_PUT_COALESCE_MAX];
    size_t n = 0;
    size_t bytes = 0;
    PutReq *end = fifo;
    while (end && n < CBTREE_PUT_COALESCE_MAX) {
        if (needs_overflow(p->page_size, end->key_len, end->val_len)) break;
        if (n > 0 && bytes + end->key_len + end->val_len > CBTREE_PUT_COALESCE_BYTES) break;
        keys[n] = end->key;
        klens[n] = end->key_len;
        vals[n] = end->val;
        vlens[n] = end->val_len;
        bytes += end->key_len + end->val_len;
        n++;
        end = end->next;
    }
    if (n == 0) return fifo;

    if (p->logical_dirty_count * 4 >= (size_t)p->cache.cap * 3) {
        if (bt_pager_checkpoint(p) != CBTREE_OK) return fifo;
        if (p->logical_dirty_count == 0) return fifo; /* now clean: normal WALF coalesce takes over */
    }

    BtTxState ts;
    if (bt_tx_state_init(&ts, p) != CBTREE_OK) return fifo;
    int ebr_slot = bt_ebr_enter(&p->ebr);
    CbtreeStatus st = CBTREE_OK;
    for (size_t i = 0; i < n && st == CBTREE_OK; i++) {
        st = tree_put(&ts, (const uint8_t *)keys[i], klens[i], (const uint8_t *)vals[i], vlens[i]);
    }
    bt_ebr_exit(&p->ebr, ebr_slot);
    if (st != CBTREE_OK) {
        bt_tx_state_destroy(&ts);
        return fifo;
    }

    size_t new_dirty = 0;
    size_t total_dirty_in_ts = 0;
    cache_lock(p);
    for (size_t k = 0; k < ts.slot_count; k++) {
        BtTxSlot *sl = &ts.slots[ts.used_pos[k]];
        if (sl->node && sl->node->is_dirty) {
            total_dirty_in_ts++;
            if (!logical_dirty_has(p, sl->id)) new_dirty++;
        }
    }
    cache_unlock(p);
    if (total_dirty_in_ts >= (size_t)p->cache.cap ||
        p->logical_dirty_count + new_dirty >= (size_t)p->cache.cap) {
        bt_tx_state_destroy(&ts);
        return fifo;
    }

    uint64_t next_lsn = p->meta.last_lsn + 1;
    st = bt_tx_state_prepare_logical(&ts);
    if (st == CBTREE_OK) {
        st = bt_wal_append_logical_batch(p->wal, next_lsn, keys, klens, vals, vlens, n, false);
    }
    bool published = false;
    if (st == CBTREE_OK) {
        st = bt_tx_state_publish_logical(&ts, next_lsn);
        published = (st == CBTREE_OK);
    }
    bt_tx_state_destroy(&ts);
    if (!published) return fifo;

    bool ckpt_done = false;
    CbtreeStatus ckst = pager_auto_checkpoint(p, &ckpt_done);
    uint64_t lsn = (ckst == CBTREE_OK && !ckpt_done && !p->opts.disable_sync) ? next_lsn : 0;
    while (fifo != end) {
        PutReq *nx = fifo->next;
        fifo->st = ckst;
        fifo->sync_lsn = lsn;
        fifo->route_batch = false;
        atomic_store_explicit(&fifo->done, 1, memory_order_release);
        fifo = nx;
    }
    return end;
}

/* Caller holds write_mu: runs the queued puts, oldest first (a few rounds of arrivals, so one
 * holder cannot keep write_mu indefinitely; none once the checkpointer is waiting for it). */
static void put_combine_locked(CbtreeDB *db) {
    for (int round = 0; round < 4; round++) {
        if (round > 0 && atomic_load_explicit(&db->pager->ckpt_lock_wait, memory_order_relaxed)) return;
        PutReq *list = atomic_exchange_explicit(&db->put_q, NULL, memory_order_acquire);
        if (!list) return;
        PutReq *fifo = NULL;
        while (list) {
            PutReq *nx = list->next;
            list->next = fifo;
            fifo = list;
            list = nx;
        }
        while (fifo && !db->tx_active) {
            if (db->pager->logical_dirty_count > 0) {
                PutReq *rest = put_coalesce_logical_locked(db, fifo);
                if (rest == fifo) break;
                fifo = rest;
            } else if (fifo->next && !db->pager->opts.disable_sync) {
                PutReq *rest = put_coalesce_locked(db, fifo);
                if (rest == fifo) break; /* failed, nothing applied: one by one below */
                fifo = rest;
            } else {
                break;
            }
        }
        while (fifo) {
            PutReq *nx = fifo->next; /* read before `done`: its owner may return right after */
            fifo->st = put_locked(db, fifo->key, fifo->key_len, fifo->val, fifo->val_len,
                                  &fifo->sync_lsn, &fifo->route_batch);
            atomic_store_explicit(&fifo->done, 1, memory_order_release);
            fifo = nx;
        }
        put_wake_waiters(db); /* completed puts return without waiting for write_mu */
    }
}

/* Durable puts from many threads are combined: each queues itself, and whichever writer gets
 * write_mu runs the queued puts, coalescing each round's into one transaction
 * (put_coalesce_locked). Waiters spin briefly, then park until their put is done (and run the
 * queue themselves if they get write_mu first). Each caller then waits for its commit to be
 * durable (group commit), so writers stop sleeping on write_mu between their durability wait
 * and their next commit, and more puts share each fdatasync. No-sync puts take write_mu directly
 * when it is free and nobody is queued (the single-leaf fast path, then they serve the queue);
 * under contention they queue too, and wait by spinning and yielding rather than parking, since
 * their round finishes in microseconds (4-64 writers: +8-21% over blocking on write_mu). */
CbtreeStatus cbtree_put(CbtreeDB *db, const void *key, size_t key_len, const void *val, size_t val_len) {
    if (!db) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus wck = db_check_writable(db);
    if (wck != CBTREE_OK) return wck;

    CbtreeStatus vst = validate_kv(db->pager->page_size, key, key_len, val, val_len);
    if (vst != CBTREE_OK) return vst;

    uint64_t sync_lsn = 0;
    bool route_batch = false;
    CbtreeStatus st;
    bool nosync = db->pager->opts.disable_sync;
    if (nosync && atomic_load_explicit(&db->put_q, memory_order_relaxed) == NULL &&
        !atomic_load_explicit(&db->pager->ckpt_lock_wait, memory_order_relaxed) &&
        pthread_mutex_trylock(&db->write_mu) == 0) {
        /* No-sync and uncontended: put directly, then serve whatever queued meanwhile. */
        st = put_locked(db, key, key_len, val, val_len, &sync_lsn, &route_batch);
        bool queued = atomic_load_explicit(&db->put_q, memory_order_relaxed) != NULL;
        if (queued) put_combine_locked(db);
        pthread_mutex_unlock(&db->write_mu);
        if (queued) put_wake_waiters(db);
    } else {
        PutReq r = {.key = key, .key_len = key_len, .val = val, .val_len = val_len};
        atomic_init(&r.done, 0);
        PutReq *head = atomic_load_explicit(&db->put_q, memory_order_relaxed);
        do {
            r.next = head;
        } while (!atomic_compare_exchange_weak_explicit(&db->put_q, &head, &r, memory_order_release,
                                                        memory_order_relaxed));
        /* A waiter never sleeps on write_mu: its put may complete (and become visible) while a
         * later holder keeps write_mu, and the call must then return at once. It parks on put_cv
         * instead, which combiners broadcast; the timed wait covers write_mu being released by
         * holders that do not combine (transactions, checkpoints). */
        long park_ns = 50000;
        for (int spin = 0; !atomic_load_explicit(&r.done, memory_order_acquire); spin++) {
            if (!atomic_load_explicit(&db->pager->ckpt_lock_wait, memory_order_relaxed) &&
                pthread_mutex_trylock(&db->write_mu) == 0) {
                put_combine_locked(db);
                pthread_mutex_unlock(&db->write_mu);
                put_wake_waiters(db);
                park_ns = 50000;
            } else if (spin < 256) {
                CBTREE_CPU_RELAX();
            } else if (nosync && spin < 256 + 4096) {
                /* A no-sync put completes in ~2 us: parking (a futex round trip) costs more than
                 * waiting, and yielding lets the combiner run when threads outnumber cores. */
                sched_yield();
            } else {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += park_ns;
                if (ts.tv_nsec >= 1000000000L) {
                    ts.tv_sec++;
                    ts.tv_nsec -= 1000000000L;
                }
                pthread_mutex_lock(&db->put_mu);
                if (!atomic_load_explicit(&r.done, memory_order_acquire)) {
                    (void)pthread_cond_timedwait(&db->put_cv, &db->put_mu, &ts);
                }
                pthread_mutex_unlock(&db->put_mu);
                if (park_ns < 2000000) park_ns *= 2;
            }
        }
        st = r.st;
        sync_lsn = r.sync_lsn;
        route_batch = r.route_batch;
    }
    if (route_batch) return cbtree_put_batch(db, &key, &key_len, &val, &val_len, 1);
    if (st == CBTREE_OK && sync_lsn > 0) st = bt_wal_wait_durable(db->pager->wal, sync_lsn);
    return st;
}

typedef struct {
    const uint8_t *key;
    const uint8_t *val;
    uint32_t prefix;
    uint32_t sort_key;
    uint16_t klen;
    uint16_t vlen;
} BtBatchItem;

/*
 * Attempts an O(1) in-place insert/update into a flat CoW leaf staged inside `ts`.
 * Returns true if absorbed into the flat leaf (keeping is_flat=1 for zero-copy
 * publication into LRU cache); returns false if the leaf needs resizing/splitting.
 */
static bool try_flat_leaf_put(BtTxState *ts, BtNode *leaf,
                              const uint8_t *key, uint16_t kl,
                              const uint8_t *val, uint16_t vl, uint32_t kpfx0) {
    if (!leaf->is_flat || !leaf->uses_arena || leaf->has_heap_ptrs != 0 || !leaf->arena || !leaf->slots) {
        return false;
    }
    uint32_t max_payload = ts->pager->page_size - CBTREE_PAGE_HEADER_SIZE;
    bool found = false;
    size_t idx = bt_node_find_leaf(leaf, key, kl, kpfx0, &found);
    if (found && bt_val_is_overflow(leaf->slots[idx].raw_vlen)) return false;

    uint32_t cur_pay = bt_node_payload_size(leaf);
    if (found) {
        uint16_t old_vl = leaf->slots[idx].raw_vlen;
        /* Overwrite in-place inside our private CoW leaf when new value fits in existing slot
         * (zero arena bloat, zero unflatten/compaction churn on repeated updates!). */
        if (vl <= old_vl) {
            if (vl > 0) memcpy(leaf->arena + leaf->slots[idx].v_off, val, vl);
            leaf->slots[idx].raw_vlen = vl;
            return true;
        }
        uint32_t new_pay = cur_pay - old_vl + (uint32_t)vl;
        if (new_pay > max_payload || leaf->arena_size + vl > leaf->arena_cap) return false;
        uint16_t v_off = (uint16_t)leaf->arena_size;
        if (vl > 0) {
            memcpy(leaf->arena + leaf->arena_size, val, vl);
            leaf->arena_size += (uint32_t)vl;
        }
        leaf->slots[idx].v_off = v_off;
        leaf->slots[idx].raw_vlen = vl;
        return true;
    }

    uint32_t add_sz = bt_leaf_entry_size(kl, vl);
    if (leaf->count + 1 > leaf->cap ||
        cur_pay + add_sz > max_payload ||
        leaf->arena_size + kl + vl > leaf->arena_cap) {
        return false;
    }

    uint32_t old_count = leaf->count;
    uint16_t old_plen = leaf->prefix_len;

    uint16_t k_off = (uint16_t)leaf->arena_size;
    uint8_t *kptr = leaf->arena + leaf->arena_size;
    memcpy(kptr, key, kl);
    leaf->arena_size += (uint32_t)kl;

    uint16_t v_off = (uint16_t)leaf->arena_size;
    if (vl > 0) {
        memcpy(leaf->arena + leaf->arena_size, val, vl);
        leaf->arena_size += (uint32_t)vl;
    }

    if (idx < old_count) {
        size_t tail = old_count - idx;
        memmove(leaf->key_prefixes + idx + 1, leaf->key_prefixes + idx, tail * sizeof(uint32_t));
        memmove(leaf->slots + idx + 1, leaf->slots + idx, tail * sizeof(BtLeafSlot));
        if (leaf->hash_tags) {
            memmove(leaf->hash_tags + idx + 1, leaf->hash_tags + idx, tail * sizeof(uint8_t));
        }
    }
    leaf->slots[idx] = (BtLeafSlot){.k_off = k_off, .k_len = kl, .v_off = v_off, .raw_vlen = vl};
    if (leaf->hash_tags) leaf->hash_tags[idx] = bt_key_hash_tag(kptr, kl);
    leaf->count = (uint16_t)(old_count + 1);
    ts->meta.entry_count++;

    bool full_recompute = old_count == 1;
    if (!full_recompute && old_plen > 0 && (idx == 0 || idx == old_count)) {
        /* See tree_put_ex: recompute only if the new first/last key changed the common prefix. */
        const BtLeafSlot *f = &leaf->slots[0], *l = &leaf->slots[old_count];
        full_recompute = bt_common_prefix_len(leaf->arena + f->k_off, f->k_len, leaf->arena + l->k_off, l->k_len) !=
                         old_plen;
    }
    if (full_recompute) {
        bt_node_recompute_prefix(leaf);
    } else {
        leaf->key_prefixes[idx] = bt_key_prefix_at(kptr, kl, old_plen);
    }
    return true;
}

/* Converts a flat leaf inside `ts` to a resizable mutable node before split/expansion. */
static CbtreeStatus tx_unflatten_node(BtTxState *ts, BtNode *leaf) {
    if (!leaf->is_flat) return CBTREE_OK;
    BtNode *mut = bt_node_clone_mutable(leaf);
    if (!mut) return CBTREE_ERR_NOMEM;
    return tx_slot_put(ts, leaf->id, mut, true);
}

static void tx_log_drop(CbtreeTx *tx);

static CbtreeStatus put_batch_impl(CbtreeDB *db,
                                   const void *const *keys, const size_t *key_lens,
                                   const void *const *vals, const size_t *val_lens,
                                   size_t count);

CbtreeStatus cbtree_put_batch(CbtreeDB *db,
                              const void *const *keys, const size_t *key_lens,
                              const void *const *vals, const size_t *val_lens,
                              size_t count) {
    if (!db || db->pager->opts.disable_sync || !db->pager->wal) {
        return put_batch_impl(db, keys, key_lens, vals, val_lens, count);
    }
    /* Visible to the group-commit leader so it waits briefly for other batches still being
     * applied under write_mu instead of flushing alone. */
    BtWAL *w = db->pager->wal;
    atomic_fetch_add_explicit(&w->inflight_batches, 1, memory_order_relaxed);
    CbtreeStatus st = put_batch_impl(db, keys, key_lens, vals, val_lens, count);
    atomic_fetch_sub_explicit(&w->inflight_batches, 1, memory_order_relaxed);
    return st;
}

static CbtreeStatus put_batch_impl(CbtreeDB *db,
                                   const void *const *keys, const size_t *key_lens,
                                   const void *const *vals, const size_t *val_lens,
                                   size_t count) {
    if (!db) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus wck = db_check_writable(db);
    if (wck != CBTREE_OK) return wck;
    if (count == 0) return CBTREE_OK;
    if (!keys || !key_lens || !vals || !val_lens) return CBTREE_ERR_INVALID_ARG;

    uint32_t page_size = db->pager->page_size;
    bool has_overflow = false;
    size_t wall_pay_len = 0;
    for (size_t i = 0; i < count; i++) {
        CbtreeStatus vst = validate_kv(page_size, keys[i], key_lens[i], vals[i], val_lens[i]);
        if (vst != CBTREE_OK) return vst;
        if (needs_overflow(page_size, key_lens[i], val_lens[i])) has_overflow = true;
        wall_pay_len += 7U + key_lens[i] + val_lens[i];
    }

    /* Fall back to atomic WALF transaction only when any entry requires overflow pages
     * (or cache capacity is tiny < 4 pages). Large non-overflow batches stay on the compact
     * WALL + radix + CoW flat-leaf path; actual dirty-page count is checked after apply. */
    if (has_overflow || db->pager->cache.cap < 4) {
        CbtreeTx *tx = NULL;
        CbtreeStatus st = cbtree_begin(db, &tx);
        if (st != CBTREE_OK) return st;
        tx_log_drop(tx); /* staged below without recording: overflow values commit physically */
        tx->ts.borrow_overflow_vals = true; /* caller's vals[] remain valid until commit returns */
        /* One EBR guard for the whole loop (cbtree_tx_put() would take one per key). */
        int ebr_slot = bt_ebr_enter(&db->pager->ebr);
        for (size_t i = 0; i < count && st == CBTREE_OK; i++) {
            st = tree_put(&tx->ts, (const uint8_t *)keys[i], key_lens[i], (const uint8_t *)vals[i], val_lens[i]);
        }
        bt_ebr_exit(&db->pager->ebr, ebr_slot);
        if (st != CBTREE_OK) {
            cbtree_tx_rollback(tx);
            return st;
        }
        return cbtree_tx_commit(tx);
    }

    /* Pre-serialize WALL payload + compute payload CRC32 OUTSIDE write_mu so multi-worker
     * callers overlap serialization and hashing instead of serializing them on write_mu. */
    alignas(64) uint8_t stack_wall[32768];
    uint8_t *wall_buf = NULL;
    uint32_t wall_pay_crc0 = 0;
    if (count >= 4) {
        size_t total_wall = (size_t)CBTREE_WAL_LOGICAL_HDR_SIZE + wall_pay_len;
        wall_buf = (total_wall <= sizeof(stack_wall)) ? stack_wall : bt_alloc_aligned64(total_wall);
        if (!wall_buf) return CBTREE_ERR_NOMEM;
        uint8_t *pay = wall_buf + CBTREE_WAL_LOGICAL_HDR_SIZE;
        size_t woff = 0;
        for (size_t i = 0; i < count; i++) {
            size_t kl = key_lens[i];
            size_t vl = val_lens[i];
            pay[woff++] = 1; /* PUT */
            bt_put_u16(pay + woff, (uint16_t)kl);
            woff += 2;
            bt_put_u32(pay + woff, (uint32_t)vl);
            woff += 4;
            if (kl > 0) {
                memcpy(pay + woff, keys[i], kl);
                woff += kl;
            }
            if (vl > 0) {
                memcpy(pay + woff, vals[i], vl);
                woff += vl;
            }
        }
        wall_pay_crc0 = bt_crc32_update(0, pay, wall_pay_len);
    }

    /* O(n) stable radix sort on the first diverging bytes (past any shared batch prefix such as
     * "key:0000000") for batches >= 128; stack buffer for <= 512 items (0 malloc!). */
    BtBatchItem stack_items[512];
    BtBatchItem *items = (count <= 512) ? stack_items : malloc(count * sizeof(BtBatchItem));
    if (!items) {
        if (wall_buf && wall_buf != stack_wall) free(wall_buf);
        return CBTREE_ERR_NOMEM;
    }
    if (count >= 128) {
        uint16_t base_plen = bt_common_prefix_len((const uint8_t *)keys[0], key_lens[0],
                                                  (const uint8_t *)keys[count >> 1], key_lens[count >> 1]);
        if (base_plen > 0) {
            uint16_t bp2 = bt_common_prefix_len((const uint8_t *)keys[0], key_lens[0],
                                                (const uint8_t *)keys[count - 1], key_lens[count - 1]);
            if (bp2 < base_plen) base_plen = bp2;
        }
        BtBatchItem *tmp = malloc(count * sizeof(BtBatchItem));
        if (!tmp) {
            if (items != stack_items) free(items);
            if (wall_buf && wall_buf != stack_wall) free(wall_buf);
            return CBTREE_ERR_NOMEM;
        }
        uint32_t c0[256], c1[256];
        memset(c0, 0, sizeof(c0));
        memset(c1, 0, sizeof(c1));
        for (size_t i = 0; i < count; i++) {
            uint32_t pfx = bt_key_prefix((const uint8_t *)keys[i], key_lens[i]);
            uint32_t sk = (base_plen == 0) ? pfx : bt_key_prefix_at((const uint8_t *)keys[i], key_lens[i], base_plen);
            items[i] = (BtBatchItem){
                .key = (const uint8_t *)keys[i],
                .val = (const uint8_t *)vals[i],
                .prefix = pfx,
                .sort_key = sk,
                .klen = (uint16_t)key_lens[i],
                .vlen = (uint16_t)val_lens[i],
            };
            c0[(sk >> 16) & 0xFFU]++;
            c1[(sk >> 24) & 0xFFU]++;
        }
        uint32_t p0 = 0, p1 = 0;
        int nb0 = 0, nb1 = 0;
        for (int b = 0; b < 256; b++) {
            if (c0[b] > 0) nb0++;
            if (c1[b] > 0) nb1++;
            uint32_t v0 = c0[b]; c0[b] = p0; p0 += v0;
            uint32_t v1 = c1[b]; c1[b] = p1; p1 += v1;
        }
        if (nb0 > 1 && nb1 > 1) {
            for (size_t i = 0; i < count; i++) tmp[c0[(items[i].sort_key >> 16) & 0xFFU]++] = items[i];
            for (size_t i = 0; i < count; i++) items[c1[(tmp[i].sort_key >> 24) & 0xFFU]++] = tmp[i];
        } else if (nb1 > 1) {
            for (size_t i = 0; i < count; i++) tmp[c1[(items[i].sort_key >> 24) & 0xFFU]++] = items[i];
            memcpy(items, tmp, count * sizeof(BtBatchItem));
        } else if (nb0 > 1) {
            for (size_t i = 0; i < count; i++) tmp[c0[(items[i].sort_key >> 16) & 0xFFU]++] = items[i];
            memcpy(items, tmp, count * sizeof(BtBatchItem));
        }
        free(tmp);
    } else {
        for (size_t i = 0; i < count; i++) {
            items[i] = (BtBatchItem){
                .key = (const uint8_t *)keys[i],
                .val = (const uint8_t *)vals[i],
                .prefix = bt_key_prefix((const uint8_t *)keys[i], key_lens[i]),
                .sort_key = 0,
                .klen = (uint16_t)key_lens[i],
                .vlen = (uint16_t)val_lens[i],
            };
        }
    }

    uint64_t sync_lsn = 0;
    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        if (items != stack_items) free(items);
        if (wall_buf && wall_buf != stack_wall) free(wall_buf);
        return CBTREE_ERR_TX_ACTIVE;
    }

    BtPager *p = db->pager;
    /* Preserve No-Steal headroom: checkpoint before starting if prior logical dirty set already >= 3/4 cache. */
    if (p->logical_dirty_count * 4 >= (size_t)p->cache.cap * 3) {
        CbtreeStatus cst = bt_pager_checkpoint(p);
        if (cst != CBTREE_OK) {
            pthread_mutex_unlock(&db->write_mu);
            if (items != stack_items) free(items);
            if (wall_buf && wall_buf != stack_wall) free(wall_buf);
            return cst;
        }
    }

    uint64_t next_lsn = p->meta.last_lsn + 1;
    CbtreeStatus st = CBTREE_OK;

    /* Ultra-fast 1-item Logical WAL path: apply CoW in-memory FIRST, then append WALL, then publish! */
    if (count == 1 && p->meta.root_page_id != 0) {
        int ebr_slot = bt_ebr_enter(&p->ebr);
        BtNode *leaf = NULL, *parent = NULL;
        size_t parent_cidx = 0;
        CbtreeStatus dst = descend_swizzled_leaf(p, items[0].key, items[0].klen,
                                                 items[0].prefix, &leaf, &parent, &parent_cidx);
        if (dst == CBTREE_OK && leaf->is_flat && leaf->uses_arena && !leaf->has_heap_ptrs && leaf->arena) {
            BtNode *nleaf = bt_node_cow_flat_leaf_ex(p, leaf, &p->writer_slabs);
            if (nleaf) {
                BtTxState dummy_ts;
                dummy_ts.pager = p;
                dummy_ts.meta = p->meta;
                dummy_ts.meta.last_lsn = next_lsn;
                if (try_flat_leaf_put(&dummy_ts, nleaf, items[0].key, items[0].klen,
                                      items[0].val, items[0].vlen, items[0].prefix)) {
                    /* Reserve the dirty-set slot (OOM fails before any WAL write), append the
                     * WALL record without cache_mu, then mark dirty and publish in ONE cache_mu
                     * section: a reader can never evict the new leaf as clean. */
                    cache_lock(p);
                    st = logical_dirty_reserve(p, 1);
                    cache_unlock(p);
                    if (st == CBTREE_OK) {
                        st = bt_wal_append_logical_batch(p->wal, next_lsn, keys, key_lens, vals, val_lens,
                                                         count, false);
                    }
                    if (st == CBTREE_OK) {
                        cache_lock(p);
                        (void)logical_dirty_add(p, nleaf->id); /* capacity reserved: cannot fail */
                        pager_publish_node_locked(p, nleaf->id, nleaf, parent, parent_cidx, &dummy_ts.meta);
                        cache_unlock(p);
                    }
                    if (st != CBTREE_OK) {
                        bt_node_free(nleaf);
                        bt_ebr_exit(&p->ebr, ebr_slot);
                        pthread_mutex_unlock(&db->write_mu);
                        if (items != stack_items) free(items);
                        if (wall_buf && wall_buf != stack_wall) free(wall_buf);
                        return st;
                    }
                    bt_ebr_exit(&p->ebr, ebr_slot);
                    bool ckpt_done = false;
                    st = pager_auto_checkpoint(p, &ckpt_done);
                    if (st == CBTREE_OK && !ckpt_done && !p->opts.disable_sync) sync_lsn = next_lsn;
                    pthread_mutex_unlock(&db->write_mu);
                    if (items != stack_items) free(items);
                    if (wall_buf && wall_buf != stack_wall) free(wall_buf);
                    if (st == CBTREE_OK && sync_lsn > 0) st = bt_wal_wait_durable(p->wal, sync_lsn);
                    return st;
                }
                bt_node_free(nleaf);
            }
        }
        bt_ebr_exit(&p->ebr, ebr_slot);
    }

    /* 1. Apply radix-clustered batch into private BtTxState FIRST (so NOMEM never writes phantom WAL!). */
    BtTxState ts;
    st = bt_tx_state_init(&ts, p);
    if (st == CBTREE_OK) {
        int ebr_slot = bt_ebr_enter(&p->ebr);
        BtNode *cursor_leaf = NULL;
        for (size_t i = 0; i < count; i++) {
            const uint8_t *ik = items[i].key;
            uint16_t ikl = items[i].klen;
            const uint8_t *iv = items[i].val;
            uint16_t ivl = items[i].vlen;
            uint32_t ipfx = items[i].prefix;

            /* Fast path 1: O(1) Leaf-Cursor hit (strictly inside last leaf's bounds). */
            if (cursor_leaf && cursor_leaf->count >= 2) {
                size_t k0l = 0, knl = 0;
                const uint8_t *k0 = bt_leaf_key_at(cursor_leaf, 0, &k0l);
                const uint8_t *kn = bt_leaf_key_at(cursor_leaf, cursor_leaf->count - 1, &knl);
                if (bt_bytes_cmp(ik, ikl, k0, k0l) > 0 && bt_bytes_cmp(ik, ikl, kn, knl) < 0) {
                    if (cursor_leaf->is_flat) {
                        if (try_flat_leaf_put(&ts, cursor_leaf, ik, ikl, iv, ivl, ipfx)) {
                            continue;
                        }
                        st = tx_unflatten_node(&ts, cursor_leaf);
                        cursor_leaf = NULL;
                        if (st != CBTREE_OK) break;
                    }
                }
            }

            /* Fast path 2: lock-free swizzled descent (hoisted EBR => 1 fence per batch!). */
            if (ts.meta.root_page_id != 0) {
                const BtNode *peek = NULL;
                const BtNode *parent_peek = NULL;
                size_t parent_cidx = 0;
                CbtreePageID cid = ts.meta.root_page_id;
                bool reached_leaf = false;

                BtTxSlot *rslot = tx_slot_find(&ts, cid);
                if (rslot && rslot->node) {
                    peek = rslot->node;
                } else {
                    BtNode *rn = NULL;
                    st = bt_pager_pin_root(p, &rn);
                    peek = rn;
                }

                while (st == CBTREE_OK && peek) {
                    if (peek->type == CBTREE_PAGE_LEAF) {
                        reached_leaf = true;
                        break;
                    }
                    if (peek->type != CBTREE_PAGE_INTERNAL) {
                        st = CBTREE_ERR_CORRUPT_PAGE;
                        break;
                    }
                    size_t cidx = bt_node_find_child(peek, ik, ikl, ipfx);
                    parent_peek = peek;
                    parent_cidx = cidx;
                    cid = peek->children[cidx];
                    BtTxSlot *cslot = tx_slot_find(&ts, cid);
                    if (cslot && cslot->node) {
                        peek = cslot->node;
                    } else if (peek->swizzled) {
                        BtNode *sw = atomic_load_explicit(&peek->swizzled[cidx], memory_order_acquire);
                        if (CBTREE_LIKELY(sw != NULL)) {
                            peek = sw;
                        } else {
                            BtNode *ch = NULL;
                            st = bt_pager_pin_child_mut(p, (BtNode *)peek, cidx, &ch);
                            peek = ch;
                        }
                    } else {
                        st = bt_pager_pin_node(p, cid, &peek);
                    }
                }
                if (st != CBTREE_OK) break;

                if (reached_leaf && peek->is_flat) {
                    BtTxSlot *existing = tx_slot_find(&ts, cid);
                    BtNode *target = NULL;
                    if (existing && existing->node) {
                        target = existing->node;
                    } else {
                        target = bt_node_cow_flat_leaf_ex(p, peek, &p->writer_slabs);
                        if (!target) { st = CBTREE_ERR_NOMEM; break; }
                        if (parent_peek && parent_peek->swizzled) {
                            target->swizzle_parent = (BtNode *)(uintptr_t)parent_peek->id;
                            target->swizzle_parent_idx = (uint32_t)parent_cidx;
                        }
                        st = tx_slot_put(&ts, cid, target, true);
                        if (st != CBTREE_OK) break;
                    }

                    if (try_flat_leaf_put(&ts, target, ik, ikl, iv, ivl, ipfx)) {
                        cursor_leaf = target;
                        continue;
                    }
                    st = tx_unflatten_node(&ts, target);
                    cursor_leaf = NULL;
                    if (st != CBTREE_OK) break;
                }
            }

            st = tree_put_ex(&ts, ik, ikl, iv, ivl, &cursor_leaf);
            if (st != CBTREE_OK) break;
        }

        /* All borrowed cached nodes are dead past this loop (ts owns private copies and
         * swizzle_parent stores integer page IDs): exit EBR BEFORE publishing so
         * pager_publish_done_locked() can advance the epoch and refill slab_pool! */
        bt_ebr_exit(&p->ebr, ebr_slot);

        /* 2. Check exact dirty-page count: if prior dirty pages + this batch >= cache.cap, flush prior
         * dirty pages first so this batch can STILL commit via compact WALL whenever new_dirty < cap;
         * fall back to atomic WALF only if this single batch alone exceeds cache.cap. */
        bool committed_walf = false;
        if (st == CBTREE_OK) {
            size_t new_dirty = 0;
            size_t total_dirty_in_ts = 0;
            bool all_flat = true;
            for (size_t k = 0; k < ts.slot_count; k++) {
                BtNode *nd = ts.slots[ts.used_pos[k]].node;
                if (nd && nd->is_dirty) {
                    total_dirty_in_ts++;
                    if (!tx_node_cache_ready(nd)) all_flat = false;
                }
            }
            bool prepared_in_lock = false;
            cache_lock(p); /* the background checkpointer may rebuild the set */
            for (size_t k = 0; k < ts.slot_count; k++) {
                BtTxSlot *sl = &ts.slots[ts.used_pos[k]];
                if (sl->node && sl->node->is_dirty && !logical_dirty_has(p, sl->id)) new_dirty++;
            }
            /* Fast path: merge logical_dirty_reserve into this same cache_mu section when all dirty
             * nodes are already flat and no checkpoint / WALF fallback is needed! */
            if (all_flat && total_dirty_in_ts < (size_t)p->cache.cap &&
                (p->logical_dirty_count == 0 || p->logical_dirty_count + new_dirty < (size_t)p->cache.cap)) {
                st = bt_tx_state_prepare_logical_ex(&ts, false);
                prepared_in_lock = true;
            }
            cache_unlock(p);
            ckpt_test_hook(6);

            if (!prepared_in_lock) {
                /* A checkpoint published since cache_unlock() shrinks the count: test the batch alone too. */
                if (p->logical_dirty_count > 0 &&
                    (total_dirty_in_ts >= (size_t)p->cache.cap ||
                     p->logical_dirty_count + new_dirty >= (size_t)p->cache.cap)) {
                    st = bt_pager_checkpoint(p);
                    if (st == CBTREE_OK) {
                        ts.meta.checkpoint_epoch = p->meta.checkpoint_epoch;
                        ts.meta.checkpoint_lsn = p->meta.checkpoint_lsn;
                        next_lsn = p->meta.last_lsn + 1;
                    }
                }
                if (st == CBTREE_OK && total_dirty_in_ts >= (size_t)p->cache.cap) {
                    ts.has_op = true;
                    st = bt_tx_state_commit(&ts, CBTREE_OP_BATCH, &sync_lsn);
                    committed_walf = true;
                } else if (st == CBTREE_OK) {
                    st = bt_tx_state_prepare_logical(&ts);
                }
            }
            if (!committed_walf && st == CBTREE_OK) {
                /* 3. Write compact Logical WAL Batch, then publish zero-copy into cache. */
                if (wall_buf) {
                    st = bt_wal_append_logical_prepacked(p->wal, next_lsn, count, wall_buf,
                                                         wall_pay_len, wall_pay_crc0, false);
                } else {
                    st = bt_wal_append_logical_batch(p->wal, next_lsn, keys, key_lens, vals, val_lens, count, false);
                }
                if (st == CBTREE_OK) {
                    st = bt_tx_state_publish_logical(&ts, next_lsn);
                }
            }
        }
        bt_tx_state_destroy(&ts);

        if (committed_walf) {
            pthread_mutex_unlock(&db->write_mu);
            if (items != stack_items) free(items);
            if (wall_buf && wall_buf != stack_wall) free(wall_buf);
            if (st == CBTREE_OK && sync_lsn > 0) st = bt_wal_wait_durable(p->wal, sync_lsn);
            return st;
        }
    }

    bool ckpt_done = false;
    if (st == CBTREE_OK) st = pager_auto_checkpoint(p, &ckpt_done);
    if (st == CBTREE_OK && !ckpt_done && !p->opts.disable_sync) sync_lsn = next_lsn;
    pthread_mutex_unlock(&db->write_mu);
    if (items != stack_items) free(items);
    if (wall_buf && wall_buf != stack_wall) free(wall_buf);

    /* 3. Flush Logical WAL to NVMe via group commit BEFORE returning CBTREE_OK! */
    if (st == CBTREE_OK && sync_lsn > 0) {
        st = bt_wal_wait_durable(p->wal, sync_lsn);
    }
    return st;
}

static CbtreeStatus logical_delete_locked(CbtreeDB *db, const void *key, size_t key_len,
                                          bool *out_deleted, uint64_t *out_sync_lsn);

/* Lock-free concurrent read protected by EBR (zero mutexes on hot cache!). */
CbtreeStatus cbtree_get(CbtreeDB *db, const void *key, size_t key_len, uint8_t **out_val, size_t *out_len) {
    if (!db || !out_val) return CBTREE_ERR_INVALID_ARG;
    if (!key || key_len == 0) return CBTREE_ERR_KEY_EMPTY;

    for (;;) {
        uint64_t seq0 = read_attempt_begin(db->pager);
        int slot = bt_ebr_enter(&db->pager->ebr);
        ReadCtx ctx = {.pager = db->pager, .ts = NULL};
        CbtreeStatus st = tree_get(&ctx, (const uint8_t *)key, key_len, out_val, out_len);
        bt_ebr_exit(&db->pager->ebr, slot);
        if (CBTREE_LIKELY(st != (CbtreeStatus)CBTREE_INTERNAL_RETRY)) return st;
        if (!read_attempt_should_retry(db->pager, seq0)) return CBTREE_ERR_CORRUPT_PAGE;
    }
}

/* Lock-free, zero-malloc concurrent read protected by EBR. */
CbtreeStatus cbtree_get_into(CbtreeDB *db, const void *key, size_t key_len, void *buf, size_t buf_cap, size_t *out_len) {
    if (CBTREE_UNLIKELY(!db || (!buf && buf_cap > 0))) return CBTREE_ERR_INVALID_ARG;
    if (CBTREE_UNLIKELY(!key || key_len == 0)) return CBTREE_ERR_KEY_EMPTY;

    for (;;) {
        uint64_t seq0 = read_attempt_begin(db->pager);
        int slot = bt_ebr_enter(&db->pager->ebr);
        ReadCtx ctx = {.pager = db->pager, .ts = NULL};
        CbtreeStatus st = tree_get_into(&ctx, (const uint8_t *)key, key_len, (uint8_t *)buf, buf_cap, out_len);
        bt_ebr_exit(&db->pager->ebr, slot);
        if (CBTREE_LIKELY(st != (CbtreeStatus)CBTREE_INTERNAL_RETRY)) return st;
        if (!read_attempt_should_retry(db->pager, seq0)) return CBTREE_ERR_CORRUPT_PAGE;
    }
}

/* ==================== High-QD io_uring Wave Batch Get ==================== */

typedef struct {
    const BtNode *cur;
    const BtNode *wait_parent;
    size_t wait_cidx;
    CbtreePageID wait_pid;
    uint32_t kpfx;
    uint64_t seq0;
    uint8_t state; /* 0 = active, 1 = waiting_io, 2 = done, 3 = need_retry */
} BtGetBatchCursor;

typedef struct {
    CbtreePageID pid;
    bool in_wal;
    const BtWAL *wal; /* WAL (active or frozen) holding frame `packed` when in_wal */
    int wal_fd;
    int64_t packed;
    uint64_t reset0;
    const BtMap *map;
    int db_fd;
    uint8_t *raw;
    BtNode *decoded;
    CbtreeStatus io_st;
    bool use_uring;
    int uring_res;
    bool raw_ok;      /* the admission filter rejected the page: a leaf is searched, not cached */
    bool raw_done;    /* its waiting keys were answered from `raw` */
    uint64_t src0;    /* src_seq when the source was snapshotted (see point_raw_done) */
} BtGetBatchMiss;

/* Keys per get_batch_chunk(): every wave rescans all cursors of a chunk, and the chunk holds one
 * EBR guard throughout, so large batches are split (a wave still issues up to 64 reads). */
#define CBTREE_GET_BATCH_CHUNK 256

/* Caller holds cache_mu: true iff missed page `id` should not be cached (see pager_admit_locked).
 * Like the point-read fast path, a miss whose sketch estimate does not beat the last victim's
 * (admit_floor) is rejected without searching for a victim under the lock; every 64th such miss
 * of a thread takes the full decision so the floor stays fresh. */
static bool get_batch_reject_locked(BtPager *p, CbtreePageID id) {
    if (!p->freq) return false;
    static _Thread_local uint32_t tl_resample_batch;
    uint32_t f = freq_bump(p, id);
    if (p->cache.count >= p->cache.cap && (++tl_resample_batch & 63U) &&
        f <= atomic_load_explicit(&p->admit_floor, memory_order_relaxed) + CBTREE_ADMIT_MARGIN) {
        return true;
    }
    return !pager_admit_locked(p, id, f);
}

/* Answers every key of the wave waiting on leaf image `m->raw` (a private copy, verified and
 * validated) without decoding or caching it, like a point read-through. Results are staged and
 * only published if every key resolves inline; otherwise the page takes the decode path. */
static bool get_batch_raw_leaf(BtGetBatchMiss *m, uint32_t page_size, BtGetBatchCursor *cur,
                               const void *const *keys, const size_t *key_lens, size_t count,
                               uint8_t **out_vals, size_t *out_lens, CbtreeStatus *out_statuses,
                               size_t *remaining) {
    uint8_t *vals[CBTREE_GET_BATCH_CHUNK];
    uint16_t lens[CBTREE_GET_BATCH_CHUNK];
    int found[CBTREE_GET_BATCH_CHUNK];
    bool ok = true;
    for (size_t i = 0; i < count; i++) {
        found[i] = -1;
        vals[i] = NULL;
    }
    for (size_t i = 0; i < count; i++) {
        if (cur[i].state != 1 || cur[i].wait_pid != m->pid) continue;
        const uint8_t *vp = NULL;
        uint16_t raw_vl = 0;
        int r = raw_leaf_find(m->raw, page_size, (const uint8_t *)keys[i], key_lens[i], &vp, &raw_vl);
        if (r == RAW_BAD || (r == RAW_FOUND && bt_val_is_overflow(raw_vl))) {
            ok = false;
            break;
        }
        found[i] = r;
        lens[i] = raw_vl;
        if (r == RAW_FOUND) {
            vals[i] = malloc((size_t)raw_vl + 1);
            if (!vals[i]) {
                ok = false;
                break;
            }
            if (raw_vl > 0) memcpy(vals[i], vp, raw_vl);
            vals[i][raw_vl] = '\0';
        }
    }
    if (!ok) {
        for (size_t i = 0; i < count; i++) free(vals[i]);
        return false;
    }
    for (size_t i = 0; i < count; i++) {
        if (found[i] < 0) continue;
        if (found[i] == RAW_FOUND) {
            out_vals[i] = vals[i];
            if (out_lens) out_lens[i] = lens[i];
        }
        out_statuses[i] = found[i] == RAW_FOUND ? CBTREE_OK : CBTREE_ERR_NOT_FOUND;
        cur[i].cur = NULL;
        cur[i].state = 2;
        (*remaining)--;
    }
    return true;
}

typedef struct {
#if CBTREE_HAVE_LINUX_NVME
    BtIoUring ring;
    bool ring_tried;
#endif
    uint8_t *raw_slab;
    size_t raw_cap;
} BtGetBatchTls;

static pthread_key_t g_gbatch_tls_key;
static pthread_once_t g_gbatch_tls_once = PTHREAD_ONCE_INIT;

static void gbatch_tls_destructor(void *val) {
    BtGetBatchTls *t = (BtGetBatchTls *)val;
    if (!t) return;
#if CBTREE_HAVE_LINUX_NVME
    bt_uring_destroy(&t->ring);
#endif
    free(t->raw_slab);
    free(t);
}

static void gbatch_tls_atexit(void) {
    BtGetBatchTls *t = (BtGetBatchTls *)pthread_getspecific(g_gbatch_tls_key);
    if (t) {
        (void)pthread_setspecific(g_gbatch_tls_key, NULL);
        gbatch_tls_destructor(t);
    }
}

static void gbatch_tls_key_init(void) {
    (void)pthread_key_create(&g_gbatch_tls_key, gbatch_tls_destructor);
    (void)atexit(gbatch_tls_atexit);
}

static BtGetBatchTls *gbatch_tls_get(void) {
    pthread_once(&g_gbatch_tls_once, gbatch_tls_key_init);
    BtGetBatchTls *t = (BtGetBatchTls *)pthread_getspecific(g_gbatch_tls_key);
    if (CBTREE_UNLIKELY(!t)) {
        t = calloc(1, sizeof(BtGetBatchTls));
        if (!t) return NULL;
#if CBTREE_HAVE_LINUX_NVME
        t->ring.ring_fd = -1;
#endif
        (void)pthread_setspecific(g_gbatch_tls_key, t);
    }
    return t;
}


static CbtreeStatus get_batch_chunk(CbtreeDB *db,
                                    const void *const *keys, const size_t *key_lens,
                                    size_t count,
                                    uint8_t **out_vals, size_t *out_lens,
                                    CbtreeStatus *out_statuses) {
    BtGetBatchCursor cur[CBTREE_GET_BATCH_CHUNK];

    BtPager *p = db->pager;
    size_t remaining = 0;
    for (size_t i = 0; i < count; i++) {
        out_vals[i] = NULL;
        if (out_lens) out_lens[i] = 0;
        if (!keys[i] || key_lens[i] == 0) {
            out_statuses[i] = CBTREE_ERR_KEY_EMPTY;
            cur[i].state = 2;
        } else {
            out_statuses[i] = CBTREE_OK;
            cur[i] = (BtGetBatchCursor){
                .cur = NULL,
                .wait_parent = NULL,
                .wait_cidx = 0,
                .wait_pid = 0,
                .kpfx = bt_key_prefix((const uint8_t *)keys[i], key_lens[i]),
                .seq0 = 0,
                .state = 0,
            };
            remaining++;
        }
    }
    if (remaining == 0) return CBTREE_OK;

    const size_t max_wave = 64;
    BtGetBatchMiss misses[64];
    BtGetBatchTls *tls = NULL;
    uint8_t *local_raw_slab = NULL;

    CbtreeStatus top_st = CBTREE_OK;
    uint32_t page_size = p->page_size;
    int ebr_slot = bt_ebr_enter(&p->ebr);

    while (remaining > 0 && top_st == CBTREE_OK) {
        ReadCtx rctx = {.pager = p, .ts = NULL};
        size_t active_progressed = 0;
        size_t waiting_cnt = 0;
        size_t retry_cnt = 0;

        /* Phase A: Lock-free CPU descent across all active keys. */
        for (size_t i = 0; i < count; i++) {
            if (cur[i].state == 3) {
                retry_cnt++;
                continue;
            }
            if (cur[i].state != 0) continue;
            active_progressed++;
            const uint8_t *k = (const uint8_t *)keys[i];
            size_t kl = key_lens[i];

            if (!cur[i].cur) {
                cur[i].seq0 = read_attempt_begin(p);
                BtNode *rn = atomic_load_explicit(&p->root_cache_node, memory_order_acquire);
                if (CBTREE_LIKELY(rn != NULL)) {
                    node_touch(rn);
                    cur[i].cur = rn;
                } else {
                    cur[i].wait_parent = NULL;
                    cur[i].wait_cidx = 0;
                    cur[i].wait_pid = 0; /* resolved from p->meta.root_page_id under cache_mu */
                    cur[i].state = 1;
                    waiting_cnt++;
                    continue;
                }
            }

            const BtNode *n = cur[i].cur;
            while (n->type == CBTREE_PAGE_INTERNAL) {
                size_t cidx = bt_node_find_child(n, k, kl, cur[i].kpfx);
                BtNode *sw = n->swizzled ? atomic_load_explicit(&n->swizzled[cidx], memory_order_acquire) : NULL;
                if (CBTREE_LIKELY(sw != NULL)) {
                    node_touch(sw);
                    n = sw;
                } else {
                    cur[i].cur = n;
                    cur[i].wait_parent = n;
                    cur[i].wait_cidx = cidx;
                    cur[i].wait_pid = n->children[cidx];
                    cur[i].state = 1;
                    waiting_cnt++;
                    break;
                }
            }
            if (cur[i].state == 1) continue;

            if (CBTREE_UNLIKELY(n->type == CBTREE_PAGE_FREE)) {
                cur[i].cur = NULL;
                cur[i].wait_parent = NULL;
                cur[i].state = 3;
                retry_cnt++;
                continue;
            }
            if (CBTREE_UNLIKELY(n->type != CBTREE_PAGE_LEAF)) {
                out_statuses[i] = CBTREE_ERR_CORRUPT_PAGE;
                cur[i].cur = NULL;
                cur[i].state = 2;
                remaining--;
                continue;
            }

            /* Reached leaf: resolve inline or overflow value. */
            if (CBTREE_LIKELY(n->slots != NULL && n->arena_cap <= 65535U)) {
                BtLeafSlot sl;
                if (!bt_node_find_leaf_slot(n, k, kl, cur[i].kpfx, &sl)) {
                    out_statuses[i] = CBTREE_ERR_NOT_FOUND;
                    cur[i].cur = NULL;
                    cur[i].state = 2;
                    remaining--;
                    continue;
                }
                if (CBTREE_UNLIKELY(bt_val_is_overflow(sl.raw_vlen))) {
                    size_t vlen = 0;
                    CbtreeStatus ost = read_overflow_alloc(&rctx, n->arena + sl.v_off, n, &out_vals[i], &vlen);
                    if (ost == (CbtreeStatus)CBTREE_INTERNAL_RETRY) {
                        cur[i].cur = NULL;
                        cur[i].wait_parent = NULL;
                        cur[i].state = 3;
                        retry_cnt++;
                        continue;
                    }
                    out_statuses[i] = ost;
                    if (ost == CBTREE_OK && out_lens) out_lens[i] = vlen;
                    cur[i].cur = NULL;
                    cur[i].state = 2;
                    remaining--;
                    continue;
                }
                size_t vlen = sl.raw_vlen;
                uint8_t *vcopy = malloc(vlen + 1);
                if (!vcopy) {
                    out_statuses[i] = CBTREE_ERR_NOMEM;
                } else {
                    if (vlen > 0) memcpy(vcopy, n->arena + sl.v_off, vlen);
                    vcopy[vlen] = '\0';
                    out_vals[i] = vcopy;
                    if (out_lens) out_lens[i] = vlen;
                    out_statuses[i] = CBTREE_OK;
                }
                cur[i].cur = NULL;
                cur[i].state = 2;
                remaining--;
            } else {
                size_t idx = 0;
                if (!bt_node_find_leaf_exact(n, k, kl, cur[i].kpfx, &idx)) {
                    out_statuses[i] = CBTREE_ERR_NOT_FOUND;
                    cur[i].cur = NULL;
                    cur[i].state = 2;
                    remaining--;
                    continue;
                }
                uint16_t raw_vl = n->val_lens[idx];
                if (CBTREE_UNLIKELY(bt_val_is_overflow(raw_vl))) {
                    size_t vlen = 0;
                    CbtreeStatus ost = read_overflow_alloc(&rctx, n->vals[idx], n, &out_vals[i], &vlen);
                    if (ost == (CbtreeStatus)CBTREE_INTERNAL_RETRY) {
                        cur[i].cur = NULL;
                        cur[i].wait_parent = NULL;
                        cur[i].state = 3;
                        retry_cnt++;
                        continue;
                    }
                    out_statuses[i] = ost;
                    if (ost == CBTREE_OK && out_lens) out_lens[i] = vlen;
                    cur[i].cur = NULL;
                    cur[i].state = 2;
                    remaining--;
                    continue;
                }
                size_t vlen = raw_vl;
                uint8_t *vcopy = malloc(vlen + 1);
                if (!vcopy) {
                    out_statuses[i] = CBTREE_ERR_NOMEM;
                } else {
                    if (vlen > 0) memcpy(vcopy, n->vals[idx], vlen);
                    vcopy[vlen] = '\0';
                    out_vals[i] = vcopy;
                    if (out_lens) out_lens[i] = vlen;
                    out_statuses[i] = CBTREE_OK;
                }
                cur[i].cur = NULL;
                cur[i].state = 2;
                remaining--;
            }
        }

        /* With the db mapping, a wave reads db-file pages synchronously from the mapping, as a
         * point read does (io_uring only serves WAL frames, which were just written and are in
         * the page cache, and unmapped pages). Keys that missed the cache are then cheaper as
         * point reads (read-through, optimistic misses, no per-wave cache_mu sections): +15-20%
         * keys/s. Each key is answered at its own moment either way. */
        if ((waiting_cnt > 0 || retry_cnt > 0) && atomic_load_explicit(&p->db_map, memory_order_acquire) != NULL) {
            for (size_t i = 0; i < count; i++) {
                if (cur[i].state != 1 && cur[i].state != 3) continue;
                uint8_t *v = NULL;
                size_t len = 0;
                CbtreeStatus kst = cbtree_get(db, keys[i], key_lens[i], &v, &len);
                out_statuses[i] = kst;
                out_vals[i] = kst == CBTREE_OK ? v : NULL;
                if (out_lens) out_lens[i] = kst == CBTREE_OK ? len : 0;
                if (kst != CBTREE_OK) free(v);
                cur[i].cur = NULL;
                cur[i].wait_parent = NULL;
                cur[i].state = 2;
                remaining--;
            }
            continue;
        }

        /* Phase B: Deduplicate cold page misses & issue parallel QD=64 I/O outside cache_mu. */
        if (waiting_cnt > 0) {
            size_t miss_cnt = 0;
            size_t uring_cnt = 0;

            pager_lock_cache(p);
            const BtMap *cur_map = atomic_load_explicit(&p->db_map, memory_order_relaxed);
            int cur_fd = atomic_load_explicit(&p->db_fd, memory_order_acquire);
            uint32_t gen0 = atomic_load_explicit(&p->file_gen, memory_order_acquire);
            uint64_t src0 = atomic_load_explicit(&p->src_seq, memory_order_acquire); /* see phase C */

            for (size_t i = 0; i < count; i++) {
                if (cur[i].state != 1) continue;
                if (CBTREE_UNLIKELY(node_ids_stale(p, cur[i].wait_parent))) {
                    cur[i].cur = NULL;
                    cur[i].wait_parent = NULL;
                    cur[i].state = 3;
                    retry_cnt++;
                    continue;
                }
                CbtreePageID pid = cur[i].wait_parent ? cur[i].wait_pid : p->meta.root_page_id;
                if (pid == 0) {
                    out_statuses[i] = cur[i].wait_parent ? CBTREE_ERR_CORRUPT_PAGE : CBTREE_ERR_NOT_FOUND;
                    cur[i].cur = NULL;
                    cur[i].state = 2;
                    remaining--;
                    continue;
                }
                cur[i].wait_pid = pid;

                /* Cache hit (or already loaded): swizzle & continue immediately! */
                BtNode *cached = cache_pin(&p->cache, pid);
                if (cached) {
                    if (CBTREE_UNLIKELY(cached->type == CBTREE_PAGE_FREE)) {
                        cur[i].cur = NULL;
                        cur[i].wait_parent = NULL;
                        cur[i].state = 3;
                        retry_cnt++;
                        continue;
                    }
                    pager_note_root_locked(p, pid, cached);
                    if (!p->opts.disable_pointer_swizzling && cur[i].wait_parent &&
                        cur[i].wait_parent->swizzled && p->cache.cap >= 2 &&
                        cached->swizzle_parent == NULL && cached != cur[i].wait_parent) {
                        BtCacheNode *pcn = cache_find(&p->cache, cur[i].wait_parent->id);
                        if (pcn && pcn->node == cur[i].wait_parent) {
                            cached->swizzle_parent = (BtNode *)cur[i].wait_parent;
                            cached->swizzle_parent_idx = (uint16_t)cur[i].wait_cidx;
                            atomic_store_explicit(&((BtNode *)cur[i].wait_parent)->swizzled[cur[i].wait_cidx],
                                                  cached, memory_order_release);
                        }
                    }
                    cur[i].cur = cached;
                    cur[i].state = 0;
                    continue;
                }

                /* Deduplicate pid in current wave's miss list (capped at max_wave = 64). */
                bool dup = false;
                for (size_t m = 0; m < miss_cnt; m++) {
                    if (misses[m].pid == pid) {
                        dup = true;
                        break;
                    }
                }
                if (dup || miss_cnt >= max_wave) continue;

                int64_t packed = 0;
                const BtWAL *src_wal = pager_wal_lookup(p, pid, &packed);
                bool in_wal = src_wal != NULL;
                size_t db_off = (size_t)(pid * (uint64_t)page_size);
                bool in_mmap = (!in_wal && cur_map && db_off + (size_t)page_size <= cur_map->len);
                misses[miss_cnt] = (BtGetBatchMiss){
                    .pid = pid,
                    .in_wal = in_wal,
                    .wal = src_wal,
                    .wal_fd = in_wal ? src_wal->fd : -1,
                    .packed = packed,
                    .reset0 = in_wal ? src_wal->reset_seq : 0,
                    .map = cur_map,
                    .db_fd = cur_fd,
                    .raw = NULL,
                    .decoded = NULL,
                    .io_st = CBTREE_OK,
                    .use_uring = !in_mmap,
                    .uring_res = -1,
                    .raw_ok = pid != CBTREE_META_PAGE_ID && get_batch_reject_locked(p, pid),
                    .src0 = atomic_load_explicit(&p->src_seq, memory_order_relaxed),
                };
                if (!in_mmap) uring_cnt++;
                miss_cnt++;
            }
            cache_unlock(p);

            if (miss_cnt > 0) {
                size_t need_slab = max_wave * (size_t)page_size;
                uint8_t *raw_slab = NULL;
                if (!tls) tls = gbatch_tls_get();
                if (tls) {
                    if (tls->raw_cap < need_slab) {
                        uint8_t *ns = bt_alloc_aligned64(need_slab);
                        if (ns) {
                            free(tls->raw_slab);
                            tls->raw_slab = ns;
                            tls->raw_cap = need_slab;
                        }
                    }
                    raw_slab = tls->raw_cap >= need_slab ? tls->raw_slab : NULL;
                }
                if (!raw_slab) {
                    if (!local_raw_slab) local_raw_slab = bt_alloc_aligned64(need_slab);
                    raw_slab = local_raw_slab;
                }
                if (!raw_slab) {
                    top_st = CBTREE_ERR_NOMEM;
                    break;
                }
                for (size_t m = 0; m < miss_cnt; m++) {
                    misses[m].raw = raw_slab + m * (size_t)page_size;
                }

                /* Issue disk/WAL reads in parallel via thread-local Linux io_uring QD=64 when >= 2 I/O misses! */
                bool did_uring = false;
                (void)uring_cnt;
#if CBTREE_HAVE_LINUX_NVME
                if (uring_cnt >= 2 && tls) {
                    if (!tls->ring_tried) {
                        tls->ring_tried = true;
                        (void)bt_uring_init(&tls->ring, 64);
                    }
                    if (tls->ring.ready) {
                        int ures[64];
                        for (size_t m = 0; m < miss_cnt; m++) ures[m] = -1;
                        uint32_t max_sub = tls->ring.entries > 1 ? tls->ring.entries - 1 : 1;
                        size_t m = 0;
                        bool ring_ok = true;
                        uint32_t in_flight = 0;
                        while (m < miss_cnt && ring_ok) {
                            uint32_t sq_tail = atomic_load_explicit((_Atomic uint32_t *)tls->ring.sq_tail, memory_order_relaxed);
                            uint32_t sq_mask = *tls->ring.sq_mask;
                            uint32_t submitted = 0;
                            while (m < miss_cnt && submitted < max_sub) {
                                if (!misses[m].use_uring) { m++; continue; }
                                uint32_t slot = sq_tail & sq_mask;
                                struct io_uring_sqe *sqe = &tls->ring.sqes[slot];
                                memset(sqe, 0, sizeof(*sqe));
                                sqe->opcode = IORING_OP_READ;
                                if (misses[m].in_wal) {
                                    sqe->fd = misses[m].wal_fd;
                                    sqe->off = (uint64_t)wal_unpack_off(misses[m].packed);
                                    sqe->len = wal_unpack_len(misses[m].packed, page_size);
                                } else {
                                    sqe->fd = misses[m].db_fd;
                                    sqe->off = (uint64_t)(misses[m].pid * (uint64_t)page_size);
                                    sqe->len = page_size;
                                }
                                sqe->addr = (uint64_t)(uintptr_t)misses[m].raw;
                                sqe->user_data = (uint64_t)m;
                                tls->ring.sq_array[slot] = slot;
                                sq_tail++;
                                submitted++;
                                m++;
                            }
                            if (submitted > 0) {
                                atomic_store_explicit((_Atomic uint32_t *)tls->ring.sq_tail, sq_tail, memory_order_release);
                                if (bt_uring_submit_reads(&tls->ring, submitted, ures, miss_cnt, &in_flight) != 0) {
                                    ring_ok = false;
                                }
                            }
                        }
                        if (!ring_ok) {
                            /* Unusable ring (it may still hold unsubmitted SQEs): drop it for this
                             * thread. Reads still in flight may land in the slab later, so abandon
                             * (leak) it and read this wave into a fresh one. */
                            bt_uring_destroy(&tls->ring);
                            if (in_flight > 0) {
                                if (raw_slab == tls->raw_slab) {
                                    tls->raw_slab = NULL;
                                    tls->raw_cap = 0;
                                } else {
                                    local_raw_slab = NULL;
                                }
                                raw_slab = local_raw_slab = bt_alloc_aligned64(need_slab);
                                if (!raw_slab) {
                                    top_st = CBTREE_ERR_NOMEM;
                                    break;
                                }
                                for (size_t k = 0; k < miss_cnt; k++) {
                                    misses[k].raw = raw_slab + k * (size_t)page_size;
                                }
                            }
                        } else {
                            did_uring = true;
                            for (size_t k = 0; k < miss_cnt; k++) {
                                if (!misses[k].use_uring) continue;
                                uint32_t want_len = misses[k].in_wal
                                                        ? wal_unpack_len(misses[k].packed, page_size)
                                                        : page_size;
                                if (ures[k] == (int)want_len) {
                                    if (want_len < page_size) {
                                        memset(misses[k].raw + want_len, 0, page_size - want_len);
                                    }
                                    misses[k].io_st = CBTREE_OK;
                                } else {
                                    misses[k].io_st = CBTREE_ERR_IO;
                                }
                            }
                        }
                    }
                }
#endif
                /* Handle mmap copies and any non-uring preads, then decode all pages OUTSIDE cache_mu. */
                for (size_t m = 0; m < miss_cnt; m++) {
                    if (!misses[m].use_uring || !did_uring) {
                        misses[m].io_st = pager_read_raw_unlocked(p, misses[m].pid, misses[m].in_wal,
                                                                  misses[m].wal_fd, misses[m].packed,
                                                                  misses[m].map, misses[m].raw);
                    }
                    if (misses[m].io_st == CBTREE_OK && misses[m].raw_ok) {
                        /* Read-through: a leaf the admission filter rejected is searched as is. The
                         * copy was taken while the parents were current (phase B); it is used only
                         * if no source was overwritten during the copy. */
                        const uint8_t *rp = misses[m].raw;
                        PointRaw pr = {.seq0 = misses[m].src0};
                        if ((BtPageType)rp[0] == CBTREE_PAGE_LEAF &&
                            page_verify(rp, page_size) && point_raw_done(p, &pr) &&
                            get_batch_raw_leaf(&misses[m], page_size, cur, keys, key_lens, count, out_vals,
                                               out_lens, out_statuses, &remaining)) {
                            misses[m].raw_done = true;
                            continue;
                        }
                    }
                    if (misses[m].io_st == CBTREE_OK) {
                        misses[m].io_st = bt_node_decode_ex(misses[m].pid, misses[m].raw, page_size,
                                                            p->opts.leaf_slot_headroom,
                                                            p->opts.leaf_arena_headroom,
                                                            &misses[m].decoded);
                    }
                }

                /* All misses answered from their images: nothing to cache. Cursors still waiting
                 * were beyond this wave's cap and keep their node for the next wave. */
                bool all_raw = true;
                for (size_t m = 0; m < miss_cnt && all_raw; m++) all_raw = misses[m].raw_done;
                if (all_raw) {
                    for (size_t i = 0; i < count; i++) {
                        if (cur[i].state == 1) cur[i].state = 0;
                    }
                    continue;
                }

                /* Phase C: Batch-insert decoded nodes into cache under ONE cache_mu lock & advance cursors.
                 * If compaction bumped file_gen meanwhile, discard all decoded old-file nodes and retry! */
                pager_lock_cache(p);
                bool gen_changed = (atomic_load_explicit(&p->file_gen, memory_order_acquire) != gen0);
                if (CBTREE_UNLIKELY(gen_changed)) {
                    for (size_t m = 0; m < miss_cnt; m++) {
                        bt_node_free(misses[m].decoded);
                        misses[m].decoded = NULL;
                    }
                    for (size_t i = 0; i < count; i++) {
                        if (cur[i].state == 1) {
                            cur[i].cur = NULL;
                            cur[i].wait_parent = NULL;
                            cur[i].state = 3;
                            retry_cnt++;
                        }
                    }
                } else {
                    for (size_t m = 0; m < miss_cnt; m++) {
                        if (misses[m].raw_done) continue;
                        BtNode *cached = cache_pin(&p->cache, misses[m].pid);
                        if (cached) {
                            bt_node_free(misses[m].decoded);
                            misses[m].decoded = cached;
                            misses[m].io_st = CBTREE_OK;
                            pager_note_root_locked(p, misses[m].pid, cached);
                            continue;
                        }
                        int64_t packed2 = 0;
                        const BtWAL *wal2 = pager_wal_lookup(p, misses[m].pid, &packed2);
                        /* src_seq: a stored image was overwritten meanwhile (e.g. a checkpoint
                         * flushed a newer version and reset the WAL): the copy may be outdated. */
                        if (CBTREE_UNLIKELY(misses[m].io_st != CBTREE_OK || wal2 != misses[m].wal ||
                                            atomic_load_explicit(&p->src_seq, memory_order_acquire) != src0 ||
                                            (wal2 && (wal2->reset_seq != misses[m].reset0 ||
                                                      wal2->fd != misses[m].wal_fd ||
                                                      packed2 != misses[m].packed)))) {
                            bt_node_free(misses[m].decoded);
                            misses[m].decoded = NULL;
                            misses[m].io_st = pager_read_raw_page(p, misses[m].pid, p->io_buf);
                            if (misses[m].io_st == CBTREE_OK) {
                                misses[m].io_st = bt_node_decode_ex(misses[m].pid, p->io_buf, page_size,
                                                                    p->opts.leaf_slot_headroom,
                                                                    p->opts.leaf_arena_headroom,
                                                                    &misses[m].decoded);
                            }
                        }
                        if (misses[m].io_st == CBTREE_OK && misses[m].decoded) {
                            CbtreePageID evicted = 0;
                            BtNode *ins = cache_put_owned(p, misses[m].pid, misses[m].decoded, &evicted);
                            if (evicted != 0 && evicted == atomic_load_explicit(&p->root_cache_id, memory_order_relaxed)) {
                                atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
                                atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
                            }
                            pager_note_root_locked(p, misses[m].pid, ins);
                            misses[m].decoded = ins;
                        }
                    }

                    for (size_t i = 0; i < count; i++) {
                        if (cur[i].state != 1) continue;
                        if (CBTREE_UNLIKELY(node_ids_stale(p, cur[i].wait_parent))) {
                            cur[i].cur = NULL;
                            cur[i].wait_parent = NULL;
                            cur[i].state = 3;
                            retry_cnt++;
                            continue;
                        }
                        if (!cur[i].wait_parent && cur[i].wait_pid != p->meta.root_page_id) {
                            cur[i].cur = NULL;
                            cur[i].wait_parent = NULL;
                            cur[i].state = 3;
                            retry_cnt++;
                            continue;
                        }
                        bool resolved = false;
                        for (size_t m = 0; m < miss_cnt; m++) {
                            if (misses[m].pid != cur[i].wait_pid) continue;
                            resolved = true;
                            if (misses[m].io_st != CBTREE_OK || !misses[m].decoded) {
                                out_statuses[i] = misses[m].io_st != CBTREE_OK ? misses[m].io_st : CBTREE_ERR_IO;
                                cur[i].cur = NULL;
                                cur[i].state = 2;
                                remaining--;
                            } else if (CBTREE_UNLIKELY(misses[m].decoded->type == CBTREE_PAGE_FREE)) {
                                cur[i].cur = NULL;
                                cur[i].wait_parent = NULL;
                                cur[i].state = 3;
                                retry_cnt++;
                            } else {
                                BtNode *nd = misses[m].decoded;
                                if (!p->opts.disable_pointer_swizzling && cur[i].wait_parent &&
                                    cur[i].wait_parent->swizzled && p->cache.cap >= 2 &&
                                    nd != cur[i].wait_parent) {
                                    /* Verify `nd` is still live in `p->cache` BEFORE reading
                                     * `swizzle_parent`: when miss_cnt >= cache.cap, a later insert
                                     * in this same wave may have evicted and EBR-retired `nd`
                                     * (replacing `swizzle_parent` with `evict_seq`, which is 0 when
                                     * publish_seq == 0!). */
                                    BtCacheNode *ccn = cache_find(&p->cache, nd->id);
                                    BtCacheNode *pcn = (ccn && ccn->node == nd && nd->swizzle_parent == NULL)
                                                           ? cache_find(&p->cache, cur[i].wait_parent->id)
                                                           : NULL;
                                    if (pcn && pcn->node == cur[i].wait_parent) {
                                        nd->swizzle_parent = (BtNode *)cur[i].wait_parent;
                                        nd->swizzle_parent_idx = (uint16_t)cur[i].wait_cidx;
                                        atomic_store_explicit(&((BtNode *)cur[i].wait_parent)->swizzled[cur[i].wait_cidx],
                                                              nd, memory_order_release);
                                    }
                                }
                                cur[i].cur = nd;
                                cur[i].state = 0;
                            }
                            break;
                        }
                        if (!resolved) {
                            /* Beyond max_wave=64 cap: leave active (still holding valid cur[i].cur) for next wave. */
                            cur[i].state = 0;
                        }
                    }
                }
                cache_unlock(p);
            }
        }

        /* Only cycle EBR to retry once NO cursor holds a borrowed BtNode* (all remaining are state == 3). */
        if (remaining > 0 && waiting_cnt == 0 && active_progressed == 0 && retry_cnt > 0) {
            bt_ebr_exit(&p->ebr, ebr_slot);
            for (size_t i = 0; i < count; i++) {
                if (cur[i].state != 3) continue;
                if (!read_attempt_should_retry(p, cur[i].seq0)) {
                    out_statuses[i] = CBTREE_ERR_CORRUPT_PAGE;
                    cur[i].state = 2;
                    remaining--;
                } else {
                    cur[i].cur = NULL;
                    cur[i].wait_parent = NULL;
                    cur[i].wait_pid = 0;
                    cur[i].state = 0;
                }
            }
            ebr_slot = bt_ebr_enter(&p->ebr);
        }
    }

    bt_ebr_exit(&p->ebr, ebr_slot);
    free(local_raw_slab);
    if (top_st != CBTREE_OK) {
        for (size_t i = 0; i < count; i++) {
            if (cur[i].state != 2) out_statuses[i] = top_st; /* never OK without a value */
        }
    }
    return top_st;
}

CbtreeStatus cbtree_get_batch(CbtreeDB *db,
                              const void *const *keys, const size_t *key_lens,
                              size_t count,
                              uint8_t **out_vals, size_t *out_lens,
                              CbtreeStatus *out_statuses) {
    if (!db || !out_vals || !out_statuses) return CBTREE_ERR_INVALID_ARG;
    if (count == 0) return CBTREE_OK;
    if (!keys || !key_lens) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus st = CBTREE_OK;
    for (size_t off = 0; off < count; off += CBTREE_GET_BATCH_CHUNK) {
        size_t n = count - off < CBTREE_GET_BATCH_CHUNK ? count - off : CBTREE_GET_BATCH_CHUNK;
        if (st != CBTREE_OK) {
            for (size_t i = off; i < off + n; i++) {
                out_vals[i] = NULL;
                if (out_lens) out_lens[i] = 0;
                out_statuses[i] = st;
            }
            continue;
        }
        st = get_batch_chunk(db, keys + off, key_lens + off, n, out_vals + off,
                             out_lens ? out_lens + off : NULL, out_statuses + off);
    }
    return st;
}

/* ==================== Interleaved (prefetching) zero-copy batch get ==================== */

/* Lookups in flight at once: enough to cover L2/L3 miss latency, few enough that the prefetches
 * of one round still sit in L1/L2 when their lookup is stepped again. */
#ifndef CBTREE_GV_WINDOW
#define CBTREE_GV_WINDOW 16
#endif
#define CBTREE_GV_CHUNK 256

enum {
    GV_PENDING = 0,
    GV_FOUND,
    GV_ABSENT,
    GV_OVERFLOW, /* cached leaf hit an overflow stub: read chain directly under existing EBR guard */
    GV_FALLBACK, /* off the cached fast path: answered by cbtree_get_into / cbtree_get */
};

enum {
    GV_ST_NODE = 0,    /* header of `n` prefetched: touch and classify it */
    GV_ST_INTERNAL,    /* search an internal node, step to the swizzled child */
    GV_ST_LEAF,        /* lower-bound the leaf's key prefixes, prefetch the slot */
    GV_ST_SLOT,        /* read the slot, prefetch the arena key/value bytes */
    GV_ST_FINAL,       /* compare the key suffix, record the value */
};

typedef struct {
    const BtNode *n;
    uint32_t key_idx;
    uint32_t kpfx;  /* prefix at key offset 0 (what bt_node_find_child expects) */
    uint32_t lo;
    uint8_t stage;
} BtGvCursor;

/* Byte equality for the short key fragments compared per lookup (node prefix, key suffix):
 * overlapping 8-byte loads instead of a libc memcmp call. */
static inline bool gv_bytes_eq(const uint8_t *a, const uint8_t *b, size_t n) {
    if (CBTREE_LIKELY(n <= 16)) {
        uint64_t x, y;
        if (n >= 8) {
            uint64_t x2, y2;
            memcpy(&x, a, 8); memcpy(&y, b, 8);
            memcpy(&x2, a + n - 8, 8); memcpy(&y2, b + n - 8, 8);
            return ((x ^ y) | (x2 ^ y2)) == 0;
        }
        if (n >= 4) {
            uint32_t u, v, u2, v2;
            memcpy(&u, a, 4); memcpy(&v, b, 4);
            memcpy(&u2, a + n - 4, 4); memcpy(&v2, b + n - 4, 4);
            return ((u ^ v) | (u2 ^ v2)) == 0;
        }
        for (size_t i = 0; i < n; i++) if (a[i] != b[i]) return false;
        return true;
    }
    return memcmp(a, b, n) == 0;
}

static inline void gv_prefetch_node(const BtNode *n) {
    CBTREE_PREFETCH_R(n);
    CBTREE_PREFETCH_R((const uint8_t *)n + 64);
}

/* Advances one lookup by one stage. Returns true when the key's result is final. Mirrors the
 * cached path of descend_point_read() + bt_node_find_leaf_slot(), split at each dependent load. */
static inline bool gv_step(BtGvCursor *c, const uint8_t *key, size_t kl,
                           const uint8_t **out_val, const BtNode **out_leaf, uint32_t *out_len, uint8_t *out_state) {
    const BtNode *n = c->n;
    switch (c->stage) {
    case GV_ST_NODE: {
        node_touch((BtNode *)n);
        if (n->type == CBTREE_PAGE_INTERNAL) {
            c->stage = GV_ST_INTERNAL;
            return false;
        }
        if (CBTREE_UNLIKELY(n->type != CBTREE_PAGE_LEAF || n->slots == NULL || n->arena_cap > 65535U)) {
            *out_state = GV_FALLBACK; /* FREE (retry), non-flat leaf or corruption: slow path decides */
            return true;
        }
        if (CBTREE_UNLIKELY(n->count == 0)) {
            *out_state = GV_ABSENT;
            return true;
        }
        if (n->prefix_len > 0) {
            CBTREE_PREFETCH_R(&n->slots[0]);
            CBTREE_PREFETCH_R(n->arena);
        }
        c->stage = GV_ST_LEAF;
        return false;
    }
    case GV_ST_INTERNAL: {
        size_t cidx = bt_node_find_child(n, key, kl, c->kpfx);
        BtNode *sw = n->swizzled ? atomic_load_explicit(&n->swizzled[cidx], memory_order_acquire) : NULL;
        if (CBTREE_UNLIKELY(sw == NULL)) {
            *out_state = GV_FALLBACK; /* child not cached: read-through path */
            return true;
        }
        gv_prefetch_node(sw);
        c->n = sw;
        c->stage = GV_ST_NODE;
        return false;
    }
    case GV_ST_LEAF: {
        uint32_t cnt = n->count;
        uint16_t plen = n->prefix_len;
        uint32_t kpfx = c->kpfx;
        if (CBTREE_UNLIKELY(plen > 0)) {
            if (kl < (size_t)plen || !gv_bytes_eq(key, n->arena + n->slots[0].k_off, plen)) {
                *out_state = GV_ABSENT;
                return true;
            }
            kpfx = bt_key_prefix_at(key, kl, plen);
        }
        const uint32_t *pfxs = n->key_prefixes;
        size_t lo = bt_prefix_lower_bound(pfxs, cnt, kpfx);
        if (lo >= cnt || pfxs[lo] != kpfx) {
            *out_state = GV_ABSENT;
            return true;
        }
        if (CBTREE_UNLIKELY(lo + 1 < cnt && pfxs[lo + 1] == kpfx)) {
            /* Several keys share the 4B prefix: the reference search (hash tags) resolves it. */
            BtLeafSlot sl;
            if (!bt_node_find_leaf_slot(n, key, kl, c->kpfx, &sl)) {
                *out_state = GV_ABSENT;
                return true;
            }
            if (CBTREE_UNLIKELY(bt_val_is_overflow(sl.raw_vlen))) {
                *out_val = n->arena + sl.v_off;
                *out_leaf = n;
                *out_state = GV_OVERFLOW;
                return true;
            }
            *out_val = n->arena + sl.v_off;
            *out_len = sl.raw_vlen;
            *out_state = GV_FOUND;
            return true;
        }
        CBTREE_PREFETCH_R(&n->slots[lo]);
        c->lo = (uint32_t)lo;
        c->stage = GV_ST_SLOT;
        return false;
    }
    case GV_ST_SLOT: {
        BtLeafSlot sl = n->slots[c->lo];
        if (sl.k_len != kl) {
            *out_state = GV_ABSENT;
            return true;
        }
        size_t skip = (size_t)n->prefix_len + 4U;
        if (kl > skip) CBTREE_PREFETCH_R(n->arena + sl.k_off + skip);
        CBTREE_PREFETCH_R(n->arena + sl.v_off);
        c->stage = GV_ST_FINAL;
        return false;
    }
    default: { /* GV_ST_FINAL */
        BtLeafSlot sl = n->slots[c->lo];
        size_t skip = (size_t)n->prefix_len + 4U;
        if (kl > skip && !gv_bytes_eq(n->arena + sl.k_off + skip, key + skip, kl - skip)) {
            *out_state = GV_ABSENT;
            return true;
        }
        if (CBTREE_UNLIKELY(bt_val_is_overflow(sl.raw_vlen))) {
            *out_val = n->arena + sl.v_off;
            *out_leaf = n;
            *out_state = GV_OVERFLOW;
            return true;
        }
        *out_val = n->arena + sl.v_off;
        *out_len = sl.raw_vlen;
        *out_state = GV_FOUND;
        return true;
    }
    }
}

/* Starts the lookup of key `i` at the current root; false (and GV_FALLBACK) if none is cached. */
static inline bool gv_start(BtPager *p, BtGvCursor *c, const void *const *keys, const size_t *key_lens,
                            size_t i, uint8_t *state) {
    BtNode *root = atomic_load_explicit(&p->root_cache_node, memory_order_acquire);
    if (CBTREE_UNLIKELY(root == NULL)) {
        state[i] = GV_FALLBACK;
        return false;
    }
    *c = (BtGvCursor){.n = root, .key_idx = (uint32_t)i,
                      .kpfx = bt_key_prefix((const uint8_t *)keys[i], key_lens[i]), .stage = GV_ST_NODE};
    return true;
}

/* Cold path of gv_emit(): reads overflow chains directly from the already-pinned leaf into a
 * 4 KiB stack buffer (zero second descent, zero malloc/free for <= 4 KiB values), and handles
 * uncached/retry fallbacks via cbtree_get_into / cbtree_get. */
static CBTREE_NOINLINE void gv_emit_slow(CbtreeDB *db, const void *key, size_t klen, size_t out_idx,
                                         const uint8_t *stub, const BtNode *leaf, uint8_t st_code,
                                         CbtreeGetVisitFn fn, void *ud) {
    alignas(64) uint8_t stack_buf[4096];
    if (st_code == GV_OVERFLOW) {
        ReadCtx rctx = {.pager = db->pager, .ts = NULL};
        size_t vl = 0;
        CbtreeStatus st = read_overflow_into(&rctx, stub, leaf, stack_buf, sizeof(stack_buf), &vl);
        if (CBTREE_LIKELY(st == CBTREE_OK)) {
            fn(ud, out_idx, CBTREE_OK, stack_buf, vl);
            return;
        }
        /* The whole chain was just read and checked and the value is longer than 4 KiB: a
         * get_into into the same 4 KiB buffer would read the chain again only to say so too. */
        if (st == CBTREE_ERR_BUFFER_TOO_SMALL) goto full_read;
    }
    {
        size_t vl = 0;
        CbtreeStatus st = cbtree_get_into(db, key, klen, stack_buf, sizeof(stack_buf), &vl);
        if (CBTREE_LIKELY(st != CBTREE_ERR_BUFFER_TOO_SMALL)) {
            fn(ud, out_idx, st, st == CBTREE_OK ? stack_buf : NULL, st == CBTREE_OK ? vl : 0);
            return;
        }
    }
full_read:;
    size_t vl = 0;
    uint8_t *v = NULL;
    CbtreeStatus st = cbtree_get(db, key, klen, &v, &vl);
    fn(ud, out_idx, st, st == CBTREE_OK ? v : NULL, st == CBTREE_OK ? vl : 0);
    free(v);
}

/* Hands key `i`'s answer to `fn`; the caller's EBR guard pins the node `vals[i]` points into. */
static inline void gv_emit(CbtreeDB *db, const void *const *keys, const size_t *key_lens, size_t base, size_t i,
                           const uint8_t *const *vals, const BtNode *const *leaves, const uint32_t *lens,
                           const uint8_t *state, CbtreeGetVisitFn fn, void *ud) {
    if (CBTREE_LIKELY(state[i] == GV_FOUND)) {
        fn(ud, base + i, CBTREE_OK, vals[i], lens[i]);
    } else if (state[i] == GV_ABSENT) {
        fn(ud, base + i, CBTREE_ERR_NOT_FOUND, NULL, 0);
    } else {
        gv_emit_slow(db, keys[i], key_lens[i], base + i, vals[i], leaves[i], state[i], fn, ud);
    }
}

static void get_visit_chunk(CbtreeDB *db, const void *const *keys, const size_t *key_lens,
                            size_t base, size_t count, CbtreeGetVisitFn fn, void *ud) {
    const uint8_t *vals[CBTREE_GV_CHUNK];
    const BtNode *leaves[CBTREE_GV_CHUNK];
    uint32_t lens[CBTREE_GV_CHUNK];
    uint8_t state[CBTREE_GV_CHUNK];
    BtGvCursor win[CBTREE_GV_WINDOW];
    BtPager *p = db->pager;

    int slot = bt_ebr_enter(&p->ebr);

    size_t next = 0, active = 0, emitted = 0;
    for (size_t i = 0; i < count; i++) {
        state[i] = (!keys[i] || key_lens[i] == 0) ? GV_FALLBACK : GV_PENDING;
        vals[i] = NULL;
        leaves[i] = NULL;
    }
    /* Fill the window. Each lookup loads the current root when it starts, like a point read. */
    while (active < CBTREE_GV_WINDOW && next < count) {
        if (state[next] == GV_PENDING && gv_start(p, &win[active], keys, key_lens, next, state)) active++;
        next++;
    }
    while (active > 0) {
        for (size_t w = 0; w < active;) {
            BtGvCursor *c = &win[w];
            size_t ki = c->key_idx;
            if (!gv_step(c, (const uint8_t *)keys[ki], key_lens[ki],
                         &vals[ki], &leaves[ki], &lens[ki], &state[ki])) {
                w++;
                continue;
            }
            /* Answer the completed prefix now, while its value lines are still in L1. */
            while (emitted < next && state[emitted] != GV_PENDING) {
                gv_emit(db, keys, key_lens, base, emitted++, vals, leaves, lens, state, fn, ud);
            }
            /* Done: refill this window slot with the next pending key, or shrink the window. */
            bool refilled = false;
            while (next < count && !refilled) {
                if (state[next] == GV_PENDING) refilled = gv_start(p, c, keys, key_lens, next, state);
                next++;
            }
            if (refilled) w++;
            else win[w] = win[--active];
        }
    }

    /* Whatever is left (all answered by now) in key order. */
    while (emitted < count) gv_emit(db, keys, key_lens, base, emitted++, vals, leaves, lens, state, fn, ud);
    bt_ebr_exit(&p->ebr, slot);
}

CbtreeStatus cbtree_get_batch_visit(CbtreeDB *db, const void *const *keys, const size_t *key_lens,
                                    size_t count, CbtreeGetVisitFn fn, void *ud) {
    if (!db || !fn) return CBTREE_ERR_INVALID_ARG;
    if (count == 0) return CBTREE_OK;
    if (!keys || !key_lens) return CBTREE_ERR_INVALID_ARG;
    for (size_t off = 0; off < count; off += CBTREE_GV_CHUNK) {
        size_t n = count - off < CBTREE_GV_CHUNK ? count - off : CBTREE_GV_CHUNK;
        get_visit_chunk(db, keys + off, key_lens + off, off, n, fn, ud);
    }
    return CBTREE_OK;
}

CbtreeStatus cbtree_delete(CbtreeDB *db, const void *key, size_t key_len, bool *out_deleted) {
    if (out_deleted) *out_deleted = false;
    if (!db) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus wck = db_check_writable(db);
    if (wck != CBTREE_OK) return wck;
    if (!key || key_len == 0) return CBTREE_ERR_KEY_EMPTY;

    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    if (CBTREE_UNLIKELY(db->pager->logical_dirty_count > 0)) {
        /* Physical (WALF) frames must not follow logical (WALL) ones within an epoch, so instead
         * of checkpointing, log this delete logically as well. */
        bool deleted = false;
        uint64_t sync_lsn = 0;
        CbtreeStatus st = logical_delete_locked(db, key, key_len, &deleted, &sync_lsn);
        pthread_mutex_unlock(&db->write_mu);
        if (st == CBTREE_OK && sync_lsn > 0) {
            st = bt_wal_wait_durable(db->pager->wal, sync_lsn);
        }
        if (out_deleted) *out_deleted = deleted;
        return st;
    }

    BtTxState ts;
    CbtreeStatus st = bt_tx_state_init(&ts, db->pager);
    if (st != CBTREE_OK) {
        pthread_mutex_unlock(&db->write_mu);
        return st;
    }

    bool deleted = false;
    uint64_t sync_lsn = 0;
    int ebr_slot = bt_ebr_enter(&db->pager->ebr); /* borrowed cached nodes, see cbtree_put() */
    st = tree_delete(&ts, (const uint8_t *)key, key_len, &deleted);
    bt_ebr_exit(&db->pager->ebr, ebr_slot);
    if (st == CBTREE_OK && deleted) {
        st = bt_tx_state_commit(&ts, CBTREE_OP_DELETE, &sync_lsn);
    }
    bt_tx_state_destroy(&ts);
    pthread_mutex_unlock(&db->write_mu);
    if (st == CBTREE_OK && sync_lsn > 0) {
        st = bt_wal_wait_durable(db->pager->wal, sync_lsn);
    }
    if (out_deleted) *out_deleted = deleted;
    return st;
}

/* Lock-free scan with transparent restart: if a concurrent commit frees an overflow chain under
 * the scan, it resumes at the undelivered key once that commit has published. */
static CbtreeStatus scan_lockfree(CbtreeDB *db, const uint8_t *start, size_t start_len,
                                  const uint8_t *end, size_t end_len,
                                  const uint8_t *prefix, size_t prefix_len, size_t limit,
                                  CbtreeScanCallback cb, void *user_data) {
    ScanResume rs = {0};
    CbtreeStatus st;
    for (;;) {
        uint64_t seq0 = read_attempt_begin(db->pager);
        int slot = bt_ebr_enter(&db->pager->ebr);
        ReadCtx ctx = {.pager = db->pager, .ts = NULL};
        bool no_raw0 = rs.no_raw;
        st = tree_scan_impl(&ctx, start, start_len, end, end_len, prefix, prefix_len,
                            limit, cb, user_data, &rs);
        bt_ebr_exit(&db->pager->ebr, slot);
        if (CBTREE_LIKELY(st != (CbtreeStatus)CBTREE_INTERNAL_RETRY)) break;
        if (rs.no_raw && !no_raw0) continue; /* a raw leaf held an overflow value: redo cached */
        if (!read_attempt_should_retry(db->pager, seq0)) {
            st = CBTREE_ERR_CORRUPT_PAGE;
            break;
        }
    }
    free(rs.key);
    free(rs.rbuf);
    return st;
}

CbtreeStatus cbtree_scan(CbtreeDB *db, const void *start, size_t start_len,
                 const void *end, size_t end_len, size_t limit,
                 CbtreeScanCallback cb, void *user_data) {
    if (!db || !cb) return CBTREE_ERR_INVALID_ARG;
    if ((!start && start_len > 0) || (!end && end_len > 0)) return CBTREE_ERR_INVALID_ARG;
    return scan_lockfree(db, (const uint8_t *)start, start_len, (const uint8_t *)end, end_len,
                         NULL, 0, limit, cb, user_data);
}

CbtreeStatus cbtree_prefix_scan(CbtreeDB *db, const void *prefix, size_t prefix_len, size_t limit,
                        CbtreeScanCallback cb, void *user_data) {
    if (!db || !cb) return CBTREE_ERR_INVALID_ARG;
    if (!prefix && prefix_len > 0) return CBTREE_ERR_INVALID_ARG;
    if (!prefix || prefix_len == 0) {
        return scan_lockfree(db, NULL, 0, NULL, 0, NULL, 0, limit, cb, user_data);
    }
    return scan_lockfree(db, NULL, 0, NULL, 0, (const uint8_t *)prefix, prefix_len,
                         limit, cb, user_data);
}

CbtreeStatus cbtree_checkpoint(CbtreeDB *db) {
    if (!db) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus wck = db_check_writable(db);
    if (wck != CBTREE_OK) return wck;
    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    CbtreeStatus st = bt_pager_checkpoint(db->pager);
    pthread_mutex_unlock(&db->write_mu);
    return st;
}

CbtreeStatus cbtree_stats(CbtreeDB *db, CbtreeStats *out_stats) {
    if (!db || !out_stats) return CBTREE_ERR_INVALID_ARG;
    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }

    int h = 0;
    int hslot = bt_ebr_enter(&db->pager->ebr); /* tree_height borrows cached nodes */
    CbtreeStatus st = tree_height(db->pager, &h);
    bt_ebr_exit(&db->pager->ebr, hslot);
    if (st != CBTREE_OK) {
        pthread_mutex_unlock(&db->write_mu);
        return st;
    }

    memset(out_stats, 0, sizeof(*out_stats));
    snprintf(out_stats->db_path, sizeof(out_stats->db_path), "%s", db->pager->db_path);
    snprintf(out_stats->wal_path, sizeof(out_stats->wal_path), "%s", db->pager->wal_path);
    out_stats->page_size = db->pager->page_size;
    out_stats->root_page_id = db->pager->meta.root_page_id;
    out_stats->page_count = db->pager->meta.page_count;
    out_stats->free_page_count = db->pager->meta.free_page_count;
    out_stats->entry_count = db->pager->meta.entry_count;
    out_stats->tree_height = h;
    out_stats->last_lsn = db->pager->meta.last_lsn;
    BtPager *p = db->pager;
    out_stats->checkpoint_lsn = atomic_load_explicit(&p->ckpt_lsn, memory_order_relaxed);
    out_stats->checkpoint_epoch = atomic_load_explicit(&p->ckpt_epoch, memory_order_relaxed);
    cache_lock(p); /* a background checkpoint may release its frozen WAL; readers update cache.count */
    out_stats->wal_frames = p->wal->committed_frames;
    out_stats->wal_dirty_pages = (uint32_t)p->wal->index_count;
    if (p->wal_frozen) {
        out_stats->wal_frames += p->wal_frozen->committed_frames;
        out_stats->wal_dirty_pages += (uint32_t)p->wal_frozen->index_count;
    }
    out_stats->cache_entries = p->cache.count;
    out_stats->cache_capacity = p->cache.cap;
    cache_unlock(p);
    out_stats->wal_file_bytes = bt_wal_file_size(db->pager->wal);
    out_stats->db_file_bytes = bt_pager_db_file_size(db->pager);
    pthread_mutex_unlock(&db->write_mu);
    return CBTREE_OK;
}

CbtreeStatus cbtree_metrics(CbtreeDB *db, CbtreeMetrics *out_metrics) {
    if (!db || !out_metrics) return CBTREE_ERR_INVALID_ARG;
    BtPager *p = db->pager;
    BtMetrics *m = &p->metrics;
    memset(out_metrics, 0, sizeof(*out_metrics));
    out_metrics->struct_size = (uint32_t)sizeof(*out_metrics);
    out_metrics->cache_misses = atomic_load_explicit(&p->miss_seq, memory_order_relaxed);
    out_metrics->cache_evictions = atomic_load_explicit(&m->cache_evictions, memory_order_relaxed);
    out_metrics->tinylfu_rejects = atomic_load_explicit(&m->tinylfu_rejects, memory_order_relaxed);
    out_metrics->wal_sync_count = atomic_load_explicit(&m->wal_sync_count, memory_order_relaxed);
    out_metrics->wal_sync_total_ns = atomic_load_explicit(&m->wal_sync_total_ns, memory_order_relaxed);
    out_metrics->wal_sync_max_ns = atomic_load_explicit(&m->wal_sync_max_ns, memory_order_relaxed);
    out_metrics->wal_sync_ewma_ns = atomic_load_explicit(&m->wal_sync_ewma_ns, memory_order_relaxed);
    out_metrics->wal_bytes_written = atomic_load_explicit(&m->wal_bytes_written, memory_order_relaxed);
    out_metrics->ckpt_count = atomic_load_explicit(&m->ckpt_count, memory_order_relaxed);
    out_metrics->ckpt_bg_count = atomic_load_explicit(&m->ckpt_bg_count, memory_order_relaxed);
    out_metrics->ckpt_total_ns = atomic_load_explicit(&m->ckpt_total_ns, memory_order_relaxed);
    out_metrics->compact_count = atomic_load_explicit(&m->compact_count, memory_order_relaxed);
    out_metrics->last_bg_error = (CbtreeStatus)atomic_load_explicit(&m->last_bg_error, memory_order_acquire);
    out_metrics->last_bg_errno = atomic_load_explicit(&m->last_bg_errno, memory_order_acquire);
    out_metrics->wal_poisoned = atomic_load_explicit(&m->poisoned, memory_order_acquire);
    return CBTREE_OK;
}

CbtreeStatus cbtree_last_error(CbtreeDB *db, int *out_errno) {
    if (!db) return CBTREE_ERR_INVALID_ARG;
    BtMetrics *m = &db->pager->metrics;
    CbtreeStatus st = (CbtreeStatus)atomic_load_explicit(&m->last_bg_error, memory_order_acquire);
    if (out_errno) *out_errno = atomic_load_explicit(&m->last_bg_errno, memory_order_acquire);
    return st;
}

static CbtreeStatus wal_append_info_txns(const BtWAL *w, CbtreeWALRecordSummary *dst, uint32_t *pos) {
    for (uint32_t i = 0; i < w->txn_count; i++) {
        const BtWALTxnEntry *src_e = &w->txns[i];
        uint32_t k = (*pos)++;
        dst[k].lsn = src_e->lsn;
        dst[k].op = src_e->op;
        dst[k].offset = src_e->offset;
        dst[k].page_count = src_e->page_count;
        if (src_e->page_count > 0) {
            CbtreePageID *pc = malloc(src_e->page_count * sizeof(CbtreePageID));
            if (!pc) return CBTREE_ERR_NOMEM;
            const CbtreePageID *src_p = src_e->page_count <= 4 ? src_e->inline_pages : src_e->heap_pages;
            memcpy(pc, src_p, src_e->page_count * sizeof(CbtreePageID));
            dst[k].pages = pc;
        }
    }
    return CBTREE_OK;
}

CbtreeStatus cbtree_wal_info(CbtreeDB *db, CbtreeWALInfo *out_info) {
    if (!db || !out_info) return CBTREE_ERR_INVALID_ARG;
    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    BtPager *p = db->pager;
    cache_lock(p); /* snapshot active + optional frozen WAL consistently with bg checkpointer */
    const BtWAL *w = p->wal;
    const BtWAL *fz = p->wal_frozen;
    CbtreeStatus st = CBTREE_OK;
    if (!fz) {
        st = bt_wal_get_info(w, out_info);
    } else {
        memset(out_info, 0, sizeof(*out_info));
        snprintf(out_info->path, sizeof(out_info->path), "%s", w->path);
        out_info->file_size = bt_wal_file_size(w) + bt_wal_file_size(fz);
        out_info->valid_end_offset = w->valid_end;
        out_info->salt = w->salt;
        out_info->page_size = w->page_size;
        out_info->committed_txns = fz->txn_count + w->txn_count;
        out_info->committed_frames = fz->committed_frames + w->committed_frames;
        out_info->dirty_page_count = (uint32_t)(fz->index_count + w->index_count);
        uint32_t total_txns = fz->txn_count + w->txn_count;
        if (total_txns > 0) {
            out_info->txns = calloc(total_txns, sizeof(CbtreeWALRecordSummary));
            if (!out_info->txns) {
                st = CBTREE_ERR_NOMEM;
            } else {
                out_info->txn_count = total_txns;
                uint32_t pos = 0;
                st = wal_append_info_txns(fz, out_info->txns, &pos);
                if (st == CBTREE_OK) st = wal_append_info_txns(w, out_info->txns, &pos);
                if (st != CBTREE_OK) cbtree_wal_info_free(out_info);
            }
        }
    }
    cache_unlock(p);
    pthread_mutex_unlock(&db->write_mu);
    return st;
}

void cbtree_wal_info_free(CbtreeWALInfo *info) {
    if (!info) return;
    for (uint32_t i = 0; i < info->txn_count; i++) {
        free(info->txns[i].pages);
    }
    free(info->txns);
    memset(info, 0, sizeof(*info));
}

CbtreeStatus cbtree_dump_tree(CbtreeDB *db, FILE *out) {
    if (!db || !out) return CBTREE_ERR_INVALID_ARG;
    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    CbtreeStatus st;
    if (db->pager->meta.root_page_id == 0) {
        fputs("(empty tree)\n", out);
        st = CBTREE_OK;
    } else {
        int ebr_slot = bt_ebr_enter(&db->pager->ebr); /* borrowed cached nodes, see cbtree_put() */
        st = dump_walk(db->pager, db->pager->meta.root_page_id, "", true, true, out);
        bt_ebr_exit(&db->pager->ebr, ebr_slot);
    }
    pthread_mutex_unlock(&db->write_mu);
    return st;
}

CbtreeStatus cbtree_verify(CbtreeDB *db, char *err_buf, size_t err_buf_len) {
    if (!db) return CBTREE_ERR_INVALID_ARG;
    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    if (err_buf && err_buf_len > 0) err_buf[0] = '\0';

    BtMetaPage meta = db->pager->meta;
    uint8_t *seen = calloc((size_t)meta.page_count, 1);
    if (!seen) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_NOMEM;
    }
    seen[CBTREE_META_PAGE_ID] = 1;

    VerifyCtx vc = {
        .pager = db->pager,
        .seen = seen,
        .page_count = meta.page_count,
        .leaf_depth = -1,
        .err_buf = err_buf,
        .err_len = err_buf_len,
    };

    CbtreeStatus st = CBTREE_OK;
    int ebr_slot = bt_ebr_enter(&db->pager->ebr); /* borrowed cached nodes, see cbtree_put() */
    if (meta.root_page_id != 0) {
        st = verify_walk(&vc, meta.root_page_id, 0, NULL, 0, NULL, 0);
        if (st == CBTREE_OK) {
            for (size_t i = 0; i < vc.leaf_count; i++) {
                const BtNode *leaf = NULL;
                st = bt_pager_pin_node(db->pager, vc.leaf_order[i], &leaf);
                if (st != CBTREE_OK) break;
                CbtreePageID want_prev = i > 0 ? vc.leaf_order[i - 1] : 0;
                CbtreePageID want_next = i + 1 < vc.leaf_count ? vc.leaf_order[i + 1] : 0;
                if (leaf->prev_page != want_prev || leaf->next_page != want_next) {
                    set_verify_err(&vc, "leaf %llu link mismatch: prev=%llu(want %llu) next=%llu(want %llu)",
                                   (unsigned long long)leaf->id,
                                   (unsigned long long)leaf->prev_page, (unsigned long long)want_prev,
                                   (unsigned long long)leaf->next_page, (unsigned long long)want_next);
                    st = CBTREE_ERR_VERIFY;
                    break;
                }
            }
        }
    }

    if (st == CBTREE_OK && vc.entry_count != meta.entry_count) {
        set_verify_err(&vc, "meta entry_count=%llu != actual %llu",
                       (unsigned long long)meta.entry_count, (unsigned long long)vc.entry_count);
        st = CBTREE_ERR_VERIFY;
    }

    if (st == CBTREE_OK) {
        uint64_t free_count = 0;
        CbtreePageID cur_free = meta.free_list_head;
        while (cur_free != 0) {
            if (cur_free >= meta.page_count) {
                set_verify_err(&vc, "free page %llu out of range", (unsigned long long)cur_free);
                st = CBTREE_ERR_VERIFY;
                break;
            }
            if (seen[cur_free]) {
                set_verify_err(&vc, "free page %llu overlaps used/free page", (unsigned long long)cur_free);
                st = CBTREE_ERR_VERIFY;
                break;
            }
            seen[cur_free] = 1;
            const BtNode *fn = NULL;
            st = bt_pager_pin_node(db->pager, cur_free, &fn);
            if (st != CBTREE_OK) {
                set_verify_err(&vc, "failed reading free page %llu", (unsigned long long)cur_free);
                break;
            }
            if (fn->type != CBTREE_PAGE_FREE) {
                set_verify_err(&vc, "free list page %llu has type %d", (unsigned long long)cur_free, (int)fn->type);
                st = CBTREE_ERR_VERIFY;
                break;
            }
            cur_free = fn->prev_page;
            free_count++;
        }
        if (st == CBTREE_OK && free_count != meta.free_page_count) {
            set_verify_err(&vc, "meta free_page_count=%llu != actual %llu",
                           (unsigned long long)meta.free_page_count, (unsigned long long)free_count);
            st = CBTREE_ERR_VERIFY;
        }
    }

    if (st == CBTREE_OK) {
        uint64_t accounted = 0;
        for (uint64_t i = 0; i < meta.page_count; i++) {
            if (seen[i]) accounted++;
        }
        if (accounted != meta.page_count) {
            set_verify_err(&vc, "page leak: accounted=%llu != page_count=%llu",
                           (unsigned long long)accounted, (unsigned long long)meta.page_count);
            st = CBTREE_ERR_VERIFY;
        }
    }

    bt_ebr_exit(&db->pager->ebr, ebr_slot);
    free(vc.leaf_order);
    free(seen);
    pthread_mutex_unlock(&db->write_mu);
    return st;
}

/* ==================== Explicit Transactions ==================== */

struct CbtreeWriteBatch;
CbtreeWriteBatch *cbtree_batch_new(void);
static CbtreeStatus batch_append_op(CbtreeWriteBatch *b, uint8_t op, const void *key, size_t klen,
                                    const void *val, size_t vlen);
static CbtreeStatus bt_wal_append_write_batch(BtWAL *w, uint64_t lsn, const CbtreeWriteBatch *b);

/* Caller holds write_mu. Like batch_commit_locked: checkpoint up front only when the logical
 * dirty set is close to the No-Steal budget, so a logical tx commit still has room. */
static CbtreeStatus tx_begin_prepare_locked(CbtreeDB *db) {
    BtPager *p = db->pager;
    if (p->logical_dirty_count > 0 && p->logical_dirty_count * 4 >= (size_t)p->cache.cap * 3) {
        return bt_pager_checkpoint(p);
    }
    return CBTREE_OK;
}

#define CBTREE_TX_LOG_MAX_BYTES (64U * 1024U * 1024U)

/* Stops recording: commit then takes the checkpoint + physical path. */
static void tx_log_drop(CbtreeTx *tx) {
    if (tx->log) {
        cbtree_batch_free(tx->log);
        tx->log = NULL;
    }
}

static void tx_log_op(CbtreeTx *tx, uint8_t op, const void *key, size_t klen, const void *val, size_t vlen);
static CbtreeStatus tx_commit_locked(CbtreeTx *tx, uint64_t *out_sync_lsn);

CbtreeStatus cbtree_begin(CbtreeDB *db, CbtreeTx **out_tx) {
    if (!db || !out_tx) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus wck = db_check_writable(db);
    if (wck != CBTREE_OK) return wck;
    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    /* Preserve WAL recovery invariant: never emit physical WALF after logical WALL in the same epoch.
     * With logical-dirty pages the tx records its ops and commits them logically (tx_commit_locked);
     * only a nearly full No-Steal budget still checkpoints here. */
    CbtreeStatus cst = tx_begin_prepare_locked(db);
    if (cst != CBTREE_OK) {
        pthread_mutex_unlock(&db->write_mu);
        return cst;
    }

    CbtreeTx *tx = calloc(1, sizeof(CbtreeTx));
    if (!tx) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_NOMEM;
    }
    /* Optional: without the log (allocation failed), commit checkpoints first as it used to. */
    if (db->pager->logical_dirty_count > 0) tx->log = cbtree_batch_new();
    CbtreeStatus st = bt_tx_state_init(&tx->ts, db->pager);
    if (st != CBTREE_OK) {
        tx_log_drop(tx);
        free(tx);
        pthread_mutex_unlock(&db->write_mu);
        return st;
    }
    tx->db = db;
    db->tx_active = true;
    *out_tx = tx;
    return CBTREE_OK; /* write_mu remains held until cbtree_tx_commit or cbtree_tx_rollback */
}

/* Each tx call holds an EBR guard while it borrows cached nodes (write_mu does not stop readers
 * from evicting them); the guard is per call so an open transaction never stalls reclamation. */
CbtreeStatus cbtree_tx_put(CbtreeTx *tx, const void *key, size_t key_len, const void *val, size_t val_len) {
    if (!tx || tx->finished) return CBTREE_ERR_TX_ACTIVE;
    if (tx->failed != CBTREE_OK) return tx->failed;
    CbtreeStatus st = validate_kv(tx->db->pager->page_size, key, key_len, val, val_len);
    if (st != CBTREE_OK) return st; /* rejected before anything changed */
    tx->writes++;
    BtEbr *ebr = &tx->db->pager->ebr;
    int slot = bt_ebr_enter(ebr);
    st = tree_put(&tx->ts, (const uint8_t *)key, key_len, (const uint8_t *)val, val_len);
    bt_ebr_exit(ebr, slot);
    if (st != CBTREE_OK) tx->failed = st;
    else tx_log_op(tx, 1, key, key_len, val, val_len);
    return st;
}

CbtreeStatus cbtree_tx_get(CbtreeTx *tx, const void *key, size_t key_len, uint8_t **out_val, size_t *out_len) {
    if (!tx || tx->finished) return CBTREE_ERR_TX_ACTIVE;
    if (tx->failed != CBTREE_OK) return tx->failed;
    if (!out_val) return CBTREE_ERR_INVALID_ARG;
    if (!key || key_len == 0) return CBTREE_ERR_KEY_EMPTY;

    ReadCtx ctx = {.pager = tx->db->pager, .ts = &tx->ts};
    int slot = bt_ebr_enter(&ctx.pager->ebr);
    CbtreeStatus st = tree_get(&ctx, (const uint8_t *)key, key_len, out_val, out_len);
    bt_ebr_exit(&ctx.pager->ebr, slot);
    return st;
}

CbtreeStatus cbtree_tx_delete(CbtreeTx *tx, const void *key, size_t key_len, bool *out_deleted) {
    if (out_deleted) *out_deleted = false;
    if (!tx || tx->finished) return CBTREE_ERR_TX_ACTIVE;
    if (tx->failed != CBTREE_OK) return tx->failed;
    if (!key || key_len == 0) return CBTREE_ERR_KEY_EMPTY; /* rejected before anything changed */
    tx->writes++;
    bool deleted = false;
    BtEbr *ebr = &tx->db->pager->ebr;
    int slot = bt_ebr_enter(ebr);
    CbtreeStatus st = tree_delete(&tx->ts, (const uint8_t *)key, key_len, &deleted);
    bt_ebr_exit(ebr, slot);
    if (st != CBTREE_OK) tx->failed = st;
    else if (deleted) tx_log_op(tx, 2, key, key_len, NULL, 0);
    if (out_deleted) *out_deleted = deleted;
    return st;
}

/* A tx scan walks the transaction's private leaves, which a cbtree_tx_put()/cbtree_tx_delete()
 * from its callback changes in place, splits, merges or frees. So the walk stops after any
 * callback that wrote, and tx_scan_run() starts it again right after the last key delivered,
 * in the updated tree. */
typedef struct {
    CbtreeTx *tx;
    CbtreeScanCallback cb;
    void *user_data;
    size_t emitted;
    bool resume;     /* the last callback wrote and asked to go on */
    bool bad_key;    /* a key longer than CBTREE_MAX_KEY_LIMIT: only a corrupt page holds one */
    size_t key_len;
    uint8_t key[CBTREE_MAX_KEY_LIMIT]; /* last key delivered: the callback may free the original */
} TxScanCtx;

static bool tx_scan_cb(const uint8_t *key, size_t key_len, const uint8_t *val, size_t val_len,
                       void *user_data) {
    TxScanCtx *c = (TxScanCtx *)user_data;
    if (key_len > sizeof(c->key)) {
        c->bad_key = true;
        return false;
    }
    memcpy(c->key, key, key_len);
    c->key_len = key_len;
    uint64_t writes = c->tx->writes;
    bool cont = c->cb(key, key_len, val, val_len, c->user_data);
    c->emitted++;
    if (c->tx->writes == writes) return cont;
    c->resume = cont;
    return false;
}

static CbtreeStatus tx_scan_run(CbtreeTx *tx, const uint8_t *start, size_t start_len,
                                const uint8_t *end, size_t end_len,
                                const uint8_t *prefix, size_t prefix_len, size_t limit,
                                CbtreeScanCallback cb, void *user_data) {
    TxScanCtx c = {.tx = tx, .cb = cb, .user_data = user_data};
    ScanResume rs = {0};
    ReadCtx ctx = {.pager = tx->db->pager, .ts = &tx->ts};
    CbtreeStatus st;
    for (;;) {
        c.resume = false;
        int slot = bt_ebr_enter(&ctx.pager->ebr);
        st = tree_scan_impl(&ctx, start, start_len, end, end_len, prefix, prefix_len,
                            limit, tx_scan_cb, &c, &rs);
        bt_ebr_exit(&ctx.pager->ebr, slot);
        if (st == CBTREE_OK && c.bad_key) st = CBTREE_ERR_CORRUPT_PAGE;
        if (st != CBTREE_OK || !c.resume) break;
        if (tx->failed != CBTREE_OK) { /* the callback's write aborted the transaction */
            st = tx->failed;
            break;
        }
        if (limit > 0 && c.emitted >= limit) break;
        st = scan_save_resume(&rs, c.key, c.key_len, c.emitted, true);
        if (st != (CbtreeStatus)CBTREE_INTERNAL_RETRY) break;
    }
    free(rs.key);
    free(rs.rbuf);
    /* No commit can free a page under a tx scan (it holds write_mu): a retry means corruption. */
    if (st == (CbtreeStatus)CBTREE_INTERNAL_RETRY) st = CBTREE_ERR_CORRUPT_PAGE;
    return st;
}

CbtreeStatus cbtree_tx_scan(CbtreeTx *tx, const void *start, size_t start_len,
                    const void *end, size_t end_len, size_t limit,
                    CbtreeScanCallback cb, void *user_data) {
    if (!tx || tx->finished) return CBTREE_ERR_TX_ACTIVE;
    if (tx->failed != CBTREE_OK) return tx->failed;
    if (!cb || (!start && start_len > 0) || (!end && end_len > 0)) return CBTREE_ERR_INVALID_ARG;

    return tx_scan_run(tx, (const uint8_t *)start, start_len, (const uint8_t *)end, end_len,
                       NULL, 0, limit, cb, user_data);
}

CbtreeStatus cbtree_tx_prefix_scan(CbtreeTx *tx, const void *prefix, size_t prefix_len, size_t limit,
                           CbtreeScanCallback cb, void *user_data) {
    if (!tx || tx->finished) return CBTREE_ERR_TX_ACTIVE;
    if (tx->failed != CBTREE_OK) return tx->failed;
    if (!cb || (!prefix && prefix_len > 0)) return CBTREE_ERR_INVALID_ARG;

    return tx_scan_run(tx, NULL, 0, NULL, 0,
                       (prefix && prefix_len > 0) ? (const uint8_t *)prefix : NULL,
                       (prefix && prefix_len > 0) ? prefix_len : 0,
                       limit, cb, user_data);
}

CbtreeStatus cbtree_tx_commit(CbtreeTx *tx) {
    if (!tx || tx->finished) return CBTREE_ERR_TX_ACTIVE;
    if (tx->failed != CBTREE_OK) { /* staged pages may be half-changed: roll back instead */
        CbtreeStatus fst = tx->failed;
        cbtree_tx_rollback(tx);
        return fst;
    }
    CbtreeDB *db = tx->db;
    tx->finished = true;
    uint64_t sync_lsn = 0;
    /* No EBR guard: the commit only publishes tx-owned nodes and looks up cached ones under
     * cache_mu, and a guard here would stall reclamation for the whole publish. */
    CbtreeStatus st = tx_commit_locked(tx, &sync_lsn);
    db->tx_active = false;
    bt_tx_state_destroy(&tx->ts);
    tx_log_drop(tx);
    free(tx);
    pthread_mutex_unlock(&db->write_mu);
    if (st == CBTREE_OK && sync_lsn > 0) {
        st = bt_wal_wait_durable(db->pager->wal, sync_lsn);
    }
    return st;
}

void cbtree_tx_rollback(CbtreeTx *tx) {
    if (!tx) return;
    CbtreeDB *db = tx->db;
    if (!tx->finished) {
        tx->finished = true;
        db->tx_active = false;
        bt_tx_state_destroy(&tx->ts);
        pthread_mutex_unlock(&db->write_mu);
    }
    tx_log_drop(tx);
    free(tx);
}

/* ==================== Convenience, Exists, Sync & Try-Begin ==================== */

CbtreeStatus cbtree_try_begin(CbtreeDB *db, CbtreeTx **out_tx) {
    if (!db || !out_tx) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus wck = db_check_writable(db);
    if (wck != CBTREE_OK) return wck;
    if (pthread_mutex_trylock(&db->write_mu) != 0) {
        return CBTREE_ERR_TX_ACTIVE;
    }
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    CbtreeStatus cst = tx_begin_prepare_locked(db);
    if (cst != CBTREE_OK) {
        pthread_mutex_unlock(&db->write_mu);
        return cst;
    }
    CbtreeTx *tx = calloc(1, sizeof(CbtreeTx));
    if (!tx) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_NOMEM;
    }
    /* Optional: without the log (allocation failed), commit checkpoints first as it used to. */
    if (db->pager->logical_dirty_count > 0) tx->log = cbtree_batch_new();
    CbtreeStatus st = bt_tx_state_init(&tx->ts, db->pager);
    if (st != CBTREE_OK) {
        tx_log_drop(tx);
        free(tx);
        pthread_mutex_unlock(&db->write_mu);
        return st;
    }
    tx->db = db;
    db->tx_active = true;
    *out_tx = tx;
    return CBTREE_OK;
}

CbtreeStatus cbtree_exists(CbtreeDB *db, const void *key, size_t key_len, bool *out_exists) {
    if (!db || !out_exists) return CBTREE_ERR_INVALID_ARG;
    if (!key || key_len == 0) return CBTREE_ERR_KEY_EMPTY;
    *out_exists = false;

    uint32_t kpfx = bt_key_prefix((const uint8_t *)key, key_len);
    BtNode *leaf = NULL;
    int slot;
    CbtreeStatus st;
    for (;;) {
        uint64_t seq0 = read_attempt_begin(db->pager);
        slot = bt_ebr_enter(&db->pager->ebr);
        PointRaw raw;
        st = descend_point_read(db->pager, (const uint8_t *)key, key_len, kpfx, &leaf, &raw);
        if (st == CBTREE_OK && !leaf) {
            const uint8_t *v = NULL;
            uint16_t rvl = 0;
            int r = raw_leaf_find(raw.page, db->pager->page_size, (const uint8_t *)key, key_len, &v, &rvl);
            if (point_raw_done(db->pager, &raw) && r != RAW_BAD) {
                bt_ebr_exit(&db->pager->ebr, slot);
                *out_exists = (r == RAW_FOUND);
                return CBTREE_OK;
            }
            /* Source changed or unparsable image: take the cached path. */
            st = descend_swizzled_leaf(db->pager, (const uint8_t *)key, key_len, kpfx, &leaf, NULL, NULL);
        }
        if (CBTREE_LIKELY(st != (CbtreeStatus)CBTREE_INTERNAL_RETRY)) break;
        bt_ebr_exit(&db->pager->ebr, slot);
        if (!read_attempt_should_retry(db->pager, seq0)) return CBTREE_ERR_CORRUPT_PAGE;
    }
    if (st == CBTREE_ERR_NOT_FOUND) {
        bt_ebr_exit(&db->pager->ebr, slot);
        return CBTREE_OK;
    }
    if (st != CBTREE_OK) {
        bt_ebr_exit(&db->pager->ebr, slot);
        return st;
    }

    if (CBTREE_LIKELY(leaf->slots != NULL && leaf->arena_cap <= 65535U)) {
        BtLeafSlot sl;
        *out_exists = bt_node_find_leaf_slot(leaf, (const uint8_t *)key, key_len, kpfx, &sl);
    } else {
        size_t idx = 0;
        *out_exists = bt_node_find_leaf_exact(leaf, (const uint8_t *)key, key_len, kpfx, &idx);
    }
    bt_ebr_exit(&db->pager->ebr, slot);
    return CBTREE_OK;
}

CbtreeStatus cbtree_sync(CbtreeDB *db) {
    if (!db) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus wck = db_check_writable(db);
    if (wck != CBTREE_OK) return wck;

    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    BtPager *p = db->pager;
    /* Wait for any active background checkpoint so a no-sync rotated frozen WAL cannot be left
     * unsynced while the newer WAL becomes durable (which would cause CORRUPT_WAL on restart). */
    pager_ckpt_wait_idle(p);
    if (wal_poisoned(p->wal)) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_IO;
    }
    int err = 0;
    if (p->wal && p->wal->fd >= 0) {
        if (fdatasync(p->wal->fd) != 0) err = 1;
    }
    cache_lock(p);
    int fz_fd = (p->wal_frozen && p->wal_frozen->fd >= 0) ? p->wal_frozen->fd : -1;
    cache_unlock(p);
    if (fz_fd >= 0) {
        if (fdatasync(fz_fd) != 0) err = 1;
    }
    int db_fd = atomic_load_explicit(&p->db_fd, memory_order_acquire);
    if (db_fd >= 0) {
        if (fdatasync(db_fd) != 0) err = 1;
    }
    if (err) {
        wal_poison(p->wal);
    } else if (p->wal) {
        uint64_t wlsn = atomic_load_explicit(&p->wal->written_lsn, memory_order_acquire);
        pthread_mutex_lock(&p->wal->sync_mu);
        if (wlsn > p->wal->durable_lsn) p->wal->durable_lsn = wlsn;
        pthread_mutex_unlock(&p->wal->sync_mu);
    }
    pthread_mutex_unlock(&db->write_mu);
    return err ? CBTREE_ERR_IO : CBTREE_OK;
}

/* ==================== Mixed Atomic WriteBatch (PUT + DELETE) ==================== */

typedef struct {
    uint8_t op; /* 1 = PUT, 2 = DELETE */
    uint32_t k_off;
    uint32_t k_len;
    uint32_t v_off;
    uint32_t v_len;
} BtBatchOp;

struct CbtreeWriteBatch {
    BtBatchOp *ops;
    size_t count;
    size_t cap;
    uint8_t *buf;
    size_t buf_len;
    size_t buf_cap;
};

CbtreeWriteBatch *cbtree_batch_new(void) {
    return calloc(1, sizeof(CbtreeWriteBatch));
}

void cbtree_batch_clear(CbtreeWriteBatch *batch) {
    if (!batch) return;
    batch->count = 0;
    batch->buf_len = 0;
}

void cbtree_batch_free(CbtreeWriteBatch *batch) {
    if (!batch) return;
    free(batch->ops);
    free(batch->buf);
    free(batch);
}

size_t cbtree_batch_count(const CbtreeWriteBatch *batch) {
    return batch ? batch->count : 0;
}

static CbtreeStatus batch_append_op(CbtreeWriteBatch *b, uint8_t op,
                                    const void *key, size_t klen,
                                    const void *val, size_t vlen) {
    if (!b) return CBTREE_ERR_INVALID_ARG;
    if (!key || klen == 0) return CBTREE_ERR_KEY_EMPTY;
    if (klen > CBTREE_MAX_KEY_LIMIT) return CBTREE_ERR_KEY_TOO_LARGE;
    /* Must reject (NULL, >0) at append time (WriteBatch has no page_size yet, so validate_kv
     * runs only at commit): skipping the copy while recording v_len would leave buf_len behind
     * v_off + v_len, causing the next op's bytes (or uninitialized buffer tail) to alias this value. */
    if (!val && vlen > 0) return CBTREE_ERR_INVALID_ARG;
    if (vlen > 0x3FFFFFFFU) return CBTREE_ERR_VALUE_TOO_LARGE;

    if (b->count == b->cap) {
        size_t ncap = b->cap == 0 ? 32 : b->cap * 2;
        BtBatchOp *no = realloc(b->ops, ncap * sizeof(BtBatchOp));
        if (!no) return CBTREE_ERR_NOMEM;
        b->ops = no;
        b->cap = ncap;
    }
    size_t need = b->buf_len + klen + vlen;
    if (need > b->buf_cap) {
        size_t ncap = b->buf_cap == 0 ? 4096 : b->buf_cap * 2;
        while (ncap < need) ncap *= 2;
        uint8_t *nb = realloc(b->buf, ncap);
        if (!nb) return CBTREE_ERR_NOMEM;
        b->buf = nb;
        b->buf_cap = ncap;
    }

    uint32_t k_off = (uint32_t)b->buf_len;
    memcpy(b->buf + b->buf_len, key, klen);
    b->buf_len += klen;

    uint32_t v_off = (uint32_t)b->buf_len;
    if (vlen > 0) {
        memcpy(b->buf + b->buf_len, val, vlen);
        b->buf_len += vlen;
    }

    b->ops[b->count++] = (BtBatchOp){
        .op = op, .k_off = k_off, .k_len = (uint32_t)klen,
        .v_off = v_off, .v_len = (uint32_t)vlen,
    };
    return CBTREE_OK;
}

CbtreeStatus cbtree_batch_put(CbtreeWriteBatch *batch, const void *key, size_t key_len,
                              const void *val, size_t val_len) {
    return batch_append_op(batch, 1, key, key_len, val, val_len);
}

CbtreeStatus cbtree_batch_delete(CbtreeWriteBatch *batch, const void *key, size_t key_len) {
    return batch_append_op(batch, 2, key, key_len, NULL, 0);
}

static CbtreeStatus bt_wal_append_write_batch(BtWAL *w, uint64_t lsn, const CbtreeWriteBatch *b) {
    if (wal_poisoned(w)) return CBTREE_ERR_IO;
    if (b->count == 0) return CBTREE_OK;
    size_t payload_len = 0;
    for (size_t i = 0; i < b->count; i++) {
        payload_len += 7U + b->ops[i].k_len + b->ops[i].v_len;
    }
    size_t total_bytes = (size_t)CBTREE_WAL_LOGICAL_HDR_SIZE + payload_len;
    uint8_t *buf = NULL;
    CbtreeStatus st = bt_wal_prepare_txn_bytes(w, total_bytes, &buf);
    if (st != CBTREE_OK) return st;

    uint8_t *hdr = buf;
    uint8_t *pay = buf + CBTREE_WAL_LOGICAL_HDR_SIZE;
    size_t off = 0;
    for (size_t i = 0; i < b->count; i++) {
        BtBatchOp op = b->ops[i];
        pay[off++] = op.op;
        bt_put_u16(pay + off, (uint16_t)op.k_len);
        off += 2;
        bt_put_u32(pay + off, op.v_len);
        off += 4;
        if (op.k_len > 0) {
            memcpy(pay + off, b->buf + op.k_off, op.k_len);
            off += op.k_len;
        }
        if (op.v_len > 0) {
            memcpy(pay + off, b->buf + op.v_off, op.v_len);
            off += op.v_len;
        }
    }

    bt_put_u32(hdr + 0, CBTREE_WAL_LOGICAL_MAGIC);
    bt_put_u64(hdr + 4, w->salt);
    bt_put_u64(hdr + 12, lsn);
    bt_put_u32(hdr + 20, (uint32_t)b->count);
    bt_put_u32(hdr + 24, (uint32_t)payload_len);
    uint32_t c = bt_crc32_init();
    c = bt_crc32_update(c, hdr, 28);
    c = bt_crc32_update(c, pay, payload_len);
    bt_put_u32(hdr + 28, bt_crc32_final(c));

    /* Record the summary first: an OOM after the write would leave a replayable record behind. */
    int64_t start_offset = w->valid_end;
    CbtreePageID dummy_pid = CBTREE_META_PAGE_ID;
    st = wal_record_txn_summary(w, lsn, CBTREE_OP_BATCH, start_offset, &dummy_pid, 1);
    if (st != CBTREE_OK) return st;
    wal_ensure_prealloc(w, start_offset + (int64_t)total_bytes);
    if (CBTREE_UNLIKELY(wal_poisoned(w))) {
        wal_drop_last_txn_summary(w);
        return CBTREE_ERR_IO;
    }

    if (bt_pwrite_full(w->fd, buf, total_bytes, (off_t)start_offset) != 0) {
        wal_drop_last_txn_summary(w);
        if (w->prealloc_chunk == 0) {
            if (ftruncate(w->fd, (off_t)start_offset) != 0) {}
        }
        return CBTREE_ERR_IO;
    }

    w->valid_end = start_offset + (int64_t)total_bytes;
    w->committed_frames++;
    w->last_lsn = lsn;
    if (w->metrics) {
        atomic_fetch_add_explicit(&w->metrics->wal_bytes_written, (uint64_t)total_bytes, memory_order_relaxed);
    }
    atomic_store_explicit(&w->written_lsn, lsn, memory_order_release);
    return CBTREE_OK;
}

/* Records one tx op for a logical commit; anything the WALL record cannot carry drops the log.
 * The cap counts the key and value bytes, the op array at its capacity after this op (it grows
 * like batch_append_op's) and the WALL record's 7-byte header per op. A tx that has staged as
 * many pages as the cache holds drops the log too: its commit takes the checkpoint path. */
static void tx_log_op(CbtreeTx *tx, uint8_t op, const void *key, size_t klen, const void *val, size_t vlen) {
    CbtreeWriteBatch *b = tx->log;
    if (!b) return;
    BtPager *p = tx->db->pager;
    size_t ops = b->count + 1;
    size_t ops_cap = ops <= b->cap ? b->cap : (b->cap == 0 ? 32 : b->cap * 2);
    size_t bytes = b->buf_len + klen + vlen + ops_cap * sizeof(BtBatchOp) + ops * 7U;
    if ((op == 1 && needs_overflow(p->page_size, klen, vlen)) || bytes > CBTREE_TX_LOG_MAX_BYTES ||
        tx->ts.slot_count >= (size_t)p->cache.cap ||
        batch_append_op(b, op, key, klen, val, vlen) != CBTREE_OK) {
        tx_log_drop(tx);
    }
}

/* Caller holds write_mu with tx->ts staged. Commits the tx; when logical-dirty pages exist it must
 * not write physical frames after their WALL records, so it either appends the recorded ops as one
 * logical record (replayed in order with the other logical batches) or checkpoints first. */
static CbtreeStatus tx_commit_locked(CbtreeTx *tx, uint64_t *out_sync_lsn) {
    BtPager *p = tx->db->pager;
    BtTxState *ts = &tx->ts;
    *out_sync_lsn = 0;
    if (p->logical_dirty_count == 0) return bt_tx_state_commit(ts, CBTREE_OP_BATCH, out_sync_lsn);
    if (!ts->has_op) return CBTREE_OK;

    bool logical = tx->log != NULL && tx->log->count > 0;
    if (logical) {
        size_t new_dirty = 0, total_dirty = 0;
        cache_lock(p);
        for (size_t k = 0; k < ts->slot_count; k++) {
            BtTxSlot *sl = &ts->slots[ts->used_pos[k]];
            if (sl->node && sl->node->is_dirty) {
                total_dirty++;
                if (!logical_dirty_has(p, sl->id)) new_dirty++;
            }
        }
        cache_unlock(p);
        if (total_dirty >= (size_t)p->cache.cap || p->logical_dirty_count + new_dirty >= (size_t)p->cache.cap) {
            logical = false;
        }
    }
    if (logical) {
        uint64_t next_lsn = p->meta.last_lsn + 1;
        CbtreeStatus st = bt_tx_state_prepare_logical(ts);
        if (st == CBTREE_OK) st = bt_wal_append_write_batch(p->wal, next_lsn, tx->log);
        if (st == CBTREE_OK) st = bt_tx_state_publish_logical(ts, next_lsn);
        if (st != CBTREE_OK) return st;
        bool ckpt_done = false;
        st = pager_auto_checkpoint(p, &ckpt_done);
        if (st == CBTREE_OK && !ckpt_done && !p->opts.disable_sync) *out_sync_lsn = next_lsn;
        return st;
    }
    CbtreeStatus st = bt_pager_checkpoint(p);
    if (st != CBTREE_OK) return st;
    ts->meta.checkpoint_epoch = p->meta.checkpoint_epoch;
    ts->meta.checkpoint_lsn = p->meta.checkpoint_lsn;
    return bt_tx_state_commit(ts, CBTREE_OP_BATCH, out_sync_lsn);
}


/* Applies a validated, overflow-free `batch` through the compact logical WAL (caller holds write_mu
 * and no explicit tx is active). Falls back to one physical WALF commit when the dirty pages would
 * exceed the No-Steal budget. `*out_first_deleted` reports whether op 0 removed a key. */
static CbtreeStatus batch_commit_locked(CbtreeDB *db, const CbtreeWriteBatch *batch,
                                        bool *out_first_deleted, uint64_t *out_sync_lsn) {
    BtPager *p = db->pager;
    *out_sync_lsn = 0;
    if (out_first_deleted) *out_first_deleted = false;

    if (p->logical_dirty_count * 4 >= (size_t)p->cache.cap * 3) {
        CbtreeStatus cst = bt_pager_checkpoint(p);
        if (cst != CBTREE_OK) return cst;
    }

    uint64_t next_lsn = p->meta.last_lsn + 1;
    BtTxState ts;
    CbtreeStatus st = bt_tx_state_init(&ts, p);
    if (st != CBTREE_OK) return st;

    int ebr_slot = bt_ebr_enter(&p->ebr);
    for (size_t i = 0; i < batch->count; i++) {
        BtBatchOp op = batch->ops[i];
        if (op.op == 1) {
            st = tree_put(&ts, batch->buf + op.k_off, op.k_len, batch->buf + op.v_off, op.v_len);
        } else {
            bool deleted = false;
            st = tree_delete(&ts, batch->buf + op.k_off, op.k_len, &deleted);
            if (i == 0 && out_first_deleted) *out_first_deleted = deleted;
        }
        if (st != CBTREE_OK) break;
    }
    bt_ebr_exit(&p->ebr, ebr_slot);
    if (st != CBTREE_OK || !ts.has_op) {
        /* Failed, or nothing changed (e.g. deleting absent keys): no WAL record at all. */
        bt_tx_state_destroy(&ts);
        return st;
    }

    size_t new_dirty = 0;
    size_t total_dirty_in_ts = 0;
    cache_lock(p); /* the background checkpointer may rebuild the set */
    for (size_t k = 0; k < ts.slot_count; k++) {
        BtTxSlot *sl = &ts.slots[ts.used_pos[k]];
        if (sl->node && sl->node->is_dirty) {
            total_dirty_in_ts++;
            if (!logical_dirty_has(p, sl->id)) new_dirty++;
        }
    }
    cache_unlock(p);
    ckpt_test_hook(6);
    /* A checkpoint published since cache_unlock() shrinks the count: test the batch alone too. */
    if (p->logical_dirty_count > 0 &&
        (total_dirty_in_ts >= (size_t)p->cache.cap ||
         p->logical_dirty_count + new_dirty >= (size_t)p->cache.cap)) {
        st = bt_pager_checkpoint(p);
        if (st != CBTREE_OK) {
            bt_tx_state_destroy(&ts);
            return st;
        }
        ts.meta.checkpoint_epoch = p->meta.checkpoint_epoch;
        ts.meta.checkpoint_lsn = p->meta.checkpoint_lsn;
        next_lsn = p->meta.last_lsn + 1;
    }
    if (total_dirty_in_ts >= (size_t)p->cache.cap) {
        st = bt_tx_state_commit(&ts, CBTREE_OP_BATCH, out_sync_lsn);
        bt_tx_state_destroy(&ts);
        return st;
    }

    st = bt_tx_state_prepare_logical(&ts);
    if (st == CBTREE_OK) st = bt_wal_append_write_batch(p->wal, next_lsn, batch);
    if (st == CBTREE_OK) {
        st = bt_tx_state_publish_logical(&ts, next_lsn);
    }
    bt_tx_state_destroy(&ts);

    bool ckpt_done = false;
    if (st == CBTREE_OK) st = pager_auto_checkpoint(p, &ckpt_done);
    if (st == CBTREE_OK && !ckpt_done && !p->opts.disable_sync) *out_sync_lsn = next_lsn;
    return st;
}

/* Single-key delete through the logical WAL (caller holds write_mu): used while logical dirty
 * pages exist, so a delete never forces a checkpoint to preserve WAL recovery ordering. */
static CbtreeStatus logical_delete_locked(CbtreeDB *db, const void *key, size_t key_len,
                                          bool *out_deleted, uint64_t *out_sync_lsn) {
    BtBatchOp op = {.op = 2, .k_off = 0, .k_len = (uint32_t)key_len, .v_off = 0, .v_len = 0};
    CbtreeWriteBatch b = {
        .ops = &op, .count = 1, .cap = 1,
        .buf = (uint8_t *)(uintptr_t)key, .buf_len = key_len, .buf_cap = key_len,
    };
    return batch_commit_locked(db, &b, out_deleted, out_sync_lsn);
}

CbtreeStatus cbtree_batch_commit(CbtreeDB *db, const CbtreeWriteBatch *batch) {
    if (!db || !batch) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus wck = db_check_writable(db);
    if (wck != CBTREE_OK) return wck;
    if (batch->count == 0) return CBTREE_OK;

    uint32_t page_size = db->pager->page_size;
    bool has_overflow = false;
    for (size_t i = 0; i < batch->count; i++) {
        BtBatchOp op = batch->ops[i];
        /* Values were already validated and copied into batch->buf by batch_append_op(). */
        CbtreeStatus vst = validate_kv(page_size, batch->buf + op.k_off, op.k_len,
                                       batch->buf + op.v_off, op.v_len);
        if (vst != CBTREE_OK) return vst;
        if (op.op == 1 && needs_overflow(page_size, op.k_len, op.v_len)) has_overflow = true;
    }

    /* Fall back to atomic WALF transaction only when any entry requires overflow pages
     * (or cache capacity is tiny < 4 pages). */
    if (has_overflow || db->pager->cache.cap < 4) {
        CbtreeTx *tx = NULL;
        CbtreeStatus st = cbtree_begin(db, &tx);
        if (st != CBTREE_OK) return st;
        tx_log_drop(tx); /* staged below without recording: overflow values commit physically */
        /* One EBR guard for the whole loop (the cbtree_tx_* calls would take one per op). */
        int ebr_slot = bt_ebr_enter(&db->pager->ebr);
        for (size_t i = 0; i < batch->count && st == CBTREE_OK; i++) {
            BtBatchOp op = batch->ops[i];
            if (op.op == 1) {
                st = tree_put(&tx->ts, batch->buf + op.k_off, op.k_len, batch->buf + op.v_off, op.v_len);
            } else {
                bool deleted = false;
                st = tree_delete(&tx->ts, batch->buf + op.k_off, op.k_len, &deleted);
            }
        }
        bt_ebr_exit(&db->pager->ebr, ebr_slot);
        if (st != CBTREE_OK) {
            cbtree_tx_rollback(tx);
            return st;
        }
        return cbtree_tx_commit(tx);
    }

    uint64_t sync_lsn = 0;
    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    CbtreeStatus st = batch_commit_locked(db, batch, NULL, &sync_lsn);
    pthread_mutex_unlock(&db->write_mu);

    if (st == CBTREE_OK && sync_lsn > 0) {
        st = bt_wal_wait_durable(db->pager->wal, sync_lsn);
    }
    return st;
}

/* ==================== Pull-Based Bidirectional Iterator ==================== */

struct CbtreeIter {
    CbtreeDB *db;
    bool valid;
    CbtreePageID leaf_id;
    size_t leaf_idx;
    bool anchor_set;     /* the current API call already moved kbuf to its target key */
    uint8_t *kbuf;
    size_t klen;
    size_t kcap;
    uint8_t *vbuf;
    size_t vlen;
    size_t vcap;
    /* Read-through position: `raw` means the current leaf (leaf_id) is the private copy `rbuf` of
     * a leaf the cache did not admit, read from the snapshotted source below (see
     * iter_raw_current). roffs[i] is the offset of record i. */
    bool raw;
    uint8_t *rbuf;
    uint16_t *roffs;
    uint32_t rcount;
    bool r_in_wal;
    int r_wal_fd;
    int64_t r_packed;
    uint64_t r_seq;
};

static bool iter_ensure_buf(uint8_t **buf, size_t *cap, size_t need) {
    if (need + 1 <= *cap) return true;
    size_t ncap = *cap == 0 ? 256 : *cap * 2;
    while (ncap < need + 1) ncap *= 2;
    uint8_t *nb = realloc(*buf, ncap);
    if (!nb) return false;
    *buf = nb;
    *cap = ncap;
    return true;
}

static CbtreeStatus iter_load_entry(CbtreeIter *it, const BtNode *leaf, size_t idx) {
    const uint8_t *kp = NULL;
    size_t kl = 0;
    const uint8_t *vp = NULL;
    uint16_t raw_vl = 0;
    if (leaf->slots && leaf->arena_cap <= 65535U) {
        BtLeafSlot sl = leaf->slots[idx];
        kp = leaf->arena + sl.k_off;
        kl = sl.k_len;
        vp = leaf->arena + sl.v_off;
        raw_vl = sl.raw_vlen;
    } else {
        kp = leaf->keys[idx];
        kl = leaf->key_lens[idx];
        vp = leaf->vals[idx];
        raw_vl = leaf->val_lens[idx];
    }
    if (!iter_ensure_buf(&it->kbuf, &it->kcap, kl)) return CBTREE_ERR_NOMEM;
    if (kl > 0) memcpy(it->kbuf, kp, kl);
    it->kbuf[kl] = '\0';
    it->klen = kl;
    it->anchor_set = true;

    if (bt_val_is_overflow(raw_vl)) {
        uint32_t total_len = bt_get_u32(vp);
        if (!iter_ensure_buf(&it->vbuf, &it->vcap, total_len)) return CBTREE_ERR_NOMEM;
        ReadCtx rctx = {.pager = it->db->pager, .ts = NULL};
        size_t got = 0;
        CbtreeStatus st = read_overflow_into(&rctx, vp, leaf, it->vbuf, total_len, &got);
        if (st != CBTREE_OK) return st;
        it->vbuf[got] = '\0';
        it->vlen = got;
    } else {
        size_t vl = raw_vl;
        if (!iter_ensure_buf(&it->vbuf, &it->vcap, vl)) return CBTREE_ERR_NOMEM;
        if (vl > 0) memcpy(it->vbuf, vp, vl);
        it->vbuf[vl] = '\0';
        it->vlen = vl;
    }

    it->leaf_id = leaf->id;
    it->leaf_idx = idx;
    it->valid = true;
    it->raw = false;
    return CBTREE_OK;
}

/* Takes the image of leaf `id` peeked into `pr` as the iterator's raw leaf: copies and indexes it,
 * then validates the copy (point_raw_done releases `pr`). False: the source was overwritten during
 * the copy, or the image does not parse; the caller loads the leaf through the cache instead. */
static bool iter_take_raw(CbtreeIter *it, BtPager *p, PointRaw *pr) {
    size_t ps = p->page_size;
    CbtreePageID id = pr->id;
    it->raw = false; /* rbuf is overwritten below: only a successful take makes it current again */
    if (!it->rbuf) it->rbuf = bt_alloc_aligned64(ps);
    if (!it->roffs) it->roffs = malloc((ps / 4) * sizeof(uint16_t));
    if (!it->rbuf || !it->roffs) {
        (void)point_raw_done(p, pr);
        return false;
    }
    uint32_t used = (pr->used >= CBTREE_PAGE_HEADER_SIZE && pr->used <= ps) ? pr->used : (uint32_t)ps;
    memcpy(it->rbuf, pr->page, used);
    bool in_wal = pr->in_wal;
    int wal_fd = pr->wal_fd;
    int64_t packed = pr->packed;
    uint64_t seq = pr->seq0;
    if (!point_raw_done(p, pr)) return false;
    uint32_t n = bt_get_u16(it->rbuf + 2);
    size_t off = CBTREE_PAGE_HEADER_SIZE;
    if (n > ps / 4) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (off + 4 > ps) return false;
        uint16_t kl = bt_get_u16(it->rbuf + off);
        size_t vl = bt_val_inline_len(bt_get_u16(it->rbuf + off + 2));
        if (off + 4 + kl + vl > ps) return false;
        it->roffs[i] = (uint16_t)off;
        off += 4 + kl + vl;
    }
    it->rcount = n;
    it->leaf_id = id;
    it->r_in_wal = in_wal;
    it->r_wal_fd = wal_fd;
    it->r_packed = packed;
    it->r_seq = seq;
    return true;
}

/* True iff the raw leaf is still the current version of its page: not cached (every new version
 * is published into the cache, and leaves it again only with a new WAL frame, a checkpoint or a
 * compaction), the same WAL frame, and no stored image overwritten (src_seq). Checked lock-free
 * like the optimistic misses; *pub: publish_seq in the same window (for following the copy's
 * next link, see bt_pager_peek_next). */
static bool iter_raw_current(BtPager *p, const CbtreeIter *it, uint64_t *pub) {
    for (int attempt = 0; attempt < 64; attempt++) {
        uint64_t s1 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
        if (s1 & 1) {
            CBTREE_CPU_RELAX();
            continue;
        }
        if (cache_contains_racy(&p->cache, it->leaf_id)) return false;
        int64_t packed = 0;
        int fd = -1;
        bool in_wal = pager_wal_lookup_racy(p, it->leaf_id, &packed, &fd);
        uint64_t seq = atomic_load_explicit(&p->src_seq, memory_order_acquire);
        *pub = atomic_load_explicit(&p->publish_seq, memory_order_acquire);
        if (atomic_load_explicit(&p->cache_seq, memory_order_relaxed) != s1) continue;
        return in_wal == it->r_in_wal && (!in_wal || (packed == it->r_packed && fd == it->r_wal_fd)) &&
               seq == it->r_seq;
    }
    return false;
}

static CbtreeStatus iter_reseek_once(CbtreeIter *it, bool forward);

/* Loads record `idx` of the raw leaf. An overflow value is read through the cached path: the
 * iterator is re-seeked to its key (`forward`: first key >= it, else last key <= it). */
static CbtreeStatus iter_raw_load(CbtreeIter *it, uint32_t idx, bool forward) {
    const uint8_t *r = it->rbuf + it->roffs[idx];
    uint16_t kl = bt_get_u16(r);
    uint16_t raw_vl = bt_get_u16(r + 2);
    if (!iter_ensure_buf(&it->kbuf, &it->kcap, kl)) return CBTREE_ERR_NOMEM;
    if (kl > 0) memcpy(it->kbuf, r + 4, kl);
    it->kbuf[kl] = '\0';
    it->klen = kl;
    it->anchor_set = true;
    if (CBTREE_UNLIKELY(bt_val_is_overflow(raw_vl))) {
        it->raw = false;
        return iter_reseek_once(it, forward);
    }
    if (!iter_ensure_buf(&it->vbuf, &it->vcap, raw_vl)) return CBTREE_ERR_NOMEM;
    if (raw_vl > 0) memcpy(it->vbuf, r + 4 + kl, raw_vl);
    it->vbuf[raw_vl] = '\0';
    it->vlen = raw_vl;
    it->leaf_idx = idx;
    it->valid = true;
    it->raw = true;
    return CBTREE_OK;
}

/* Moves to the first entry of the first non-empty leaf after the current one: `leaf` (cached) or,
 * if NULL, the raw leaf whose next link is `next_id`, valid while publish_seq is `pub`. Neighbours
 * the cache does not admit become the raw leaf. CBTREE_INTERNAL_RETRY: a link went stale (a
 * publish happened; the caller repeats the step on the cached path). */
static CbtreeStatus iter_forward_from(CbtreeIter *it, BtPager *p, const BtNode *leaf, CbtreePageID next_id,
                                      uint64_t pub) {
    for (;;) {
        if (leaf) next_id = leaf->next_page;
        if (next_id == 0) {
            it->valid = false;
            it->raw = false;
            return CBTREE_OK;
        }
        PointRaw pr;
        const BtNode *nx = NULL;
        CbtreeStatus st = bt_pager_peek_next(p, leaf, next_id, pub, false, &nx, &pr, false);
        if (st == CBTREE_OK && !nx) {
            uint64_t npub = pr.pub0;
            if (iter_take_raw(it, p, &pr)) {
                if (it->rcount > 0) return iter_raw_load(it, 0, true);
                leaf = NULL;
                next_id = bt_get_u64(it->rbuf + 16);
                pub = npub;
                continue;
            }
            st = bt_pager_peek_next(p, leaf, next_id, pub, true, &nx, &pr, false); /* through the cache */
        }
        if (st != CBTREE_OK) {
            it->valid = false;
            it->raw = false;
            return st;
        }
        if (nx->type != CBTREE_PAGE_LEAF) {
            it->valid = false;
            it->raw = false;
            return CBTREE_ERR_CORRUPT_PAGE;
        }
        if (nx->count > 0) return iter_load_entry(it, nx, 0);
        leaf = nx;
    }
}

/* For following a link of cached node `n` with bt_pager_peek_next(NULL, ...): the publish_seq
 * read in one cache_seq window in which `n` was not stale. False: `n` is stale (a publish
 * happened since it was read; the caller retries). */
static bool node_link_pub(BtPager *p, const BtNode *n, uint64_t *pub) {
    for (int attempt = 0; attempt < 64; attempt++) {
        uint64_t s1 = atomic_load_explicit(&p->cache_seq, memory_order_acquire);
        if (s1 & 1) {
            CBTREE_CPU_RELAX();
            continue;
        }
        bool stale = node_ids_stale(p, n);
        *pub = atomic_load_explicit(&p->publish_seq, memory_order_acquire);
        if (atomic_load_explicit(&p->cache_seq, memory_order_relaxed) == s1) return !stale;
    }
    pager_lock_cache(p);
    bool stale = node_ids_stale(p, n);
    *pub = atomic_load_explicit(&p->publish_seq, memory_order_relaxed);
    cache_unlock(p);
    return !stale;
}

/* Moves to the last entry of the first non-empty leaf before the raw leaf, whose prev link is
 * `prev_id`, valid while publish_seq is `pub` (bt_pager_peek_next works for either link of a raw
 * copy). Cached predecessors continue on the cached path (bt_pager_pin_node_from). */
static CbtreeStatus iter_backward_from(CbtreeIter *it, BtPager *p, CbtreePageID from_id, CbtreePageID prev_id,
                                       uint64_t pub) {
    /* With the link validated, the predecessor's next link must lead back to `from_id`: anything
     * else is a corrupt prev link (which could otherwise loop or reorder keys). */
    for (;;) {
        if (prev_id == 0) {
            it->valid = false;
            it->raw = false;
            return CBTREE_OK;
        }
        PointRaw pr;
        const BtNode *nx = NULL;
        CbtreeStatus st = bt_pager_peek_next(p, NULL, prev_id, pub, false, &nx, &pr, false);
        if (st == CBTREE_OK && !nx) {
            uint64_t npub = pr.pub0;
            if (iter_take_raw(it, p, &pr)) {
                if (bt_get_u64(it->rbuf + 16) != from_id) {
                    it->valid = false;
                    it->raw = false;
                    return CBTREE_ERR_CORRUPT_PAGE;
                }
                if (it->rcount > 0) return iter_raw_load(it, it->rcount - 1, false);
                from_id = prev_id;
                prev_id = bt_get_u64(it->rbuf + 8);
                pub = npub;
                continue;
            }
            st = bt_pager_peek_next(p, NULL, prev_id, pub, true, &nx, &pr, false); /* through the cache */
        }
        while (st == CBTREE_OK) {
            if (nx->type != CBTREE_PAGE_LEAF || nx->next_page != from_id) {
                st = CBTREE_ERR_CORRUPT_PAGE;
                break;
            }
            if (nx->count > 0) return iter_load_entry(it, nx, nx->count - 1);
            if (nx->prev_page == 0) {
                it->valid = false;
                it->raw = false;
                return CBTREE_OK;
            }
            from_id = nx->id;
            st = bt_pager_pin_node_from(p, nx->prev_page, nx, &nx);
        }
        it->valid = false;
        it->raw = false;
        return st;
    }
}

static const uint8_t *iter_leaf_key(const BtNode *leaf, size_t idx, size_t *out_len) {
    if (leaf->slots && leaf->arena_cap <= 65535U) {
        BtLeafSlot sl = leaf->slots[idx];
        *out_len = sl.k_len;
        return leaf->arena + sl.k_off;
    }
    *out_len = leaf->key_lens[idx];
    return leaf->keys[idx];
}

static bool iter_leaf_matches_cur(const CbtreeIter *it, const BtNode *leaf) {
    if (!leaf || leaf->type != CBTREE_PAGE_LEAF || it->leaf_idx >= leaf->count) return false;
    size_t kl = 0;
    const uint8_t *kp = iter_leaf_key(leaf, it->leaf_idx, &kl);
    return kl == it->klen && (kl == 0 || memcmp(kp, it->kbuf, kl) == 0);
}

static CbtreeStatus iter_descend_ge(BtPager *p, const uint8_t *key, size_t key_len,
                                    const BtNode **out_leaf, size_t *out_idx) {
    uint32_t kpfx = bt_key_prefix(key, key_len);
    BtNode *leaf = NULL;
    CbtreeStatus st = descend_swizzled_leaf(p, key, key_len, kpfx, &leaf, NULL, NULL);
    if (st != CBTREE_OK) return st;

    while (leaf) {
        size_t idx = bt_node_find_leaf(leaf, key, key_len, kpfx, NULL);
        if (idx < leaf->count) {
            *out_leaf = leaf;
            *out_idx = idx;
            return CBTREE_OK;
        }
        if (leaf->next_page == 0) return CBTREE_ERR_NOT_FOUND;
        const BtNode *next = NULL;
        st = bt_pager_pin_next_leaf(p, leaf, &next);
        if (st != CBTREE_OK) return st;
        leaf = (BtNode *)next;
    }
    return CBTREE_ERR_NOT_FOUND;
}

CbtreeIter *cbtree_iter_new(CbtreeDB *db) {
    if (!db) return NULL;
    CbtreeIter *it = calloc(1, sizeof(CbtreeIter));
    if (!it) return NULL;
    it->db = db;
    return it;
}

void cbtree_iter_free(CbtreeIter *it) {
    if (!it) return;
    free(it->kbuf);
    free(it->vbuf);
    free(it->rbuf);
    free(it->roffs);
    free(it);
}

bool cbtree_iter_valid(const CbtreeIter *it) {
    return it && it->valid;
}

const uint8_t *cbtree_iter_key(const CbtreeIter *it, size_t *out_len) {
    if (!it || !it->valid) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    if (out_len) *out_len = it->klen;
    return it->kbuf;
}

const uint8_t *cbtree_iter_val(const CbtreeIter *it, size_t *out_len) {
    if (!it || !it->valid) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    if (out_len) *out_len = it->vlen;
    return it->vbuf;
}

static CbtreeStatus iter_seek_first_once(CbtreeIter *it) {
    if (!it) return CBTREE_ERR_INVALID_ARG;
    it->valid = false;
    BtPager *p = it->db->pager;
    int slot = bt_ebr_enter(&p->ebr);

    BtNode *cur = NULL;
    CbtreeStatus st = bt_pager_pin_root(p, &cur);
    if (st == CBTREE_ERR_NOT_FOUND) {
        bt_ebr_exit(&p->ebr, slot);
        return CBTREE_OK;
    }
    while (st == CBTREE_OK && cur->type == CBTREE_PAGE_INTERNAL) {
        st = bt_pager_pin_child_mut(p, cur, 0, &cur);
    }
    while (st == CBTREE_OK && cur && cur->count == 0) {
        if (cur->next_page == 0) { cur = NULL; break; }
        const BtNode *nxt = NULL;
        st = bt_pager_pin_next_leaf(p, cur, &nxt);
        cur = (BtNode *)nxt;
    }
    if (st == CBTREE_OK && cur && cur->count > 0) {
        st = iter_load_entry(it, cur, 0);
    }
    bt_ebr_exit(&p->ebr, slot);
    return st;
}

static CbtreeStatus iter_seek_last_once(CbtreeIter *it) {
    if (!it) return CBTREE_ERR_INVALID_ARG;
    it->valid = false;
    BtPager *p = it->db->pager;
    int slot = bt_ebr_enter(&p->ebr);

    BtNode *cur = NULL;
    CbtreeStatus st = bt_pager_pin_root(p, &cur);
    if (st == CBTREE_ERR_NOT_FOUND) {
        bt_ebr_exit(&p->ebr, slot);
        return CBTREE_OK;
    }
    while (st == CBTREE_OK && cur->type == CBTREE_PAGE_INTERNAL) {
        st = bt_pager_pin_child_mut(p, cur, cur->count, &cur);
    }
    while (st == CBTREE_OK && cur && cur->count == 0) {
        if (cur->prev_page == 0) { cur = NULL; break; }
        const BtNode *prv = NULL;
        st = bt_pager_pin_node_from(p, cur->prev_page, cur, &prv);
        cur = (BtNode *)prv;
    }
    if (st == CBTREE_OK && cur && cur->count > 0) {
        st = iter_load_entry(it, cur, cur->count - 1);
    }
    bt_ebr_exit(&p->ebr, slot);
    return st;
}

static CbtreeStatus iter_seek_once(CbtreeIter *it, const void *key, size_t key_len) {
    if (!it) return CBTREE_ERR_INVALID_ARG;
    if (!key || key_len == 0) return iter_seek_first_once(it);
    it->valid = false;
    BtPager *p = it->db->pager;
    int slot = bt_ebr_enter(&p->ebr);

    const uint8_t *k = (const uint8_t *)key;
    uint32_t kpfx = bt_key_prefix(k, key_len);
    BtNode *mleaf = NULL;
    PointRaw pr;
    CbtreeStatus st = descend_point_read(p, k, key_len, kpfx, &mleaf, &pr);
    if (st == CBTREE_OK && !mleaf) {
        /* Unadmitted leaf: position in its private copy (first key >= key). */
        uint64_t pub = pr.pub0;
        if (iter_take_raw(it, p, &pr)) {
            uint32_t lo = 0, hi = it->rcount;
            while (lo < hi) {
                uint32_t mid = lo + (hi - lo) / 2;
                const uint8_t *r = it->rbuf + it->roffs[mid];
                if (bt_bytes_cmp(r + 4, bt_get_u16(r), k, key_len) < 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            st = lo < it->rcount ? iter_raw_load(it, lo, true)
                                 : iter_forward_from(it, p, NULL, bt_get_u64(it->rbuf + 16), pub);
            bt_ebr_exit(&p->ebr, slot);
            return st;
        }
        st = descend_swizzled_leaf(p, k, key_len, kpfx, &mleaf, NULL, NULL); /* through the cache */
    }
    if (st == CBTREE_ERR_NOT_FOUND) {
        bt_ebr_exit(&p->ebr, slot);
        return CBTREE_OK;
    }
    if (st == CBTREE_OK) {
        size_t idx = bt_node_find_leaf(mleaf, k, key_len, kpfx, NULL);
        st = idx < mleaf->count ? iter_load_entry(it, mleaf, idx) : iter_forward_from(it, p, mleaf, 0, 0);
    }
    bt_ebr_exit(&p->ebr, slot);
    return st;
}

static CbtreeStatus iter_next_once(CbtreeIter *it) {
    if (!it) return CBTREE_ERR_INVALID_ARG;
    if (!it->valid) return CBTREE_OK;
    BtPager *p = it->db->pager;
    int slot = bt_ebr_enter(&p->ebr);

    if (it->raw) {
        uint64_t pub = 0;
        if (iter_raw_current(p, it, &pub)) {
            CbtreeStatus rst = it->leaf_idx + 1 < it->rcount
                                   ? iter_raw_load(it, (uint32_t)it->leaf_idx + 1, true)
                                   : iter_forward_from(it, p, NULL, bt_get_u64(it->rbuf + 16), pub);
            bt_ebr_exit(&p->ebr, slot);
            return rst;
        }
        it->raw = false; /* changed, or cached now: the cached path re-finds the position */
    }

    const BtNode *leaf = NULL;
    /* leaf_id is only a hint (compaction may even have renumbered it): the leaf must still hold
     * the current key at leaf_idx, and any failure falls through to the re-seek below. */
    CbtreeStatus st = bt_pager_pin_node(p, it->leaf_id, &leaf);
    if (st == CBTREE_OK && iter_leaf_matches_cur(it, leaf)) {
        if (it->leaf_idx + 1 < leaf->count) {
            st = iter_load_entry(it, leaf, it->leaf_idx + 1);
        } else {
            st = iter_forward_from(it, p, leaf, 0, 0);
        }
        bt_ebr_exit(&p->ebr, slot);
        return st;
    }

    /* Fallback if concurrent writes modified/split the leaf: re-seek strictly > cur key. */
    size_t idx = 0;
    st = iter_descend_ge(p, it->kbuf, it->klen, &leaf, &idx);
    if (st == CBTREE_ERR_NOT_FOUND) {
        it->valid = false;
        bt_ebr_exit(&p->ebr, slot);
        return CBTREE_OK;
    }
    if (st != CBTREE_OK) {
        it->valid = false;
        bt_ebr_exit(&p->ebr, slot);
        return st;
    }
    /* Skip current key if still present. */
    size_t ckl = 0;
    const uint8_t *ck = iter_leaf_key(leaf, idx, &ckl);
    if (bt_bytes_cmp(ck, ckl, it->kbuf, it->klen) == 0) {
        if (idx + 1 < leaf->count) {
            idx++;
        } else {
            /* Step to the first non-empty successor leaf. */
            const BtNode *nxt = leaf;
            do {
                if (nxt->next_page == 0) {
                    nxt = NULL;
                    break;
                }
                st = bt_pager_pin_next_leaf(p, nxt, &nxt);
            } while (st == CBTREE_OK && nxt->count == 0);
            leaf = nxt;
            idx = 0;
        }
    }
    if (st == CBTREE_OK && leaf && idx < leaf->count) {
        st = iter_load_entry(it, leaf, idx);
    } else {
        it->valid = false;
    }
    bt_ebr_exit(&p->ebr, slot);
    return st;
}

static CbtreeStatus iter_prev_once(CbtreeIter *it) {
    if (!it) return CBTREE_ERR_INVALID_ARG;
    if (!it->valid) return CBTREE_OK;
    BtPager *p = it->db->pager;
    int slot = bt_ebr_enter(&p->ebr);

    if (it->raw) {
        uint64_t pub = 0;
        if (iter_raw_current(p, it, &pub)) {
            CbtreeStatus rst = it->leaf_idx > 0 ? iter_raw_load(it, (uint32_t)it->leaf_idx - 1, false)
                                                : iter_backward_from(it, p, it->leaf_id, bt_get_u64(it->rbuf + 8), pub);
            bt_ebr_exit(&p->ebr, slot);
            return rst;
        }
        it->raw = false; /* changed, or cached now: the cached path re-finds the position */
    }

    const BtNode *leaf = NULL;
    /* leaf_id is only a hint (compaction may even have renumbered it): the leaf must still hold
     * the current key at leaf_idx, and any failure falls through to the re-seek below. */
    CbtreeStatus st = bt_pager_pin_node(p, it->leaf_id, &leaf);
    if (st == CBTREE_OK && iter_leaf_matches_cur(it, leaf)) {
        if (it->leaf_idx > 0) {
            st = iter_load_entry(it, leaf, it->leaf_idx - 1);
        } else {
            /* Leaves have no swizzled prev pointer: follow the link like from a raw copy, with the
             * publish_seq that validates it (read while `leaf` was not stale). */
            uint64_t pub = 0;
            st = node_link_pub(p, leaf, &pub) ? iter_backward_from(it, p, leaf->id, leaf->prev_page, pub)
                                              : (CbtreeStatus)CBTREE_INTERNAL_RETRY;
        }
        bt_ebr_exit(&p->ebr, slot);
        return st;
    }

    /* Fallback if concurrent writes modified/split the leaf: descend to cur key and step back 1. */
    uint32_t kpfx = bt_key_prefix(it->kbuf, it->klen);
    BtNode *mleaf = NULL;
    st = descend_swizzled_leaf(p, it->kbuf, it->klen, kpfx, &mleaf, NULL, NULL);
    if (st == CBTREE_ERR_NOT_FOUND) {
        it->valid = false;
        bt_ebr_exit(&p->ebr, slot);
        return CBTREE_OK;
    }
    if (st != CBTREE_OK) {
        it->valid = false;
        bt_ebr_exit(&p->ebr, slot);
        return st;
    }
    size_t idx = bt_node_find_leaf(mleaf, it->kbuf, it->klen, kpfx, NULL);
    if (idx > 0) {
        st = iter_load_entry(it, mleaf, idx - 1);
    } else {
        const BtNode *cur_l = mleaf;
        it->valid = false;
        while (cur_l->prev_page != 0) {
            const BtNode *prv = NULL;
            st = bt_pager_pin_node_from(p, cur_l->prev_page, cur_l, &prv);
            if (st != CBTREE_OK) break;
            if (prv->type != CBTREE_PAGE_LEAF || prv->next_page != cur_l->id) { /* see iter_backward_from */
                st = CBTREE_ERR_CORRUPT_PAGE;
                break;
            }
            cur_l = prv;
            if (cur_l->count > 0) {
                st = iter_load_entry(it, cur_l, cur_l->count - 1);
                break;
            }
        }
    }
    bt_ebr_exit(&p->ebr, slot);
    return st;
}

/* Re-positions the iterator at the entry whose overflow value could not be read because a
 * concurrent commit freed it: the first key >= it->kbuf (forward) or <= it->kbuf (backward). */
static CbtreeStatus iter_reseek_once(CbtreeIter *it, bool forward) {
    BtPager *p = it->db->pager;
    int slot = bt_ebr_enter(&p->ebr);
    it->valid = false;
    uint32_t kpfx = bt_key_prefix(it->kbuf, it->klen);
    BtNode *leaf = NULL;
    CbtreeStatus st = descend_swizzled_leaf(p, it->kbuf, it->klen, kpfx, &leaf, NULL, NULL);
    if (st == CBTREE_ERR_NOT_FOUND) {
        bt_ebr_exit(&p->ebr, slot);
        return CBTREE_OK;
    }
    if (st == CBTREE_OK) {
        size_t idx = bt_node_find_leaf(leaf, it->kbuf, it->klen, kpfx, NULL);
        if (forward) {
            const BtNode *cur = leaf;
            while (st == CBTREE_OK && cur && idx >= cur->count) {
                if (cur->next_page == 0) {
                    cur = NULL;
                    break;
                }
                st = bt_pager_pin_next_leaf(p, cur, &cur);
                idx = 0;
            }
            if (st == CBTREE_OK && cur) st = iter_load_entry(it, cur, idx);
        } else {
            size_t kl = 0;
            const uint8_t *k = idx < leaf->count ? iter_leaf_key(leaf, idx, &kl) : NULL;
            if (k && bt_bytes_cmp(k, kl, it->kbuf, it->klen) == 0) {
                st = iter_load_entry(it, leaf, idx);
            } else if (idx > 0) {
                st = iter_load_entry(it, leaf, idx - 1);
            } else {
                const BtNode *cur = leaf;
                while (cur->prev_page != 0) {
                    CbtreePageID from = cur->id;
                    st = bt_pager_pin_node_from(p, cur->prev_page, cur, &cur);
                    if (st != CBTREE_OK) break;
                    if (cur->type != CBTREE_PAGE_LEAF || cur->next_page != from) { /* see iter_backward_from */
                        st = CBTREE_ERR_CORRUPT_PAGE;
                        break;
                    }
                    if (cur->count > 0) {
                        st = iter_load_entry(it, cur, cur->count - 1);
                        break;
                    }
                }
            }
        }
    }
    bt_ebr_exit(&p->ebr, slot);
    return st;
}

typedef enum { ITER_OP_FIRST, ITER_OP_LAST, ITER_OP_SEEK, ITER_OP_NEXT, ITER_OP_PREV } IterOp;

static CbtreeStatus iter_step_once(CbtreeIter *it, IterOp op, const void *key, size_t key_len,
                                   bool was_valid) {
    /* Once this call moved kbuf to its target key (and then failed reading it), re-seek there. */
    if (it->anchor_set) return iter_reseek_once(it, op != ITER_OP_LAST && op != ITER_OP_PREV);
    switch (op) {
        case ITER_OP_FIRST: return iter_seek_first_once(it);
        case ITER_OP_LAST: return iter_seek_last_once(it);
        case ITER_OP_SEEK: return iter_seek_once(it, key, key_len);
        case ITER_OP_NEXT: it->valid = was_valid; return iter_next_once(it);
        default: it->valid = was_valid; return iter_prev_once(it);
    }
}

/* Runs one iterator step, repeating it while it hits a page freed by a concurrent commit or
 * renumbered by compaction (see read_attempt_should_retry). Until the step loads a new entry,
 * kbuf still holds the starting key, so the step itself is repeated (leaf_id is only a hint: a
 * read-through step may have moved it to an empty neighbour, and the cached path re-finds the
 * position by key). */
static CbtreeStatus iter_step(CbtreeIter *it, IterOp op, const void *key, size_t key_len) {
    if (!it) return CBTREE_ERR_INVALID_ARG;
    bool was_valid = it->valid;
    it->anchor_set = false;
    for (;;) {
        uint64_t seq0 = read_attempt_begin(it->db->pager);
        CbtreeStatus st = iter_step_once(it, op, key, key_len, was_valid);
        if (CBTREE_LIKELY(st != (CbtreeStatus)CBTREE_INTERNAL_RETRY)) return st;
        if (!read_attempt_should_retry(it->db->pager, seq0)) {
            it->valid = false;
            return CBTREE_ERR_CORRUPT_PAGE;
        }
    }
}

CbtreeStatus cbtree_iter_seek_first(CbtreeIter *it) {
    return iter_step(it, ITER_OP_FIRST, NULL, 0);
}

CbtreeStatus cbtree_iter_seek_last(CbtreeIter *it) {
    return iter_step(it, ITER_OP_LAST, NULL, 0);
}

CbtreeStatus cbtree_iter_seek(CbtreeIter *it, const void *key, size_t key_len) {
    if (!key && key_len > 0) return CBTREE_ERR_INVALID_ARG;
    return iter_step(it, ITER_OP_SEEK, key, key_len);
}

CbtreeStatus cbtree_iter_next(CbtreeIter *it) {
    return iter_step(it, ITER_OP_NEXT, NULL, 0);
}

CbtreeStatus cbtree_iter_prev(CbtreeIter *it) {
    return iter_step(it, ITER_OP_PREV, NULL, 0);
}

/* ==================== Online Backup & Compaction ==================== */

/* Copies `len` bytes of `src_fd` into a fresh `dst_path` (via `<dst_path>.tmp` + fdatasync + rename). */
static CbtreeStatus backup_copy_file_meta(int src_fd, size_t len, const char *dst_path,
                                          const BtMetaPage *override_meta, uint32_t page_size) {
    char tmp_path[560];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", dst_path);
    if (n < 0 || (size_t)n >= sizeof(tmp_path)) return CBTREE_ERR_INVALID_ARG;

    int out_fd = open(tmp_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (out_fd < 0) return CBTREE_ERR_IO;

    size_t chunk = 256U * 1024U;
    uint8_t *buf = malloc(chunk);
    if (!buf) {
        close(out_fd);
        unlink(tmp_path);
        return CBTREE_ERR_NOMEM;
    }

    CbtreeStatus st = CBTREE_OK;
    size_t off = 0;
    while (off < len) {
        size_t take = (len - off) < chunk ? (len - off) : chunk;
        if (bt_pread_full(src_fd, buf, take, (off_t)off) != (ssize_t)take) {
            st = CBTREE_ERR_IO;
            break;
        }
        if (off == 0 && override_meta && take >= (size_t)page_size) {
            /* Stamp a fresh DB identity into Page 0 so restoring this backup next to a later
             * non-checkpointed WAL from the original DB can never overlay mismatched frames. */
            bt_meta_encode(override_meta, page_size, buf);
        }
        if (bt_pwrite_full(out_fd, buf, take, (off_t)off) != 0) {
            st = CBTREE_ERR_IO;
            break;
        }
        off += take;
    }
    free(buf);

    if (st == CBTREE_OK && fdatasync(out_fd) != 0) st = CBTREE_ERR_IO;
    close(out_fd);
    if (st == CBTREE_OK && rename(tmp_path, dst_path) != 0) st = CBTREE_ERR_IO;
    if (st != CBTREE_OK) unlink(tmp_path);
    return st;
}

static CbtreeStatus backup_copy_file(int src_fd, size_t len, const char *dst_path) {
    return backup_copy_file_meta(src_fd, len, dst_path, NULL, 0);
}

/* True if `path` names the open database file or one of its WAL files. Compared by device and
 * inode: the same file has many spellings (./, symlinks, hard links). */
static bool backup_path_is_live(const BtPager *p, const char *path) {
    struct stat ds, ls;
    if (stat(path, &ds) != 0) return false;
    int fds[3] = {p->db_fd, p->wal ? p->wal->fd : -1, p->wal_alt ? p->wal_alt->fd : -1};
    for (int i = 0; i < 3; i++) {
        if (fds[i] >= 0 && fstat(fds[i], &ls) == 0 && ls.st_dev == ds.st_dev && ls.st_ino == ds.st_ino) {
            return true;
        }
    }
    return false;
}

CbtreeStatus cbtree_backup(CbtreeDB *db, const char *dst_path) {
    if (!db || !dst_path || dst_path[0] == '\0') return CBTREE_ERR_INVALID_ARG;
    char dst_wal[540], dst_wal_old[548], dst_dw[540], dst_tmp[540];
    int n = snprintf(dst_wal, sizeof(dst_wal), "%s.wal", dst_path);
    if (n < 0 || (size_t)n >= sizeof(dst_wal)) return CBTREE_ERR_INVALID_ARG;
    snprintf(dst_wal_old, sizeof(dst_wal_old), "%s.wal-old", dst_path);
    snprintf(dst_dw, sizeof(dst_dw), "%s.dw", dst_path);
    snprintf(dst_tmp, sizeof(dst_tmp), "%s.tmp", dst_path);

    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }
    BtPager *p = db->pager;
    /* The backup replaces dst_path and deletes or truncates the files next to it. If any of them
     * is this database's own file or WAL, every later write would go to an unlinked file and be
     * lost on reopen (and a read-only handle would lose its lock on the path). */
    const char *dst_files[5] = {dst_path, dst_tmp, dst_wal, dst_wal_old, dst_dw};
    for (int i = 0; i < 5; i++) {
        if (backup_path_is_live(p, dst_files[i])) {
            pthread_mutex_unlock(&db->write_mu);
            return CBTREE_ERR_INVALID_ARG;
        }
    }
    if (!p->opts.read_only) {
        CbtreeStatus cst = bt_pager_checkpoint(p);
        if (cst != CBTREE_OK) {
            pthread_mutex_unlock(&db->write_mu);
            return cst;
        }
    }

    /* A stale WAL/doublewrite file next to the destination would be replayed over the copy. */
    unlink(dst_wal);
    unlink(dst_wal_old);
    unlink(dst_dw);

    size_t total = (size_t)(p->meta.page_count * (uint64_t)p->page_size);
    CbtreeStatus st;
    if (!p->opts.read_only) {
        BtMetaPage bak_meta = p->meta;
        bak_meta.db_id = bt_gen_db_id(p->meta.db_id);
        st = backup_copy_file_meta(p->db_fd, total, dst_path, &bak_meta, p->page_size);
    } else {
        st = backup_copy_file(p->db_fd, total, dst_path);
    }

    /* A read-only handle cannot checkpoint: committed data may live only in the WAL (shared flock
     * excludes writers, so DB file + WAL form a consistent pair). Copy the WAL alongside. */
    if (st == CBTREE_OK && p->opts.read_only) {
        /* Both WALs when a crash during a background checkpoint left a frozen one. */
        const BtWAL *wals[2] = {p->wal, p->wal_frozen};
        const char *dsts[2] = {dst_wal, dst_wal_old};
        for (int i = 0; i < 2 && st == CBTREE_OK; i++) {
            if (!wals[i] || wals[i]->fd < 0) continue;
            struct stat wst;
            if (fstat(wals[i]->fd, &wst) != 0) {
                st = CBTREE_ERR_IO;
            } else if (wst.st_size > 0) {
                st = backup_copy_file(wals[i]->fd, (size_t)wst.st_size, dsts[i]);
            }
        }
        if (st != CBTREE_OK) {
            unlink(dst_path);
            unlink(dst_wal);
            unlink(dst_wal_old);
        }
    }
    if (st == CBTREE_OK) sync_parent_dir(dst_path);

    pthread_mutex_unlock(&db->write_mu);
    return st;
}

/* Compaction copies the sorted scan output into the new file in chunks through
 * cbtree_put_batch instead of one commit per key. A chunk without overflow values is one logical
 * WAL record; a chunk with any goes through cbtree_begin and commits as one physical transaction,
 * after a checkpoint if logical-dirty pages exist (most chunks when values overflow often). Scan
 * pointers are only valid inside the callback, so each pair is copied into `buf`. */
#define COMPACT_CHUNK_KEYS 4096u
#define COMPACT_CHUNK_BYTES (4u * 1024u * 1024u)

typedef struct {
    CbtreeDB *dst;
    CbtreeStatus err;
    uint8_t *buf;
    size_t buf_len, buf_cap;
    size_t n;
    size_t k_off[COMPACT_CHUNK_KEYS], v_off[COMPACT_CHUNK_KEYS];
    size_t k_len[COMPACT_CHUNK_KEYS], v_len[COMPACT_CHUNK_KEYS];
    const void *kp[COMPACT_CHUNK_KEYS], *vp[COMPACT_CHUNK_KEYS];
} CompactCtx;

static CbtreeStatus compact_flush(CompactCtx *cc) {
    if (cc->n == 0) return CBTREE_OK;
    for (size_t i = 0; i < cc->n; i++) {
        cc->kp[i] = cc->buf + cc->k_off[i];
        cc->vp[i] = cc->buf + cc->v_off[i];
    }
    CbtreeStatus st = cbtree_put_batch(cc->dst, cc->kp, cc->k_len, cc->vp, cc->v_len, cc->n);
    cc->n = 0;
    cc->buf_len = 0;
    return st;
}

static bool compact_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    CompactCtx *cc = (CompactCtx *)ud;
    if (kl + vl > COMPACT_CHUNK_BYTES) {
        /* Large (overflow) value: flush what is buffered, then copy this pair on its own. */
        cc->err = compact_flush(cc);
        if (cc->err == CBTREE_OK) cc->err = cbtree_put(cc->dst, k, kl, v, vl);
        return cc->err == CBTREE_OK;
    }
    if (cc->n == COMPACT_CHUNK_KEYS || cc->buf_len + kl + vl > COMPACT_CHUNK_BYTES) {
        cc->err = compact_flush(cc);
        if (cc->err != CBTREE_OK) return false;
    }
    if (!cc->buf) {
        cc->buf = malloc(COMPACT_CHUNK_BYTES);
        if (!cc->buf) {
            cc->err = CBTREE_ERR_NOMEM;
            return false;
        }
        cc->buf_cap = COMPACT_CHUNK_BYTES;
    }
    cc->k_off[cc->n] = cc->buf_len;
    cc->k_len[cc->n] = kl;
    if (kl) memcpy(cc->buf + cc->buf_len, k, kl);
    cc->buf_len += kl;
    cc->v_off[cc->n] = cc->buf_len;
    cc->v_len[cc->n] = vl;
    if (vl) memcpy(cc->buf + cc->buf_len, v, vl);
    cc->buf_len += vl;
    cc->n++;
    return true;
}

CbtreeStatus cbtree_compact(CbtreeDB *db) {
    if (!db) return CBTREE_ERR_INVALID_ARG;
    CbtreeStatus wck = db_check_writable(db);
    if (wck != CBTREE_OK) return wck;

    db_write_lock(db);
    if (db->tx_active) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_TX_ACTIVE;
    }

    BtPager *p = db->pager;
    CbtreeStatus st = bt_pager_checkpoint(p);
    if (st != CBTREE_OK) {
        pthread_mutex_unlock(&db->write_mu);
        return st;
    }

    char tmp_db_path[540], tmp_wal_path[550], tmp_wal_old_path[560], tmp_dw_path[550];
    int n = snprintf(tmp_db_path, sizeof(tmp_db_path), "%s.compact", p->db_path);
    if (n < 0 || (size_t)n >= sizeof(tmp_db_path)) {
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_INVALID_ARG;
    }
    snprintf(tmp_wal_path, sizeof(tmp_wal_path), "%s.wal", tmp_db_path);
    snprintf(tmp_wal_old_path, sizeof(tmp_wal_old_path), "%s.wal-old", tmp_db_path);
    snprintf(tmp_dw_path, sizeof(tmp_dw_path), "%s.dw", tmp_db_path);
    unlink(tmp_db_path);
    unlink(tmp_wal_path);
    unlink(tmp_wal_old_path);
    /* A crashed earlier compaction may have left the temp DB's doublewrite file: replaying it
     * into the fresh temp DB would restore that old copy's contents. */
    unlink(tmp_dw_path);

    CbtreeOptions copts = p->opts;
    copts.page_size = p->page_size;
    copts.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;
    copts.disable_sync = true; /* we will explicitly checkpoint + fdatasync before rename */
    copts.read_only = false;
    copts.disable_background_checkpoint = true;
    copts.log_fn = NULL;
    copts.log_user_data = NULL;

    CbtreeDB *tmp_db = NULL;
    st = cbtree_open(tmp_db_path, &copts, &tmp_db);
    if (st != CBTREE_OK) {
        unlink(tmp_wal_path);
        unlink(tmp_wal_old_path);
        unlink(tmp_dw_path);
        unlink(tmp_db_path);
        pthread_mutex_unlock(&db->write_mu);
        return st;
    }

    /* Stream all live KV pairs into compact temporary DB. */
    CompactCtx *cctx = calloc(1, sizeof(*cctx));
    if (!cctx) {
        cbtree_close(tmp_db);
        unlink(tmp_wal_path);
        unlink(tmp_wal_old_path);
        unlink(tmp_dw_path);
        unlink(tmp_db_path);
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_NOMEM;
    }
    cctx->dst = tmp_db;
    cctx->err = CBTREE_OK;
    int ebr_slot = bt_ebr_enter(&p->ebr);
    ReadCtx rctx = {.pager = p, .ts = NULL};
    /* write_mu is held: no concurrent commit can free pages, so no resume state is needed. */
    st = tree_scan_impl(&rctx, NULL, 0, NULL, 0, NULL, 0, 0, compact_scan_cb, cctx, NULL);
    bt_ebr_exit(&p->ebr, ebr_slot);
    if (st == CBTREE_OK) st = cctx->err;
    if (st == CBTREE_OK) st = compact_flush(cctx);
    free(cctx->buf);
    free(cctx);

    if (st == CBTREE_OK) {
        tmp_db->pager->opts.disable_sync = p->opts.disable_sync;
        st = cbtree_checkpoint(tmp_db); /* flush every page (may have nothing left to write) */
        if (st == CBTREE_OK) {
            /* Preserve monotonic checkpoint_epoch and last_lsn across compaction. Written
             * explicitly: the checkpoint above is a no-op when the copy left no dirty pages. */
            BtPager *tp = tmp_db->pager;
            BtMetaPage m = tp->meta;
            m.checkpoint_epoch = p->meta.checkpoint_epoch + 1;
            m.last_lsn = p->meta.last_lsn + 1;
            m.checkpoint_lsn = m.last_lsn;
            uint8_t *mbuf = bt_alloc_aligned64(tp->page_size);
            if (!mbuf) {
                st = CBTREE_ERR_NOMEM;
            } else {
                bt_meta_encode(&m, tp->page_size, mbuf);
                if (bt_pwrite_full(tp->db_fd, mbuf, tp->page_size, 0) != 0) st = CBTREE_ERR_IO;
                free(mbuf);
            }
            if (st == CBTREE_OK) tp->meta = m;
        }
        if (st == CBTREE_OK && !p->opts.disable_sync) {
            if (fdatasync(tmp_db->pager->db_fd) != 0) st = CBTREE_ERR_IO;
        }
    }
    BtMetaPage new_meta = tmp_db->pager->meta;
    cbtree_close(tmp_db);
    unlink(tmp_wal_path);
    unlink(tmp_wal_old_path);
    unlink(tmp_dw_path);

    if (st != CBTREE_OK) {
        unlink(tmp_db_path);
        pthread_mutex_unlock(&db->write_mu);
        return st;
    }

    /* Lock the compacted file before it replaces db_path, so no other process can open and lock
     * the new inode in between. */
    int new_fd = open(tmp_db_path, O_RDWR);
    if (new_fd < 0 || flock(new_fd, LOCK_EX | LOCK_NB) != 0) {
        if (new_fd >= 0) close(new_fd);
        unlink(tmp_db_path);
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_IO;
    }
#if defined(POSIX_FADV_RANDOM)
    (void)posix_fadvise(new_fd, 0, 0, POSIX_FADV_RANDOM);
#endif

    /* Swap compacted DB file into place under cache_mu, retiring all old cached nodes via EBR. */
    cache_lock(p);
    if (rename(tmp_db_path, p->db_path) != 0) {
        cache_unlock(p);
        close(new_fd);
        unlink(tmp_db_path);
        pthread_mutex_unlock(&db->write_mu);
        return CBTREE_ERR_IO;
    }
    if (!p->opts.disable_sync) sync_parent_dir(p->db_path);

    pager_unmap_db_locked(p);
    /* Every page ID changed meaning. Lock-free readers may still hold old nodes (EBR) and must not
     * resolve their child/next/overflow IDs against the new file: bump the generation stamped on
     * cached nodes before publishing the new fd, and keep the old fd open (a reader may have
     * loaded it for a lock-free pread) until its EBR grace period ends. */
    uint32_t gen = atomic_load_explicit(&p->file_gen, memory_order_relaxed) + 1;
    while ((uint16_t)gen == 0 || (uint16_t)gen >= CBTREE_GEN_EVICTED) gen++;
    atomic_store_explicit(&p->file_gen, gen, memory_order_release);
    /* Nodes evicted earlier are stamped EVICTED and stay valid only until the next publish: count
     * this one BEFORE a lock-free overflow reader can load the new fd (it re-checks afterwards). */
    atomic_fetch_add_explicit(&p->publish_seq, 1, memory_order_release);
    /* Likewise for point reads that snapshotted a db page and load the fd only to read it. */
    atomic_fetch_add_explicit(&p->src_seq, 1, memory_order_seq_cst);
    int old_fd = atomic_load_explicit(&p->db_fd, memory_order_relaxed);
    atomic_store_explicit(&p->db_fd, new_fd, memory_order_release);
    pager_retire_res_locked(p, old_fd, NULL);

    /* Evict & EBR-retire all cached nodes from the pre-compaction file. */
    atomic_store_explicit(&p->root_cache_node, NULL, memory_order_release);
    atomic_store_explicit(&p->root_cache_id, 0, memory_order_relaxed);
    while (p->cache.head) {
        cache_evict_if_present(p, p->cache.head->id);
    }
    logical_dirty_clear(p);
    p->meta = new_meta;
    atomic_store_explicit(&p->ckpt_epoch, new_meta.checkpoint_epoch, memory_order_relaxed);
    atomic_store_explicit(&p->ckpt_lsn, new_meta.checkpoint_lsn, memory_order_relaxed);
    pager_remap_db_locked(p);
    atomic_fetch_add_explicit(&p->src_seq, 1, memory_order_seq_cst); /* new file, reset WAL */
    st = bt_wal_reset(p->wal, p->page_size, p->meta.checkpoint_epoch + 1, p->meta.db_id, !p->opts.disable_sync);
    if (st != CBTREE_OK) wal_poison_with(p->wal, errno, "compact wal_reset failed"); /* compacted DB already replaced db_path: fail-stop */
    if (st == CBTREE_OK) atomic_fetch_add_explicit(&p->metrics.compact_count, 1, memory_order_relaxed);
    /* Readers that hit a stale generation detect it under cache_mu, i.e. after this bump, so they
     * re-descend from the new root instead of reporting corruption. */
    atomic_fetch_add_explicit(&p->publish_seq, 1, memory_order_release);
    bt_ebr_try_reclaim(&p->ebr);
    cache_unlock(p);

    pthread_mutex_unlock(&db->write_mu);
    return st;
}
