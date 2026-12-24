/*
 * fault_cbtree.c — Deterministic OOM Injection, EIO/fsync Fail-Stop Injection, and
 *                  Out-of-Order 512B-Sector Power-Loss Simulator for cbtree.
 *
 * Uses GNU linker `--wrap` interception so ZERO hooks or runtime overhead are added to cbtree.c:
 *   1. Deterministic OOM sweep: counts allocations N per API call, then fails exact allocation
 *      k = 1..N across open, put, put_batch, batch_commit, delete, tx_put/commit, checkpoint,
 *      compact, backup, get_batch, get_batch_visit, and iterator operations; verifies clean
 *      error handling, preserved committed data, and cbtree_verify() == CBTREE_OK.
 *   2. Deterministic EIO / fdatasync fail-stop sweep: fails each pwrite / pwritev2 / fdatasync /
 *      fsync call individually across physical WAL, logical WAL, 4-phase logical-only DW
 *      checkpoint, cbtree_sync, cbtree_compact, and cbtree_backup; verifies fail-stop poisoning
 *      and 100% crash recovery of all prior ACKed commits.
 *   3. Out-of-order 512B-sector power-loss simulator: records every sector write and sync barrier
 *      across WALF, WALL, overflow, 4-phase logical-only DW checkpoints, and compaction, then
 *      materializes hundreds of reordered / torn-page / torn-sector power-loss disk images and
 *      verifies zero data loss, transaction atomicity, and cbtree_verify() on every image.
 *   4. Deterministic ENOSPC sweep across compact, backup, and WAL sync.
 *   5. Linux io_uring checkpoint fault suite: wraps io_uring_setup/io_uring_enter/free/close to
 *      verify partial-submit, wait-error, zero-submit, CQE error, errno recording, fd-reuse
 *      teardown, and background-checkpoint fail-stop races.
 *
 * Build & run (via `make fault`):
 *   gcc -std=c11 -Wall -Wextra -Werror -g -O1 -pthread -D_POSIX_C_SOURCE=200809L -I. \
 *       -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc -Wl,--wrap=posix_memalign \
 *       -Wl,--wrap=free -Wl,--wrap=pwrite -Wl,--wrap=pwritev2 -Wl,--wrap=fdatasync -Wl,--wrap=fsync \
 *       -Wl,--wrap=syscall -Wl,--wrap=close -Wl,--wrap=unlink \
 *       cbtree.c examples/fault_cbtree.c -o fault_cbtree
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "cbtree.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif

/* ==================== Linker --wrap Declarations ==================== */

void *__real_malloc(size_t size);
void *__real_calloc(size_t nmemb, size_t size);
void *__real_realloc(void *ptr, size_t size);
int __real_posix_memalign(void **memptr, size_t alignment, size_t size);
void __real_free(void *ptr);
ssize_t __real_pwrite(int fd, const void *buf, size_t count, off_t offset);
ssize_t __real_pwritev2(int fd, const struct iovec *iov, int iovcnt, off_t offset, int flags);
int __real_fdatasync(int fd);
int __real_fsync(int fd);
long __real_syscall(long number, ...);
int __real_close(int fd);
int __real_unlink(const char *path);

/* ==================== Fault Injection Control State ==================== */

static _Thread_local bool tl_oom_armed = false;
static _Thread_local int tl_oom_count = 0;
static _Thread_local int tl_oom_fail_at = 0; /* >0: fail exact k-th allocation */

extern void (*_Atomic cbtree_test_ckpt_hook)(int stage);

static _Thread_local bool tl_eio_armed = false;
static _Thread_local int tl_eio_count = 0;
static _Thread_local int tl_eio_fail_at = 0; /* >0: fail exact k-th write/sync syscall */
static _Thread_local bool tl_eio_sync_only = false;
static _Thread_local bool tl_force_fallback = false;
static _Thread_local int tl_eio_errno = EIO;
static _Thread_local int tl_fdatasync_count = 0;
static _Thread_local int tl_dir_fsync_count = 0;
static _Thread_local bool tl_unlink_fail = false;

static bool oom_should_fail(void) {
    if (!tl_oom_armed) return false;
    int idx = ++tl_oom_count;
    return tl_oom_fail_at > 0 && idx == tl_oom_fail_at;
}

static bool eio_should_fail(bool is_sync) {
    if (!tl_eio_armed) return false;
    if (tl_eio_sync_only && !is_sync) return false;
    int idx = ++tl_eio_count;
    return tl_eio_fail_at > 0 && idx == tl_eio_fail_at;
}

/* ==================== Power-Loss Sector Journal Recorder ==================== */

enum {
    PL_FILE_NONE = -1,
    PL_FILE_DB = 0,
    PL_FILE_WAL = 1,
    PL_FILE_WAL_OLD = 2,
    PL_FILE_DW = 3,
    PL_FILE_COUNT = 4
};

typedef enum {
    PL_REC_WRITE = 1,
    PL_REC_SYNC = 2,
    PL_REC_ACK_MARKER = 3
} PlRecType;

typedef struct {
    PlRecType type;
    int file_id;
    off_t offset;
    size_t len;
    uint8_t *data;
    int ack_epoch; /* for PL_REC_ACK_MARKER: committed key count guaranteed durable */
} PlRecord;

static bool g_pl_recording = false;
static char g_pl_prefix[256];
static PlRecord *g_pl_log = NULL;
static size_t g_pl_len = 0;
static size_t g_pl_cap = 0;

static int pl_identify_fd(int fd) {
    if (!g_pl_recording || fd < 0) return PL_FILE_NONE;
    char linkp[64], target[512];
    snprintf(linkp, sizeof(linkp), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(linkp, target, sizeof(target) - 1);
    if (n <= 0) return PL_FILE_NONE;
    target[n] = '\0';
    size_t plen = strlen(g_pl_prefix);
    if (strncmp(target, g_pl_prefix, plen) != 0) return PL_FILE_NONE;
    const char *suf = target + plen;
    if (suf[0] == '\0') return PL_FILE_DB;
    if (strcmp(suf, ".wal") == 0) return PL_FILE_WAL;
    if (strcmp(suf, ".wal-old") == 0) return PL_FILE_WAL_OLD;
    if (strcmp(suf, ".dw") == 0) return PL_FILE_DW;
    return PL_FILE_NONE;
}

static void pl_append(PlRecord rec) {
    if (g_pl_len == g_pl_cap) {
        size_t ncap = g_pl_cap == 0 ? 1024 : g_pl_cap * 2;
        PlRecord *nr = __real_realloc(g_pl_log, ncap * sizeof(PlRecord));
        if (!nr) abort();
        g_pl_log = nr;
        g_pl_cap = ncap;
    }
    g_pl_log[g_pl_len++] = rec;
}

static void pl_record_write(int fd, const void *buf, size_t count, off_t offset, bool dsync) {
    int fid = pl_identify_fd(fd);
    if (fid == PL_FILE_NONE || count == 0) return;
    /* Split into 512-byte sector-aligned slices to model partial/reordered NVMe sector writes. */
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < count) {
        off_t cur_off = offset + (off_t)done;
        size_t sec_rem = 512U - (size_t)(cur_off & 511);
        size_t take = (count - done) < sec_rem ? (count - done) : sec_rem;
        uint8_t *cp = __real_malloc(take);
        if (!cp) abort();
        memcpy(cp, p + done, take);
        pl_append((PlRecord){.type = PL_REC_WRITE, .file_id = fid, .offset = cur_off, .len = take, .data = cp});
        done += take;
    }
    if (dsync) {
        pl_append((PlRecord){.type = PL_REC_SYNC, .file_id = fid});
    }
}

static void pl_record_sync(int fd) {
    int fid = pl_identify_fd(fd);
    if (fid == PL_FILE_NONE) return;
    pl_append((PlRecord){.type = PL_REC_SYNC, .file_id = fid});
}

static void pl_record_ack(int ack_epoch) {
    pl_append((PlRecord){.type = PL_REC_ACK_MARKER, .file_id = PL_FILE_NONE, .ack_epoch = ack_epoch});
}

static void pl_reset(void) {
    for (size_t i = 0; i < g_pl_len; i++) free(g_pl_log[i].data);
    free(g_pl_log);
    g_pl_log = NULL;
    g_pl_len = 0;
    g_pl_cap = 0;
    g_pl_recording = false;
}

/* ==================== Wrapped Allocator & I/O Syscalls ==================== */

void *__wrap_malloc(size_t size) {
    if (oom_should_fail()) { errno = ENOMEM; return NULL; }
    return __real_malloc(size);
}

void *__wrap_calloc(size_t nmemb, size_t size) {
    if (oom_should_fail()) { errno = ENOMEM; return NULL; }
    return __real_calloc(nmemb, size);
}

void *__wrap_realloc(void *ptr, size_t size) {
    if (oom_should_fail()) { errno = ENOMEM; return NULL; }
    return __real_realloc(ptr, size);
}

#if defined(__linux__)
typedef enum {
    UMOCK_NONE = 0,
    UMOCK_OK_WITH_EINTR,
    UMOCK_PARTIAL_SUBMIT_WAIT_FAIL,
    UMOCK_PARTIAL_SUBMIT_REAP_OK,
    UMOCK_FULL_SUBMIT_WAIT_FAIL,
    UMOCK_ZERO_SUBMIT,
    UMOCK_PARTIAL_THEN_ZERO_SUBMIT,
    UMOCK_CQE_ENOSPC,
} UringMockMode;

#define UMOCK_ALLOC_CAP 512
#define UMOCK_ZERO_WATCHDOG 32

typedef struct {
    void *ptr;
    size_t size;
} UringAlloc;

typedef struct {
    UringMockMode mode;
    int ring_fd;
    void *ring_map;
    size_t ring_sz;
    struct io_uring_sqe *sqes_map;
    size_t sqes_sz;
    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_mask;
    uint32_t *sq_array;
    uint32_t *cq_head;
    uint32_t *cq_tail;
    uint32_t *cq_mask;
    struct io_uring_cqe *cqes;

    bool setup_called;
    bool ring_closed;
    uint32_t ring_close_count;
    bool ring_closed_at_free;
    void *stage_base;
    bool stage_freed;
    uint32_t in_flight_at_free;
    bool uaf_free_detected;
    bool bad_wait_detected;
    bool hold_enter;
    bool release_enter;
    uint32_t first_to_submit;
    uint32_t submitted_total;
    uint32_t enter_calls;
    uint32_t wait_calls;
    uint32_t zero_submit_calls;
    bool eintr_submit_done;
    bool eintr_wait_done;
    bool partial_done;

    uint64_t pending_ud[64];
    int pending_res[64];
    uint32_t pending_cnt;

    UringAlloc allocs[UMOCK_ALLOC_CAP];
    size_t alloc_cnt;
} UringMock;

static _Atomic bool g_umock_armed = false;
static pthread_mutex_t g_umock_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_umock_cv = PTHREAD_COND_INITIALIZER;
static UringMock g_umock;

static void umock_cleanup_locked(void) {
    if (g_umock.sqes_map && g_umock.sqes_map != MAP_FAILED) {
        munmap(g_umock.sqes_map, g_umock.sqes_sz);
    }
    if (g_umock.ring_map && g_umock.ring_map != MAP_FAILED) {
        munmap(g_umock.ring_map, g_umock.ring_sz);
    }
    memset(&g_umock, 0, sizeof(g_umock));
    g_umock.ring_fd = -1;
}

static void umock_arm(UringMockMode mode) {
    pthread_mutex_lock(&g_umock_mu);
    umock_cleanup_locked();
    g_umock.mode = mode;
    atomic_store_explicit(&g_umock_armed, true, memory_order_release);
    pthread_mutex_unlock(&g_umock_mu);
}

static void umock_disarm(void) {
    atomic_store_explicit(&g_umock_armed, false, memory_order_release);
    pthread_mutex_lock(&g_umock_mu);
    umock_cleanup_locked();
    pthread_mutex_unlock(&g_umock_mu);
}

static void *umock_find_alloc_locked(uint64_t addr) {
    uintptr_t a = (uintptr_t)addr;
    for (size_t i = 0; i < g_umock.alloc_cnt; i++) {
        uintptr_t base = (uintptr_t)g_umock.allocs[i].ptr;
        if (a >= base && a < base + g_umock.allocs[i].size) return g_umock.allocs[i].ptr;
    }
    return NULL;
}

static void umock_post_cqe_locked(uint64_t user_data, int res) {
    uint32_t tail = atomic_load_explicit((_Atomic uint32_t *)g_umock.cq_tail, memory_order_relaxed);
    struct io_uring_cqe *cqe = &g_umock.cqes[tail & *g_umock.cq_mask];
    cqe->user_data = user_data;
    cqe->res = res;
    cqe->flags = 0;
    atomic_store_explicit((_Atomic uint32_t *)g_umock.cq_tail, tail + 1, memory_order_release);
}

static int umock_exec_sqe_write(const struct io_uring_sqe *sqe) {
    if (sqe->opcode != IORING_OP_WRITE) return -EINVAL;
    const uint8_t *buf = (const uint8_t *)(uintptr_t)sqe->addr;
    size_t done = 0;
    while (done < sqe->len) {
        ssize_t n = __real_pwrite(sqe->fd, buf + done, sqe->len - done, (off_t)(sqe->off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) return (int)done;
        done += (size_t)n;
    }
    return (int)done;
}

static int umock_setup_locked(uint32_t entries, struct io_uring_params *params) {
    if (entries == 0 || (entries & (entries - 1)) != 0) {
        errno = EINVAL;
        return -1;
    }
    char path[] = "/tmp/cbtree_fault_uring_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return -1;
    unlink(path);

    uint32_t cq_entries = entries * 2U;
    size_t ring_sz = 512U + cq_entries * sizeof(struct io_uring_cqe);
    size_t sqes_sz = entries * sizeof(struct io_uring_sqe);
    if (ftruncate(fd, (off_t)(IORING_OFF_SQES + sqes_sz)) != 0) {
        int saved = errno;
        __real_close(fd);
        errno = saved;
        return -1;
    }
    void *ring_map = mmap(NULL, ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, IORING_OFF_SQ_RING);
    if (ring_map == MAP_FAILED) {
        int saved = errno;
        __real_close(fd);
        errno = saved;
        return -1;
    }
    struct io_uring_sqe *sqes_map =
        mmap(NULL, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, IORING_OFF_SQES);
    if (sqes_map == MAP_FAILED) {
        int saved = errno;
        munmap(ring_map, ring_sz);
        __real_close(fd);
        errno = saved;
        return -1;
    }

    memset(ring_map, 0, ring_sz);
    memset(params, 0, sizeof(*params));
    params->sq_entries = entries;
    params->cq_entries = cq_entries;
    params->features = IORING_FEAT_SINGLE_MMAP;
    params->sq_off.head = 0;
    params->sq_off.tail = 4;
    params->sq_off.ring_mask = 8;
    params->sq_off.array = 64;
    params->cq_off.head = 12;
    params->cq_off.tail = 16;
    params->cq_off.ring_mask = 20;
    params->cq_off.cqes = 512;

    uint8_t *base = (uint8_t *)ring_map;
    g_umock.ring_fd = fd;
    g_umock.ring_map = ring_map;
    g_umock.ring_sz = ring_sz;
    g_umock.sqes_map = sqes_map;
    g_umock.sqes_sz = sqes_sz;
    g_umock.sq_head = (uint32_t *)(base + params->sq_off.head);
    g_umock.sq_tail = (uint32_t *)(base + params->sq_off.tail);
    g_umock.sq_mask = (uint32_t *)(base + params->sq_off.ring_mask);
    g_umock.sq_array = (uint32_t *)(base + params->sq_off.array);
    g_umock.cq_head = (uint32_t *)(base + params->cq_off.head);
    g_umock.cq_tail = (uint32_t *)(base + params->cq_off.tail);
    g_umock.cq_mask = (uint32_t *)(base + params->cq_off.ring_mask);
    g_umock.cqes = (struct io_uring_cqe *)(base + params->cq_off.cqes);
    *g_umock.sq_mask = entries - 1U;
    *g_umock.cq_mask = cq_entries - 1U;
    g_umock.setup_called = true;
    g_umock.ring_closed = false;
    g_umock.ring_close_count = 0;
    return fd;
}

static long umock_enter_locked(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
    (void)flags;
    if (fd != g_umock.ring_fd || g_umock.ring_closed) {
        errno = EBADF;
        return -1;
    }
    g_umock.enter_calls++;
    pthread_cond_broadcast(&g_umock_cv);
    if (g_umock.hold_enter) {
        while (!g_umock.release_enter) {
            pthread_cond_wait(&g_umock_cv, &g_umock_mu);
        }
    }

    uint32_t sqh = atomic_load_explicit((_Atomic uint32_t *)g_umock.sq_head, memory_order_relaxed);
    uint32_t sqt = atomic_load_explicit((_Atomic uint32_t *)g_umock.sq_tail, memory_order_acquire);
    if (!g_umock.stage_base && sqh != sqt) {
        uint32_t idx = g_umock.sq_array[sqh & *g_umock.sq_mask];
        g_umock.stage_base = umock_find_alloc_locked(g_umock.sqes_map[idx & *g_umock.sq_mask].addr);
    }

    if (to_submit > 0) {
        if (g_umock.first_to_submit == 0) g_umock.first_to_submit = to_submit;
        switch (g_umock.mode) {
            case UMOCK_OK_WITH_EINTR:
                if (!g_umock.eintr_submit_done) {
                    g_umock.eintr_submit_done = true;
                    errno = EINTR;
                    return -1;
                }
                for (uint32_t i = 0; i < to_submit; i++) {
                    uint32_t idx = g_umock.sq_array[sqh & *g_umock.sq_mask];
                    struct io_uring_sqe *sqe = &g_umock.sqes_map[idx & *g_umock.sq_mask];
                    int wres = umock_exec_sqe_write(sqe);
                    if (g_umock.pending_cnt < 64) {
                        g_umock.pending_ud[g_umock.pending_cnt] = sqe->user_data;
                        g_umock.pending_res[g_umock.pending_cnt] = wres;
                        g_umock.pending_cnt++;
                    }
                    sqh++;
                    g_umock.submitted_total++;
                }
                atomic_store_explicit((_Atomic uint32_t *)g_umock.sq_head, sqh, memory_order_release);
                return (long)to_submit;

            case UMOCK_PARTIAL_SUBMIT_WAIT_FAIL:
                if (!g_umock.partial_done) {
                    g_umock.partial_done = true;
                    sqh++;
                    g_umock.submitted_total++;
                    atomic_store_explicit((_Atomic uint32_t *)g_umock.sq_head, sqh, memory_order_release);
                    return 1;
                }
                errno = ENOMEM;
                return -1;

            case UMOCK_PARTIAL_SUBMIT_REAP_OK:
                if (!g_umock.partial_done) {
                    g_umock.partial_done = true;
                    uint32_t idx = g_umock.sq_array[sqh & *g_umock.sq_mask];
                    struct io_uring_sqe *sqe = &g_umock.sqes_map[idx & *g_umock.sq_mask];
                    umock_post_cqe_locked(sqe->user_data, umock_exec_sqe_write(sqe));
                    sqh++;
                    g_umock.submitted_total++;
                    atomic_store_explicit((_Atomic uint32_t *)g_umock.sq_head, sqh, memory_order_release);
                    return 1;
                }
                errno = EBUSY;
                return -1;

            case UMOCK_FULL_SUBMIT_WAIT_FAIL:
                for (uint32_t i = 0; i < to_submit; i++) {
                    uint32_t idx = g_umock.sq_array[sqh & *g_umock.sq_mask];
                    struct io_uring_sqe *sqe = &g_umock.sqes_map[idx & *g_umock.sq_mask];
                    if (i == 0 && to_submit > 1) {
                        umock_post_cqe_locked(sqe->user_data, umock_exec_sqe_write(sqe));
                    }
                    sqh++;
                    g_umock.submitted_total++;
                }
                atomic_store_explicit((_Atomic uint32_t *)g_umock.sq_head, sqh, memory_order_release);
                return (long)to_submit;

            case UMOCK_ZERO_SUBMIT:
                g_umock.zero_submit_calls++;
                if (g_umock.zero_submit_calls <= UMOCK_ZERO_WATCHDOG) return 0;
                errno = EIO;
                return -1;

            case UMOCK_PARTIAL_THEN_ZERO_SUBMIT:
                if (!g_umock.partial_done) {
                    g_umock.partial_done = true;
                    sqh++;
                    g_umock.submitted_total++;
                    atomic_store_explicit((_Atomic uint32_t *)g_umock.sq_head, sqh, memory_order_release);
                    return 1;
                }
                g_umock.zero_submit_calls++;
                if (g_umock.zero_submit_calls <= UMOCK_ZERO_WATCHDOG) return 0;
                errno = EIO;
                return -1;

            case UMOCK_CQE_ENOSPC:
                for (uint32_t i = 0; i < to_submit; i++) {
                    uint32_t idx = g_umock.sq_array[sqh & *g_umock.sq_mask];
                    struct io_uring_sqe *sqe = &g_umock.sqes_map[idx & *g_umock.sq_mask];
                    int res = (i == 0) ? -ENOSPC : umock_exec_sqe_write(sqe);
                    umock_post_cqe_locked(sqe->user_data, res);
                    sqh++;
                    g_umock.submitted_total++;
                }
                atomic_store_explicit((_Atomic uint32_t *)g_umock.sq_head, sqh, memory_order_release);
                return (long)to_submit;

            default:
                errno = ENOSYS;
                return -1;
        }
    }

    g_umock.wait_calls++;
    uint32_t cqh = atomic_load_explicit((_Atomic uint32_t *)g_umock.cq_head, memory_order_acquire);
    uint32_t remaining = g_umock.submitted_total >= cqh ? g_umock.submitted_total - cqh : 0;
    if (min_complete > remaining) g_umock.bad_wait_detected = true;
    switch (g_umock.mode) {
        case UMOCK_OK_WITH_EINTR:
            if (!g_umock.eintr_wait_done) {
                g_umock.eintr_wait_done = true;
                errno = EINTR;
                return -1;
            }
            for (uint32_t i = 0; i < g_umock.pending_cnt; i++) {
                umock_post_cqe_locked(g_umock.pending_ud[i], g_umock.pending_res[i]);
            }
            g_umock.pending_cnt = 0;
            return 0;

        case UMOCK_PARTIAL_SUBMIT_WAIT_FAIL:
            errno = ENOMEM;
            return -1;

        case UMOCK_FULL_SUBMIT_WAIT_FAIL:
        case UMOCK_PARTIAL_THEN_ZERO_SUBMIT:
            errno = EBUSY;
            return -1;

        default:
            errno = EIO;
            return -1;
    }
}
#endif

int __wrap_posix_memalign(void **memptr, size_t alignment, size_t size) {
    if (oom_should_fail()) return ENOMEM;
    int rc = __real_posix_memalign(memptr, alignment, size);
#if defined(__linux__)
    if (rc == 0 && atomic_load_explicit(&g_umock_armed, memory_order_acquire)) {
        int saved = errno;
        pthread_mutex_lock(&g_umock_mu);
        if (g_umock.alloc_cnt < UMOCK_ALLOC_CAP) {
            g_umock.allocs[g_umock.alloc_cnt++] = (UringAlloc){.ptr = *memptr, .size = size};
        }
        pthread_mutex_unlock(&g_umock_mu);
        errno = saved;
    }
#endif
    return rc;
}

void __wrap_free(void *ptr) {
#if defined(__linux__)
    if (ptr && atomic_load_explicit(&g_umock_armed, memory_order_acquire)) {
        int saved = errno;
        pthread_mutex_lock(&g_umock_mu);
        if (ptr == g_umock.stage_base) {
            uint32_t cqh = g_umock.cq_head
                               ? atomic_load_explicit((_Atomic uint32_t *)g_umock.cq_head,
                                                      memory_order_acquire)
                               : 0;
            uint32_t inflight = g_umock.submitted_total >= cqh ? g_umock.submitted_total - cqh : 0;
            g_umock.stage_freed = true;
            g_umock.in_flight_at_free = inflight;
            g_umock.ring_closed_at_free = g_umock.ring_closed;
            if (inflight > 0) g_umock.uaf_free_detected = true;
        }
        for (size_t i = 0; i < g_umock.alloc_cnt; i++) {
            if (g_umock.allocs[i].ptr == ptr) {
                g_umock.allocs[i] = g_umock.allocs[--g_umock.alloc_cnt];
                break;
            }
        }
        pthread_mutex_unlock(&g_umock_mu);
        errno = saved;
    }
#endif
    __real_free(ptr);
}

int __wrap_close(int fd) {
#if defined(__linux__)
    if (fd >= 0 && atomic_load_explicit(&g_umock_armed, memory_order_acquire)) {
        int saved = errno;
        pthread_mutex_lock(&g_umock_mu);
        if (fd == g_umock.ring_fd) {
            g_umock.ring_closed = true;
            g_umock.ring_close_count++;
            pthread_cond_broadcast(&g_umock_cv);
        }
        pthread_mutex_unlock(&g_umock_mu);
        errno = saved;
    }
#endif
    return __real_close(fd);
}

long __wrap_syscall(long number, ...) {
    va_list ap;
    va_start(ap, number);
#if defined(__linux__)
    if (atomic_load_explicit(&g_umock_armed, memory_order_acquire)) {
        if (number == __NR_io_uring_setup) {
            uint32_t entries = (uint32_t)va_arg(ap, long);
            struct io_uring_params *params = (struct io_uring_params *)(uintptr_t)va_arg(ap, long);
            va_end(ap);
            pthread_mutex_lock(&g_umock_mu);
            long r = (long)umock_setup_locked(entries, params);
            int saved = errno;
            pthread_mutex_unlock(&g_umock_mu);
            errno = saved;
            return r;
        }
        if (number == __NR_io_uring_enter) {
            int fd = (int)va_arg(ap, long);
            uint32_t to_submit = (uint32_t)va_arg(ap, long);
            uint32_t min_complete = (uint32_t)va_arg(ap, long);
            uint32_t flags = (uint32_t)va_arg(ap, long);
            (void)va_arg(ap, long);
            (void)va_arg(ap, long);
            va_end(ap);
            int entry_errno = errno;
            pthread_mutex_lock(&g_umock_mu);
            errno = entry_errno;
            long r = umock_enter_locked(fd, to_submit, min_complete, flags);
            int saved = errno;
            pthread_mutex_unlock(&g_umock_mu);
            errno = saved;
            return r;
        }
    }
    if (number == SYS_membarrier || number == SYS_getrandom) {
        long a1 = va_arg(ap, long);
        long a2 = va_arg(ap, long);
        long a3 = va_arg(ap, long);
        va_end(ap);
        return __real_syscall(number, a1, a2, a3);
    }
    if (number == __NR_io_uring_setup) {
        long a1 = va_arg(ap, long);
        long a2 = va_arg(ap, long);
        va_end(ap);
        return __real_syscall(number, a1, a2);
    }
#endif
    long a1 = va_arg(ap, long);
    long a2 = va_arg(ap, long);
    long a3 = va_arg(ap, long);
    long a4 = va_arg(ap, long);
    long a5 = va_arg(ap, long);
    long a6 = va_arg(ap, long);
    va_end(ap);
    return __real_syscall(number, a1, a2, a3, a4, a5, a6);
}

ssize_t __wrap_pwrite(int fd, const void *buf, size_t count, off_t offset) {
    if (eio_should_fail(false)) { errno = tl_eio_errno; return -1; }
    ssize_t r = __real_pwrite(fd, buf, count, offset);
    if (r > 0 && g_pl_recording) pl_record_write(fd, buf, (size_t)r, offset, false);
    return r;
}

ssize_t __wrap_pwritev2(int fd, const struct iovec *iov, int iovcnt, off_t offset, int flags) {
    bool is_dsync = false;
#ifdef RWF_DSYNC
    if (flags & RWF_DSYNC) is_dsync = true;
#endif
    if (tl_force_fallback && is_dsync) { errno = EOPNOTSUPP; return -1; }
    if (eio_should_fail(is_dsync)) { errno = tl_eio_errno; return -1; }
    ssize_t r = __real_pwritev2(fd, iov, iovcnt, offset, flags);
    if (r > 0 && g_pl_recording) {
        size_t rem = (size_t)r;
        off_t cur = offset;
        for (int i = 0; i < iovcnt && rem > 0; i++) {
            size_t take = iov[i].iov_len < rem ? iov[i].iov_len : rem;
            pl_record_write(fd, iov[i].iov_base, take, cur, is_dsync && (rem == take));
            cur += (off_t)take;
            rem -= take;
        }
    }
    return r;
}

int __wrap_fdatasync(int fd) {
    tl_fdatasync_count++;
    if (eio_should_fail(true)) { errno = tl_eio_errno; return -1; }
    int r = __real_fdatasync(fd);
    if (r == 0 && g_pl_recording) pl_record_sync(fd);
    return r;
}

int __wrap_fsync(int fd) {
    struct stat st;
    bool is_dir = (fstat(fd, &st) == 0 && S_ISDIR(st.st_mode));
    if (is_dir) tl_dir_fsync_count++;
    if (!is_dir && eio_should_fail(true)) { errno = tl_eio_errno; return -1; }
    int r = __real_fsync(fd);
    if (r == 0 && !is_dir && g_pl_recording) pl_record_sync(fd);
    return r;
}

int __wrap_unlink(const char *path) {
    if (tl_unlink_fail) { errno = EACCES; return -1; }
    return __real_unlink(path);
}

/* ==================== Helpers ==================== */

#define FAULT_ASSERT(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAULT TEST FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

#define FAULT_OK(expr) do { \
    CbtreeStatus _s = (expr); \
    if (_s != CBTREE_OK) { \
        fprintf(stderr, "FAULT TEST FAIL %s:%d: %s -> %s (%d)\n", \
                __FILE__, __LINE__, #expr, cbtree_status_str(_s), (int)_s); \
        exit(1); \
    } \
} while (0)

static void clean_db(const char *path) {
    char tmp[320];
    unlink(path);
    snprintf(tmp, sizeof(tmp), "%s.wal", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.wal-old", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.dw", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.compact", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.compact.wal", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.bak", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.bak.tmp", path); unlink(tmp);
}

static void verify_live(CbtreeDB *db, const char *ctx) {
    char err[256] = {0};
    CbtreeStatus st = cbtree_verify(db, err, sizeof(err));
    if (st != CBTREE_OK) {
        fprintf(stderr, "VERIFY FAILED (%s): %s (%s)\n", ctx, cbtree_status_str(st), err);
        exit(1);
    }
}

static void put_seeds(CbtreeDB *db, int nkeys) {
    for (int i = 0; i < nkeys; i++) {
        char k[24], v[32];
        snprintf(k, sizeof(k), "seed:%04d", i);
        snprintf(v, sizeof(v), "sval:%04d", i);
        FAULT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
}

static void seed_db(const char *path, const CbtreeOptions *o, int nkeys) {
    clean_db(path);
    CbtreeDB *db = NULL;
    FAULT_OK(cbtree_open(path, o, &db));
    put_seeds(db, nkeys);
    FAULT_OK(cbtree_checkpoint(db));
    FAULT_OK(cbtree_close(db));
}

static void check_seeds(CbtreeDB *db, int nkeys) {
    for (int i = 0; i < nkeys; i++) {
        char k[24], want[32], got[64];
        snprintf(k, sizeof(k), "seed:%04d", i);
        snprintf(want, sizeof(want), "sval:%04d", i);
        size_t gl = 0;
        FAULT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl));
        FAULT_ASSERT(gl == strlen(want) && memcmp(got, want, gl) == 0);
    }
}

/* ==================== Suite 1: Deterministic OOM Injection ==================== */

typedef CbtreeStatus (*OomOpFn)(CbtreeDB *db, const char *path, const CbtreeOptions *o);

static CbtreeStatus op_put_inline(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)path; (void)o;
    return cbtree_put(db, "oom:inline", 10, "val-inline", 10);
}

static CbtreeStatus op_put_overflow(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)path; (void)o;
    uint8_t big[1536];
    memset(big, 'O', sizeof(big));
    return cbtree_put(db, "oom:ovf", 7, big, sizeof(big));
}

static CbtreeStatus op_put_batch_logical(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)path; (void)o;
    const void *ks[8] = {"b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"};
    const void *vs[8] = {"v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"};
    size_t kl[8] = {2, 2, 2, 2, 2, 2, 2, 2}, vl[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    return cbtree_put_batch(db, ks, kl, vs, vl, 8);
}

static CbtreeStatus op_write_batch(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)path; (void)o;
    CbtreeWriteBatch *wb = cbtree_batch_new();
    if (!wb) return CBTREE_ERR_NOMEM;
    CbtreeStatus st = cbtree_batch_put(wb, "wb:k1", 5, "wb:v1", 5);
    if (st == CBTREE_OK) st = cbtree_batch_delete(wb, "absent", 6);
    if (st == CBTREE_OK) st = cbtree_batch_commit(db, wb);
    cbtree_batch_free(wb);
    return st;
}

static CbtreeStatus op_explicit_tx(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)path; (void)o;
    CbtreeTx *tx = NULL;
    CbtreeStatus st = cbtree_begin(db, &tx);
    if (st != CBTREE_OK) return st;
    st = cbtree_tx_put(tx, "tx:k1", 5, "tx:v1", 5);
    if (st != CBTREE_OK) {
        cbtree_tx_rollback(tx);
        return st;
    }
    return cbtree_tx_commit(tx);
}

static CbtreeStatus op_delete_key(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)path; (void)o;
    bool d = false;
    return cbtree_delete(db, "seed:0005", 9, &d);
}

static CbtreeStatus op_checkpoint(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)path; (void)o;
    return cbtree_checkpoint(db);
}

static CbtreeStatus op_compact(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)path; (void)o;
    return cbtree_compact(db);
}

static CbtreeStatus op_backup(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)o;
    char bak[300];
    snprintf(bak, sizeof(bak), "%s.bak", path);
    return cbtree_backup(db, bak);
}

static void noop_visit(void *ud, size_t idx, CbtreeStatus st, const void *val, size_t vlen) {
    (void)ud; (void)idx; (void)st; (void)val; (void)vlen;
}

static CbtreeStatus op_reads_and_iter(CbtreeDB *db, const char *path, const CbtreeOptions *o) {
    (void)path; (void)o;
    const void *ks[2] = {"seed:0001", "seed:0020"};
    size_t kl[2] = {9, 9};
    uint8_t *ov[2] = {NULL, NULL};
    size_t ol[2] = {0, 0};
    CbtreeStatus os[2] = {CBTREE_OK, CBTREE_OK};
    CbtreeStatus st = cbtree_get_batch(db, ks, kl, 2, ov, ol, os);
    free(ov[0]);
    free(ov[1]);
    if (st != CBTREE_OK) return st;
    st = cbtree_get_batch_visit(db, ks, kl, 2, noop_visit, NULL);
    if (st != CBTREE_OK) return st;
    CbtreeIter *it = cbtree_iter_new(db);
    if (!it) return CBTREE_ERR_NOMEM;
    st = cbtree_iter_seek_first(it);
    if (st == CBTREE_OK && cbtree_iter_valid(it)) st = cbtree_iter_next(it);
    cbtree_iter_free(it);
    return st;
}

static void run_oom_sweep(void) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/opencode/fault_oom_%ld.db", (long)getpid());
    CbtreeOptions o = cbtree_options_default();
    o.page_size = 512;
    o.cache_size = 32;
    o.disable_sync = true;
    o.disable_background_checkpoint = true;
    o.auto_checkpoint_frames = -1;
    o.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;

    /* 1a. Deterministic OOM on cbtree_open() */
    seed_db(path, &o, 40);
    CbtreeDB *db = NULL;
    tl_oom_count = 0;
    tl_oom_fail_at = 0;
    tl_oom_armed = true;
    FAULT_OK(cbtree_open(path, &o, &db));
    tl_oom_armed = false;
    int open_allocs = tl_oom_count;
    FAULT_OK(cbtree_close(db));

    int total_injected = 0;
    for (int k = 1; k <= open_allocs; k++) {
        db = NULL;
        tl_oom_count = 0;
        tl_oom_fail_at = k;
        tl_oom_armed = true;
        CbtreeStatus st = cbtree_open(path, &o, &db);
        tl_oom_armed = false;
        total_injected++;
        if (st == CBTREE_OK) {
            verify_live(db, "oom open succeeded");
            FAULT_OK(cbtree_close(db));
        } else {
            FAULT_ASSERT(db == NULL);
        }
    }

    /* 1b. Deterministic OOM across every mutating & read API */
    static const struct {
        const char *name;
        OomOpFn fn;
        bool dirty_before;
    } ops[] = {
        {"put_inline", op_put_inline, false},
        {"put_overflow", op_put_overflow, false},
        {"put_batch_logical", op_put_batch_logical, false},
        {"write_batch", op_write_batch, false},
        {"explicit_tx", op_explicit_tx, false},
        {"delete_key", op_delete_key, false},
        {"checkpoint", op_checkpoint, true},
        {"compact", op_compact, false},
        {"backup", op_backup, false},
        {"reads_and_iter", op_reads_and_iter, false},
    };

    for (size_t oi = 0; oi < sizeof(ops) / sizeof(ops[0]); oi++) {
        seed_db(path, &o, 40);
        FAULT_OK(cbtree_open(path, &o, &db));
        if (ops[oi].dirty_before) {
            FAULT_OK(op_put_inline(db, path, &o));
            FAULT_OK(op_put_batch_logical(db, path, &o));
        }
        tl_oom_count = 0;
        tl_oom_fail_at = 0;
        tl_oom_armed = true;
        FAULT_OK(ops[oi].fn(db, path, &o));
        tl_oom_armed = false;
        int nallocs = tl_oom_count;
        FAULT_OK(cbtree_close(db));

        int cap = nallocs > 80 ? 80 : nallocs;
        for (int k = 1; k <= cap; k++) {
            seed_db(path, &o, 40);
            FAULT_OK(cbtree_open(path, &o, &db));
            if (ops[oi].dirty_before) {
                FAULT_OK(op_put_inline(db, path, &o));
                FAULT_OK(op_put_batch_logical(db, path, &o));
            }
            tl_oom_count = 0;
            tl_oom_fail_at = k;
            tl_oom_armed = true;
            CbtreeStatus st = ops[oi].fn(db, path, &o);
            tl_oom_armed = false;
            total_injected++;
            FAULT_ASSERT(st == CBTREE_OK || st == CBTREE_ERR_NOMEM);
            verify_live(db, ops[oi].name);
            if (ops[oi].fn != op_delete_key) check_seeds(db, 40);
            FAULT_OK(cbtree_close(db));

            /* Reopen from disk: tree must remain 100% consistent after OOM failure! */
            FAULT_OK(cbtree_open(path, &o, &db));
            verify_live(db, ops[oi].name);
            if (ops[oi].fn != op_delete_key) check_seeds(db, 40);
            FAULT_OK(cbtree_close(db));
        }
    }

    clean_db(path);
    printf("[PASS] Fault 1: Deterministic OOM sweep (%d exact allocation-point failures, 0 corruption)\n",
           total_injected);
}

/* ==================== Suite 2: Deterministic EIO / Fail-Stop Sweep ==================== */

/* Fail the first data write after the checkpoint has persisted <db>.dw. */
static void fail_after_dw(int stage) {
    if (stage != 5) return;
    tl_eio_count = 0;
    tl_eio_fail_at = 1;
    tl_eio_sync_only = false;
    tl_eio_armed = true;
}

static uint64_t stage_pending_dw(const char *path, const char *dw_path, const CbtreeOptions *o) {
    seed_db(path, o, 30);
    CbtreeDB *db = NULL;
    FAULT_OK(cbtree_open(path, o, &db));
    FAULT_OK(op_put_batch_logical(db, path, o));
    atomic_store(&cbtree_test_ckpt_hook, fail_after_dw);
    CbtreeStatus st = cbtree_checkpoint(db);
    atomic_store(&cbtree_test_ckpt_hook, NULL);
    tl_eio_armed = false;
    FAULT_ASSERT(st == CBTREE_ERR_IO);
    FAULT_OK(cbtree_close(db));

    /* First logical page ID follows the 32-byte header. */
    int fd = open(dw_path, O_RDONLY);
    FAULT_ASSERT(fd >= 0);
    uint8_t buf[8];
    FAULT_ASSERT(pread(fd, buf, sizeof(buf), 32) == (ssize_t)sizeof(buf));
    close(fd);
    uint64_t pid = 0;
    for (int i = 0; i < 8; i++) pid |= (uint64_t)buf[i] << (8 * i);
    FAULT_ASSERT(pid > 0);
    return pid;
}

static void tear_db_page(const char *path, uint64_t pid) {
    int fd = open(path, O_RDWR);
    FAULT_ASSERT(fd >= 0);
    uint8_t trash[512];
    memset(trash, 0xEE, sizeof(trash));
    FAULT_ASSERT(__real_pwrite(fd, trash, sizeof(trash), (off_t)(pid * sizeof(trash))) ==
                 (ssize_t)sizeof(trash));
    close(fd);
}

static void fail_dw_sync(const char *path, const char *dw_path, const CbtreeOptions *o, int nth) {
    CbtreeDB *db = NULL;
    tl_fdatasync_count = tl_dir_fsync_count = tl_eio_count = 0;
    tl_eio_fail_at = nth;
    tl_eio_sync_only = true;
    tl_eio_armed = true;
    CbtreeStatus st = cbtree_open(path, o, &db);
    tl_eio_armed = false;
    FAULT_ASSERT(st == CBTREE_ERR_IO && db == NULL);
    FAULT_ASSERT(access(dw_path, F_OK) == 0);
    FAULT_ASSERT(tl_fdatasync_count == nth && tl_dir_fsync_count == 0);
}

static void check_dw_recovery(const char *path, const char *dw_path, const CbtreeOptions *o) {
    CbtreeDB *db = NULL;
    tl_fdatasync_count = tl_dir_fsync_count = 0;
    FAULT_OK(cbtree_open(path, o, &db));
    if (o->disable_sync) {
        FAULT_ASSERT(tl_fdatasync_count == 0 && tl_dir_fsync_count == 0);
    } else {
        /* Replay syncs data and Page 0. WAL recovery must not sync Page 0 again. */
        FAULT_ASSERT(tl_fdatasync_count == 2 && tl_dir_fsync_count >= 1);
    }
    FAULT_ASSERT(access(dw_path, F_OK) != 0 && errno == ENOENT);
    verify_live(db, "dw recovery");
    check_seeds(db, 30);
    for (int i = 0; i < 8; i++) {
        char k[8], want[8], got[16];
        snprintf(k, sizeof(k), "b%d", i);
        snprintf(want, sizeof(want), "v%d", i);
        size_t gl = 0;
        FAULT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl));
        FAULT_ASSERT(gl == strlen(want) && memcmp(got, want, gl) == 0);
    }
    FAULT_OK(cbtree_close(db));
}

static void run_dw_recovery_eio_tests(const char *path, const CbtreeOptions *o, int *total_eio) {
    char dw_path[320];
    snprintf(dw_path, sizeof(dw_path), "%s.dw", path);

    /* Lose a replayed data page on writeback failure. Page 0 must not have advanced:
     * a read-only open must still refuse to expose the torn page. */
    uint64_t pid = stage_pending_dw(path, dw_path, o);
    fail_dw_sync(path, dw_path, o, 1);
    tear_db_page(path, pid);
    CbtreeOptions ro = *o;
    ro.read_only = true;
    CbtreeDB *db = NULL;
    FAULT_ASSERT(cbtree_open(path, &ro, &db) == CBTREE_ERR_READ_ONLY && db == NULL);
    check_dw_recovery(path, dw_path, o);

    /* Page 0 is now cached at dw_epoch after the second sync fails. A read-only open
     * may read the synced data without unlinking <db>.dw, while a read-write retry must
     * still replay and propagate persistent EIO rather than discarding the sidecar. */
    stage_pending_dw(path, dw_path, o);
    tear_db_page(path, 0);
    fail_dw_sync(path, dw_path, o, 2);
    FAULT_OK(cbtree_open(path, &ro, &db));
    FAULT_ASSERT(access(dw_path, F_OK) == 0);
    verify_live(db, "dw equal-epoch read-only");
    FAULT_OK(cbtree_close(db));
    fail_dw_sync(path, dw_path, o, 1);
    check_dw_recovery(path, dw_path, o);
    *total_eio += 3;

    pid = stage_pending_dw(path, dw_path, o);
    tear_db_page(path, pid);
    CbtreeOptions ns = *o;
    ns.disable_sync = true;
    check_dw_recovery(path, dw_path, &ns);

    /* An empty db must stay empty until the leftover <db>.dw is really gone. */
    stage_pending_dw(path, dw_path, o);
    FAULT_ASSERT(truncate(path, 0) == 0);
    tl_unlink_fail = true;
    FAULT_ASSERT(cbtree_open(path, o, &db) == CBTREE_ERR_IO && db == NULL);
    tl_unlink_fail = false;
    struct stat st;
    FAULT_ASSERT(stat(path, &st) == 0 && st.st_size == 0);
    FAULT_OK(cbtree_open(path, o, &db));
    CbtreeStats s;
    FAULT_OK(cbtree_stats(db, &s));
    FAULT_ASSERT(s.entry_count == 0 && access(dw_path, F_OK) != 0);
    FAULT_OK(cbtree_close(db));
}

/* Fail Phase 4 after Page 0 has reached the page cache. For a background checkpoint
 * let the triggering put finish before poisoning its handle. */
static _Atomic bool put_done, meta_pending;

static void fail_meta_sync(int stage) {
    if (stage == 2) {
        atomic_store(&meta_pending, true);
        for (int i = 0; i < 10000 && !atomic_load(&put_done); i++) usleep(1000);
        FAULT_ASSERT(atomic_load(&put_done));
    }
    if (stage != 4) return;
    tl_force_fallback = true;
    tl_eio_count = 0;
    tl_eio_fail_at = 1;
    tl_eio_sync_only = true;
    tl_eio_armed = true;
}

static uint32_t wal_checksum(const char *path) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    FAULT_ASSERT(fd >= 0 && !fstat(fd, &st) && st.st_size >= 32);
    size_t len = (size_t)st.st_size;
    uint8_t *buf = malloc(len);
    FAULT_ASSERT(buf && pread(fd, buf, len, 0) == (ssize_t)len);
    close(fd);
    uint32_t crc = cbtree_crc32(buf, len);
    free(buf);
    return crc;
}

static void check_meta_sync_retry(const char *path, CbtreeOptions o, bool background, bool no_sync) {
    clean_db(path);
    CbtreeDB *db = NULL;
    o.wal_prealloc_bytes = 0;
    o.disable_background_checkpoint = !background;
    o.auto_checkpoint_frames = background ? 8 : -1;
    FAULT_OK(cbtree_open(path, &o, &db));
    uint8_t disk[512];
    int fd = open(path, O_RDWR);
    FAULT_ASSERT(fd >= 0 && pread(fd, disk, sizeof(disk), 0) == (ssize_t)sizeof(disk));
    close(fd);
    atomic_store(&put_done, false);
    atomic_store(&meta_pending, false);
    atomic_store(&cbtree_test_ckpt_hook, fail_meta_sync);
    /* Four two-frame puts trigger exactly one rotation. Don't write into backpressure. */
    put_seeds(db, 4);
    if (background) {
        atomic_store(&put_done, true);
        for (int i = 0; i < 10000 && !atomic_load(&meta_pending); i++) usleep(1000);
        FAULT_ASSERT(atomic_load(&meta_pending));
    } else {
        FAULT_ASSERT(cbtree_checkpoint(db) == CBTREE_ERR_IO);
        tl_eio_armed = tl_force_fallback = false;
    }
    FAULT_OK(cbtree_close(db));
    atomic_store(&cbtree_test_ckpt_hook, NULL);

    /* Switch to append mode. Even trimming an unused tail must wait for the DB sync. */
    o.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;
    o.disable_background_checkpoint = true;
    char wal[320], old[320], tmp[320];
    snprintf(wal, sizeof(wal), "%s.wal", path);
    snprintf(old, sizeof(old), "%s.wal-old", path);
    snprintf(tmp, sizeof(tmp), "%s.swap", path);
    for (int layout = 0; layout < (background ? 2 : 1); layout++) {
        if (layout) {
            FAULT_ASSERT(!rename(wal, tmp) && !rename(old, wal) && !rename(tmp, old));
        }
        uint32_t crc = wal_checksum(wal), old_crc = background ? wal_checksum(old) : 0;
        o.read_only = true;
        tl_fdatasync_count = 0;
        FAULT_OK(cbtree_open(path, &o, &db));
        FAULT_ASSERT(tl_fdatasync_count == 0);
        check_seeds(db, 4);
        FAULT_OK(cbtree_close(db));
        o.read_only = false;
        for (int nth = 1; nth <= 2; nth++) {
            tl_fdatasync_count = tl_eio_count = 0;
            tl_eio_fail_at = nth;
            tl_eio_sync_only = false;
            tl_eio_armed = true;
            FAULT_ASSERT(cbtree_open(path, &o, &db) == CBTREE_ERR_IO && db == NULL);
            tl_eio_armed = false;
            FAULT_ASSERT(tl_fdatasync_count == nth - 1);
            FAULT_ASSERT(wal_checksum(wal) == crc);
            if (background) FAULT_ASSERT(wal_checksum(old) == old_crc);
        }
    }
    /* Model a clean cached Page 0 after writeback EIO. Only new writes followed by
     * a successful sync reach disk; a bare fdatasync leaves the old epoch there. */
    snprintf(g_pl_prefix, sizeof(g_pl_prefix), "%s", path);
    g_pl_recording = true;
    o.disable_sync = no_sync;
    tl_fdatasync_count = 0;
    FAULT_OK(cbtree_open(path, &o, &db));
    FAULT_ASSERT(tl_fdatasync_count == (no_sync ? 0 : 1));
    check_seeds(db, 4);
    verify_live(db, "meta sync retry");
    FAULT_OK(cbtree_close(db));
    uint8_t pending[512];
    memcpy(pending, disk, sizeof(disk));
    for (size_t i = 0; i < g_pl_len; i++) {
        PlRecord *r = &g_pl_log[i];
        if (r->file_id != PL_FILE_DB) continue;
        FAULT_ASSERT(!no_sync);
        if (r->type == PL_REC_SYNC) memcpy(disk, pending, sizeof(disk));
        if (r->type == PL_REC_WRITE && r->offset == 0) memcpy(pending, r->data, r->len);
    }
    pl_reset();
    if (!no_sync) {
        fd = open(path, O_RDWR);
        FAULT_ASSERT(fd >= 0 && pwrite(fd, disk, sizeof(disk), 0) == (ssize_t)sizeof(disk));
        close(fd);
        FAULT_OK(cbtree_open(path, &o, &db));
        check_seeds(db, 4);
        verify_live(db, "meta eviction");
        FAULT_OK(cbtree_close(db));
    }
}

static void seed_prealloc_wal(const char *path, CbtreeOptions o, bool alternate, int64_t *end, uint8_t hdr[32]) {
    char wal[320], old[320];
    snprintf(wal, sizeof(wal), "%s.wal", path);
    snprintf(old, sizeof(old), "%s.wal-old", path);
    clean_db(path);
    CbtreeDB *db = NULL;
    o.wal_prealloc_bytes = 65536;
    FAULT_OK(cbtree_open(path, &o, &db));
    put_seeds(db, 1);
    CbtreeWALInfo info;
    FAULT_OK(cbtree_wal_info(db, &info));
    if (end) *end = info.valid_end_offset;
    cbtree_wal_info_free(&info);
    FAULT_OK(cbtree_close(db));
    int fd = open(wal, O_RDONLY);
    FAULT_ASSERT(fd >= 0 && read(fd, hdr, 32) == 32);
    close(fd);
    if (alternate) FAULT_ASSERT(rename(wal, old) == 0);
}

static void write_bytes_file(const char *path, const uint8_t *buf, size_t len) {
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    FAULT_ASSERT(fd >= 0 && write(fd, buf, len) == (ssize_t)len);
    close(fd);
}

/* Live WALs trim tails without a DB sync (or checkpoint when preallocated).
 * Foreign WALs and WAL-less backups need no DB sync. */
static void check_live_wal(const char *path, const char *backup, CbtreeOptions o, bool alternate, int *total_eio) {
    char wal[320], old[320];
    snprintf(wal, sizeof(wal), "%s.wal", path);
    snprintf(old, sizeof(old), "%s.wal-old", path);
    CbtreeDB *db = NULL;
    CbtreeWALInfo info;
    int64_t end = 0;
    uint8_t hdr[32];

    /* 1. Append-mode reopen trims a live preallocated WAL under either name without a DB sync. */
    seed_prealloc_wal(path, o, alternate, &end, hdr);
    CbtreeOptions append = o;
    append.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;
    tl_fdatasync_count = 0;
    FAULT_OK(cbtree_open(path, &append, &db));
    FAULT_ASSERT(tl_fdatasync_count == 0);
    FAULT_OK(cbtree_wal_info(db, &info));
    FAULT_ASSERT(info.file_size == end && info.committed_txns == 1);
    cbtree_wal_info_free(&info);
    check_seeds(db, 1);
    FAULT_OK(cbtree_close(db));

    /* A failed fsync after trimming either live tail must still fail the open. */
    seed_prealloc_wal(path, o, alternate, NULL, hdr);
    write_bytes_file(alternate ? wal : old, hdr, sizeof(hdr));
    tl_fdatasync_count = tl_eio_count = 0;
    tl_eio_fail_at = 1;
    tl_eio_sync_only = tl_eio_armed = true;
    FAULT_ASSERT(cbtree_open(path, &append, &db) == CBTREE_ERR_IO && db == NULL);
    tl_eio_armed = false;
    FAULT_ASSERT(tl_fdatasync_count == 0);
    *total_eio += 1;

    /* A failed allocation while scanning a live WAL must fail the open rather than drop keys. */
    if (alternate) {
        seed_prealloc_wal(path, o, true, NULL, hdr);
        tl_oom_count = 0; tl_oom_fail_at = 0; tl_oom_armed = true;
        FAULT_OK(cbtree_open(path, &append, &db));
        tl_oom_armed = false;
        int n = tl_oom_count;
        FAULT_OK(cbtree_close(db));
        for (int k = 1; k <= n; k++) {
            seed_prealloc_wal(path, o, true, NULL, hdr);
            tl_oom_count = 0; tl_oom_fail_at = k; tl_oom_armed = true;
            CbtreeStatus st = cbtree_open(path, &append, &db);
            tl_oom_armed = false;
            if (st == CBTREE_OK) {
                check_seeds(db, 1);
                FAULT_OK(cbtree_close(db));
            } else FAULT_ASSERT(db == NULL);
        }
    }

    /* 2. Preallocated reopen keeps the extent and checkpoints the live tail instead of trimming.
     * A backup gets a fresh db_id: opening without a WAL or beside a foreign WAL needs no DB sync. */
    seed_prealloc_wal(path, o, alternate, NULL, hdr);
    CbtreeOptions prealloc = o;
    prealloc.wal_prealloc_bytes = 65536;
    FAULT_OK(cbtree_open(path, &prealloc, &db));
    FAULT_OK(cbtree_wal_info(db, &info));
    FAULT_ASSERT(info.file_size == 65536 && info.committed_txns == 0);
    cbtree_wal_info_free(&info);
    check_seeds(db, 1);
    FAULT_OK(cbtree_backup(db, backup));
    FAULT_OK(cbtree_close(db));
    char foreign[352];
    snprintf(foreign, sizeof(foreign), "%s%s", backup, alternate ? ".wal-old" : ".wal");
    for (int i = 0; i < 2; i++) {
        if (i) write_bytes_file(foreign, hdr, sizeof(hdr));
        tl_fdatasync_count = 0;
        FAULT_OK(cbtree_open(backup, &append, &db));
        FAULT_ASSERT(tl_fdatasync_count == 0);
        check_seeds(db, 1);
        verify_live(db, "backup reopen");
        FAULT_OK(cbtree_close(db));
    }
    clean_db(backup);

    /* 3. A matching WAL from two checkpoints earlier (salt < epoch) still triggers the DB sync. */
    clean_db(path);
    FAULT_OK(cbtree_open(path, &append, &db));
    put_seeds(db, 1);
    struct stat st;
    FAULT_ASSERT(stat(wal, &st) == 0 && st.st_size >= 32);
    size_t saved_len = (size_t)st.st_size;
    uint8_t *saved = malloc(saved_len);
    int fd = open(wal, O_RDONLY);
    FAULT_ASSERT(saved && fd >= 0 && pread(fd, saved, saved_len, 0) == (ssize_t)saved_len);
    close(fd);
    FAULT_OK(cbtree_checkpoint(db));
    put_seeds(db, 2);
    FAULT_OK(cbtree_checkpoint(db));
    FAULT_OK(cbtree_close(db));
    const char *stale = alternate ? old : wal;
    write_bytes_file(stale, saved, saved_len);
    free(saved);
    uint32_t stale_crc = wal_checksum(stale);
    tl_fdatasync_count = 0;
    tl_eio_count = 0;
    tl_eio_fail_at = 1;
    tl_eio_sync_only = true;
    tl_eio_armed = true;
    FAULT_ASSERT(cbtree_open(path, &append, &db) == CBTREE_ERR_IO && db == NULL);
    tl_eio_armed = false;
    FAULT_ASSERT(tl_fdatasync_count == 1 && wal_checksum(stale) == stale_crc);
    *total_eio += 1;
    tl_fdatasync_count = 0;
    FAULT_OK(cbtree_open(path, &append, &db));
    FAULT_ASSERT(tl_fdatasync_count == 1);
    check_seeds(db, 2);
    FAULT_OK(cbtree_close(db));
}

static void run_eio_sweep(void) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/opencode/fault_eio_%ld.db", (long)getpid());
    CbtreeOptions o = cbtree_options_default();
    o.page_size = 512;
    o.cache_size = 64;
    o.disable_sync = false; /* real fdatasync / RWF_DSYNC enabled! */
    o.disable_background_checkpoint = true;
    o.auto_checkpoint_frames = -1;
    o.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;

    static const struct {
        const char *name;
        OomOpFn fn;
        bool dirty_before;
    } ops[] = {
        {"put_inline_sync", op_put_inline, false},
        {"put_overflow_sync", op_put_overflow, false},
        {"put_batch_sync", op_put_batch_logical, false},
        {"explicit_tx_sync", op_explicit_tx, false},
        {"checkpoint_mixed_sync", op_checkpoint, true},
        {"compact_sync", op_compact, false},
        {"backup_sync", op_backup, false},
    };

    int total_eio = 0;
    for (size_t oi = 0; oi < sizeof(ops) / sizeof(ops[0]); oi++) {
        seed_db(path, &o, 30);
        CbtreeDB *db = NULL;
        FAULT_OK(cbtree_open(path, &o, &db));
        if (ops[oi].dirty_before) {
            FAULT_OK(op_put_inline(db, path, &o));
            FAULT_OK(op_put_batch_logical(db, path, &o));
        }
        tl_eio_count = 0;
        tl_eio_fail_at = 0;
        tl_eio_sync_only = false;
        tl_eio_armed = true;
        FAULT_OK(ops[oi].fn(db, path, &o));
        tl_eio_armed = false;
        int nio = tl_eio_count;
        FAULT_OK(cbtree_close(db));

        for (int k = 1; k <= nio; k++) {
            seed_db(path, &o, 30);
            FAULT_OK(cbtree_open(path, &o, &db));
            if (ops[oi].dirty_before) {
                FAULT_OK(op_put_inline(db, path, &o));
                FAULT_OK(op_put_batch_logical(db, path, &o));
            }
            tl_eio_count = 0;
            tl_eio_fail_at = k;
            tl_eio_sync_only = false;
            tl_eio_armed = true;
            CbtreeStatus st = ops[oi].fn(db, path, &o);
            tl_eio_armed = false;
            total_eio++;
            if (st != CBTREE_ERR_IO) {
                fprintf(stderr, "EIO NOT PROPAGATED: op=%s k=%d/%d st=%s\n",
                        ops[oi].name, k, nio, cbtree_status_str(st));
                FAULT_ASSERT(st == CBTREE_ERR_IO);
            }

            /* Reads must keep working even if the handle was fail-stopped! */
            check_seeds(db, 30);
            FAULT_OK(cbtree_close(db));

            /* Reopen must recover 100% of previously durable seed keys with zero corruption. */
            FAULT_OK(cbtree_open(path, &o, &db));
            verify_live(db, ops[oi].name);
            check_seeds(db, 30);
            FAULT_OK(cbtree_close(db));
        }
    }

    /* Verify cbtree_sync() fail-stop poisoning explicitly on fdatasync EIO. */
    seed_db(path, &o, 20);
    CbtreeOptions ns = o;
    ns.disable_sync = true;
    CbtreeDB *db = NULL;
    FAULT_OK(cbtree_open(path, &ns, &db));
    FAULT_OK(cbtree_put(db, "sync:k", 6, "sync:v", 6));
    tl_eio_count = 0;
    tl_eio_fail_at = 1;
    tl_eio_sync_only = true;
    tl_eio_armed = true;
    FAULT_ASSERT(cbtree_sync(db) == CBTREE_ERR_IO);
    tl_eio_armed = false;
    total_eio++;
    /* Handle must now be poisoned (fail-stop): subsequent writes return CBTREE_ERR_IO. */
    FAULT_ASSERT(cbtree_put(db, "after:poison", 12, "x", 1) == CBTREE_ERR_IO);
    check_seeds(db, 20);
    FAULT_OK(cbtree_close(db));

    run_dw_recovery_eio_tests(path, &o, &total_eio);
    check_meta_sync_retry(path, o, false, false);
    check_meta_sync_retry(path, o, true, true);
    total_eio += 8; /* two checkpoints, three reopen writes and three reopen syncs */

    char backup[320];
    snprintf(backup, sizeof(backup), "%s.bak", path);
    check_live_wal(path, backup, o, false, &total_eio);
    check_live_wal(path, backup, o, true, &total_eio);

    clean_db(path);
    printf("[PASS] Fault 2: Deterministic EIO & fail-stop sweep (%d exact I/O failure points, 0 corruption)\n",
           total_eio);
}

/* ==================== Suite 3: Out-of-Order 512B-Sector Power-Loss Simulator ==================== */

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
    bool exists;
} SimFile;

static void sim_apply(SimFile *f, off_t off, const uint8_t *data, size_t len) {
    size_t end = (size_t)off + len;
    if (end > f->cap) {
        size_t ncap = f->cap == 0 ? 4096 : f->cap * 2;
        while (ncap < end) ncap *= 2;
        uint8_t *nb = __real_realloc(f->buf, ncap);
        if (!nb) abort();
        memset(nb + f->cap, 0, ncap - f->cap);
        f->buf = nb;
        f->cap = ncap;
    }
    memcpy(f->buf + off, data, len);
    if (end > f->len) f->len = end;
    f->exists = true;
}

static void sim_copy_from(SimFile *dst, const SimFile *src) {
    dst->exists = src->exists;
    dst->len = src->len;
    if (src->len > 0) {
        dst->buf = __real_malloc(src->len);
        if (!dst->buf) abort();
        memcpy(dst->buf, src->buf, src->len);
        dst->cap = src->len;
    } else {
        dst->buf = NULL;
        dst->cap = 0;
    }
}

static void sim_free(SimFile *f) {
    free(f->buf);
    f->buf = NULL;
    f->len = 0;
    f->cap = 0;
    f->exists = false;
}

static void sim_write_disk(const char *base_path, const SimFile files[PL_FILE_COUNT]) {
    static const char *sufs[PL_FILE_COUNT] = {"", ".wal", ".wal-old", ".dw"};
    clean_db(base_path);
    for (int f = 0; f < PL_FILE_COUNT; f++) {
        if (!files[f].exists) continue;
        char fp[320];
        snprintf(fp, sizeof(fp), "%s%s", base_path, sufs[f]);
        int fd = open(fp, O_CREAT | O_RDWR | O_TRUNC, 0644);
        FAULT_ASSERT(fd >= 0);
        if (files[f].len > 0) {
            FAULT_ASSERT(__real_pwrite(fd, files[f].buf, files[f].len, 0) == (ssize_t)files[f].len);
        }
        close(fd);
    }
}

static void verify_power_loss_image(const char *sim_path, const CbtreeOptions *o,
                                    const SimFile img[PL_FILE_COUNT], int min_acked, int max_possible) {
    sim_write_disk(sim_path, img);
    CbtreeDB *db = NULL;
    CbtreeOptions ro = *o;
    ro.disable_sync = true;
    FAULT_OK(cbtree_open(sim_path, &ro, &db));
    verify_live(db, "power-loss image");

    /* 1. Every key ACKed prior to the last sync barrier MUST be present with its exact value! */
    for (int i = 0; i < min_acked; i++) {
        char k[24], want[32], got[1600];
        snprintf(k, sizeof(k), "pl:%04d", i);
        size_t gl = 0;
        CbtreeStatus st = cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl);
        FAULT_ASSERT(st == CBTREE_OK);
        if (i % 7 == 0) {
            FAULT_ASSERT(gl == 1200 && got[0] == (uint8_t)('A' + (i % 26)) &&
                         got[1199] == (uint8_t)('A' + (i % 26)));
        } else {
            int wl = snprintf(want, sizeof(want), "pv:%04d", i);
            FAULT_ASSERT(gl == (size_t)wl && memcmp(got, want, gl) == 0);
        }
    }
    /* 2. Any key in [min_acked, max_possible) may be present or absent, but if present must have
     *    its exact intact value (never torn/corrupt!). */
    for (int i = min_acked; i < max_possible; i++) {
        char k[24], want[32], got[1600];
        snprintf(k, sizeof(k), "pl:%04d", i);
        size_t gl = 0;
        CbtreeStatus st = cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl);
        if (st == CBTREE_OK) {
            if (i % 7 == 0) {
                FAULT_ASSERT(gl == 1200 && got[0] == (uint8_t)('A' + (i % 26)) &&
                             got[1199] == (uint8_t)('A' + (i % 26)));
            } else {
                int wl = snprintf(want, sizeof(want), "pv:%04d", i);
                FAULT_ASSERT(gl == (size_t)wl && memcmp(got, want, gl) == 0);
            }
        } else {
            FAULT_ASSERT(st == CBTREE_ERR_NOT_FOUND);
        }
    }
    FAULT_OK(cbtree_close(db));
}

static uint64_t pl_rng(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static void run_power_loss_simulator_mode(bool prealloc, bool nosync_create) {
    char rec_path[256], sim_path[256];
    snprintf(rec_path, sizeof(rec_path), "/tmp/opencode/fault_pl_%s_rec_%ld.db",
             prealloc ? "pre" : "app", (long)getpid());
    snprintf(sim_path, sizeof(sim_path), "/tmp/opencode/fault_pl_%s_sim_%ld.db",
             prealloc ? "pre" : "app", (long)getpid());
    clean_db(rec_path);
    clean_db(sim_path);

    CbtreeOptions o = cbtree_options_default();
    o.page_size = 512;
    o.cache_size = 64;
    o.disable_sync = false; /* real barriers required for power-loss durability! */
    o.disable_background_checkpoint = true;
    o.auto_checkpoint_frames = -1;
    o.wal_prealloc_bytes = prealloc ? (64U * 1024U) : CBTREE_WAL_PREALLOC_NONE;

    pl_reset();
    snprintf(g_pl_prefix, sizeof(g_pl_prefix), "%s", rec_path);
    g_pl_recording = true;

    CbtreeDB *db = NULL;
    if (nosync_create) { /* ACKed writes of a later durable session must still survive */
        CbtreeOptions ns = o;
        ns.disable_sync = true;
        tl_dir_fsync_count = 0;
        FAULT_OK(cbtree_open(rec_path, &ns, &db));
        FAULT_OK(cbtree_close(db));
        FAULT_ASSERT(tl_dir_fsync_count == 1);
    }
    FAULT_OK(cbtree_open(rec_path, &o, &db));
    pl_record_ack(0);

    /* Mix WALF inline puts, 1.2KB overflow puts (3 pages at 512B!), WALL logical batches,
     * and 4-phase logical-only Doublewrite checkpoints! */
    int total_keys = 0;
    for (int i = 0; i < 20; i++) {
        char k[24], v[32];
        snprintf(k, sizeof(k), "pl:%04d", i);
        if (i % 7 == 0) {
            uint8_t ov[1200];
            memset(ov, (uint8_t)('A' + (i % 26)), sizeof(ov));
            FAULT_OK(cbtree_put(db, k, strlen(k), ov, sizeof(ov)));
        } else {
            snprintf(v, sizeof(v), "pv:%04d", i);
            FAULT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        }
        total_keys = i + 1;
        pl_record_ack(total_keys);
    }

    /* Logical batch of 8 keys (creates mixed WALF + WALL state for 4-phase DW checkpoint!) */
    {
        const void *kp[8], *vp[8];
        size_t kl[8], vl[8];
        char ks[8][24], vs[8][32];
        for (int j = 0; j < 8; j++) {
            int id = total_keys + j;
            /* Avoid overflow inside logical batch (make sure j=0..7 skip %7==0 or write inline) */
            kl[j] = (size_t)snprintf(ks[j], sizeof(ks[j]), "pl:%04d", id);
            vl[j] = (size_t)snprintf(vs[j], sizeof(vs[j]), "pv:%04d", id);
            if (id % 7 == 0) {
                /* Skip overflow keys in logical batch by adding them separately after */
                kl[j] = (size_t)snprintf(ks[j], sizeof(ks[j]), "pl_b:%04d", id);
            }
            kp[j] = ks[j];
            vp[j] = vs[j];
        }
        FAULT_OK(cbtree_put_batch(db, kp, kl, vp, vl, 8));
        /* Only advance contiguous pl:%04d verification up to first skipped id */
    }
    FAULT_OK(cbtree_checkpoint(db));
    pl_record_ack(total_keys);

    /* One more wave of puts + checkpoint after first checkpoint */
    for (int i = total_keys; i < total_keys + 12; i++) {
        char k[24], v[32];
        snprintf(k, sizeof(k), "pl:%04d", i);
        if (i % 7 == 0) {
            uint8_t ov[1200];
            memset(ov, (uint8_t)('A' + (i % 26)), sizeof(ov));
            FAULT_OK(cbtree_put(db, k, strlen(k), ov, sizeof(ov)));
        } else {
            snprintf(v, sizeof(v), "pv:%04d", i);
            FAULT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        }
        pl_record_ack(i + 1);
    }
    total_keys += 12;
    FAULT_OK(cbtree_checkpoint(db));
    pl_record_ack(total_keys);

    g_pl_recording = false;
    FAULT_OK(cbtree_close(db));

    /* Replay recorded 512B sector writes and simulate out-of-order / torn power-loss at every window! */
    SimFile durable[PL_FILE_COUNT] = {0};
    size_t pending_idx[4096];
    size_t pending_cnt = 0;
    int durable_acked = 0;
    int images_tested = 0;
    uint64_t rng = 0x517cc1b727220a95ULL;

    for (size_t r = 0; r < g_pl_len; r++) {
        PlRecord *rec = &g_pl_log[r];
        if (rec->type == PL_REC_ACK_MARKER) {
            durable_acked = rec->ack_epoch;
            continue;
        }
        if (rec->type == PL_REC_WRITE) {
            if (pending_cnt < 4096) pending_idx[pending_cnt++] = r;
            continue;
        }
        /* PL_REC_SYNC on rec->file_id: before applying this barrier, test power-loss subsets
         * of the currently pending unsynced sector writes (once DB has been initialized).
         * An ACKed write proves that it has been. */
        if (((durable[PL_FILE_DB].exists && durable[PL_FILE_DB].len >= 512) || durable_acked > 0) &&
            pending_cnt > 0) {
            /* Test 4 crash patterns per sync window:
             *   0 = 0% of pending landed (drop all unsynced sectors)
             *   1 = random ~50% out-of-order subset of pending 512B sectors
             *   2 = last pending sector ONLY (pure out-of-order inversion!)
             *   3 = random subset + one torn 512B sector (second half garbage) */
            for (int pat = 0; pat < 4; pat++) {
                SimFile img[PL_FILE_COUNT] = {0};
                for (int f = 0; f < PL_FILE_COUNT; f++) sim_copy_from(&img[f], &durable[f]);
                for (size_t p = 0; p < pending_cnt; p++) {
                    PlRecord *w = &g_pl_log[pending_idx[p]];
                    bool apply = false;
                    if (pat == 0) apply = false;
                    else if (pat == 1) apply = (pl_rng(&rng) & 1ULL) != 0;
                    else if (pat == 2) apply = (p == pending_cnt - 1);
                    else apply = (pl_rng(&rng) % 3ULL) != 0;
                    if (!apply) continue;
                    if (pat == 3 && p == pending_cnt - 1 && w->len >= 16) {
                        uint8_t torn[512];
                        memcpy(torn, w->data, w->len);
                        memset(torn + w->len / 2, 0xA5, w->len - w->len / 2);
                        sim_apply(&img[w->file_id], w->offset, torn, w->len);
                    } else {
                        sim_apply(&img[w->file_id], w->offset, w->data, w->len);
                    }
                }
                verify_power_loss_image(sim_path, &o, img, durable_acked, total_keys);
                for (int f = 0; f < PL_FILE_COUNT; f++) sim_free(&img[f]);
                images_tested++;
            }
        }

        /* Commit all pending writes for rec->file_id into durable[rec->file_id]. */
        size_t kept = 0;
        for (size_t p = 0; p < pending_cnt; p++) {
            PlRecord *w = &g_pl_log[pending_idx[p]];
            if (w->file_id == rec->file_id) {
                sim_apply(&durable[w->file_id], w->offset, w->data, w->len);
            } else {
                pending_idx[kept++] = pending_idx[p];
            }
        }
        pending_cnt = kept;
    }

    for (int f = 0; f < PL_FILE_COUNT; f++) sim_free(&durable[f]);
    pl_reset();
    clean_db(rec_path);
    clean_db(sim_path);
    printf("[PASS] Fault 3 (%s WAL%s): Out-of-order 512B-sector power-loss simulator (%d crash images verified, 0 data loss)\n",
           prealloc ? "prealloc" : "appending", nosync_create ? ", created with disable_sync" : "", images_tested);
}

static void run_power_loss_simulator(void) {
    run_power_loss_simulator_mode(false, false);
    run_power_loss_simulator_mode(true, false);
    run_power_loss_simulator_mode(false, true);
}

static void fault_log_capture(CbtreeLogLevel level, const char *msg, void *ud) {
    (void)level;
    (void)msg;
    int *cnt = (int *)ud;
    if (cnt) (*cnt)++;
}

static void run_enospc_sweep(void) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/opencode/fault_enospc_%d.db", (int)getpid());
    int log_calls = 0;
    CbtreeOptions o = cbtree_options_default();
    o.page_size = 1024;
    o.cache_size = 32;
    o.auto_checkpoint_frames = -1;
    o.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;
    o.disable_background_checkpoint = true;
    o.log_fn = fault_log_capture;
    o.log_user_data = &log_calls;

    int total_enospc = 0;
    tl_eio_errno = ENOSPC;

    /* 1. ENOSPC during cbtree_compact: must fail cleanly and leave ZERO .compact* temp files. */
    seed_db(path, &o, 60);
    CbtreeDB *db = NULL;
    FAULT_OK(cbtree_open(path, &o, &db));
    for (int i = 0; i < 40; i++) {
        char k[32];
        snprintf(k, sizeof(k), "seed:%04d", i);
        bool del = false;
        FAULT_OK(cbtree_delete(db, k, strlen(k), &del));
    }
    FAULT_OK(cbtree_checkpoint(db));

    tl_eio_count = 0;
    tl_eio_fail_at = 0;
    tl_eio_sync_only = false;
    tl_eio_armed = true;
    FAULT_OK(cbtree_compact(db));
    tl_eio_armed = false;
    int compact_io = tl_eio_count;
    FAULT_ASSERT(compact_io > 0);
    FAULT_OK(cbtree_close(db));

    for (int k = 1; k <= compact_io; k++) {
        seed_db(path, &o, 60);
        FAULT_OK(cbtree_open(path, &o, &db));
        for (int i = 0; i < 40; i++) {
            char kb[32];
            snprintf(kb, sizeof(kb), "seed:%04d", i);
            bool del = false;
            FAULT_OK(cbtree_delete(db, kb, strlen(kb), &del));
        }
        FAULT_OK(cbtree_checkpoint(db));

        tl_eio_count = 0;
        tl_eio_fail_at = k;
        tl_eio_sync_only = false;
        tl_eio_armed = true;
        CbtreeStatus st = cbtree_compact(db);
        tl_eio_armed = false;
        FAULT_ASSERT(st == CBTREE_ERR_IO);
        total_enospc++;

        char tmp_p[300], tmp_w[310], tmp_wo[316], tmp_dw[310];
        snprintf(tmp_p, sizeof(tmp_p), "%s.compact", path);
        snprintf(tmp_w, sizeof(tmp_w), "%s.compact.wal", path);
        snprintf(tmp_wo, sizeof(tmp_wo), "%s.compact.wal-old", path);
        snprintf(tmp_dw, sizeof(tmp_dw), "%s.compact.dw", path);
        FAULT_ASSERT(access(tmp_p, F_OK) != 0);
        FAULT_ASSERT(access(tmp_w, F_OK) != 0);
        FAULT_ASSERT(access(tmp_wo, F_OK) != 0);
        FAULT_ASSERT(access(tmp_dw, F_OK) != 0);

        FAULT_OK(cbtree_close(db));
        FAULT_OK(cbtree_open(path, &o, &db));
        verify_live(db, "enospc-compact");
        FAULT_OK(cbtree_close(db));
    }

    /* 2. ENOSPC during cbtree_backup: must fail cleanly with zero leftover .tmp files. */
    seed_db(path, &o, 30);
    FAULT_OK(cbtree_open(path, &o, &db));
    char bak[280], bak_tmp[290];
    snprintf(bak, sizeof(bak), "%s.bak", path);
    snprintf(bak_tmp, sizeof(bak_tmp), "%s.tmp", bak);
    unlink(bak);
    unlink(bak_tmp);
    tl_eio_count = 0;
    tl_eio_fail_at = 1;
    tl_eio_sync_only = false;
    tl_eio_armed = true;
    FAULT_ASSERT(cbtree_backup(db, bak) == CBTREE_ERR_IO);
    tl_eio_armed = false;
    total_enospc++;
    FAULT_ASSERT(access(bak, F_OK) != 0);
    FAULT_ASSERT(access(bak_tmp, F_OK) != 0);
    FAULT_OK(cbtree_close(db));

    /* 3. ENOSPC on wal sync: records last_bg_errno == ENOSPC, poisons handle, invokes log_fn. */
    seed_db(path, &o, 20);
    log_calls = 0;
    FAULT_OK(cbtree_open(path, &o, &db));
    tl_eio_count = 0;
    tl_eio_fail_at = 1;
    tl_eio_sync_only = true;
    tl_eio_armed = true;
    FAULT_ASSERT(cbtree_put(db, "enospc:k", 8, "v", 1) == CBTREE_ERR_IO);
    tl_eio_armed = false;
    total_enospc++;

    int eno = 0;
    FAULT_ASSERT(cbtree_last_error(db, &eno) == CBTREE_ERR_IO);
    FAULT_ASSERT(eno == ENOSPC);
    CbtreeMetrics m;
    FAULT_OK(cbtree_metrics(db, &m));
    FAULT_ASSERT(m.wal_poisoned && m.last_bg_error == CBTREE_ERR_IO && m.last_bg_errno == ENOSPC);
    FAULT_ASSERT(log_calls >= 1);
    FAULT_OK(cbtree_close(db));

    tl_eio_errno = EIO;
    clean_db(path);
    printf("[PASS] Fault 4: Deterministic ENOSPC sweep (%d disk-full injection points, 0 temp leaks, 0 corruption)\n",
           total_enospc);
}

#if defined(__linux__)
static void seed_uring_db(const char *path, const CbtreeOptions *o, int nkeys) {
    clean_db(path);
    setenv("CBTREE_DISABLE_URING", "1", 1);
    CbtreeDB *db = NULL;
    FAULT_OK(cbtree_open(path, o, &db));
    for (int i = 0; i < nkeys; i++) {
        char k[24], v[64];
        snprintf(k, sizeof(k), "uk:%04d", i);
        snprintf(v, sizeof(v), "seed_val_%04d_padding_for_leaf_splits_xxxx", i);
        FAULT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    FAULT_OK(cbtree_checkpoint(db));
    FAULT_OK(cbtree_close(db));
    unsetenv("CBTREE_DISABLE_URING");
}

static void verify_uring_reopen(const char *path, const CbtreeOptions *o, int nkeys,
                                int step, int updated_count, const char *pfx) {
    setenv("CBTREE_DISABLE_URING", "1", 1);
    CbtreeDB *db = NULL;
    FAULT_OK(cbtree_open(path, o, &db));
    verify_live(db, "uring-reopen");
    for (int i = 0; i < nkeys; i++) {
        char k[24], want[64], got[128];
        size_t gl = 0;
        snprintf(k, sizeof(k), "uk:%04d", i);
        if (updated_count > 0 && (i % step == 0) && (i / step < updated_count)) {
            snprintf(want, sizeof(want), "%s_%04d_padding_for_leaf_splits_yyyy", pfx, i);
        } else {
            snprintf(want, sizeof(want), "seed_val_%04d_padding_for_leaf_splits_xxxx", i);
        }
        FAULT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl));
        FAULT_ASSERT(gl == strlen(want) && memcmp(got, want, gl) == 0);
    }
    FAULT_OK(cbtree_close(db));
    unsetenv("CBTREE_DISABLE_URING");
}

static int occupy_closed_ring_fd(int ring_fd) {
    FAULT_ASSERT(ring_fd >= 0);
    int devnull = open("/dev/null", O_RDONLY);
    FAULT_ASSERT(devnull >= 0);
    if (devnull == ring_fd) return devnull;
    int reused = dup2(devnull, ring_fd);
    __real_close(devnull);
    FAULT_ASSERT(reused == ring_fd);
    return reused;
}

static void run_uring_sync_case(const char *tag, UringMockMode mode, bool logical_batch,
                                bool expect_ok, bool expect_ring_closed,
                                bool expect_stage_freed, bool expect_wait_attempt,
                                int expected_errno) {
    char dir[] = "/tmp/cbtree_fault_uring_dir_XXXXXX";
    FAULT_ASSERT(mkdtemp(dir) != NULL);
    char path[256];
    snprintf(path, sizeof(path), "%s/fault_uring_%s.db", dir, tag);
    const int nkeys = 80, step = 8, upd_cnt = 10;

    int log_calls = 0;
    CbtreeOptions o = cbtree_options_default();
    o.page_size = 512;
    o.cache_size = 128;
    o.disable_sync = false;
    o.disable_background_checkpoint = true;
    o.auto_checkpoint_frames = -1;
    o.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;
    o.log_fn = fault_log_capture;
    o.log_user_data = &log_calls;

    seed_uring_db(path, &o, nkeys);

    umock_arm(mode);
    CbtreeDB *db = NULL;
    FAULT_OK(cbtree_open(path, &o, &db));
    if (logical_batch) {
        const void *kp[10], *vp[10];
        size_t kl[10], vl[10];
        char ks[10][24], vs[10][64];
        for (int j = 0; j < upd_cnt; j++) {
            int idx = j * step;
            kl[j] = (size_t)snprintf(ks[j], sizeof(ks[j]), "uk:%04d", idx);
            vl[j] = (size_t)snprintf(vs[j], sizeof(vs[j]), "upd_val_%04d_padding_for_leaf_splits_yyyy", idx);
            kp[j] = ks[j];
            vp[j] = vs[j];
        }
        FAULT_OK(cbtree_put_batch(db, kp, kl, vp, vl, (size_t)upd_cnt));
    } else {
        for (int j = 0; j < upd_cnt; j++) {
            int idx = j * step;
            char k[24], v[64];
            snprintf(k, sizeof(k), "uk:%04d", idx);
            snprintf(v, sizeof(v), "upd_val_%04d_padding_for_leaf_splits_yyyy", idx);
            FAULT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        }
    }

    log_calls = 0;
    errno = ENOTTY; /* preset stale errno to ensure r == 0 / CQE errors never leak it */
    CbtreeStatus cst = cbtree_checkpoint(db);
    pthread_mutex_lock(&g_umock_mu);
    UringMock snap = g_umock;
    uint32_t cqh = g_umock.cq_head
                       ? atomic_load_explicit((_Atomic uint32_t *)g_umock.cq_head, memory_order_acquire)
                       : 0;
    pthread_mutex_unlock(&g_umock_mu);

    FAULT_ASSERT(snap.setup_called && snap.first_to_submit >= 2 && snap.stage_base != NULL);
    FAULT_ASSERT(cst == (expect_ok ? CBTREE_OK : CBTREE_ERR_IO));
    FAULT_ASSERT(!snap.uaf_free_detected);
    FAULT_ASSERT(!snap.bad_wait_detected);
    FAULT_ASSERT(snap.zero_submit_calls <= 1);
    FAULT_ASSERT(snap.ring_closed == expect_ring_closed);
    FAULT_ASSERT(snap.ring_close_count == (expect_ring_closed ? 1U : 0U));
    FAULT_ASSERT(snap.stage_freed == expect_stage_freed);
    if (expect_stage_freed && expect_ring_closed) FAULT_ASSERT(snap.ring_closed_at_free);
    FAULT_ASSERT(expect_wait_attempt ? (snap.wait_calls >= 1) : (snap.wait_calls == 0));
    if (mode == UMOCK_PARTIAL_SUBMIT_REAP_OK) FAULT_ASSERT(cqh == snap.submitted_total);

    if (!expect_ok) {
        int eno = 0;
        FAULT_ASSERT(cbtree_last_error(db, &eno) == CBTREE_ERR_IO);
        FAULT_ASSERT(eno == expected_errno && eno != ENOTTY);
        CbtreeMetrics m;
        FAULT_OK(cbtree_metrics(db, &m));
        FAULT_ASSERT(m.wal_poisoned && m.last_bg_error == CBTREE_ERR_IO &&
                     m.last_bg_errno == expected_errno);
        FAULT_ASSERT(log_calls >= 1);
        FAULT_ASSERT(cbtree_put(db, "after:fail", 10, "v", 1) == CBTREE_ERR_IO);
        FAULT_ASSERT(cbtree_checkpoint(db) == CBTREE_ERR_IO);
        char got[128];
        size_t gl = 0;
        FAULT_OK(cbtree_get_into(db, "uk:0000", 7, got, sizeof(got), &gl));
        if (logical_batch) {
            char dw_path[300];
            snprintf(dw_path, sizeof(dw_path), "%s.dw", path);
            FAULT_ASSERT(access(dw_path, F_OK) == 0);
        }
    }

    int reused_fd = expect_ring_closed ? occupy_closed_ring_fd(snap.ring_fd) : -1;
    FAULT_OK(cbtree_close(db));
    pthread_mutex_lock(&g_umock_mu);
    uint32_t final_closes = g_umock.ring_close_count;
    pthread_mutex_unlock(&g_umock_mu);
    FAULT_ASSERT(final_closes == 1U);
    if (reused_fd >= 0) {
        FAULT_ASSERT(fcntl(reused_fd, F_GETFD) != -1);
        __real_close(reused_fd);
    }

    umock_disarm();
    verify_uring_reopen(path, &o, nkeys, step, upd_cnt, "upd_val");
    clean_db(path);
    FAULT_ASSERT(rmdir(dir) == 0);
}

typedef struct {
    CbtreeDB *db;
    bool call_sync;
    CbtreeStatus st;
} UringBgWaiter;

static void *uring_bg_waiter_main(void *arg) {
    UringBgWaiter *w = (UringBgWaiter *)arg;
    w->st = w->call_sync ? cbtree_sync(w->db) : cbtree_checkpoint(w->db);
    return NULL;
}

static void run_uring_bg_case(const char *tag, UringMockMode mode, bool expect_stage_freed,
                              bool disable_sync, bool waiter_sync, int expected_errno) {
    char dir[] = "/tmp/cbtree_fault_uring_dir_XXXXXX";
    FAULT_ASSERT(mkdtemp(dir) != NULL);
    char path[256];
    snprintf(path, sizeof(path), "%s/fault_uring_%s.db", dir, tag);
    const int nkeys = 80, step = 8, upd_cnt = 10;

    CbtreeOptions seed_o = cbtree_options_default();
    seed_o.page_size = 512;
    seed_o.cache_size = 128;
    seed_o.disable_sync = false;
    seed_o.disable_background_checkpoint = true;
    seed_o.auto_checkpoint_frames = -1;
    seed_o.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;
    seed_uring_db(path, &seed_o, nkeys);

    CbtreeOptions o = seed_o;
    o.disable_sync = disable_sync;
    o.disable_background_checkpoint = false;
    o.auto_checkpoint_frames = 8;

    umock_arm(mode);
    pthread_mutex_lock(&g_umock_mu);
    g_umock.hold_enter = true;
    pthread_mutex_unlock(&g_umock_mu);

    CbtreeDB *db = NULL;
    FAULT_OK(cbtree_open(path, &o, &db));
    int acked = 0;
    for (int j = 0; j < upd_cnt; j++) {
        int idx = j * step;
        char k[24], v[64];
        snprintf(k, sizeof(k), "uk:%04d", idx);
        snprintf(v, sizeof(v), "bg_val_%04d_padding_for_leaf_splits_yyyy", idx);
        FAULT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        acked++;
    }

    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 5;
    pthread_mutex_lock(&g_umock_mu);
    while (g_umock.enter_calls == 0) {
        if (pthread_cond_timedwait(&g_umock_cv, &g_umock_mu, &ts) == ETIMEDOUT) break;
    }
    FAULT_ASSERT(g_umock.enter_calls > 0);
    pthread_mutex_unlock(&g_umock_mu);

    /* Park a concurrent cbtree_checkpoint or cbtree_sync inside pager_ckpt_wait_idle() before
     * releasing the background checkpoint's io_uring_enter failure. */
    UringBgWaiter waiter = {.db = db, .call_sync = waiter_sync, .st = CBTREE_OK};
    pthread_t wt;
    FAULT_ASSERT(pthread_create(&wt, NULL, uring_bg_waiter_main, &waiter) == 0);
    for (;;) {
        CbtreeTx *tx = NULL;
        CbtreeStatus tst = cbtree_try_begin(db, &tx);
        if (tst == CBTREE_ERR_TX_ACTIVE) break;
        FAULT_OK(tst);
        cbtree_tx_rollback(tx);
        sched_yield();
    }

    pthread_mutex_lock(&g_umock_mu);
    g_umock.release_enter = true;
    pthread_cond_broadcast(&g_umock_cv);
    pthread_mutex_unlock(&g_umock_mu);

    FAULT_ASSERT(pthread_join(wt, NULL) == 0);
    FAULT_ASSERT(waiter.st == CBTREE_ERR_IO);

    pthread_mutex_lock(&g_umock_mu);
    UringMock snap = g_umock;
    pthread_mutex_unlock(&g_umock_mu);

    FAULT_ASSERT(!snap.uaf_free_detected);
    FAULT_ASSERT(!snap.bad_wait_detected);
    FAULT_ASSERT(snap.zero_submit_calls <= 1);
    FAULT_ASSERT(snap.ring_closed && snap.ring_close_count == 1U);
    FAULT_ASSERT(snap.stage_freed == expect_stage_freed);
    int eno = 0;
    FAULT_ASSERT(cbtree_last_error(db, &eno) == CBTREE_ERR_IO);
    FAULT_ASSERT(eno == expected_errno);

    int reused_fd = occupy_closed_ring_fd(snap.ring_fd);
    FAULT_OK(cbtree_close(db));
    pthread_mutex_lock(&g_umock_mu);
    uint32_t final_closes = g_umock.ring_close_count;
    pthread_mutex_unlock(&g_umock_mu);
    FAULT_ASSERT(final_closes == 1U);
    FAULT_ASSERT(fcntl(reused_fd, F_GETFD) != -1);
    __real_close(reused_fd);

    umock_disarm();
    verify_uring_reopen(path, &seed_o, nkeys, step, acked, "bg_val");
    clean_db(path);
    FAULT_ASSERT(rmdir(dir) == 0);
}

static void run_uring_checkpoint_faults(void) {
    run_uring_sync_case("ok_eintr",         UMOCK_OK_WITH_EINTR,            false, true,  false, true,  true,  0);
    run_uring_sync_case("partial_wait_err", UMOCK_PARTIAL_SUBMIT_WAIT_FAIL, false, false, true,  false, true,  ENOMEM);
    run_uring_sync_case("partial_reap_ok",  UMOCK_PARTIAL_SUBMIT_REAP_OK,   false, false, true,  true,  false, EBUSY);
    run_uring_sync_case("full_wait_err",    UMOCK_FULL_SUBMIT_WAIT_FAIL,    false, false, true,  false, true,  EBUSY);
    run_uring_sync_case("zero_submit",      UMOCK_ZERO_SUBMIT,              false, false, true,  true,  false, EIO);
    run_uring_sync_case("partial_zero_sub", UMOCK_PARTIAL_THEN_ZERO_SUBMIT, false, false, true,  false, true,  EIO);
    run_uring_sync_case("cqe_enospc",       UMOCK_CQE_ENOSPC,               false, false, false, true,  false, ENOSPC);
    run_uring_sync_case("dw_wait_err",      UMOCK_FULL_SUBMIT_WAIT_FAIL,    true,  false, true,  false, true,  EBUSY);
    run_uring_bg_case("bg_zero_submit",     UMOCK_ZERO_SUBMIT,              true,  true,  false, EIO);
    run_uring_bg_case("bg_wait_err_sync",   UMOCK_FULL_SUBMIT_WAIT_FAIL,    false, false, true,  EBUSY);
    printf("[PASS] Fault 5: Linux io_uring checkpoint fault suite (10 scenarios: UAF/abandon, zero-submit, errno, fd-reuse, CQE, DW & bg)\n");
}
#endif

int main(void) {
    /* Force coalesced pwrite() instead of io_uring so 100% of DB/WAL/DW writes pass through
     * __wrap_pwrite / __wrap_pwritev2 for EIO injection and 512B-sector power-loss simulation. */
    setenv("CBTREE_DISABLE_URING", "1", 1);
    run_oom_sweep();
    run_eio_sweep();
    run_power_loss_simulator();
    run_enospc_sweep();
#if defined(__linux__)
    unsetenv("CBTREE_DISABLE_URING");
    run_uring_checkpoint_faults();
    printf("ALL 5 FAULT-INJECTION & POWER-LOSS SUITES PASSED!\n");
#else
    printf("ALL 4 FAULT-INJECTION & POWER-LOSS SUITES PASSED!\n");
#endif
    return 0;
}
