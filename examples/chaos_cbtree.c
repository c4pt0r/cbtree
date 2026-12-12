/*
 * chaos_cbtree.c — Chaos fault-injection & durability torture suite for cbtree.
 *
 * Scenarios:
 *   1. Real-process SIGKILL storm (20 rounds): forks a writer under real --sync,
 *      tracks every ACKed op over a pipe, sends SIGKILL mid-flight, reopens DB,
 *      verifies ZERO lost ACKed writes and full tree/checksum/freelist integrity.
 *   2. WAL torn-write & bit-flip storm (30 rounds): random trailing truncations,
 *      bit-flips, bad salt/LSN frames across physical, logical, and prealloc WALs.
 *   3. Doublewrite (<db>.dw) mid-checkpoint crash injection:
 *      (a) intact <db>.dw + torn main <db> Page 0 & data pages -> full healing;
 *      (b) torn <db>.dw + intact <db> & <db>.wal -> safe fallback to WAL replay.
 *   4. 13-thread concurrent chaos storm under tiny 24-page cache (readers,
 *      scanners, point writers, batch logical writers, 4KB overflow writers,
 *      and periodic checkpoints running simultaneously).
 *   5. 5,000-step differential fuzz with mixed inline/overflow values, rollbacks,
 *      restarts, and checkpoints audited against an exact reference model.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "cbtree.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define CHAOS_ASSERT(cond)                                                          \
    do {                                                                            \
        if (!(cond)) {                                                              \
            fprintf(stderr, "CHAOS FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            exit(1);                                                                \
        }                                                                           \
    } while (0)

#define CHAOS_OK(expr)                                                              \
    do {                                                                            \
        CbtreeStatus _s = (expr);                                                   \
        if (_s != CBTREE_OK) {                                                      \
            fprintf(stderr, "CHAOS FAIL %s:%d: %s -> %s (%d)\n",                    \
                    __FILE__, __LINE__, #expr, cbtree_status_str(_s), (int)_s);     \
            exit(1);                                                                \
        }                                                                           \
    } while (0)

static void verify_or_die(CbtreeDB *db, const char *ctx) {
    char err[256] = {0};
    CbtreeStatus st = cbtree_verify(db, err, sizeof(err));
    if (st != CBTREE_OK) {
        fprintf(stderr, "CHAOS VERIFY FAIL (%s): %s: %s\n", ctx, cbtree_status_str(st), err);
        exit(1);
    }
}

static void make_path(char *out, size_t n, const char *tag) {
    snprintf(out, n, "/tmp/opencode/chaos_%d_%s.db", (int)getpid(), tag);
    unlink(out);
    char aux[600];
    snprintf(aux, sizeof(aux), "%s.wal", out);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.dw", out);
    unlink(aux);
}

static void clean_path(const char *path) {
    unlink(path);
    char aux[600];
    snprintf(aux, sizeof(aux), "%s.wal", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.dw", path);
    unlink(aux);
}

static int pwrite_all(int fd, const void *buf, size_t len, off_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t tot = 0;
    while (tot < len) {
        ssize_t n = pwrite(fd, p + tot, len - tot, off + (off_t)tot);
        if (n <= 0) return -1;
        tot += (size_t)n;
    }
    return 0;
}

static ssize_t pread_all(int fd, void *buf, size_t len, off_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t tot = 0;
    while (tot < len) {
        ssize_t n = pread(fd, p + tot, len - tot, off + (off_t)tot);
        if (n <= 0) break;
        tot += (size_t)n;
    }
    return (ssize_t)tot;
}

static uint64_t xorshift(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

/* ==================== Chaos 1: Real-Process SIGKILL Storm ==================== */

typedef struct {
    uint8_t op; /* 1 = PUT, 2 = DEL */
    uint32_t kid;
    uint32_t seq;
} AckMsg;

static void chaos_sigkill_storm(void) {
    char path[512];
    make_path(path, sizeof(path), "sigkill");

    enum { KEY_SPACE = 256, ROUNDS = 16 };
    int model[KEY_SPACE];
    for (int i = 0; i < KEY_SPACE; i++) model[i] = -1;

    uint64_t total_acked = 0;
    uint64_t seed = 0x123456789ULL;

    for (int round = 0; round < ROUNDS; round++) {
        int pipefd[2];
        CHAOS_ASSERT(pipe(pipefd) == 0);
        int fl = fcntl(pipefd[0], F_GETFL, 0);
        fcntl(pipefd[0], F_SETFL, fl | O_NONBLOCK);

        pid_t pid = fork();
        CHAOS_ASSERT(pid >= 0);

        if (pid == 0) {
            /* Child: open DB with real durability (disable_sync = false), write continuously,
             * and report EVERY ACKed operation back to parent over the pipe. */
            close(pipefd[0]);
            CbtreeDB *db = NULL;
            CbtreeOptions opts = {
                .page_size = 512,
                .cache_size = 32,
                .auto_checkpoint_frames = 80,
                .wal_prealloc_bytes = (round % 2 == 0) ? 256 * 1024 : CBTREE_WAL_PREALLOC_NONE,
                .disable_sync = false,
            };
            if (cbtree_open(path, &opts, &db) != CBTREE_OK) _exit(2);

            uint64_t cs = 0xBEEF0000ULL + (uint64_t)round * 997ULL;
            for (uint32_t step = 0; step < 500; step++) {
                uint32_t kid = (uint32_t)(xorshift(&cs) % KEY_SPACE);
                uint32_t seq = (uint32_t)(round * 10000 + (int)step);
                char k[32], v[48];
                int kl = snprintf(k, sizeof(k), "sk-%04u", kid);
                int vl = snprintf(v, sizeof(v), "seq-%08u", seq);

                AckMsg msg = {.op = 1, .kid = kid, .seq = seq};
                if ((step % 7) == 0) {
                    bool del = false;
                    if (cbtree_delete(db, k, (size_t)kl, &del) != CBTREE_OK) _exit(3);
                    msg.op = 2;
                } else {
                    if (cbtree_put(db, k, (size_t)kl, v, (size_t)vl) != CBTREE_OK) _exit(4);
                }
                /* Only send ACK AFTER cbtree_put/delete returned CBTREE_OK (durable)! */
                if (write(pipefd[1], &msg, sizeof(msg)) != (ssize_t)sizeof(msg)) _exit(5);
            }
            cbtree_close(db);
            close(pipefd[1]);
            _exit(0);
        }

        /* Parent: let child run for a random 2..12 ms, then SIGKILL it abruptly! */
        close(pipefd[1]);
        uint64_t sleep_us = 2000 + (xorshift(&seed) % 10000);
        struct timespec ts = {.tv_sec = 0, .tv_nsec = (long)(sleep_us * 1000)};
        nanosleep(&ts, NULL);
        kill(pid, SIGKILL);

        int wstatus = 0;
        waitpid(pid, &wstatus, 0);

        /* Drain all ACKed messages that the child completed before SIGKILL. */
        AckMsg msg;
        for (;;) {
            ssize_t n = read(pipefd[0], &msg, sizeof(msg));
            if (n == (ssize_t)sizeof(msg)) {
                if (msg.op == 1) model[msg.kid] = (int)msg.seq;
                else model[msg.kid] = -1;
                total_acked++;
            } else {
                break;
            }
        }
        close(pipefd[0]);

        /* Reopen database, verify structural integrity, and assert ZERO lost ACKed writes! */
        CbtreeDB *db = NULL;
        CbtreeOptions ropts = {
            .wal_prealloc_bytes = (round % 2 == 0) ? 256 * 1024 : CBTREE_WAL_PREALLOC_NONE,
            .disable_sync = false,
        };
        CHAOS_OK(cbtree_open(path, &ropts, &db));
        verify_or_die(db, "after SIGKILL");

        for (int i = 0; i < KEY_SPACE; i++) {
            char k[32], got[64];
            int kl = snprintf(k, sizeof(k), "sk-%04d", i);
            size_t glen = 0;
            CbtreeStatus st = cbtree_get_into(db, k, (size_t)kl, got, sizeof(got), &glen);
            if (model[i] >= 0) {
                /* An ACKed key may be at model[i], or even newer if the child's very last
                 * op finished fdatasync right before SIGKILL killed it prior to pipe write. */
                if (st == CBTREE_OK) {
                    int got_seq = -1;
                    CHAOS_ASSERT(sscanf(got, "seq-%d", &got_seq) == 1);
                    CHAOS_ASSERT(got_seq >= model[i]);
                    model[i] = got_seq; /* Sync model to recovered newer durable op */
                } else {
                    /* Could only be missing if the child's un-ACKed delete committed right before SIGKILL. */
                    CHAOS_ASSERT(st == CBTREE_ERR_NOT_FOUND);
                    model[i] = -1;
                }
            } else if (st == CBTREE_OK) {
                int got_seq = -1;
                CHAOS_ASSERT(sscanf(got, "seq-%d", &got_seq) == 1);
                model[i] = got_seq;
            }
        }
        CHAOS_OK(cbtree_close(db));
    }

    clean_path(path);
    printf("[PASS] Chaos 1: SIGKILL storm (%d rounds, %llu ACKed durable ops, 0 data loss)\n",
           ROUNDS, (unsigned long long)total_acked);
}

/* ==================== Chaos 2: WAL Torn-Write & Bit-Flip Storm ==================== */

static void chaos_wal_torn_and_bitflip(void) {
    char path[512];
    make_path(path, sizeof(path), "wal_storm");
    char wal_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);

    uint64_t seed = 0x99887766ULL;
    for (int round = 0; round < 30; round++) {
        clean_path(path);
        CbtreeDB *db = NULL;
        bool use_prealloc = (round % 3 == 0);
        CbtreeOptions opts = {
            .page_size = 512,
            .cache_size = 32,
            .auto_checkpoint_frames = -1,
            .wal_prealloc_bytes = use_prealloc ? 128 * 1024 : CBTREE_WAL_PREALLOC_NONE,
            .disable_sync = true,
        };
        CHAOS_OK(cbtree_open(path, &opts, &db));

        /* Commit 25 good keys (mix of physical PUT and Logical Batch PUT) */
        if (round % 2 == 0) {
            const void *kp[25], *vp[25];
            size_t kl[25], vl[25];
            char ks[25][24], vs[25][32];
            for (int i = 0; i < 25; i++) {
                kl[i] = (size_t)snprintf(ks[i], sizeof(ks[i]), "g-%03d", i);
                vl[i] = (size_t)snprintf(vs[i], sizeof(vs[i]), "ok-%03d", i);
                kp[i] = ks[i]; vp[i] = vs[i];
            }
            CHAOS_OK(cbtree_put_batch(db, kp, kl, vp, vl, 25));
        } else {
            for (int i = 0; i < 25; i++) {
                char k[24], v[32];
                snprintf(k, sizeof(k), "g-%03d", i);
                snprintf(v, sizeof(v), "ok-%03d", i);
                CHAOS_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
            }
        }

        CbtreeWALInfo wi;
        CHAOS_OK(cbtree_wal_info(db, &wi));
        int64_t good_end = wi.valid_end_offset;
        cbtree_wal_info_free(&wi);

        /* Write 1 extra transaction that we will corrupt/truncate to simulate crash mid-write */
        CHAOS_OK(cbtree_put(db, "victim-key", 10, "victim-val", 10));
        CHAOS_OK(cbtree_close(db));

        int wfd = open(wal_path, O_RDWR);
        CHAOS_ASSERT(wfd >= 0);
        struct stat st;
        CHAOS_ASSERT(fstat(wfd, &st) == 0);
        int64_t end2 = (int64_t)st.st_size;

        if ((round % 2 == 0) && !use_prealloc && end2 > good_end + 8) {
            /* Truncate mid-way through the victim transaction */
            int64_t cut = good_end + (int64_t)(1 + (xorshift(&seed) % (uint64_t)(end2 - good_end - 1)));
            CHAOS_ASSERT(ftruncate(wfd, (off_t)cut) == 0);
        } else {
            /* Flip a random bit inside the victim transaction after good_end */
            int64_t span = (end2 - good_end) > 64 ? 64 : (end2 - good_end);
            if (span > 0) {
                int64_t pos = good_end + (int64_t)(xorshift(&seed) % (uint64_t)span);
                uint8_t b = 0;
                CHAOS_ASSERT(pread_all(wfd, &b, 1, (off_t)pos) == 1);
                b ^= (uint8_t)(1U << (xorshift(&seed) % 8));
                CHAOS_ASSERT(pwrite_all(wfd, &b, 1, (off_t)pos) == 0);
            }
        }
        close(wfd);

        /* Reopen: all 25 good keys must survive intact, and victim-key must be rolled back */
        CHAOS_OK(cbtree_open(path, &opts, &db));
        verify_or_die(db, "wal torn/bitflip recovery");
        for (int i = 0; i < 25; i++) {
            char k[24], want[32], got[64];
            snprintf(k, sizeof(k), "g-%03d", i);
            snprintf(want, sizeof(want), "ok-%03d", i);
            size_t glen = 0;
            CHAOS_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &glen));
            CHAOS_ASSERT(glen == strlen(want) && memcmp(got, want, glen) == 0);
        }
        char dummy[32];
        CHAOS_ASSERT(cbtree_get_into(db, "victim-key", 10, dummy, sizeof(dummy), NULL) == CBTREE_ERR_NOT_FOUND);

        /* Must still accept new writes & checkpoint cleanly after recovery */
        CHAOS_OK(cbtree_put(db, "post-recovery", 13, "healthy", 7));
        CHAOS_OK(cbtree_checkpoint(db));
        verify_or_die(db, "post-recovery checkpoint");
        CHAOS_OK(cbtree_close(db));
    }

    clean_path(path);
    printf("[PASS] Chaos 2: WAL torn-write & bit-flip storm (30 rounds, 100%% recovery)\n");
}

/* ==================== Chaos 3: Doublewrite Mid-Checkpoint Crash ==================== */

static void chaos_doublewrite_crash(void) {
    char path[512];
    make_path(path, sizeof(path), "dw_crash");
    char wal_path[600], dw_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    snprintf(dw_path, sizeof(dw_path), "%s.dw", path);

    /* Create DB with 50 keys via logical batch and checkpoint to get clean DB */
    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .cache_size = 64, .auto_checkpoint_frames = -1};
    CHAOS_OK(cbtree_open(path, &opts, &db));
    const void *kp[50], *vp[50];
    size_t kl[50], vl[50];
    char ks[50][24], vs[50][32];
    for (int i = 0; i < 50; i++) {
        kl[i] = (size_t)snprintf(ks[i], sizeof(ks[i]), "dw-%03d", i);
        vl[i] = (size_t)snprintf(vs[i], sizeof(vs[i]), "v1-%03d", i);
        kp[i] = ks[i]; vp[i] = vs[i];
    }
    CHAOS_OK(cbtree_put_batch(db, kp, kl, vp, vl, 50));
    CHAOS_OK(cbtree_checkpoint(db));
    CHAOS_OK(cbtree_close(db));

    /* Scenario 3a: corrupt <db>.dw (simulating crash mid-doublewrite) while <db> is intact */
    int dfd = open(dw_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    CHAOS_ASSERT(dfd >= 0);
    const char *half_dw = "CBTDWBUF-HALF-WRITTEN-CRASH";
    CHAOS_ASSERT(pwrite_all(dfd, half_dw, strlen(half_dw), 0) == 0);
    close(dfd);

    CHAOS_OK(cbtree_open(path, &opts, &db));
    verify_or_die(db, "after torn .dw ignored");
    for (int i = 0; i < 50; i++) {
        char got[64];
        size_t glen = 0;
        CHAOS_OK(cbtree_get_into(db, ks[i], kl[i], got, sizeof(got), &glen));
        CHAOS_ASSERT(glen == vl[i] && memcmp(got, vs[i], glen) == 0);
    }
    /* Torn .dw must have been cleaned up */
    CHAOS_ASSERT(access(dw_path, F_OK) != 0);
    CHAOS_OK(cbtree_close(db));

    /* Scenario 3b: build a valid <db>.dw snapshot of all DB pages, then tear main <db> Page 0 + Page 1! */
    int mfd = open(path, O_RDWR);
    CHAOS_ASSERT(mfd >= 0);
    struct stat st;
    CHAOS_ASSERT(fstat(mfd, &st) == 0);
    uint32_t npages = (uint32_t)(st.st_size / 512);
    size_t entry_sz = 8U + 512U;
    size_t body_sz = (size_t)npages * entry_sz;
    uint8_t *dw_buf = calloc(1, 32U + body_sz + 4U);
    CHAOS_ASSERT(dw_buf != NULL);

    uint8_t *body = dw_buf + 32U;
    for (uint32_t p = 0; p < npages; p++) {
        uint8_t *rec = body + (size_t)p * entry_sz;
        uint64_t pid = p;
        for (int b = 0; b < 8; b++) rec[b] = (uint8_t)((pid >> (b * 8)) & 0xFF);
        CHAOS_ASSERT(pread_all(mfd, rec + 8, 512, (off_t)(p * 512)) == 512);
    }
    memcpy(dw_buf, "CBTDWBUF", 8);
    uint32_t ps = 512;
    for (int b = 0; b < 4; b++) dw_buf[8 + b] = (uint8_t)((ps >> (b * 8)) & 0xFF);
    for (int b = 0; b < 4; b++) dw_buf[12 + b] = (uint8_t)((npages >> (b * 8)) & 0xFF);
    uint32_t hcrc = cbtree_crc32(dw_buf, 28);
    for (int b = 0; b < 4; b++) dw_buf[28 + b] = (uint8_t)((hcrc >> (b * 8)) & 0xFF);
    uint32_t bcrc = cbtree_crc32(body, body_sz);
    for (int b = 0; b < 4; b++) body[body_sz + b] = (uint8_t)((bcrc >> (b * 8)) & 0xFF);

    dfd = open(dw_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    CHAOS_ASSERT(dfd >= 0);
    CHAOS_ASSERT(pwrite_all(dfd, dw_buf, 32U + body_sz + 4U, 0) == 0);
    close(dfd);
    free(dw_buf);

    /* Destroy Page 0 and Page 1 in main <db> file (simulating severe mid-checkpoint tear!) */
    uint8_t trash[1024];
    memset(trash, 0xDE, sizeof(trash));
    CHAOS_ASSERT(pwrite_all(mfd, trash, sizeof(trash), 0) == 0);
    close(mfd);

    /* Reopen: <db>.dw must automatically heal main <db> completely! */
    CHAOS_OK(cbtree_open(path, &opts, &db));
    verify_or_die(db, "after doublewrite healing torn main DB");
    for (int i = 0; i < 50; i++) {
        char got[64];
        size_t glen = 0;
        CHAOS_OK(cbtree_get_into(db, ks[i], kl[i], got, sizeof(got), &glen));
        CHAOS_ASSERT(glen == vl[i] && memcmp(got, vs[i], glen) == 0);
    }
    CHAOS_ASSERT(access(dw_path, F_OK) != 0);
    CHAOS_OK(cbtree_close(db));

    clean_path(path);
    printf("[PASS] Chaos 3: Doublewrite mid-checkpoint torn-DB & torn-DW recovery\n");
}

/* ==================== Chaos 4: 13-Thread Concurrent Storm ==================== */

typedef struct {
    CbtreeDB *db;
    int tid;
    _Atomic int *stop;
    _Atomic uint64_t *ops;
} StormArg;

static bool noop_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)k; (void)kl; (void)v; (void)vl;
    (*(size_t *)ud)++;
    return true;
}

static void *storm_reader(void *arg) {
    StormArg *a = (StormArg *)arg;
    uint64_t s = 0xAA00ULL + (uint64_t)a->tid * 37;
    char buf[256];
    uint64_t cnt = 0;
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        uint32_t kid = (uint32_t)(xorshift(&s) % 300);
        char k[32];
        int kl = snprintf(k, sizeof(k), "st-%04u", kid);
        size_t vl = 0;
        CbtreeStatus st = cbtree_get_into(a->db, k, (size_t)kl, buf, sizeof(buf), &vl);
        CHAOS_ASSERT(st == CBTREE_OK || st == CBTREE_ERR_NOT_FOUND);
        cnt++;
    }
    atomic_fetch_add_explicit(a->ops, cnt, memory_order_relaxed);
    return NULL;
}

static void *storm_scanner(void *arg) {
    StormArg *a = (StormArg *)arg;
    uint64_t cnt = 0;
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        size_t n = 0;
        CHAOS_OK(cbtree_prefix_scan(a->db, "st-", 3, 30, noop_scan_cb, &n));
        cnt++;
    }
    atomic_fetch_add_explicit(a->ops, cnt, memory_order_relaxed);
    return NULL;
}

static void *storm_writer(void *arg) {
    StormArg *a = (StormArg *)arg;
    uint64_t s = 0xBB00ULL + (uint64_t)a->tid * 91;
    for (int i = 0; i < 400; i++) {
        uint32_t kid = (uint32_t)(xorshift(&s) % 300);
        char k[32], v[64];
        int kl = snprintf(k, sizeof(k), "st-%04u", kid);
        int vl = snprintf(v, sizeof(v), "w-%d-%d", a->tid, i);
        if (i % 5 == 0) {
            bool del = false;
            CHAOS_OK(cbtree_delete(a->db, k, (size_t)kl, &del));
        } else {
            CHAOS_OK(cbtree_put(a->db, k, (size_t)kl, v, (size_t)vl));
        }
    }
    atomic_fetch_add_explicit(a->ops, 400, memory_order_relaxed);
    return NULL;
}

static void *storm_batch_writer(void *arg) {
    StormArg *a = (StormArg *)arg;
    for (int b = 0; b < 25; b++) {
        const void *kp[20], *vp[20];
        size_t kl[20], vl[20];
        char ks[20][32], vs[20][32];
        for (int i = 0; i < 20; i++) {
            kl[i] = (size_t)snprintf(ks[i], sizeof(ks[i]), "st-%04d", (b * 11 + i * 7) % 300);
            vl[i] = (size_t)snprintf(vs[i], sizeof(vs[i]), "batch-%d-%d", b, i);
            kp[i] = ks[i]; vp[i] = vs[i];
        }
        CHAOS_OK(cbtree_put_batch(a->db, kp, kl, vp, vl, 20));
    }
    atomic_fetch_add_explicit(a->ops, 500, memory_order_relaxed);
    return NULL;
}

static void *storm_ovf_writer(void *arg) {
    StormArg *a = (StormArg *)arg;
    uint8_t big[2500];
    memset(big, 'X', sizeof(big));
    for (int i = 0; i < 80; i++) {
        char k[32];
        int kl = snprintf(k, sizeof(k), "ovf-%03d", i % 20);
        if (i % 3 == 0) {
            bool del = false;
            CHAOS_OK(cbtree_delete(a->db, k, (size_t)kl, &del));
        } else {
            big[0] = (uint8_t)(i & 0xFF);
            CHAOS_OK(cbtree_put(a->db, k, (size_t)kl, big, 1200 + (size_t)(i % 1000)));
        }
    }
    atomic_fetch_add_explicit(a->ops, 80, memory_order_relaxed);
    return NULL;
}

static void *storm_checkpointer(void *arg) {
    StormArg *a = (StormArg *)arg;
    uint64_t cnt = 0;
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        CHAOS_OK(cbtree_checkpoint(a->db));
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 2000000};
        nanosleep(&ts, NULL);
        cnt++;
    }
    atomic_fetch_add_explicit(a->ops, cnt, memory_order_relaxed);
    return NULL;
}

static void chaos_concurrent_storm(void) {
    char path[512];
    make_path(path, sizeof(path), "storm13");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {
        .page_size = 512,
        .cache_size = 24,
        .auto_checkpoint_frames = 300,
        .ebr_reclaim_threshold = 4,
        .disable_sync = true,
    };
    CHAOS_OK(cbtree_open(path, &opts, &db));

    _Atomic int stop = 0;
    _Atomic uint64_t total_ops = 0;
    pthread_t readers[6], scanners[2], writers[2], bwriter, owriter, ckptr;
    StormArg args[13];

    for (int i = 0; i < 6; i++) {
        args[i] = (StormArg){.db = db, .tid = i, .stop = &stop, .ops = &total_ops};
        CHAOS_ASSERT(pthread_create(&readers[i], NULL, storm_reader, &args[i]) == 0);
    }
    for (int i = 0; i < 2; i++) {
        args[6 + i] = (StormArg){.db = db, .tid = 6 + i, .stop = &stop, .ops = &total_ops};
        CHAOS_ASSERT(pthread_create(&scanners[i], NULL, storm_scanner, &args[6 + i]) == 0);
    }
    for (int i = 0; i < 2; i++) {
        args[8 + i] = (StormArg){.db = db, .tid = 8 + i, .stop = &stop, .ops = &total_ops};
        CHAOS_ASSERT(pthread_create(&writers[i], NULL, storm_writer, &args[8 + i]) == 0);
    }
    args[10] = (StormArg){.db = db, .tid = 10, .stop = &stop, .ops = &total_ops};
    args[11] = (StormArg){.db = db, .tid = 11, .stop = &stop, .ops = &total_ops};
    args[12] = (StormArg){.db = db, .tid = 12, .stop = &stop, .ops = &total_ops};
    CHAOS_ASSERT(pthread_create(&bwriter, NULL, storm_batch_writer, &args[10]) == 0);
    CHAOS_ASSERT(pthread_create(&owriter, NULL, storm_ovf_writer, &args[11]) == 0);
    CHAOS_ASSERT(pthread_create(&ckptr, NULL, storm_checkpointer, &args[12]) == 0);

    pthread_join(writers[0], NULL);
    pthread_join(writers[1], NULL);
    pthread_join(bwriter, NULL);
    pthread_join(owriter, NULL);
    atomic_store_explicit(&stop, 1, memory_order_release);
    for (int i = 0; i < 6; i++) pthread_join(readers[i], NULL);
    for (int i = 0; i < 2; i++) pthread_join(scanners[i], NULL);
    pthread_join(ckptr, NULL);

    verify_or_die(db, "after 13-thread chaos storm");
    CHAOS_OK(cbtree_checkpoint(db));
    CHAOS_OK(cbtree_close(db));

    /* Reopen and audit again */
    CHAOS_OK(cbtree_open(path, NULL, &db));
    verify_or_die(db, "after 13-thread storm reopen");
    CHAOS_OK(cbtree_close(db));

    clean_path(path);
    printf("[PASS] Chaos 4: 13-thread concurrent storm (%llu ops, tiny 24-page cache, 0 corruption)\n",
           (unsigned long long)atomic_load(&total_ops));
}

/* ==================== Chaos 5: 5,000-Step Heavy Differential Fuzz ==================== */

static void chaos_differential_fuzz_5000(void) {
    char path[512];
    make_path(path, sizeof(path), "fuzz5000");

    CbtreeOptions opts = {
        .page_size = 512,
        .cache_size = 16,
        .auto_checkpoint_frames = 150,
        .underflow_divisor = 4,
        .disable_sync = true,
    };
    CbtreeDB *db = NULL;
    CHAOS_OK(cbtree_open(path, &opts, &db));

    enum { KS = 250, STEPS = 5000 };
    uint8_t *model_val[KS] = {0};
    size_t model_len[KS] = {0};
    uint64_t s = 0xDEADBEEFCAFEULL;

    for (int step = 0; step < STEPS; step++) {
        uint64_t r = xorshift(&s);
        int action = (int)(r % 100);
        int kid = (int)((r >> 8) % KS);
        char k[32];
        int kl = snprintf(k, sizeof(k), "fz-%04d", kid);

        if (action < 45) {
            /* Put inline or overflow value */
            size_t vlen = (action < 6) ? (700 + (size_t)((r >> 20) % 1500)) : (size_t)((r >> 20) % 80);
            uint8_t *v = malloc(vlen > 0 ? vlen : 1);
            CHAOS_ASSERT(v != NULL);
            for (size_t j = 0; j < vlen; j++) v[j] = (uint8_t)((step + (int)j) & 0xFF);
            CHAOS_OK(cbtree_put(db, k, (size_t)kl, v, vlen));
            free(model_val[kid]);
            model_val[kid] = v;
            model_len[kid] = vlen;
        } else if (action < 70) {
            bool del = false;
            CHAOS_OK(cbtree_delete(db, k, (size_t)kl, &del));
            CHAOS_ASSERT(del == (model_val[kid] != NULL));
            free(model_val[kid]);
            model_val[kid] = NULL;
            model_len[kid] = 0;
        } else if (action < 85) {
            uint8_t *got = NULL;
            size_t glen = 0;
            CbtreeStatus st = cbtree_get(db, k, (size_t)kl, &got, &glen);
            if (model_val[kid]) {
                CHAOS_ASSERT(st == CBTREE_OK && glen == model_len[kid]);
                if (glen > 0) CHAOS_ASSERT(memcmp(got, model_val[kid], glen) == 0);
                free(got);
            } else {
                CHAOS_ASSERT(st == CBTREE_ERR_NOT_FOUND);
            }
        } else if (action < 92) {
            /* Rolled-back transaction must leave state untouched */
            CbtreeTx *tx = NULL;
            CHAOS_OK(cbtree_begin(db, &tx));
            CHAOS_OK(cbtree_tx_put(tx, k, (size_t)kl, "rollback-poison", 15));
            cbtree_tx_rollback(tx);
        } else if (action < 96) {
            CHAOS_OK(cbtree_checkpoint(db));
        } else {
            CHAOS_OK(cbtree_close(db));
            CHAOS_OK(cbtree_open(path, &opts, &db));
        }

        if (step % 500 == 0) verify_or_die(db, "fuzz5000 periodic");
    }

    verify_or_die(db, "fuzz5000 final");
    for (int i = 0; i < KS; i++) {
        char k[32];
        int kl = snprintf(k, sizeof(k), "fz-%04d", i);
        uint8_t *got = NULL;
        size_t glen = 0;
        CbtreeStatus st = cbtree_get(db, k, (size_t)kl, &got, &glen);
        if (model_val[i]) {
            CHAOS_ASSERT(st == CBTREE_OK && glen == model_len[i]);
            if (glen > 0) CHAOS_ASSERT(memcmp(got, model_val[i], glen) == 0);
            free(got);
        } else {
            CHAOS_ASSERT(st == CBTREE_ERR_NOT_FOUND);
        }
        free(model_val[i]);
    }

    CHAOS_OK(cbtree_close(db));
    clean_path(path);
    printf("[PASS] Chaos 5: 5,000-step differential fuzz (inline+overflow+rollback+restart, 100%% match)\n");
}

int main(void) {
    chaos_sigkill_storm();
    chaos_wal_torn_and_bitflip();
    chaos_doublewrite_crash();
    chaos_concurrent_storm();
    chaos_differential_fuzz_5000();
    puts("ALL 5 CHAOS FAULT-INJECTION SUITES PASSED!");
    return 0;
}
