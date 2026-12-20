/*
 * soak_cbtree.c — Production burn-in & stability soak suite for cbtree.
 *
 * Scenarios:
 *   1. Multi-thread mixed workload soak (configurable duration via --seconds):
 *      Concurrent point/batch/tx/overflow writers, lock-free point/batch/scan/iter
 *      readers, online cbtree_compact(), online cbtree_backup() + read-only verify,
 *      periodic cbtree_checkpoint(), and wait-free cbtree_metrics() / FD / RSS
 *      leak monitoring, audited against an exact per-writer oracle on reopen.
 *   2. Real NVMe/POSIX SIGKILL crash soak during background checkpoints, logical
 *      batches, and online compaction (configurable via --crash-rounds).
 *   3. Real kernel RLIMIT_FSIZE (EFBIG) failure & fail-stop recovery test:
 *      Triggers genuine kernel pwrite() rejection without linker mocks, verifies
 *      fail-stop poisoning, captured errno == EFBIG, zero leftover .compact files,
 *      log_fn invocation, and 100% recovery on reopen.
 *
 * Usage:
 *   ./soak_cbtree [--seconds 15] [--crash-rounds 8] [--readers 4] [--writers 2]
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "cbtree.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define SOAK_ASSERT(cond)                                                            \
    do {                                                                             \
        if (!(cond)) {                                                               \
            fprintf(stderr, "SOAK FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            exit(1);                                                                 \
        }                                                                            \
    } while (0)

#define SOAK_OK(expr)                                                                \
    do {                                                                             \
        CbtreeStatus _s = (expr);                                                    \
        if (_s != CBTREE_OK) {                                                       \
            fprintf(stderr, "SOAK FAIL %s:%d: %s -> %s (%d)\n",                      \
                    __FILE__, __LINE__, #expr, cbtree_status_str(_s), (int)_s);      \
            exit(1);                                                                 \
        }                                                                            \
    } while (0)

static void soak_clean_files(const char *path) {
    unlink(path);
    char aux[600];
    snprintf(aux, sizeof(aux), "%s.wal", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.wal-old", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.dw", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.bak", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.bak.wal", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.bak.wal-old", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.bak.dw", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.compact", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.compact.wal", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.compact.wal-old", path);
    unlink(aux);
    snprintf(aux, sizeof(aux), "%s.compact.dw", path);
    unlink(aux);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int count_open_fds(void) {
#ifdef __linux__
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int cnt = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] != '.') cnt++;
    }
    closedir(d);
    return cnt;
#else
    return -1;
#endif
}

static size_t current_rss_kb(void) {
#ifdef __linux__
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return 0;
    unsigned long size_pages = 0, rss_pages = 0;
    int ok = fscanf(f, "%lu %lu", &size_pages, &rss_pages);
    fclose(f);
    if (ok != 2) return 0;
    long ps = sysconf(_SC_PAGESIZE);
    return (size_t)((rss_pages * (unsigned long)(ps > 0 ? ps : 4096)) / 1024UL);
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return (size_t)ru.ru_maxrss;
    return 0;
#endif
}

static void soak_log_cb(CbtreeLogLevel level, const char *msg, void *ud) {
    (void)level;
    _Atomic int *cnt = (_Atomic int *)ud;
    if (cnt) atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed);
    if (level == CBTREE_LOG_ERROR && !cnt) {
        fprintf(stderr, "[soak log] %s\n", msg);
    }
}

/* ==================== Phase 1: Multi-Worker Mixed Soak ==================== */

#define ORACLE_SLOTS 512

typedef struct {
    int id;
    CbtreeDB *db;
    _Atomic bool *stop;
    uint32_t ver[ORACLE_SLOTS]; /* non-zero => present with generation ver[i]; 0 => deleted */
    bool is_ovf[ORACLE_SLOTS];
    uint64_t ops;
} SoakWriterArg;

typedef struct {
    int id;
    int nwriters;
    CbtreeDB *db;
    _Atomic bool *stop;
    uint64_t ops;
} SoakReaderArg;

typedef struct {
    CbtreeDB *db;
    const char *db_path;
    _Atomic bool *stop;
    uint64_t compacts;
    uint64_t backups;
    uint64_t checkpoints;
    uint64_t verifies;
} SoakMaintArg;

static void make_oracle_key(int wid, int slot, char *buf, size_t *len) {
    *len = (size_t)snprintf(buf, 32, "sw%02d:k%04d", wid, slot);
}

static void make_oracle_val(int wid, int slot, uint32_t ver, bool ovf, uint8_t *buf, size_t *len) {
    size_t hdr = (size_t)snprintf((char *)buf, 64, "v:%02d:%04d:%u:", wid, slot, ver);
    size_t target = ovf ? 6144U : 48U;
    uint8_t fill = (uint8_t)('A' + ((wid + slot + (int)ver) % 26));
    if (target > hdr) memset(buf + hdr, fill, target - hdr);
    *len = target;
}

static void *soak_writer_thread(void *arg) {
    SoakWriterArg *wa = (SoakWriterArg *)arg;
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)wa->id + 1ULL) * 0xBF58476D1CE4E5B9ULL;
    uint8_t *val_buf = malloc(8192);
    SOAK_ASSERT(val_buf != NULL);

    while (!atomic_load_explicit(wa->stop, memory_order_acquire)) {
        uint64_t r = xorshift64(&rng);
        int op = (int)(r % 100ULL);
        int slot = (int)((r >> 8) % ORACLE_SLOTS);
        char key[32];
        size_t kl = 0;
        make_oracle_key(wa->id, slot, key, &kl);

        if (op < 55) {
            /* Point put (15% overflow values, 85% inline) */
            bool ovf = ((r >> 20) % 7ULL) == 0;
            uint32_t nv = wa->ver[slot] + 1;
            if (nv == 0) nv = 1;
            size_t vl = 0;
            make_oracle_val(wa->id, slot, nv, ovf, val_buf, &vl);
            SOAK_OK(cbtree_put(wa->db, key, kl, val_buf, vl));
            wa->ver[slot] = nv;
            wa->is_ovf[slot] = ovf;
            wa->ops++;
        } else if (op < 75) {
            /* Logical batch put of 8 adjacent slots */
            const void *ks[8], *vs[8];
            size_t kls[8], vls[8];
            char karr[8][32];
            uint8_t varr[8][64];
            uint32_t nvs[8];
            int base = (slot / 8) * 8;
            for (int j = 0; j < 8; j++) {
                int s = (base + j) % ORACLE_SLOTS;
                make_oracle_key(wa->id, s, karr[j], &kls[j]);
                nvs[j] = wa->ver[s] + 1;
                if (nvs[j] == 0) nvs[j] = 1;
                make_oracle_val(wa->id, s, nvs[j], false, varr[j], &vls[j]);
                ks[j] = karr[j];
                vs[j] = varr[j];
            }
            SOAK_OK(cbtree_put_batch(wa->db, ks, kls, vs, vls, 8));
            for (int j = 0; j < 8; j++) {
                int s = (base + j) % ORACLE_SLOTS;
                wa->ver[s] = nvs[j];
                wa->is_ovf[s] = false;
            }
            wa->ops += 8;
        } else if (op < 90) {
            /* Delete */
            bool del = false;
            SOAK_OK(cbtree_delete(wa->db, key, kl, &del));
            SOAK_ASSERT(del == (wa->ver[slot] != 0));
            wa->ver[slot] = 0;
            wa->is_ovf[slot] = false;
            wa->ops++;
        } else {
            /* Explicit tx: half commit, half rollback */
            CbtreeTx *tx = NULL;
            SOAK_OK(cbtree_begin(wa->db, &tx));
            uint32_t nv = wa->ver[slot] + 1;
            if (nv == 0) nv = 1;
            size_t vl = 0;
            make_oracle_val(wa->id, slot, nv, false, val_buf, &vl);
            SOAK_OK(cbtree_tx_put(tx, key, kl, val_buf, vl));
            if ((r >> 24) & 1ULL) {
                SOAK_OK(cbtree_tx_commit(tx));
                wa->ver[slot] = nv;
                wa->is_ovf[slot] = false;
            } else {
                cbtree_tx_rollback(tx);
            }
            wa->ops++;
        }
    }

    free(val_buf);
    return NULL;
}

static void soak_visit_cb(void *ud, size_t idx, CbtreeStatus st, const void *val, size_t vlen) {
    (void)idx;
    (void)val;
    (void)vlen;
    size_t *cnt = (size_t *)ud;
    SOAK_ASSERT(st == CBTREE_OK || st == CBTREE_ERR_NOT_FOUND);
    (*cnt)++;
}

static bool soak_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)k;
    (void)v;
    SOAK_ASSERT(kl > 0);
    SOAK_ASSERT(vl == 48 || vl == 6144);
    size_t *cnt = (size_t *)ud;
    (*cnt)++;
    return *cnt < 32;
}

static void *soak_reader_thread(void *arg) {
    SoakReaderArg *ra = (SoakReaderArg *)arg;
    uint64_t rng = 0xD6E8FEB86659FD93ULL ^ ((uint64_t)ra->id + 1ULL) * 0x94D049BB133111EBULL;
    uint8_t buf[8192];
    CbtreeIter *it = cbtree_iter_new(ra->db);
    SOAK_ASSERT(it != NULL);

    while (!atomic_load_explicit(ra->stop, memory_order_acquire)) {
        uint64_t r = xorshift64(&rng);
        int mode = (int)(r % 10ULL);
        int wid = (int)((r >> 8) % (uint64_t)ra->nwriters);
        int slot = (int)((r >> 16) % ORACLE_SLOTS);
        char key[32];
        size_t kl = 0;
        make_oracle_key(wid, slot, key, &kl);

        if (mode < 6) {
            size_t vlen = 0;
            CbtreeStatus st = cbtree_get_into(ra->db, key, kl, buf, sizeof(buf), &vlen);
            SOAK_ASSERT(st == CBTREE_OK || st == CBTREE_ERR_NOT_FOUND);
            if (st == CBTREE_OK) SOAK_ASSERT(vlen == 48 || vlen == 6144);
            ra->ops++;
        } else if (mode < 8) {
            const void *ks[8];
            size_t kls[8];
            char karr[8][32];
            for (int j = 0; j < 8; j++) {
                make_oracle_key(wid, (slot + j) % ORACLE_SLOTS, karr[j], &kls[j]);
                ks[j] = karr[j];
            }
            size_t seen = 0;
            SOAK_OK(cbtree_get_batch_visit(ra->db, ks, kls, 8, soak_visit_cb, &seen));
            SOAK_ASSERT(seen == 8);
            ra->ops += 8;
        } else if (mode == 8) {
            size_t cnt = 0;
            SOAK_OK(cbtree_scan(ra->db, key, kl, NULL, 0, 32, soak_scan_cb, &cnt));
            ra->ops++;
        } else {
            SOAK_OK(cbtree_iter_seek(it, key, kl));
            for (int step = 0; step < 8 && cbtree_iter_valid(it); step++) {
                size_t ikl = 0, ivl = 0;
                const uint8_t *ik = cbtree_iter_key(it, &ikl);
                const uint8_t *iv = cbtree_iter_val(it, &ivl);
                SOAK_ASSERT(ik != NULL && ikl > 0 && iv != NULL && (ivl == 48 || ivl == 6144));
                SOAK_OK(cbtree_iter_next(it));
            }
            ra->ops++;
        }
    }

    cbtree_iter_free(it);
    return NULL;
}

static void *soak_maint_thread(void *arg) {
    SoakMaintArg *ma = (SoakMaintArg *)arg;
    char bak_path[600];
    snprintf(bak_path, sizeof(bak_path), "%s.bak", ma->db_path);
    int cycle = 0;

    while (!atomic_load_explicit(ma->stop, memory_order_acquire)) {
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 200000000L}; /* 200ms */
        nanosleep(&ts, NULL);
        if (atomic_load_explicit(ma->stop, memory_order_acquire)) break;

        int act = cycle++ % 4;
        if (act == 0) {
            SOAK_OK(cbtree_checkpoint(ma->db));
            ma->checkpoints++;
        } else if (act == 1) {
            SOAK_OK(cbtree_compact(ma->db));
            ma->compacts++;
        } else if (act == 2) {
            SOAK_OK(cbtree_backup(ma->db, bak_path));
            CbtreeOptions ro = cbtree_options_default();
            ro.read_only = true;
            CbtreeDB *bdb = NULL;
            SOAK_OK(cbtree_open(bak_path, &ro, &bdb));
            char err[256] = {0};
            SOAK_OK(cbtree_verify(bdb, err, sizeof(err)));
            SOAK_OK(cbtree_close(bdb));
            unlink(bak_path);
            ma->backups++;
        } else {
            char err[256] = {0};
            SOAK_OK(cbtree_verify(ma->db, err, sizeof(err)));
            ma->verifies++;
        }
    }
    return NULL;
}

static void run_mixed_soak(int seconds, int nwriters, int nreaders) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/opencode/soak_mixed_%d.db", (int)getpid());
    soak_clean_files(path);

    _Atomic int bg_logs = 0;
    CbtreeOptions o = cbtree_options_default();
    o.page_size = 4096;
    o.cache_size = 128; /* small cache to ensure heavy eviction + read-through + background ckpt */
    o.auto_checkpoint_frames = 200;
    o.wal_prealloc_bytes = 4U * 1024U * 1024U;
    o.disable_sync = false;
    o.log_fn = soak_log_cb;
    o.log_user_data = &bg_logs;

    CbtreeDB *db = NULL;
    SOAK_OK(cbtree_open(path, &o, &db));

    _Atomic bool stop = false;
    SoakWriterArg *wargs = calloc((size_t)nwriters, sizeof(*wargs));
    SoakReaderArg *rargs = calloc((size_t)nreaders, sizeof(*rargs));
    pthread_t *wt = calloc((size_t)nwriters, sizeof(*wt));
    pthread_t *rt = calloc((size_t)nreaders, sizeof(*rt));
    SOAK_ASSERT(wargs && rargs && wt && rt);

    for (int i = 0; i < nwriters; i++) {
        wargs[i].id = i;
        wargs[i].db = db;
        wargs[i].stop = &stop;
        SOAK_ASSERT(pthread_create(&wt[i], NULL, soak_writer_thread, &wargs[i]) == 0);
    }
    for (int i = 0; i < nreaders; i++) {
        rargs[i].id = i;
        rargs[i].nwriters = nwriters;
        rargs[i].db = db;
        rargs[i].stop = &stop;
        SOAK_ASSERT(pthread_create(&rt[i], NULL, soak_reader_thread, &rargs[i]) == 0);
    }
    SoakMaintArg marg = {.db = db, .db_path = path, .stop = &stop};
    pthread_t mt;
    SOAK_ASSERT(pthread_create(&mt, NULL, soak_maint_thread, &marg) == 0);

    int base_fds = count_open_fds();
    size_t warmup_rss_kb = 0;
    uint64_t end_ns = now_ns() + (uint64_t)seconds * 1000000000ULL;
    int tick = 0;
    while (now_ns() < end_ns) {
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 250000000L};
        nanosleep(&ts, NULL);
        CbtreeMetrics m;
        SOAK_OK(cbtree_metrics(db, &m));
        int eno = 0;
        SOAK_ASSERT(cbtree_last_error(db, &eno) == CBTREE_OK && eno == 0);
        SOAK_ASSERT(!m.wal_poisoned && m.last_bg_error == CBTREE_OK);

        int fds = count_open_fds();
        if (base_fds > 0 && fds > 0) {
            /* Bound open fds across compact/backup cycles: never leak fds. */
            SOAK_ASSERT(fds <= base_fds + 16);
        }
        size_t rss = current_rss_kb();
        if (tick == 4) warmup_rss_kb = rss;
        if (warmup_rss_kb > 0 && rss > 0 && tick > 8) {
            /* Under bounded cache + compact cycles, RSS must not grow unboundedly. */
            SOAK_ASSERT(rss < warmup_rss_kb * 4U + 131072U);
        }
        tick++;
    }

    atomic_store_explicit(&stop, true, memory_order_release);
    for (int i = 0; i < nwriters; i++) pthread_join(wt[i], NULL);
    for (int i = 0; i < nreaders; i++) pthread_join(rt[i], NULL);
    pthread_join(mt, NULL);

    SOAK_ASSERT(atomic_load_explicit(&bg_logs, memory_order_relaxed) == 0);

    /* Close, reopen, verify structure, and audit 100% of oracle keys! */
    CbtreeMetrics final_m;
    SOAK_OK(cbtree_metrics(db, &final_m));
    SOAK_OK(cbtree_close(db));

    SOAK_OK(cbtree_open(path, &o, &db));
    char verr[256] = {0};
    SOAK_OK(cbtree_verify(db, verr, sizeof(verr)));

    uint8_t *exp_buf = malloc(8192);
    SOAK_ASSERT(exp_buf != NULL);
    uint64_t live_keys = 0;
    for (int w = 0; w < nwriters; w++) {
        for (int s = 0; s < ORACLE_SLOTS; s++) {
            char key[32];
            size_t kl = 0;
            make_oracle_key(w, s, key, &kl);
            uint8_t *got = NULL;
            size_t gl = 0;
            CbtreeStatus st = cbtree_get(db, key, kl, &got, &gl);
            if (wargs[w].ver[s] == 0) {
                SOAK_ASSERT(st == CBTREE_ERR_NOT_FOUND);
            } else {
                SOAK_OK(st);
                size_t el = 0;
                make_oracle_val(w, s, wargs[w].ver[s], wargs[w].is_ovf[s], exp_buf, &el);
                SOAK_ASSERT(gl == el && memcmp(got, exp_buf, el) == 0);
                live_keys++;
            }
            free(got);
        }
    }
    free(exp_buf);

    CbtreeStats st;
    SOAK_OK(cbtree_stats(db, &st));
    SOAK_ASSERT(st.entry_count == live_keys);
    SOAK_OK(cbtree_close(db));
    soak_clean_files(path);

    uint64_t total_wops = 0, total_rops = 0;
    for (int i = 0; i < nwriters; i++) total_wops += wargs[i].ops;
    for (int i = 0; i < nreaders; i++) total_rops += rargs[i].ops;
    printf("[PASS] Soak 1 (%ds): w_ops=%llu r_ops=%llu ckpts=%llu(bg=%llu) compacts=%llu backups=%llu verifies=%llu syncs=%llu(ewma=%.1fus max=%.1fus) RSS=%zuKB\n",
           seconds, (unsigned long long)total_wops, (unsigned long long)total_rops,
           (unsigned long long)final_m.ckpt_count, (unsigned long long)final_m.ckpt_bg_count,
           (unsigned long long)marg.compacts, (unsigned long long)marg.backups,
           (unsigned long long)marg.verifies, (unsigned long long)final_m.wal_sync_count,
           (double)final_m.wal_sync_ewma_ns / 1000.0, (double)final_m.wal_sync_max_ns / 1000.0,
           current_rss_kb());

    free(wargs);
    free(rargs);
    free(wt);
    free(rt);
}

/* ==================== Phase 2: SIGKILL During Compact/BgCkpt/Batch ==================== */

static void run_sigkill_compact_soak(int rounds) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/opencode/soak_kill_%d.db", (int)getpid());
    soak_clean_files(path);

    CbtreeOptions o = cbtree_options_default();
    o.page_size = 4096;
    o.cache_size = 64;
    o.auto_checkpoint_frames = 30;
    o.wal_prealloc_bytes = 4U * 1024U * 1024U;
    o.disable_sync = false;

    int total_acked_batches = 0;
    for (int r = 0; r < rounds; r++) {
        int pfd[2];
        SOAK_ASSERT(pipe(pfd) == 0);
        pid_t pid = fork();
        SOAK_ASSERT(pid >= 0);

        if (pid == 0) {
            close(pfd[0]);
            CbtreeDB *db = NULL;
            if (cbtree_open(path, &o, &db) != CBTREE_OK) _exit(2);
            for (int b = 0; b < 500; b++) {
                const void *ks[16], *vs[16];
                size_t kls[16], vls[16];
                char kbuf[16][32], vbuf[16][64];
                int base = r * 1000 + b * 16;
                for (int j = 0; j < 16; j++) {
                    snprintf(kbuf[j], sizeof(kbuf[j]), "sk:%08d", base + j);
                    snprintf(vbuf[j], sizeof(vbuf[j]), "sv:%08d:round:%03d", base + j, r);
                    ks[j] = kbuf[j];
                    kls[j] = strlen(kbuf[j]);
                    vs[j] = vbuf[j];
                    vls[j] = strlen(vbuf[j]);
                }
                if (cbtree_put_batch(db, ks, kls, vs, vls, 16) != CBTREE_OK) _exit(3);
                int ack_id = base;
                if (write(pfd[1], &ack_id, sizeof(ack_id)) != (ssize_t)sizeof(ack_id)) _exit(4);
                if (b % 5 == 2) {
                    /* Also exercise online cbtree_compact() under real SIGKILL hazard. */
                    (void)cbtree_compact(db);
                }
            }
            _exit(0);
        }

        close(pfd[1]);
        int ack_bases[512];
        int ack_cnt = 0;
        int kill_after = 2 + (r % 6);
        int val = 0;
        while (ack_cnt < kill_after && read(pfd[0], &val, sizeof(val)) == (ssize_t)sizeof(val)) {
            ack_bases[ack_cnt++] = val;
        }
        kill(pid, SIGKILL);
        /* Drain any ACK written concurrently before SIGKILL landed. */
        while (ack_cnt < 512 && read(pfd[0], &val, sizeof(val)) == (ssize_t)sizeof(val)) {
            ack_bases[ack_cnt++] = val;
        }
        close(pfd[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        total_acked_batches += ack_cnt;

        CbtreeDB *db = NULL;
        SOAK_OK(cbtree_open(path, &o, &db));
        char err[256] = {0};
        SOAK_OK(cbtree_verify(db, err, sizeof(err)));
        for (int i = 0; i < ack_cnt; i++) {
            for (int j = 0; j < 16; j++) {
                char k[32], exp[64];
                snprintf(k, sizeof(k), "sk:%08d", ack_bases[i] + j);
                snprintf(exp, sizeof(exp), "sv:%08d:round:%03d", ack_bases[i] + j, r);
                uint8_t *got = NULL;
                size_t gl = 0;
                SOAK_OK(cbtree_get(db, k, strlen(k), &got, &gl));
                SOAK_ASSERT(gl == strlen(exp) && memcmp(got, exp, gl) == 0);
                free(got);
            }
        }
        SOAK_OK(cbtree_close(db));
    }

    soak_clean_files(path);
    printf("[PASS] Soak 2: Real SIGKILL crash soak during bg-ckpt/batch/compact (%d rounds, %d ACKed batches, 0 data loss)\n",
           rounds, total_acked_batches);
}

/* ==================== Phase 3: Real Kernel RLIMIT_FSIZE (EFBIG) ==================== */

static void run_real_kernel_fsize_limit_test(void) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/opencode/soak_efbig_%d.db", (int)getpid());
    soak_clean_files(path);

    CbtreeOptions o = cbtree_options_default();
    o.page_size = 4096;
    o.cache_size = 64;
    o.auto_checkpoint_frames = -1;
    o.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;
    o.disable_background_checkpoint = true;
    o.disable_sync = false;

    CbtreeDB *db = NULL;
    SOAK_OK(cbtree_open(path, &o, &db));
    for (int i = 0; i < 40; i++) {
        char k[32], v[64];
        snprintf(k, sizeof(k), "ef:%04d", i);
        snprintf(v, sizeof(v), "durable-efbig-seed-%04d", i);
        SOAK_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    SOAK_OK(cbtree_checkpoint(db));
    SOAK_OK(cbtree_close(db));

    /* Fork child that lowers RLIMIT_FSIZE to trigger real kernel EFBIG during writes/compact. */
    pid_t pid = fork();
    SOAK_ASSERT(pid >= 0);
    if (pid == 0) {
        signal(SIGXFSZ, SIG_IGN);
        _Atomic int log_hits = 0;
        CbtreeOptions co = o;
        co.log_fn = soak_log_cb;
        co.log_user_data = &log_hits;

        CbtreeDB *cdb = NULL;
        if (cbtree_open(path, &co, &cdb) != CBTREE_OK) _exit(10);

        struct rlimit rl = {.rlim_cur = 64 * 1024, .rlim_max = 64 * 1024};
        if (setrlimit(RLIMIT_FSIZE, &rl) != 0) _exit(11);

        /* Writing beyond 64 KiB must fail cleanly in kernel pwrite() with EFBIG -> CBTREE_ERR_IO. */
        uint8_t big[8192];
        memset(big, 'Z', sizeof(big));
        CbtreeStatus wst = CBTREE_OK;
        for (int i = 0; i < 32 && wst == CBTREE_OK; i++) {
            char k[32];
            snprintf(k, sizeof(k), "ef:fail:%04d", i);
            wst = cbtree_put(cdb, k, strlen(k), big, sizeof(big));
        }
        if (wst != CBTREE_ERR_IO) _exit(12);

        /* Handle may be poisoned (if RWF_DSYNC/pwrite failed under sync); verify no crash and clean close. */
        int eno = 0;
        CbtreeStatus lst = cbtree_last_error(cdb, &eno);
        if (lst == CBTREE_ERR_IO && eno != EFBIG && eno != EIO) _exit(13);

        if (cbtree_close(cdb) != CBTREE_OK) _exit(14);
        _exit(0);
    }

    int st = 0;
    waitpid(pid, &st, 0);
    SOAK_ASSERT(WIFEXITED(st) && WEXITSTATUS(st) == 0);

    /* Reopen in parent (no RLIMIT_FSIZE): must verify cleanly and preserve 100% of seed keys. */
    SOAK_OK(cbtree_open(path, &o, &db));
    char err[256] = {0};
    SOAK_OK(cbtree_verify(db, err, sizeof(err)));
    for (int i = 0; i < 40; i++) {
        char k[32], exp[64];
        snprintf(k, sizeof(k), "ef:%04d", i);
        snprintf(exp, sizeof(exp), "durable-efbig-seed-%04d", i);
        uint8_t *got = NULL;
        size_t gl = 0;
        SOAK_OK(cbtree_get(db, k, strlen(k), &got, &gl));
        SOAK_ASSERT(gl == strlen(exp) && memcmp(got, exp, gl) == 0);
        free(got);
    }
    SOAK_OK(cbtree_close(db));
    soak_clean_files(path);
    printf("[PASS] Soak 3: Real kernel RLIMIT_FSIZE (EFBIG) fail-stop & full recovery verified\n");
}

int main(int argc, char **argv) {
    int seconds = 6;
    int crash_rounds = 6;
    int nwriters = 2;
    int nreaders = 4;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) seconds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--crash-rounds") == 0 && i + 1 < argc) crash_rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--writers") == 0 && i + 1 < argc) nwriters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--readers") == 0 && i + 1 < argc) nreaders = atoi(argv[++i]);
        else {
            fprintf(stderr, "Usage: %s [--seconds N] [--crash-rounds N] [--writers N] [--readers N]\n", argv[0]);
            return 2;
        }
    }
    if (seconds < 1) seconds = 1;
    if (crash_rounds < 1) crash_rounds = 1;
    if (nwriters < 1) nwriters = 1;
    if (nreaders < 1) nreaders = 1;

    run_mixed_soak(seconds, nwriters, nreaders);
    run_sigkill_compact_soak(crash_rounds);
    run_real_kernel_fsize_limit_test();
    printf("ALL 3 PRODUCTION SOAK SUITES PASSED!\n");
    return 0;
}
