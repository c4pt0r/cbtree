#include "cbtree.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    if (va < vb) return -1;
    if (va > vb) return 1;
    return 0;
}

static double current_rss_mb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return (double)ru.ru_maxrss / 1024.0;
}

static void print_percentiles(const char *label, uint64_t *samples, size_t n, double total_sec, size_t total_ops) {
    qsort(samples, n, sizeof(uint64_t), cmp_u64);
    uint64_t p50 = samples[(size_t)((double)n * 0.50)];
    uint64_t p95 = samples[(size_t)((double)n * 0.95)];
    uint64_t p99 = samples[(size_t)((double)n * 0.99)];
    uint64_t p999 = samples[(size_t)((double)n * 0.999)];
    printf("  %-34s %10.0f ops/s | avg %7.1f ns | p50 %5llu | p95 %5llu | p99 %6llu | p99.9 %6llu ns\n",
           label, (double)total_ops / total_sec, total_sec * 1e9 / (double)total_ops,
           (unsigned long long)p50, (unsigned long long)p95,
           (unsigned long long)p99, (unsigned long long)p999);
}

typedef struct {
    size_t count;
    uint64_t chk;
} ScanCtx;

static bool scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    ScanCtx *c = (ScanCtx *)ud;
    c->count++;
    if (kl > 0) c->chk += k[0];
    if (vl > 0) c->chk += v[0];
    return true;
}

typedef struct {
    CbtreeDB *db;
    char (*keys)[20];
    int N;
    int ops;
    int tid;
    uint64_t sink;
} MtReadArg;

static void *mt_read_worker(void *arg) {
    MtReadArg *a = (MtReadArg *)arg;
    uint64_t s = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(a->tid + 1) * 0xBF58476D1CE4E5B9ULL;
    char vbuf[256];
    uint64_t sink = 0;
    for (int i = 0; i < a->ops; i++) {
        int idx = (int)(xorshift64(&s) % (uint64_t)a->N);
        size_t vlen = 0;
        if (cbtree_get_into(a->db, a->keys[idx], 20, vbuf, sizeof(vbuf), &vlen) != CBTREE_OK) {
            fprintf(stderr, "mt_read_worker: get failed\n");
            exit(1);
        }
        sink += (uint8_t)vbuf[0] + vlen;
    }
    a->sink = sink;
    return NULL;
}

typedef struct {
    CbtreeDB *db;
    char (*keys)[20];
    int N;
    int tid;
    _Atomic int *stop;
    _Atomic uint64_t *ops_done;
    uint64_t sink;
} MixReaderArg;

static void *mix_reader_worker(void *arg) {
    MixReaderArg *a = (MixReaderArg *)arg;
    uint64_t s = 0x123456789ABCDEFULL ^ (uint64_t)(a->tid + 1) * 0x94D049BB133111EBULL;
    char vbuf[256];
    uint64_t done = 0, sink = 0;
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        for (int b = 0; b < 64; b++) {
            int idx = (int)(xorshift64(&s) % (uint64_t)a->N);
            size_t vlen = 0;
            CbtreeStatus st = cbtree_get_into(a->db, a->keys[idx], 20, vbuf, sizeof(vbuf), &vlen);
            if (st == CBTREE_OK) sink += (uint8_t)vbuf[0] + vlen;
            done++;
        }
    }
    atomic_fetch_add_explicit(a->ops_done, done, memory_order_relaxed);
    a->sink = sink;
    return NULL;
}

typedef struct {
    CbtreeDB *db;
    char (*keys)[20];
    uint8_t *val;
    int val_size;
    int N;
    int ops;
    int tid;
} MtWriteArg;

static void *mt_write_worker(void *arg) {
    MtWriteArg *a = (MtWriteArg *)arg;
    uint64_t s = 0xCAFEBABE12345678ULL ^ (uint64_t)(a->tid + 1) * 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < a->ops; i++) {
        int idx = (int)(xorshift64(&s) % (uint64_t)a->N);
        if (cbtree_put(a->db, a->keys[idx], 20, a->val, (size_t)a->val_size) != CBTREE_OK) {
            fprintf(stderr, "mt_write_worker: put failed\n");
            exit(1);
        }
    }
    return NULL;
}

static void print_help(void) {
    puts("Usage: bench_suite [options]\n"
         "  --keys <N>                Number of keys (default 200000)\n"
         "  --ops <M>                 Read ops per thread (default 400000)\n"
         "  --threads <T>             Max concurrent threads (default 8)\n"
         "  --page-size <bytes>       Page size (default 4096)\n"
         "  --cache-size <pages>      LRU cache size in pages (default 16384)\n"
         "  --val-size <bytes>        Value size in bytes (default 32)\n"
         "  --underflow-divisor <2..16> Underflow divisor (default 4)\n"
         "  --no-swizzle              Disable pointer swizzling\n"
         "  --no-fast-put             Disable CoW fast-path put\n"
         "  --sync                    Enable fsync on every commit (default disabled)\n");
}

int main(int argc, char **argv) {
    int N = 200000;
    int ops = 400000;
    int max_threads = 8;
    int val_size = 32;
    CbtreeOptions opts = {
        .page_size = 4096,
        .cache_size = 16384,
        .auto_checkpoint_frames = 200000,
        .disable_sync = true,
        .underflow_divisor = 4,
    };

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--keys") == 0 && i + 1 < argc) N = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ops") == 0 && i + 1 < argc) ops = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) max_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--page-size") == 0 && i + 1 < argc) opts.page_size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--cache-size") == 0 && i + 1 < argc) opts.cache_size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--val-size") == 0 && i + 1 < argc) val_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--underflow-divisor") == 0 && i + 1 < argc) opts.underflow_divisor = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-swizzle") == 0) opts.disable_pointer_swizzling = true;
        else if (strcmp(argv[i], "--no-fast-put") == 0) opts.disable_fast_put = true;
        else if (strcmp(argv[i], "--wal-prealloc") == 0 && i + 1 < argc) opts.wal_prealloc_bytes = (uint32_t)atoi(argv[++i]) * 1024U * 1024U;
        else if (strcmp(argv[i], "--no-mmap") == 0) opts.disable_mmap = true;
        else if (strcmp(argv[i], "--sync") == 0) opts.disable_sync = false;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_help(); return 0; }
        else { fprintf(stderr, "Unknown option: %s\n", argv[i]); print_help(); return 2; }
    }
    if (max_threads < 1) max_threads = 1;
    if (max_threads > 32) max_threads = 32;
    if (val_size < 8) val_size = 8;
    if (val_size > 200) val_size = 200;

    printf("==================================================================================\n");
    printf("cbtree Benchmark Suite | keys=%d | ops/th=%d | max_threads=%d | page=%uB | cache=%u pages | sync=%s | swizzle=%s\n",
           N, ops, max_threads, opts.page_size, opts.cache_size,
           opts.disable_sync ? "off" : "on",
           opts.disable_pointer_swizzling ? "off" : "on");
    printf("==================================================================================\n");

    const char *path = "/tmp/opencode/btree_suite.db";
    char wal[256];
    snprintf(wal, sizeof(wal), "%s.wal", path);
    unlink(path);
    unlink(wal);

    /* Pre-generate 20B hashed keys */
    char (*keys)[20] = malloc((size_t)N * 20);
    uint8_t *val = malloc((size_t)val_size);
    memset(val, 'V', (size_t)val_size);
    uint64_t seed = 42;
    for (int i = 0; i < N; i++) {
        uint64_t h1 = xorshift64(&seed);
        uint64_t h2 = xorshift64(&seed);
        snprintf(keys[i], 20, "%016llx%03x", (unsigned long long)h1, (unsigned)(h2 & 0xFFF));
    }

    CbtreeDB *db = NULL;
    if (cbtree_open(path, &opts, &db) != CBTREE_OK) { fprintf(stderr, "cbtree_open failed\n"); return 1; }

    /* 1. Logical-WAL Durable Batch Load (10k/batch, each batch fdatasync'd when --sync) */
    const void **kptrs = malloc((size_t)N * sizeof(void *));
    const void **vptrs = malloc((size_t)N * sizeof(void *));
    size_t *klens = malloc((size_t)N * sizeof(size_t));
    size_t *vlens = malloc((size_t)N * sizeof(size_t));
    for (int i = 0; i < N; i++) {
        kptrs[i] = keys[i];
        vptrs[i] = val;
        klens[i] = 20;
        vlens[i] = (size_t)val_size;
    }
    double t0 = now_sec();
    const int batch_sz = 50000;
    for (int base = 0; base < N; base += batch_sz) {
        size_t cnt = (size_t)(base + batch_sz < N ? batch_sz : N - base);
        if (cbtree_put_batch(db, kptrs + base, klens + base, vptrs + base, vlens + base, cnt) != CBTREE_OK) {
            fprintf(stderr, "cbtree_put_batch failed\n");
            return 1;
        }
    }
    double t1 = now_sec();
    free(kptrs); free(vptrs); free(klens); free(vlens);
    cbtree_checkpoint(db);

    CbtreeStats st;
    cbtree_stats(db, &st);
    printf("[1] Logical Batch Load (50k/b, %d keys): %10.0f ops/s | avg %7.1f ns | height=%d | db=%.1f MB | RSS=%.1f MB\n",
           N, N / (t1 - t0), (t1 - t0) * 1e9 / N, st.tree_height,
           (double)st.db_file_bytes / (1024.0 * 1024.0), current_rss_mb());

    /* Warm up swizzled pointers */
    {
        char vbuf[256];
        uint64_t ws = 999;
        for (int i = 0; i < N; i++) {
            int idx = (int)(xorshift64(&ws) % (uint64_t)N);
            size_t vl = 0;
            (void)cbtree_get_into(db, keys[idx], 20, vbuf, sizeof(vbuf), &vl);
        }
    }

    /* 2. Single-Thread Random GetInto + Tail Latency Percentiles */
    size_t sample_n = (size_t)ops;
    uint64_t *lat = malloc(sample_n * sizeof(uint64_t));
    char vbuf[256];
    uint64_t sink = 0;
    uint64_t gs = 1337;
    t0 = now_sec();
    for (int i = 0; i < ops; i++) {
        int idx = (int)(xorshift64(&gs) % (uint64_t)N);
        size_t vl = 0;
        uint64_t s0 = now_ns();
        if (cbtree_get_into(db, keys[idx], 20, vbuf, sizeof(vbuf), &vl) != CBTREE_OK) {
            fprintf(stderr, "get failed\n"); return 1;
        }
        lat[i] = now_ns() - s0;
        sink += (uint8_t)vbuf[0] + vl;
    }
    t1 = now_sec();
    printf("[2] Single-Thread Random GetInto (sink=%llu):\n", (unsigned long long)sink);
    print_percentiles("Random GetInto (1 thread)", lat, sample_n, t1 - t0, (size_t)ops);

    /* 3. Multi-Thread Random GetInto Scaling */
    printf("[3] Multi-Thread Random GetInto Scaling:\n");
    int thread_counts[] = {1, 4, 8, 16};
    for (size_t ti = 0; ti < sizeof(thread_counts) / sizeof(thread_counts[0]); ti++) {
        int tc = thread_counts[ti];
        if (tc > max_threads) continue;
        pthread_t th[32];
        MtReadArg args[32];
        double mt0 = now_sec();
        for (int i = 0; i < tc; i++) {
            args[i] = (MtReadArg){.db = db, .keys = keys, .N = N, .ops = ops, .tid = i};
            pthread_create(&th[i], NULL, mt_read_worker, &args[i]);
        }
        uint64_t msink = 0;
        for (int i = 0; i < tc; i++) {
            pthread_join(th[i], NULL);
            msink += args[i].sink;
        }
        double mt1 = now_sec();
        double tot = (double)tc * (double)ops;
        printf("  %-34s %10.0f ops/s | eff %7.1f ns/op (%.2fM ops, sink=%llu)\n",
               tc == 1 ? "1 thread" : (tc == 4 ? "4 threads" : (tc == 8 ? "8 threads" : "16 threads")),
               tot / (mt1 - mt0), (mt1 - mt0) * 1e9 / tot, tot / 1e6, (unsigned long long)msink);
    }

    /* 4. Full Scan & Bounded 64-Key Range Scan */
    ScanCtx sc = {0};
    t0 = now_sec();
    cbtree_scan(db, NULL, 0, NULL, 0, 0, scan_cb, &sc);
    t1 = now_sec();
    printf("[4] Full Scan (%zu keys):         %10.0f keys/s | avg %6.2f ns/key\n",
           sc.count, (double)sc.count / (t1 - t0), (t1 - t0) * 1e9 / (double)sc.count);

    const int range_ops = 50000;
    t0 = now_sec();
    uint64_t rs = 777;
    size_t rtotal = 0;
    for (int i = 0; i < range_ops; i++) {
        int idx = (int)(xorshift64(&rs) % (uint64_t)N);
        ScanCtx rc = {0};
        cbtree_scan(db, keys[idx], 20, NULL, 0, 64, scan_cb, &rc);
        rtotal += rc.count;
    }
    t1 = now_sec();
    printf("    Bounded Range64 (%d scans):  %10.0f scans/s | avg %6.1f ns/scan (avg %.1f keys)\n",
           range_ops, range_ops / (t1 - t0), (t1 - t0) * 1e9 / range_ops, (double)rtotal / range_ops);

    /* 5. Single-Op Random Put (WAL + PCLMULQDQ CRC32) + Tail Latency */
    const int put_ops = opts.disable_sync ? 30000 : 1000;
    uint64_t *put_lat = malloc((size_t)put_ops * sizeof(uint64_t));
    uint64_t ps = 5555;
    t0 = now_sec();
    for (int i = 0; i < put_ops; i++) {
        int idx = (int)(xorshift64(&ps) % (uint64_t)N);
        uint64_t s0 = now_ns();
        if (cbtree_put(db, keys[idx], 20, val, (size_t)val_size) != CBTREE_OK) {
            fprintf(stderr, "random put failed\n"); return 1;
        }
        put_lat[i] = now_ns() - s0;
    }
    t1 = now_sec();
    printf("[5] Single-Op Random Put (WAL, %d ops):\n", put_ops);
    print_percentiles("Random Put (with WAL)", put_lat, (size_t)put_ops, t1 - t0, (size_t)put_ops);
    free(put_lat);

    /* 5b. Multi-Thread Group-Commit Random Put */
    if (max_threads >= 2) {
        int wt = max_threads;
        int w_per_th = opts.disable_sync ? 4000 : 250;
        pthread_t wth[32];
        MtWriteArg wargs[32];
        double gt0 = now_sec();
        for (int i = 0; i < wt; i++) {
            wargs[i] = (MtWriteArg){
                .db = db, .keys = keys, .val = val, .val_size = val_size,
                .N = N, .ops = w_per_th, .tid = i,
            };
            pthread_create(&wth[i], NULL, mt_write_worker, &wargs[i]);
        }
        for (int i = 0; i < wt; i++) pthread_join(wth[i], NULL);
        double gt1 = now_sec();
        double tot_w = (double)wt * (double)w_per_th;
        printf("[5b] Group-Commit Put (%2d threads): %10.0f ops/s | eff %7.1f us/op (%d ops, sync=%s)\n",
               wt, tot_w / (gt1 - gt0), (gt1 - gt0) * 1e6 / tot_w, (int)tot_w,
               opts.disable_sync ? "off" : "on");
    }

    /* 6. Concurrent Mixed Workload ((max_threads-1) Readers + 1 Writer) */
    if (max_threads >= 2) {
        int nreaders = max_threads - 1;
        const int wops = opts.disable_sync ? 20000 : 500;
        _Atomic int stop = 0;
        _Atomic uint64_t rdone = 0;
        pthread_t rth[32];
        MixReaderArg rargs[32];

        double mx0 = now_sec();
        for (int i = 0; i < nreaders; i++) {
            rargs[i] = (MixReaderArg){.db = db, .keys = keys, .N = N, .tid = i, .stop = &stop, .ops_done = &rdone};
            pthread_create(&rth[i], NULL, mix_reader_worker, &rargs[i]);
        }
        uint64_t ws = 8888;
        for (int i = 0; i < wops; i++) {
            int idx = (int)(xorshift64(&ws) % (uint64_t)N);
            if (cbtree_put(db, keys[idx], 20, val, (size_t)val_size) != CBTREE_OK) {
                fprintf(stderr, "mix write failed\n"); return 1;
            }
        }
        atomic_store_explicit(&stop, 1, memory_order_release);
        for (int i = 0; i < nreaders; i++) pthread_join(rth[i], NULL);
        double mx1 = now_sec();
        uint64_t total_reads = atomic_load(&rdone);
        printf("[6] Concurrent Mixed (%dR + 1W):    Reads %10.0f ops/s | Writes %8.0f ops/s (%.3fs)\n",
               nreaders, (double)total_reads / (mx1 - mx0), (double)wops / (mx1 - mx0), mx1 - mx0);
    }

    /* 7. Large Value Overflow Pages (4 KB values) */
    {
        const int ovf_n = 2000;
        uint8_t big[4096];
        memset(big, 'O', sizeof(big));
        t0 = now_sec();
        for (int i = 0; i < ovf_n; i++) {
            char k[32];
            int kl = snprintf(k, sizeof(k), "ovf-bench-%06d", i);
            big[0] = (uint8_t)(i & 0xFF);
            if (cbtree_put(db, k, (size_t)kl, big, sizeof(big)) != CBTREE_OK) {
                fprintf(stderr, "ovf put fail\n"); return 1;
            }
        }
        t1 = now_sec();
        double w_sec = t1 - t0;

        uint8_t out_big[4096];
        t0 = now_sec();
        uint64_t os = 31415;
        uint64_t osink = 0;
        for (int i = 0; i < ovf_n * 5; i++) {
            char k[32];
            int kl = snprintf(k, sizeof(k), "ovf-bench-%06d", (int)(xorshift64(&os) % (uint64_t)ovf_n));
            size_t olen = 0;
            if (cbtree_get_into(db, k, (size_t)kl, out_big, sizeof(out_big), &olen) != CBTREE_OK || olen != sizeof(big)) {
                fprintf(stderr, "ovf get fail\n"); return 1;
            }
            osink += out_big[0];
        }
        t1 = now_sec();
        printf("[7] Overflow 4KB Values:            Put %8.0f ops/s (%6.1f us) | Get %8.0f ops/s (%5.1f us) (sink=%llu)\n",
               ovf_n / w_sec, w_sec * 1e6 / ovf_n,
               (ovf_n * 5) / (t1 - t0), (t1 - t0) * 1e6 / (ovf_n * 5), (unsigned long long)osink);
    }

    printf("==================================================================================\n");
    cbtree_close(db);
    free(lat);
    free(val);
    free(keys);
    unlink(path);
    unlink(wal);
    return 0;
}
