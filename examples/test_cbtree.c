#include "cbtree.h"

#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    unsigned count;
    unsigned waiting;
    unsigned gen;
} pthread_barrier_t;
static int pthread_barrier_init(pthread_barrier_t *b, const void *attr, unsigned count) {
    (void)attr;
    if (count == 0) return -1;
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->count = count;
    b->waiting = 0;
    b->gen = 0;
    return 0;
}
static int pthread_barrier_wait(pthread_barrier_t *b) {
    pthread_mutex_lock(&b->mu);
    unsigned g = b->gen;
    if (++b->waiting == b->count) {
        b->waiting = 0;
        b->gen++;
        pthread_cond_broadcast(&b->cv);
        pthread_mutex_unlock(&b->mu);
        return 1;
    }
    while (b->gen == g) pthread_cond_wait(&b->cv, &b->mu);
    pthread_mutex_unlock(&b->mu);
    return 0;
}
static int pthread_barrier_destroy(pthread_barrier_t *b) {
    pthread_cond_destroy(&b->cv);
    pthread_mutex_destroy(&b->mu);
    return 0;
}
#endif

static void test_put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU); p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU); p[3] = (uint8_t)((v >> 24) & 0xFFU);
}
static void test_put_u64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFULL);
}
static ssize_t test_pread_full(int fd, void *buf, size_t count, off_t off) {
    uint8_t *p = (uint8_t *)buf; size_t tot = 0;
    while (tot < count) {
        ssize_t n = pread(fd, p + tot, count - tot, off + (off_t)tot);
        if (n <= 0) break;
        tot += (size_t)n;
    }
    return (ssize_t)tot;
}
static int test_pwrite_full(int fd, const void *buf, size_t count, off_t off) {
    const uint8_t *p = (const uint8_t *)buf; size_t tot = 0;
    while (tot < count) {
        ssize_t n = pwrite(fd, p + tot, count - tot, off + (off_t)tot);
        if (n <= 0) return -1;
        tot += (size_t)n;
    }
    return 0;
}
#define TEST_WAL_HEADER_SIZE 32U
#define TEST_WAL_FRAME_HEADER_SIZE 48U
#define TEST_WAL_FRAME_MAGIC 0x57414C46U


static int tests_run = 0;

#define ASSERT_OK(expr)                                                               \
    do {                                                                              \
        CbtreeStatus _s = (expr);                                                         \
        if (_s != CBTREE_OK) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s returned %s (%d)\n",                      \
                    __FILE__, __LINE__, #expr, cbtree_status_str(_s), (int)_s);           \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define ASSERT_TRUE(cond)                                                             \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "FAIL %s:%d: condition failed: %s\n",                     \
                    __FILE__, __LINE__, #cond);                                       \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

static void verify_db(CbtreeDB *db, const char *ctx) {
    char detail[256] = {0};
    CbtreeStatus st = cbtree_verify(db, detail, sizeof(detail));
    if (st != CBTREE_OK) {
        fprintf(stderr, "VERIFY FAIL (%s): %s: %s\n", ctx, cbtree_status_str(st), detail);
        exit(1);
    }
}

static void make_temp_db_path(char *out, size_t out_len, const char *name) {
    (void)mkdir("/tmp/opencode", 0755);
    snprintf(out, out_len, "/tmp/opencode/c_btree_test_%d_%s.db", (int)getpid(), name);
    unlink(out);
    char wal[600];
    snprintf(wal, sizeof(wal), "%s.wal", out);
    unlink(wal);
    snprintf(wal, sizeof(wal), "%s.wal-old", out);
    unlink(wal);
}

static void cleanup_db_files(const char *path) {
    unlink(path);
    char wal[600];
    snprintf(wal, sizeof(wal), "%s.wal", path);
    unlink(wal);
    snprintf(wal, sizeof(wal), "%s.wal-old", path);
    unlink(wal);
}

static uint32_t rng_state = 123456789U;
static uint32_t rng_next(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

typedef struct {
    char keys[256][64];
    char vals[256][128];
    size_t count;
} ScanCollector;

static bool collect_cb(const uint8_t *k, size_t klen, const uint8_t *v, size_t vlen, void *ud) {
    ScanCollector *sc = (ScanCollector *)ud;
    ASSERT_TRUE(sc->count < 256);
    ASSERT_TRUE(klen < 64 && vlen < 128);
    if (klen > 0) memcpy(sc->keys[sc->count], k, klen);
    sc->keys[sc->count][klen] = '\0';
    if (vlen > 0) memcpy(sc->vals[sc->count], v, vlen);
    sc->vals[sc->count][vlen] = '\0';
    sc->count++;
    return true;
}

static void test_basic_crud_and_validation(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "basic");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 4096};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    uint8_t *val = NULL;
    size_t vlen = 0;
    ASSERT_TRUE(cbtree_get(db, "missing", 7, &val, &vlen) == CBTREE_ERR_NOT_FOUND);

    bool deleted = true;
    ASSERT_OK(cbtree_delete(db, "missing", 7, &deleted));
    ASSERT_TRUE(!deleted);

    /* Validation */
    ASSERT_TRUE(cbtree_put(db, "", 0, "v", 1) == CBTREE_ERR_KEY_EMPTY);
    char big_k[600];
    memset(big_k, 'k', sizeof(big_k));
    ASSERT_TRUE(cbtree_put(db, big_k, sizeof(big_k), "v", 1) == CBTREE_ERR_KEY_TOO_LARGE);

    /* Put, Update, Empty Value, Get, Delete */
    ASSERT_OK(cbtree_put(db, "alpha", 5, "1", 1));
    ASSERT_OK(cbtree_put(db, "beta", 4, "2", 1));
    ASSERT_OK(cbtree_put(db, "emptyval", 8, "", 0));
    ASSERT_OK(cbtree_put(db, "alpha", 5, "1-updated", 9));

    ASSERT_OK(cbtree_get(db, "alpha", 5, &val, &vlen));
    ASSERT_TRUE(vlen == 9 && strcmp((char *)val, "1-updated") == 0);
    free(val);

    ASSERT_OK(cbtree_get(db, "emptyval", 8, &val, &vlen));
    ASSERT_TRUE(vlen == 0 && val[0] == '\0');
    free(val);

    ASSERT_OK(cbtree_delete(db, "alpha", 5, &deleted));
    ASSERT_TRUE(deleted);
    ASSERT_TRUE(cbtree_get(db, "alpha", 5, &val, &vlen) == CBTREE_ERR_NOT_FOUND);

    verify_db(db, "basic");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_multi_level_split_merge_and_freelist(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "multilevel");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {
        .page_size = 256,
        .cache_size = 16,
        .auto_checkpoint_frames = -1,
        .disable_sync = true,
    };
    ASSERT_OK(cbtree_open(path, &opts, &db));

    const int N = 300;
    for (int i = 0; i < N; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "key-%04d", i);
        snprintf(v, sizeof(v), "val-%04d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        if (i % 25 == 0) verify_db(db, "insert");
    }

    CbtreeStats st;
    ASSERT_OK(cbtree_stats(db, &st));
    ASSERT_TRUE(st.tree_height >= 3);
    ASSERT_TRUE(st.entry_count == (uint64_t)N);
    verify_db(db, "after all inserts");

    /* Read all back */
    for (int i = 0; i < N; i++) {
        char k[32], want[32];
        snprintf(k, sizeof(k), "key-%04d", i);
        snprintf(want, sizeof(want), "val-%04d", i);
        uint8_t *got = NULL;
        size_t glen = 0;
        ASSERT_OK(cbtree_get(db, k, strlen(k), &got, &glen));
        ASSERT_TRUE(glen == strlen(want) && memcmp(got, want, glen) == 0);
        free(got);
    }

    uint64_t peak_pages = st.page_count;

    /* Delete all in shuffled order */
    int order[300];
    for (int i = 0; i < N; i++) order[i] = i;
    rng_state = 42;
    for (int i = N - 1; i > 0; i--) {
        int j = (int)(rng_next() % (uint32_t)(i + 1));
        int tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }

    for (int step = 0; step < N; step++) {
        char k[32];
        snprintf(k, sizeof(k), "key-%04d", order[step]);
        bool deleted = false;
        ASSERT_OK(cbtree_delete(db, k, strlen(k), &deleted));
        ASSERT_TRUE(deleted);
        if (step % 20 == 0) verify_db(db, "delete");
    }

    verify_db(db, "after deleting all");
    ASSERT_OK(cbtree_stats(db, &st));
    ASSERT_TRUE(st.entry_count == 0 && st.root_page_id == 0 && st.tree_height == 0);
    ASSERT_TRUE(st.free_page_count == st.page_count - 1);

    /* Re-insert N identical-size keys: verify 100% free list reuse */
    for (int i = 0; i < N; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "key-%04d", i);
        snprintf(v, sizeof(v), "val-%04d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    verify_db(db, "after reinsert");
    CbtreeStats st2;
    ASSERT_OK(cbtree_stats(db, &st2));
    ASSERT_TRUE(st2.page_count == peak_pages && st2.free_page_count == 0);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_variable_size_keys_and_parent_split_on_borrow(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "varsize");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {
        .page_size = 256,
        .auto_checkpoint_frames = -1,
        .disable_sync = true,
    };
    ASSERT_OK(cbtree_open(path, &opts, &db));

    uint32_t max_k = cbtree_max_key_size(256);
    for (int i = 0; i < 120; i++) {
        char k[64];
        if (i % 2 == 0) {
            snprintf(k, sizeof(k), "k%03d", i);
        } else {
            int pfx = snprintf(k, sizeof(k), "k%03d-", i);
            memset(k + pfx, 'x', max_k - (uint32_t)pfx);
            k[max_k] = '\0';
        }
        ASSERT_OK(cbtree_put(db, k, strlen(k), "s", 1));
    }
    verify_db(db, "varsize inserts");

    /* Grow values via in-place updates (leaf split on overwrite) */
    char big_val[81];
    memset(big_val, 'V', 80);
    big_val[80] = '\0';
    for (int i = 0; i < 120; i += 2) {
        char k[32];
        snprintf(k, sizeof(k), "k%03d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), big_val, 80));
    }
    verify_db(db, "varsize value growth");

    /* Delete alternating short keys (borrow long keys into parents) */
    for (int i = 0; i < 120; i += 2) {
        char k[32];
        snprintf(k, sizeof(k), "k%03d", i);
        bool del = false;
        ASSERT_OK(cbtree_delete(db, k, strlen(k), &del));
        ASSERT_TRUE(del);
        verify_db(db, "varsize delete");
    }

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_scan_and_prefix_scan(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "scan");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 256, .disable_sync = true};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    const char *keys[] = {"a:1", "a:2", "a:3", "b:1", "b:2", "b:3", "b:4", "c:1", "c:2"};
    const size_t nkeys = sizeof(keys) / sizeof(keys[0]);
    for (size_t i = 0; i < nkeys; i++) {
        char v[32];
        snprintf(v, sizeof(v), "val-%s", keys[i]);
        ASSERT_OK(cbtree_put(db, keys[i], strlen(keys[i]), v, strlen(v)));
    }

    ScanCollector sc = {0};
    ASSERT_OK(cbtree_scan(db, NULL, 0, NULL, 0, 0, collect_cb, &sc));
    ASSERT_TRUE(sc.count == nkeys);
    for (size_t i = 0; i < nkeys; i++) {
        ASSERT_TRUE(strcmp(sc.keys[i], keys[i]) == 0);
    }

    memset(&sc, 0, sizeof(sc));
    ASSERT_OK(cbtree_scan(db, "a:2", 3, "b:3", 3, 3, collect_cb, &sc));
    ASSERT_TRUE(sc.count == 3);
    ASSERT_TRUE(strcmp(sc.keys[0], "a:2") == 0);
    ASSERT_TRUE(strcmp(sc.keys[1], "a:3") == 0);
    ASSERT_TRUE(strcmp(sc.keys[2], "b:1") == 0);

    memset(&sc, 0, sizeof(sc));
    ASSERT_OK(cbtree_prefix_scan(db, "b:", 2, 0, collect_cb, &sc));
    ASSERT_TRUE(sc.count == 4);
    ASSERT_TRUE(strcmp(sc.keys[0], "b:1") == 0 && strcmp(sc.keys[3], "b:4") == 0);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_persistence_wal_recovery_and_checkpoint(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "persist");

    /* Checks the truncation of an appending WAL (a preallocated one keeps its extent). */
    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .auto_checkpoint_frames = -1,
                          .wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    for (int i = 0; i < 60; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "k%03d", i);
        snprintf(v, sizeof(v), "v%03d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }

    CbtreeWALInfo wi;
    ASSERT_OK(cbtree_wal_info(db, &wi));
    ASSERT_TRUE(wi.committed_txns == 60 && wi.committed_frames > 0);
    cbtree_wal_info_free(&wi);
    ASSERT_OK(cbtree_close(db));

    /* Reopen without checkpoint: everything must recover from WAL */
    CbtreeOptions reopen_opts = {.auto_checkpoint_frames = -1, .wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE};
    ASSERT_OK(cbtree_open(path, &reopen_opts, &db));
    verify_db(db, "wal reopen");
    for (int i = 0; i < 60; i++) {
        char k[32], want[32];
        snprintf(k, sizeof(k), "k%03d", i);
        snprintf(want, sizeof(want), "v%03d", i);
        uint8_t *got = NULL;
        size_t glen = 0;
        ASSERT_OK(cbtree_get(db, k, strlen(k), &got, &glen));
        ASSERT_TRUE(strcmp((char *)got, want) == 0);
        free(got);
    }

    /* Checkpoint and verify WAL truncated */
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_wal_info(db, &wi));
    ASSERT_TRUE(wi.committed_txns == 0 && wi.committed_frames == 0 && wi.file_size == TEST_WAL_HEADER_SIZE);
    cbtree_wal_info_free(&wi);
    ASSERT_OK(cbtree_close(db));

    /* Remove WAL completely: DB file alone must have all 60 entries */
    char wal_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    ASSERT_TRUE(unlink(wal_path) == 0);

    ASSERT_OK(cbtree_open(path, NULL, &db));
    verify_db(db, "db-only reopen");
    for (int i = 0; i < 60; i++) {
        char k[32], want[32];
        snprintf(k, sizeof(k), "k%03d", i);
        snprintf(want, sizeof(want), "v%03d", i);
        uint8_t *got = NULL;
        size_t glen = 0;
        ASSERT_OK(cbtree_get(db, k, strlen(k), &got, &glen));
        ASSERT_TRUE(strcmp((char *)got, want) == 0);
        free(got);
    }

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_wal_crash_torn_write_and_uncommitted(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "torn");

    /* Checks the truncation of an appending WAL (a preallocated one keeps its extent). */
    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .auto_checkpoint_frames = -1,
                          .wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    for (int i = 0; i < 20; i++) {
        char k[32];
        snprintf(k, sizeof(k), "good-%02d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "ok", 2));
    }

    CbtreeWALInfo wi;
    ASSERT_OK(cbtree_wal_info(db, &wi));
    int64_t valid_end_before = wi.valid_end_offset;
    uint64_t salt = wi.salt;
    cbtree_wal_info_free(&wi);
    ASSERT_OK(cbtree_close(db));

    /* Append an uncommitted frame 0 of a 2-frame txn + torn trailing garbage */
    char wal_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    int wfd = open(wal_path, O_RDWR);
    ASSERT_TRUE(wfd >= 0);

    size_t frame_sz = TEST_WAL_FRAME_HEADER_SIZE + 512;
    uint8_t *frame = calloc(1, frame_sz);
    ASSERT_TRUE(frame != NULL);
    test_put_u32(frame + 0, TEST_WAL_FRAME_MAGIC);
    test_put_u64(frame + 4, salt);
    test_put_u64(frame + 12, 999);
    test_put_u64(frame + 20, 1);
    test_put_u32(frame + 28, 0); /* FrameSeq 0 */
    test_put_u32(frame + 32, 2); /* TotalFrames 2 (missing commit frame 1) */
    frame[36] = (uint8_t)CBTREE_OP_PUT;
    frame[37] = 0; /* not committed */
    test_put_u32(frame + 40, 512);
    uint8_t crc_in[44 + 512];
    memcpy(crc_in, frame, 44);
    memcpy(crc_in + 44, frame + TEST_WAL_FRAME_HEADER_SIZE, 512);
    test_put_u32(frame + 44, cbtree_crc32(crc_in, sizeof(crc_in)));

    ASSERT_TRUE(test_pwrite_full(wfd, frame, frame_sz, (off_t)valid_end_before) == 0);
    const char *garbage = "TORN-CRASH-BYTES-12345";
    ASSERT_TRUE(test_pwrite_full(wfd, garbage, strlen(garbage), (off_t)(valid_end_before + (int64_t)frame_sz)) == 0);
    close(wfd);
    free(frame);

    /* Reopen: uncommitted frame & torn tail must be discarded and truncated */
    CbtreeOptions reopen_opts = {.auto_checkpoint_frames = -1, .wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE};
    ASSERT_OK(cbtree_open(path, &reopen_opts, &db));
    verify_db(db, "after torn crash recovery");
    ASSERT_OK(cbtree_wal_info(db, &wi));
    ASSERT_TRUE(wi.file_size == valid_end_before && wi.committed_txns == 20);
    cbtree_wal_info_free(&wi);

    /* Subsequent writes succeed on top of clean truncated WAL */
    ASSERT_OK(cbtree_put(db, "after-crash", 11, "recovered", 9));
    ASSERT_OK(cbtree_close(db));

    ASSERT_OK(cbtree_open(path, NULL, &db));
    uint8_t *got = NULL;
    size_t glen = 0;
    ASSERT_OK(cbtree_get(db, "after-crash", 11, &got, &glen));
    ASSERT_TRUE(strcmp((char *)got, "recovered") == 0);
    free(got);
    verify_db(db, "final torn recovery");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_mid_checkpoint_crash_recovery(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "midckpt");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .auto_checkpoint_frames = -1};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    for (int i = 0; i < 15; i++) {
        char k[32];
        snprintf(k, sizeof(k), "k%02d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "v1", 2));
    }
    ASSERT_OK(cbtree_checkpoint(db));

    for (int i = 0; i < 15; i++) {
        char k[32];
        snprintf(k, sizeof(k), "k%02d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "v2-in-wal", 9));
    }
    ASSERT_OK(cbtree_close(db));

    /* Corrupt Page 0 (Meta) in main DB file to simulate torn write during checkpoint */
    int dfd = open(path, O_RDWR);
    ASSERT_TRUE(dfd >= 0);
    uint8_t bad[128];
    memset(bad, 0xDE, sizeof(bad));
    ASSERT_TRUE(test_pwrite_full(dfd, bad, sizeof(bad), 0) == 0);
    close(dfd);

    /* Reopen: recovers intact Meta & data pages from WAL */
    CbtreeOptions reopen_opts = {.auto_checkpoint_frames = -1};
    ASSERT_OK(cbtree_open(path, &reopen_opts, &db));
    verify_db(db, "mid-checkpoint recovery");
    for (int i = 0; i < 15; i++) {
        char k[32];
        snprintf(k, sizeof(k), "k%02d", i);
        uint8_t *got = NULL;
        ASSERT_OK(cbtree_get(db, k, strlen(k), &got, NULL));
        ASSERT_TRUE(strcmp((char *)got, "v2-in-wal") == 0);
        free(got);
    }

    /* Healing checkpoint repairs DB file; remove WAL and verify */
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));

    char wal_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    unlink(wal_path);

    ASSERT_OK(cbtree_open(path, NULL, &db));
    verify_db(db, "healed DB");
    for (int i = 0; i < 15; i++) {
        char k[32];
        snprintf(k, sizeof(k), "k%02d", i);
        uint8_t *got = NULL;
        ASSERT_OK(cbtree_get(db, k, strlen(k), &got, NULL));
        ASSERT_TRUE(strcmp((char *)got, "v2-in-wal") == 0);
        free(got);
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_checkpoint_crash_before_wal_reset(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "ckpt_before_reset");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .auto_checkpoint_frames = -1};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    for (int i = 0; i < 20; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "item-%02d", i);
        snprintf(v, sizeof(v), "val-%02d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }

    /* Snapshot pre-checkpoint WAL */
    char wal_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    struct stat st;
    ASSERT_TRUE(stat(wal_path, &st) == 0);
    uint8_t *stale_wal = malloc((size_t)st.st_size);
    ASSERT_TRUE(stale_wal != NULL);
    int wfd = open(wal_path, O_RDONLY);
    ASSERT_TRUE(wfd >= 0);
    ASSERT_TRUE(test_pread_full(wfd, stale_wal, (size_t)st.st_size, 0) == st.st_size);
    close(wfd);

    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));

    /* Restore stale WAL (salt=1) while DB is already at checkpoint_epoch=1 */
    wfd = open(wal_path, O_WRONLY | O_TRUNC);
    ASSERT_TRUE(wfd >= 0);
    ASSERT_TRUE(test_pwrite_full(wfd, stale_wal, (size_t)st.st_size, 0) == 0);
    close(wfd);
    free(stale_wal);

    CbtreeOptions reopen_opts = {.auto_checkpoint_frames = -1};
    ASSERT_OK(cbtree_open(path, &reopen_opts, &db));
    CbtreeWALInfo wi;
    ASSERT_OK(cbtree_wal_info(db, &wi));
    ASSERT_TRUE(wi.committed_txns == 0 && wi.salt == 2);
    cbtree_wal_info_free(&wi);
    verify_db(db, "after stale wal reset");

    for (int i = 0; i < 20; i++) {
        char k[32], want[32];
        snprintf(k, sizeof(k), "item-%02d", i);
        snprintf(want, sizeof(want), "val-%02d", i);
        uint8_t *got = NULL;
        ASSERT_OK(cbtree_get(db, k, strlen(k), &got, NULL));
        ASSERT_TRUE(strcmp((char *)got, want) == 0);
        free(got);
    }

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_explicit_tx_commit_and_rollback(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "tx");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .auto_checkpoint_frames = -1};
    ASSERT_OK(cbtree_open(path, &opts, &db));
    ASSERT_OK(cbtree_put(db, "base", 4, "1", 1));

    /* Tx 1: stage writes and rollback */
    CbtreeTx *tx = NULL;
    ASSERT_OK(cbtree_begin(db, &tx));
    ASSERT_OK(cbtree_tx_put(tx, "temp", 4, "gone", 4));
    ASSERT_OK(cbtree_tx_put(tx, "base", 4, "in-tx", 5));

    uint8_t *got = NULL;
    ASSERT_OK(cbtree_tx_get(tx, "base", 4, &got, NULL));
    ASSERT_TRUE(strcmp((char *)got, "in-tx") == 0);
    free(got);
    cbtree_tx_rollback(tx);

    ASSERT_OK(cbtree_get(db, "base", 4, &got, NULL));
    ASSERT_TRUE(strcmp((char *)got, "1") == 0);
    free(got);
    ASSERT_TRUE(cbtree_get(db, "temp", 4, &got, NULL) == CBTREE_ERR_NOT_FOUND);

    /* Tx 2: batch commit as a single WAL transaction */
    CbtreeWALInfo before, after;
    ASSERT_OK(cbtree_wal_info(db, &before));
    ASSERT_OK(cbtree_begin(db, &tx));
    for (int i = 0; i < 10; i++) {
        char k[32];
        snprintf(k, sizeof(k), "batch-%d", i);
        ASSERT_OK(cbtree_tx_put(tx, k, strlen(k), "ok", 2));
    }
    ASSERT_OK(cbtree_tx_commit(tx));
    ASSERT_OK(cbtree_wal_info(db, &after));
    ASSERT_TRUE(after.committed_txns == before.committed_txns + 1);
    cbtree_wal_info_free(&before);
    cbtree_wal_info_free(&after);

    verify_db(db, "after batch tx");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_auto_checkpoint(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "autockpt");

    for (int bg = 0; bg < 2; bg++) {
        CbtreeDB *db = NULL;
        CbtreeOptions opts = {.page_size = 512, .auto_checkpoint_frames = 20, .disable_sync = true,
                              .disable_background_checkpoint = !bg};
        ASSERT_OK(cbtree_open(path, &opts, &db));

        for (int i = 0; i < 40; i++) {
            char k[32];
            snprintf(k, sizeof(k), "k%03d", i);
            ASSERT_OK(cbtree_put(db, k, strlen(k), "val", 3));
        }
        CbtreeStats st;
        ASSERT_OK(cbtree_stats(db, &st));
        if (bg) {
            /* Asynchronous: wait for the checkpointer; the WAL stays bounded meanwhile. */
            ASSERT_TRUE(st.wal_frames < 4 * 20 + 2);
            for (int spin = 0; spin < 5000 && st.checkpoint_epoch <= 2; spin++) {
                nanosleep(&(struct timespec){.tv_nsec = 1000000}, NULL);
                ASSERT_OK(cbtree_stats(db, &st));
            }
            ASSERT_TRUE(st.checkpoint_epoch > 2);
        } else {
            ASSERT_TRUE(st.checkpoint_epoch >= 1);
            ASSERT_TRUE(st.wal_frames < 20);
        }
        verify_db(db, "auto checkpoint");

        ASSERT_OK(cbtree_close(db));
    }
    cleanup_db_files(path);
    tests_run++;
}

static void test_randomized_differential_fuzz(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "fuzz");

    CbtreeOptions opts = {
        .page_size = 256,
        .cache_size = 8,
        .auto_checkpoint_frames = 80,
        .disable_sync = true,
    };
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    enum { KEY_SPACE = 160, OPS = 1500 };
    bool present[KEY_SPACE] = {0};
    char model_vals[KEY_SPACE][96];

    rng_state = 20261210U;
    for (int step = 0; step < OPS; step++) {
        uint32_t action = rng_next() % 100U;
        uint32_t kid = rng_next() % KEY_SPACE;
        char k[32];
        snprintf(k, sizeof(k), "k-%03u", kid);

        if (action < 48) {
            uint32_t vlen = rng_next() % 56U;
            char v[96];
            int pfx = snprintf(v, sizeof(v), "v%d-", step);
            char fill = (char)('a' + (rng_next() % 26U));
            memset(v + pfx, fill, vlen);
            v[pfx + (int)vlen] = '\0';

            ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
            present[kid] = true;
            strcpy(model_vals[kid], v);
        } else if (action < 78) {
            bool del = false;
            ASSERT_OK(cbtree_delete(db, k, strlen(k), &del));
            ASSERT_TRUE(del == present[kid]);
            present[kid] = false;
        } else if (action < 90) {
            uint8_t *got = NULL;
            size_t glen = 0;
            CbtreeStatus st = cbtree_get(db, k, strlen(k), &got, &glen);
            if (present[kid]) {
                ASSERT_TRUE(st == CBTREE_OK);
                ASSERT_TRUE(glen == strlen(model_vals[kid]) && strcmp((char *)got, model_vals[kid]) == 0);
                free(got);
            } else {
                ASSERT_TRUE(st == CBTREE_ERR_NOT_FOUND);
            }
        } else if (action < 95) {
            ASSERT_OK(cbtree_checkpoint(db));
        } else {
            ASSERT_OK(cbtree_close(db));
            ASSERT_OK(cbtree_open(path, &opts, &db));
        }

        if (step % 100 == 0) {
            verify_db(db, "fuzz periodic");
        }
    }

    verify_db(db, "fuzz final");

    /* Full scan must match model exactly */
    ScanCollector sc = {0};
    ASSERT_OK(cbtree_scan(db, NULL, 0, NULL, 0, 0, collect_cb, &sc));
    size_t idx = 0;
    for (int i = 0; i < KEY_SPACE; i++) {
        if (!present[i]) continue;
        char want_k[32];
        snprintf(want_k, sizeof(want_k), "k-%03d", i);
        ASSERT_TRUE(idx < sc.count);
        ASSERT_TRUE(strcmp(sc.keys[idx], want_k) == 0);
        ASSERT_TRUE(strcmp(sc.vals[idx], model_vals[i]) == 0);
        idx++;
    }
    ASSERT_TRUE(idx == sc.count);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static uint32_t ref_crc32_bitwise(const uint8_t *data, size_t len) {
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; i++) {
        c ^= data[i];
        for (int b = 0; b < 8; b++) {
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        }
    }
    return c ^ 0xFFFFFFFFU;
}

static void test_crc32_pclmul_matches_reference(void) {
    uint8_t buf[4200];
    for (size_t i = 0; i < sizeof(buf); i++) {
        buf[i] = (uint8_t)((i * 131U + 17U) & 0xFFU);
    }
    const size_t lengths[] = {0, 1, 3, 7, 8, 15, 16, 31, 63, 64, 65, 79, 80, 127, 128, 255, 512, 4096, 4144};
    for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); i++) {
        size_t len = lengths[i];
        uint32_t want = ref_crc32_bitwise(buf, len);
        uint32_t got = cbtree_crc32(buf, len);
        ASSERT_TRUE(got == want);
    }
    tests_run++;
}

typedef struct {
    size_t count;
    size_t last_val_len;
} OvfScanCtx;

static bool ovf_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)k;
    (void)kl;
    (void)v;
    OvfScanCtx *c = (OvfScanCtx *)ud;
    c->count++;
    c->last_val_len = vl;
    return true;
}

static void test_overflow_large_values(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "overflow");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .cache_size = 16, .auto_checkpoint_frames = -1};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    /* 12 KB and 65 KB values (spanning 25+ and 135+ overflow pages on 512B pages) */
    size_t len1 = 12345;
    size_t len2 = 65537;
    uint8_t *big1 = malloc(len1);
    uint8_t *big2 = malloc(len2);
    ASSERT_TRUE(big1 && big2);
    for (size_t i = 0; i < len1; i++) big1[i] = (uint8_t)((i * 73U + 11U) & 0xFFU);
    for (size_t i = 0; i < len2; i++) big2[i] = (uint8_t)((i * 19U + 5U) & 0xFFU);

    ASSERT_OK(cbtree_put(db, "small", 5, "inline", 6));
    ASSERT_OK(cbtree_put(db, "big1", 4, big1, len1));
    ASSERT_OK(cbtree_put(db, "big2", 4, big2, len2));
    verify_db(db, "after overflow inserts");

    /* Read back via cbtree_get and cbtree_get_into */
    uint8_t *got = NULL;
    size_t glen = 0;
    ASSERT_OK(cbtree_get(db, "big1", 4, &got, &glen));
    ASSERT_TRUE(glen == len1 && memcmp(got, big1, len1) == 0);
    free(got);

    uint8_t *into = malloc(len2 + 1);
    ASSERT_TRUE(into != NULL);
    ASSERT_OK(cbtree_get_into(db, "big2", 4, into, len2 + 1, &glen));
    ASSERT_TRUE(glen == len2 && memcmp(into, big2, len2) == 0);
    free(into);

    /* Scan across inline + overflow entries */
    OvfScanCtx osc = {0};
    ASSERT_OK(cbtree_scan(db, NULL, 0, NULL, 0, 0, ovf_scan_cb, &osc));
    ASSERT_TRUE(osc.count == 3);

    /* Overwrite overflow -> inline (must free old overflow chain) */
    ASSERT_OK(cbtree_put(db, "big1", 4, "now-small", 9));
    verify_db(db, "after overflow->inline overwrite");
    ASSERT_OK(cbtree_get(db, "big1", 4, &got, &glen));
    ASSERT_TRUE(glen == 9 && memcmp(got, "now-small", 9) == 0);
    free(got);

    /* Overwrite inline -> overflow */
    ASSERT_OK(cbtree_put(db, "small", 5, big1, len1));
    verify_db(db, "after inline->overflow overwrite");

    /* Checkpoint, close, delete WAL, reopen and verify large values persisted */
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));
    char wal_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    unlink(wal_path);

    ASSERT_OK(cbtree_open(path, NULL, &db));
    verify_db(db, "after overflow reopen");
    ASSERT_OK(cbtree_get(db, "big2", 4, &got, &glen));
    ASSERT_TRUE(glen == len2 && memcmp(got, big2, len2) == 0);
    free(got);

    /* Delete all overflow entries and verify zero page leaks */
    bool del = false;
    ASSERT_OK(cbtree_delete(db, "big2", 4, &del));
    ASSERT_TRUE(del);
    ASSERT_OK(cbtree_delete(db, "small", 5, &del));
    ASSERT_TRUE(del);
    ASSERT_OK(cbtree_delete(db, "big1", 4, &del));
    ASSERT_TRUE(del);
    verify_db(db, "after deleting all overflow entries");

    CbtreeStats st;
    ASSERT_OK(cbtree_stats(db, &st));
    ASSERT_TRUE(st.entry_count == 0 && st.root_page_id == 0);
    ASSERT_TRUE(st.free_page_count == st.page_count - 1);

    ASSERT_OK(cbtree_close(db));
    free(big1);
    free(big2);
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    int tid;
    _Atomic int *stop_flag;
    _Atomic uint64_t *read_ops;
    _Atomic uint64_t *write_ops;
} ConcWorkerArg;

static void *conc_reader_fn(void *arg) {
    ConcWorkerArg *wa = (ConcWorkerArg *)arg;
    uint32_t s = (uint32_t)(1000 + wa->tid * 97);
    char vbuf[128];
    uint64_t local_ops = 0;

    while (!atomic_load_explicit(wa->stop_flag, memory_order_acquire)) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        uint32_t kid = s % 400U;
        char k[32];
        int kl = snprintf(k, sizeof(k), "ck-%04u", kid);
        size_t vlen = 0;
        CbtreeStatus st = cbtree_get_into(wa->db, k, (size_t)kl, vbuf, sizeof(vbuf), &vlen);
        ASSERT_TRUE(st == CBTREE_OK || st == CBTREE_ERR_NOT_FOUND);
        if (st == CBTREE_OK) {
            /* Value must always match valid format written by writers (never torn/corrupt). */
            ASSERT_TRUE(vlen >= 4 && memcmp(vbuf, "val-", 4) == 0);
        }
        local_ops++;
    }
    atomic_fetch_add_explicit(wa->read_ops, local_ops, memory_order_relaxed);
    return NULL;
}

static void *conc_writer_fn(void *arg) {
    ConcWorkerArg *wa = (ConcWorkerArg *)arg;
    uint32_t s = (uint32_t)(5000 + wa->tid * 131);
    uint64_t local_ops = 0;

    for (int i = 0; i < 600; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        uint32_t kid = s % 400U;
        char k[32], v[64];
        int kl = snprintf(k, sizeof(k), "ck-%04u", kid);
        int vl = snprintf(v, sizeof(v), "val-%d-%d", wa->tid, i);
        if ((s % 5U) == 0) {
            bool del = false;
            ASSERT_OK(cbtree_delete(wa->db, k, (size_t)kl, &del));
        } else {
            ASSERT_OK(cbtree_put(wa->db, k, (size_t)kl, v, (size_t)vl));
        }
        if (i > 0 && i % 200 == 0) {
            ASSERT_OK(cbtree_checkpoint(wa->db));
        }
        local_ops++;
    }
    atomic_fetch_add_explicit(wa->write_ops, local_ops, memory_order_relaxed);
    return NULL;
}

static void test_concurrent_readers_and_writers(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "concurrent");

    CbtreeDB *db = NULL;
    /* Small page + modest cache exercises splits, merges, LRU evictions, and EBR simultaneously! */
    CbtreeOptions opts = {
        .page_size = 512,
        .cache_size = 32,
        .auto_checkpoint_frames = 400,
        .disable_sync = true,
    };
    ASSERT_OK(cbtree_open(path, &opts, &db));

    for (int i = 0; i < 200; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "ck-%04d", i);
        snprintf(v, sizeof(v), "val-init-%d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }

    _Atomic int stop_flag = 0;
    _Atomic uint64_t read_ops = 0;
    _Atomic uint64_t write_ops = 0;

    enum { N_READERS = 6, N_WRITERS = 2 };
    pthread_t readers[N_READERS], writers[N_WRITERS];
    ConcWorkerArg rargs[N_READERS], wargs[N_WRITERS];

    for (int i = 0; i < N_READERS; i++) {
        rargs[i] = (ConcWorkerArg){.db = db, .tid = i, .stop_flag = &stop_flag, .read_ops = &read_ops};
        ASSERT_TRUE(pthread_create(&readers[i], NULL, conc_reader_fn, &rargs[i]) == 0);
    }
    for (int i = 0; i < N_WRITERS; i++) {
        wargs[i] = (ConcWorkerArg){.db = db, .tid = i, .stop_flag = &stop_flag, .write_ops = &write_ops};
        ASSERT_TRUE(pthread_create(&writers[i], NULL, conc_writer_fn, &wargs[i]) == 0);
    }

    for (int i = 0; i < N_WRITERS; i++) {
        ASSERT_TRUE(pthread_join(writers[i], NULL) == 0);
    }
    atomic_store_explicit(&stop_flag, 1, memory_order_release);
    for (int i = 0; i < N_READERS; i++) {
        ASSERT_TRUE(pthread_join(readers[i], NULL) == 0);
    }

    ASSERT_TRUE(atomic_load(&read_ops) > 1000);
    ASSERT_TRUE(atomic_load(&write_ops) == N_WRITERS * 600);
    verify_db(db, "after concurrent stress");

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_tuning_knobs_validation_and_behavior(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "knobs");

    /* Invalid knob values must be rejected cleanly */
    CbtreeDB *db = NULL;
    CbtreeOptions bad1 = {.underflow_divisor = 1};
    ASSERT_TRUE(cbtree_open(path, &bad1, &db) == CBTREE_ERR_INVALID_ARG);
    CbtreeOptions bad2 = {.underflow_divisor = 17};
    ASSERT_TRUE(cbtree_open(path, &bad2, &db) == CBTREE_ERR_INVALID_ARG);
    CbtreeOptions bad3 = {.leaf_slot_headroom = 500};
    ASSERT_TRUE(cbtree_open(path, &bad3, &db) == CBTREE_ERR_INVALID_ARG);
    CbtreeOptions bad4 = {.leaf_arena_headroom = 20000};
    ASSERT_TRUE(cbtree_open(path, &bad4, &db) == CBTREE_ERR_INVALID_ARG);
    CbtreeOptions bad5 = {.ebr_reclaim_threshold = 5000};
    ASSERT_TRUE(cbtree_open(path, &bad5, &db) == CBTREE_ERR_INVALID_ARG);

    /* Exercise extreme valid knobs: underflow=8, zero headroom, no swizzle, no fast put, ebr=1 */
    CbtreeOptions extreme = {
        .page_size = 512,
        .cache_size = 12,
        .auto_checkpoint_frames = 100,
        .disable_sync = true,
        .underflow_divisor = 8,
        .leaf_slot_headroom = 0xFFFFFFFFU,
        .leaf_arena_headroom = 0xFFFFFFFFU,
        .ebr_reclaim_threshold = 1,
        .disable_pointer_swizzling = true,
        .disable_fast_put = true,
    };
    ASSERT_OK(cbtree_open(path, &extreme, &db));
    for (int i = 0; i < 150; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "knob-%04d", i);
        snprintf(v, sizeof(v), "v-%04d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    verify_db(db, "extreme knobs insert");
    for (int i = 0; i < 150; i += 2) {
        char k[32];
        snprintf(k, sizeof(k), "knob-%04d", i);
        bool del = false;
        ASSERT_OK(cbtree_delete(db, k, strlen(k), &del));
        ASSERT_TRUE(del);
    }
    verify_db(db, "extreme knobs delete");
    ASSERT_OK(cbtree_close(db));

    /* Reopen with mismatched page_size must fail with CBTREE_ERR_PAGE_SIZE_MISMATCH */
    CbtreeOptions wrong_ps = {.page_size = 4096};
    ASSERT_TRUE(cbtree_open(path, &wrong_ps, &db) == CBTREE_ERR_PAGE_SIZE_MISMATCH);

    /* Reopen with underflow_divisor = 2 (strict 1/2 merge) */
    CbtreeOptions strict = {.underflow_divisor = 2, .disable_sync = true};
    ASSERT_OK(cbtree_open(path, &strict, &db));
    verify_db(db, "reopen strict underflow");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_binary_keys_with_embedded_nulls(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "binary");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .disable_sync = true};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    const uint8_t k1[] = {0x00};
    const uint8_t k2[] = {0x00, 0x00};
    const uint8_t k3[] = {0x00, 0x00, 'a'};
    const uint8_t k4[] = {0x00, 0x00, 'a', 0x00};
    const uint8_t k5[] = {0x00, 0xFF, 0x00, 0xFE};
    const uint8_t k6[] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00};
    const uint8_t k7[] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01};
    const uint8_t v_bin[] = {0x00, 0x11, 0x00, 0x22, 0xFF, 0x00};

    const uint8_t *ks[] = {k1, k2, k3, k4, k5, k6, k7};
    const size_t klens[] = {sizeof(k1), sizeof(k2), sizeof(k3), sizeof(k4), sizeof(k5), sizeof(k6), sizeof(k7)};

    for (size_t i = 0; i < 7; i++) {
        ASSERT_OK(cbtree_put(db, ks[i], klens[i], v_bin, sizeof(v_bin)));
    }
    verify_db(db, "binary keys");

    for (size_t i = 0; i < 7; i++) {
        uint8_t *got = NULL;
        size_t glen = 0;
        ASSERT_OK(cbtree_get(db, ks[i], klens[i], &got, &glen));
        ASSERT_TRUE(glen == sizeof(v_bin) && memcmp(got, v_bin, sizeof(v_bin)) == 0);
        free(got);
    }

    /* Distinct keys differing only by trailing NUL must not collide */
    bool del = false;
    ASSERT_OK(cbtree_delete(db, k3, sizeof(k3), &del));
    ASSERT_TRUE(del);
    uint8_t *got = NULL;
    size_t glen = 0;
    ASSERT_TRUE(cbtree_get(db, k3, sizeof(k3), &got, &glen) == CBTREE_ERR_NOT_FOUND);
    ASSERT_OK(cbtree_get(db, k4, sizeof(k4), &got, &glen));
    free(got);

    verify_db(db, "binary keys after delete");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_long_common_prefix_keys(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "longpfx");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .cache_size = 32, .disable_sync = true};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    const char *pfx = "https://example.com/api/v2/organizations/org-001/users/";
    const int N = 250;
    for (int i = 0; i < N; i++) {
        char k[128], v[32];
        int kl = snprintf(k, sizeof(k), "%s%05d", pfx, i);
        int vl = snprintf(v, sizeof(v), "u-%d", i);
        ASSERT_OK(cbtree_put(db, k, (size_t)kl, v, (size_t)vl));
    }
    verify_db(db, "long prefix insert");

    /* Verify exact hits and misses sharing the exact same 55-byte prefix */
    for (int i = 0; i < N; i++) {
        char k[128], want[32], got[32];
        int kl = snprintf(k, sizeof(k), "%s%05d", pfx, i);
        int wl = snprintf(want, sizeof(want), "u-%d", i);
        size_t glen = 0;
        ASSERT_OK(cbtree_get_into(db, k, (size_t)kl, got, sizeof(got), &glen));
        ASSERT_TRUE(glen == (size_t)wl && memcmp(got, want, glen) == 0);
    }
    char miss[128];
    int ml = snprintf(miss, sizeof(miss), "%s99999", pfx);
    char dummy[16];
    ASSERT_TRUE(cbtree_get_into(db, miss, (size_t)ml, dummy, sizeof(dummy), NULL) == CBTREE_ERR_NOT_FOUND);

    /* Delete half and reopen to verify prefix stripping across restarts */
    for (int i = 0; i < N; i += 2) {
        char k[128];
        int kl = snprintf(k, sizeof(k), "%s%05d", pfx, i);
        bool del = false;
        ASSERT_OK(cbtree_delete(db, k, (size_t)kl, &del));
        ASSERT_TRUE(del);
    }
    verify_db(db, "long prefix delete");
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));

    ASSERT_OK(cbtree_open(path, NULL, &db));
    verify_db(db, "long prefix reopen");
    for (int i = 1; i < N; i += 2) {
        char k[128], want[32], got[32];
        int kl = snprintf(k, sizeof(k), "%s%05d", pfx, i);
        int wl = snprintf(want, sizeof(want), "u-%d", i);
        size_t glen = 0;
        ASSERT_OK(cbtree_get_into(db, k, (size_t)kl, got, sizeof(got), &glen));
        ASSERT_TRUE(glen == (size_t)wl && memcmp(got, want, glen) == 0);
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static bool count_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)k; (void)kl; (void)v; (void)vl;
    (*(size_t *)ud)++;
    return true;
}

static void test_disk_spill_tiny_cache_out_of_core(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "outofcore");

    /* Tiny 4-page LRU cache while DB grows to ~100+ pages (25x larger than memory cache!). */
    CbtreeDB *db = NULL;
    CbtreeOptions opts = {
        .page_size = 512,
        .cache_size = 4,
        .auto_checkpoint_frames = 200,
        .ebr_reclaim_threshold = 4,
        .disable_sync = true,
    };
    ASSERT_OK(cbtree_open(path, &opts, &db));

    const int N = 1500;
    for (int i = 0; i < N; i++) {
        char k[32], v[48];
        snprintf(k, sizeof(k), "ooc-%05d", i);
        snprintf(v, sizeof(v), "disk-backed-val-%05d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    ASSERT_OK(cbtree_checkpoint(db));

    CbtreeStats st;
    ASSERT_OK(cbtree_stats(db, &st));
    ASSERT_TRUE(st.page_count > 60);
    ASSERT_TRUE(st.cache_entries <= 4);
    verify_db(db, "out-of-core tiny cache");

    /* Verify every single key reads back from disk through the 4-page LRU cache */
    for (int i = 0; i < N; i++) {
        char k[32], want[48], got[64];
        snprintf(k, sizeof(k), "ooc-%05d", i);
        snprintf(want, sizeof(want), "disk-backed-val-%05d", i);
        size_t glen = 0;
        ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &glen));
        ASSERT_TRUE(glen == strlen(want) && memcmp(got, want, glen) == 0);
    }

    size_t scanned = 0;
    ASSERT_OK(cbtree_scan(db, NULL, 0, NULL, 0, 0, count_scan_cb, &scanned));
    ASSERT_TRUE(scanned == (size_t)N);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_overflow_with_splits_merges_and_tx_rollback(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "ovf_split");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 256, .cache_size = 16, .auto_checkpoint_frames = -1, .disable_sync = true};
    ASSERT_OK(cbtree_open(path, &opts, &db));

    uint8_t big[3000];
    for (size_t i = 0; i < sizeof(big); i++) big[i] = (uint8_t)(i & 0xFFU);

    /* Mix 25 overflow values and 40 inline values to trigger multi-level splits */
    for (int i = 0; i < 65; i++) {
        char k[32];
        snprintf(k, sizeof(k), "m-%03d", i);
        if (i % 3 == 0) {
            big[0] = (uint8_t)i;
            ASSERT_OK(cbtree_put(db, k, strlen(k), big, 1000 + (size_t)(i * 20)));
        } else {
            ASSERT_OK(cbtree_put(db, k, strlen(k), "tiny", 4));
        }
    }
    verify_db(db, "mixed overflow splits");

    /* Stage overflow writes in an explicit Tx and rollback */
    CbtreeTx *tx = NULL;
    ASSERT_OK(cbtree_begin(db, &tx));
    ASSERT_OK(cbtree_tx_put(tx, "rollback-big", 12, big, sizeof(big)));
    ASSERT_OK(cbtree_tx_put(tx, "m-000", 5, "replaced-in-tx", 14));
    cbtree_tx_rollback(tx);

    verify_db(db, "after overflow tx rollback");
    uint8_t *got = NULL;
    size_t glen = 0;
    ASSERT_TRUE(cbtree_get(db, "rollback-big", 12, &got, &glen) == CBTREE_ERR_NOT_FOUND);
    ASSERT_OK(cbtree_get(db, "m-000", 5, &got, &glen));
    ASSERT_TRUE(glen == 1000 && got[0] == 0);
    free(got);

    /* Delete everything and confirm 100% page reclamation */
    for (int i = 0; i < 65; i++) {
        char k[32];
        snprintf(k, sizeof(k), "m-%03d", i);
        bool del = false;
        ASSERT_OK(cbtree_delete(db, k, strlen(k), &del));
        ASSERT_TRUE(del);
    }
    verify_db(db, "after deleting all mixed overflow");
    CbtreeStats st;
    ASSERT_OK(cbtree_stats(db, &st));
    ASSERT_TRUE(st.entry_count == 0 && st.free_page_count == st.page_count - 1);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_corrupt_page_and_meta_detection(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "corrupt");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {.page_size = 512, .auto_checkpoint_frames = -1};
    ASSERT_OK(cbtree_open(path, &opts, &db));
    uint8_t big[1200];
    memset(big, 'Z', sizeof(big));
    ASSERT_OK(cbtree_put(db, "k1", 2, "v1", 2));
    ASSERT_OK(cbtree_put(db, "ovf", 3, big, sizeof(big)));
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));

    /* Flip 1 bit in Page 1 (data/overflow page) and verify CRC32 catches corruption */
    int fd = open(path, O_RDWR);
    ASSERT_TRUE(fd >= 0);
    uint8_t b = 0;
    ASSERT_TRUE(test_pread_full(fd, &b, 1, 512 + 40) == 1);
    b ^= 0x01;
    ASSERT_TRUE(test_pwrite_full(fd, &b, 1, 512 + 40) == 0);
    close(fd);

    ASSERT_OK(cbtree_open(path, NULL, &db));
    char errbuf[128] = {0};
    ASSERT_TRUE(cbtree_verify(db, errbuf, sizeof(errbuf)) == CBTREE_ERR_CORRUPT_PAGE);
    ASSERT_OK(cbtree_close(db));

    /* Corrupt Page 0 (Meta) with clean empty WAL -> cbtree_open must fail with CBTREE_ERR_CORRUPT_META */
    fd = open(path, O_RDWR);
    ASSERT_TRUE(fd >= 0);
    uint8_t bad_meta[16] = {0xFF};
    ASSERT_TRUE(test_pwrite_full(fd, bad_meta, sizeof(bad_meta), 0) == 0);
    close(fd);

    ASSERT_TRUE(cbtree_open(path, NULL, &db) == CBTREE_ERR_CORRUPT_META);
    cleanup_db_files(path);
    tests_run++;
}

static void *conc_scanner_fn(void *arg) {
    ConcWorkerArg *wa = (ConcWorkerArg *)arg;
    uint64_t local_ops = 0;
    while (!atomic_load_explicit(wa->stop_flag, memory_order_acquire)) {
        size_t cnt = 0;
        ASSERT_OK(cbtree_prefix_scan(wa->db, "ck-", 3, 25, count_scan_cb, &cnt));
        local_ops++;
    }
    atomic_fetch_add_explicit(wa->read_ops, local_ops, memory_order_relaxed);
    return NULL;
}

static void *conc_ovf_writer_fn(void *arg) {
    ConcWorkerArg *wa = (ConcWorkerArg *)arg;
    uint8_t big[1500];
    memset(big, 'B', sizeof(big));
    for (int i = 0; i < 150; i++) {
        char k[32];
        int kl = snprintf(k, sizeof(k), "ov-%03d", i % 30);
        if (i % 3 == 0) {
            bool del = false;
            ASSERT_OK(cbtree_delete(wa->db, k, (size_t)kl, &del));
        } else {
            big[0] = (uint8_t)('a' + (i % 26));
            ASSERT_OK(cbtree_put(wa->db, k, (size_t)kl, big, 900 + (size_t)(i % 400)));
        }
    }
    atomic_fetch_add_explicit(wa->write_ops, 150, memory_order_relaxed);
    return NULL;
}

static void test_concurrent_scans_overflow_and_eviction(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "conc_scan_ovf");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {
        .page_size = 512,
        .cache_size = 16,
        .auto_checkpoint_frames = 250,
        .ebr_reclaim_threshold = 4,
        .disable_sync = true,
    };
    ASSERT_OK(cbtree_open(path, &opts, &db));

    for (int i = 0; i < 120; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "ck-%04d", i);
        snprintf(v, sizeof(v), "val-init-%d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }

    _Atomic int stop_flag = 0;
    _Atomic uint64_t read_ops = 0;
    _Atomic uint64_t write_ops = 0;

    pthread_t readers[4], scanners[2], writers[2];
    ConcWorkerArg rargs[4], sargs[2], wargs[2];

    for (int i = 0; i < 4; i++) {
        rargs[i] = (ConcWorkerArg){.db = db, .tid = i, .stop_flag = &stop_flag, .read_ops = &read_ops};
        ASSERT_TRUE(pthread_create(&readers[i], NULL, conc_reader_fn, &rargs[i]) == 0);
    }
    for (int i = 0; i < 2; i++) {
        sargs[i] = (ConcWorkerArg){.db = db, .tid = 10 + i, .stop_flag = &stop_flag, .read_ops = &read_ops};
        ASSERT_TRUE(pthread_create(&scanners[i], NULL, conc_scanner_fn, &sargs[i]) == 0);
    }
    wargs[0] = (ConcWorkerArg){.db = db, .tid = 0, .stop_flag = &stop_flag, .write_ops = &write_ops};
    wargs[1] = (ConcWorkerArg){.db = db, .tid = 1, .stop_flag = &stop_flag, .write_ops = &write_ops};
    ASSERT_TRUE(pthread_create(&writers[0], NULL, conc_writer_fn, &wargs[0]) == 0);
    ASSERT_TRUE(pthread_create(&writers[1], NULL, conc_ovf_writer_fn, &wargs[1]) == 0);

    for (int i = 0; i < 2; i++) ASSERT_TRUE(pthread_join(writers[i], NULL) == 0);
    atomic_store_explicit(&stop_flag, 1, memory_order_release);
    for (int i = 0; i < 4; i++) ASSERT_TRUE(pthread_join(readers[i], NULL) == 0);
    for (int i = 0; i < 2; i++) ASSERT_TRUE(pthread_join(scanners[i], NULL) == 0);

    verify_db(db, "after concurrent scan+overflow+eviction");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_multi_restart_durability_cycle(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "restarts");

    int expected[200];
    for (int i = 0; i < 200; i++) expected[i] = -1;

    for (int round = 0; round < 15; round++) {
        CbtreeDB *db = NULL;
        CbtreeOptions opts = {.page_size = 512, .auto_checkpoint_frames = -1};
        ASSERT_OK(cbtree_open(path, &opts, &db));
        verify_db(db, "restart cycle open");

        /* Check all previously committed keys survived restart */
        for (int i = 0; i < 200; i++) {
            char k[32], got[32];
            snprintf(k, sizeof(k), "r-%03d", i);
            size_t glen = 0;
            CbtreeStatus st = cbtree_get_into(db, k, strlen(k), got, sizeof(got), &glen);
            if (expected[i] < 0) {
                ASSERT_TRUE(st == CBTREE_ERR_NOT_FOUND);
            } else {
                char want[32];
                snprintf(want, sizeof(want), "round-%d", expected[i]);
                ASSERT_TRUE(st == CBTREE_OK && glen == strlen(want) && memcmp(got, want, glen) == 0);
            }
        }

        /* Mutate a slice of keys */
        for (int j = 0; j < 20; j++) {
            int idx = (round * 13 + j * 7) % 200;
            char k[32], v[32];
            snprintf(k, sizeof(k), "r-%03d", idx);
            if (j % 4 == 0 && expected[idx] >= 0) {
                bool del = false;
                ASSERT_OK(cbtree_delete(db, k, strlen(k), &del));
                ASSERT_TRUE(del);
                expected[idx] = -1;
            } else {
                snprintf(v, sizeof(v), "round-%d", round);
                ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
                expected[idx] = round;
            }
        }

        /* Checkpoint only on every 3rd round so other rounds test WAL-only recovery */
        if (round % 3 == 0) {
            ASSERT_OK(cbtree_checkpoint(db));
        }
        ASSERT_OK(cbtree_close(db));
    }

    cleanup_db_files(path);
    tests_run++;
}

static void test_nvme_prealloc_wal_crash_recovery(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "nvme_prealloc");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {
        .page_size = 512,
        .cache_size = 32,
        .auto_checkpoint_frames = -1,
        .wal_prealloc_bytes = 256 * 1024,
        .disable_sync = false, /* real RWF_DSYNC durability */
    };
    ASSERT_OK(cbtree_open(path, &opts, &db));

    for (int i = 0; i < 40; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "nvme-%03d", i);
        snprintf(v, sizeof(v), "durable-%03d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    CbtreeWALInfo wi;
    ASSERT_OK(cbtree_wal_info(db, &wi));
    int64_t valid_end = wi.valid_end_offset;
#if defined(__linux__)
    ASSERT_TRUE(wi.file_size >= 256 * 1024);
#else
    ASSERT_TRUE(wi.file_size >= valid_end);
#endif
    cbtree_wal_info_free(&wi);
    ASSERT_OK(cbtree_close(db));

    /* Inject torn garbage right at valid_end inside the preallocated WAL */
    char wal_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    int wfd = open(wal_path, O_RDWR);
    ASSERT_TRUE(wfd >= 0);
    const char *torn = "TORN-NVME-POWERLOSS-FRAME-BYTES";
    ASSERT_TRUE(test_pwrite_full(wfd, torn, strlen(torn), (off_t)valid_end) == 0);
    close(wfd);

    /* Reopen: all 40 committed keys must survive, torn bytes must be ignored & zero-sentineled */
    ASSERT_OK(cbtree_open(path, &opts, &db));
    verify_db(db, "nvme prealloc crash recovery");
    for (int i = 0; i < 40; i++) {
        char k[32], want[32], got[64];
        snprintf(k, sizeof(k), "nvme-%03d", i);
        snprintf(want, sizeof(want), "durable-%03d", i);
        size_t glen = 0;
        ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &glen));
        ASSERT_TRUE(glen == strlen(want) && memcmp(got, want, glen) == 0);
    }

    /* Append 40 more keys, checkpoint (exercises io_uring + RWF_DSYNC), delete WAL, reopen */
    for (int i = 40; i < 80; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "nvme-%03d", i);
        snprintf(v, sizeof(v), "durable-%03d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));
    unlink(wal_path);

    ASSERT_OK(cbtree_open(path, NULL, &db));
    verify_db(db, "nvme prealloc after checkpoint & wal delete");
    for (int i = 0; i < 80; i++) {
        char k[32], want[32], got[64];
        snprintf(k, sizeof(k), "nvme-%03d", i);
        snprintf(want, sizeof(want), "durable-%03d", i);
        size_t glen = 0;
        ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &glen));
        ASSERT_TRUE(glen == strlen(want) && memcmp(got, want, glen) == 0);
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    int tid;
    int n_ops;
} GroupCommitArg;

static void *group_commit_writer_fn(void *arg) {
    GroupCommitArg *a = (GroupCommitArg *)arg;
    for (int i = 0; i < a->n_ops; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "gc-%02d-%03d", a->tid, i);
        snprintf(v, sizeof(v), "durable-%02d-%03d", a->tid, i);
        ASSERT_OK(cbtree_put(a->db, k, strlen(k), v, strlen(v)));
    }
    return NULL;
}

static void test_concurrent_sync_group_commit(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "group_commit");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {
        .page_size = 4096,
        .cache_size = 64,
        .auto_checkpoint_frames = -1,
        .wal_prealloc_bytes = 256 * 1024,
        .disable_sync = false, /* real fdatasync group commit */
    };
    ASSERT_OK(cbtree_open(path, &opts, &db));

    enum { N_THREADS = 8, OPS_PER_TH = 15 };
    pthread_t th[N_THREADS];
    GroupCommitArg args[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) {
        args[i] = (GroupCommitArg){.db = db, .tid = i, .n_ops = OPS_PER_TH};
        ASSERT_TRUE(pthread_create(&th[i], NULL, group_commit_writer_fn, &args[i]) == 0);
    }
    for (int i = 0; i < N_THREADS; i++) {
        ASSERT_TRUE(pthread_join(th[i], NULL) == 0);
    }
    verify_db(db, "after group commit writes");
    ASSERT_OK(cbtree_close(db));

    /* Reopen without checkpoint: every single committed key must survive in WAL */
    ASSERT_OK(cbtree_open(path, &opts, &db));
    verify_db(db, "after group commit reopen");
    for (int t = 0; t < N_THREADS; t++) {
        for (int i = 0; i < OPS_PER_TH; i++) {
            char k[32], want[32], got[64];
            snprintf(k, sizeof(k), "gc-%02d-%03d", t, i);
            snprintf(want, sizeof(want), "durable-%02d-%03d", t, i);
            size_t glen = 0;
            ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &glen));
            ASSERT_TRUE(glen == strlen(want) && memcmp(got, want, glen) == 0);
        }
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_logical_wal_batch_crash_recovery(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "logical_batch");

    CbtreeDB *db = NULL;
    CbtreeOptions opts = {
        .page_size = 4096,
        .cache_size = 256,
        .auto_checkpoint_frames = -1,
        .wal_prealloc_bytes = 512 * 1024,
        .disable_sync = false, /* real fdatasync durability */
    };
    ASSERT_OK(cbtree_open(path, &opts, &db));

    enum { BN = 500 };
    char ks[BN][24], vs[BN][32];
    const void *kptrs[BN], *vptrs[BN];
    size_t klens[BN], vlens[BN];
    for (int i = 0; i < BN; i++) {
        klens[i] = (size_t)snprintf(ks[i], sizeof(ks[i]), "lb-%05d", (i * 7919) % BN);
        vlens[i] = (size_t)snprintf(vs[i], sizeof(vs[i]), "batch-durable-%05d", (i * 7919) % BN);
        kptrs[i] = ks[i];
        vptrs[i] = vs[i];
    }

    ASSERT_OK(cbtree_put_batch(db, kptrs, klens, vptrs, vlens, BN));
    CbtreeWALInfo wi;
    ASSERT_OK(cbtree_wal_info(db, &wi));
    int64_t valid_end = wi.valid_end_offset;
    cbtree_wal_info_free(&wi);
    ASSERT_OK(cbtree_close(db));

    /* Inject torn write tail after the committed Logical WAL batch */
    char wal_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    int wfd = open(wal_path, O_RDWR);
    ASSERT_TRUE(wfd >= 0);
    const char *torn = "WALL-TORN-UNCOMMITTED-CRASH-TAIL";
    ASSERT_TRUE(test_pwrite_full(wfd, torn, strlen(torn), (off_t)valid_end) == 0);
    close(wfd);

    /* Reopen: all 500 keys must recover from Logical WAL! */
    ASSERT_OK(cbtree_open(path, &opts, &db));
    verify_db(db, "after logical WAL replay");
    for (int i = 0; i < BN; i++) {
        char k[24], want[32], got[64];
        snprintf(k, sizeof(k), "lb-%05d", i);
        snprintf(want, sizeof(want), "batch-durable-%05d", i);
        size_t glen = 0;
        ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &glen));
        ASSERT_TRUE(glen == strlen(want) && memcmp(got, want, glen) == 0);
    }

    /* Checkpoint (exercises Doublewrite + io_uring), delete WAL, reopen and verify! */
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));
    unlink(wal_path);

    ASSERT_OK(cbtree_open(path, NULL, &db));
    verify_db(db, "after logical batch doublewrite checkpoint");
    for (int i = 0; i < BN; i++) {
        char k[24], want[32], got[64];
        snprintf(k, sizeof(k), "lb-%05d", i);
        snprintf(want, sizeof(want), "batch-durable-%05d", i);
        size_t glen = 0;
        ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &glen));
        ASSERT_TRUE(glen == strlen(want) && memcmp(got, want, glen) == 0);
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_bidirectional_iterator(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "iter");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 512;
    opts.cache_size = 32;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    /* Empty DB iterator */
    CbtreeIter *it = cbtree_iter_new(db);
    ASSERT_TRUE(it != NULL);
    ASSERT_OK(cbtree_iter_seek_first(it));
    ASSERT_TRUE(!cbtree_iter_valid(it));
    ASSERT_OK(cbtree_iter_seek_last(it));
    ASSERT_TRUE(!cbtree_iter_valid(it));

    /* Insert 120 keys + 1 overflow value */
    for (int i = 0; i < 120; i++) {
        char k[24], v[32];
        snprintf(k, sizeof(k), "key-%04d", i * 2);
        snprintf(v, sizeof(v), "val-%04d", i * 2);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    uint8_t big[1500];
    memset(big, 'Z', sizeof(big));
    ASSERT_OK(cbtree_put(db, "key-0101", 8, big, sizeof(big)));

    /* Full forward walk */
    int fwd = 0;
    ASSERT_OK(cbtree_iter_seek_first(it));
    while (cbtree_iter_valid(it)) {
        size_t kl = 0, vl = 0;
        const uint8_t *kp = cbtree_iter_key(it, &kl);
        const uint8_t *vp = cbtree_iter_val(it, &vl);
        ASSERT_TRUE(kp != NULL && kl == 8);
        if (memcmp(kp, "key-0101", 8) == 0) {
            ASSERT_TRUE(vl == sizeof(big) && memcmp(vp, big, sizeof(big)) == 0);
        }
        fwd++;
        ASSERT_OK(cbtree_iter_next(it));
    }
    ASSERT_TRUE(fwd == 121);

    /* Full reverse walk */
    int rev = 0;
    ASSERT_OK(cbtree_iter_seek_last(it));
    while (cbtree_iter_valid(it)) {
        rev++;
        ASSERT_OK(cbtree_iter_prev(it));
    }
    ASSERT_TRUE(rev == 121);

    /* Seek exact, between keys, and past end */
    ASSERT_OK(cbtree_iter_seek(it, "key-0051", 8));
    ASSERT_TRUE(cbtree_iter_valid(it));
    size_t kl = 0;
    const uint8_t *kp = cbtree_iter_key(it, &kl);
    ASSERT_TRUE(kl == 8 && memcmp(kp, "key-0052", 8) == 0);
    ASSERT_OK(cbtree_iter_prev(it));
    kp = cbtree_iter_key(it, &kl);
    ASSERT_TRUE(kl == 8 && memcmp(kp, "key-0050", 8) == 0);

    /* Concurrent modification mid-iteration */
    ASSERT_OK(cbtree_put(db, "key-0051", 8, "mid", 3));
    ASSERT_OK(cbtree_iter_next(it));
    kp = cbtree_iter_key(it, &kl);
    ASSERT_TRUE(kl == 8 && memcmp(kp, "key-0051", 8) == 0);

    ASSERT_OK(cbtree_iter_seek(it, "zzz", 3));
    ASSERT_TRUE(!cbtree_iter_valid(it));

    cbtree_iter_free(it);
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_write_batch_mixed_and_recovery(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "wbatch");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 4096;
    opts.cache_size = 256;
    opts.disable_sync = false;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    CbtreeWriteBatch *b = cbtree_batch_new();
    ASSERT_TRUE(b != NULL);
    for (int i = 0; i < 100; i++) {
        char k[24], v[32];
        snprintf(k, sizeof(k), "wb-%04d", i);
        snprintf(v, sizeof(v), "v1-%04d", i);
        ASSERT_OK(cbtree_batch_put(b, k, strlen(k), v, strlen(v)));
    }
    /* Delete even keys, then re-insert key 0 and overwrite key 1 in the SAME atomic batch! */
    for (int i = 0; i < 100; i += 2) {
        char k[24];
        snprintf(k, sizeof(k), "wb-%04d", i);
        ASSERT_OK(cbtree_batch_delete(b, k, strlen(k)));
    }
    ASSERT_OK(cbtree_batch_put(b, "wb-0000", 7, "reborn", 6));
    ASSERT_OK(cbtree_batch_put(b, "wb-0001", 7, "updated", 7));
    ASSERT_TRUE(cbtree_batch_count(b) == 152);
    ASSERT_OK(cbtree_batch_commit(db, b));
    cbtree_batch_clear(b);
    ASSERT_TRUE(cbtree_batch_count(b) == 0);
    cbtree_batch_free(b);

    /* Reopen WITHOUT checkpoint to test WALL logical WAL replay of both PUT and DELETE! */
    ASSERT_OK(cbtree_close(db));
    ASSERT_OK(cbtree_open(path, &opts, &db));

    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));

    char got[64];
    size_t gl = 0;
    ASSERT_OK(cbtree_get_into(db, "wb-0000", 7, got, sizeof(got), &gl));
    ASSERT_TRUE(gl == 6 && memcmp(got, "reborn", 6) == 0);
    ASSERT_OK(cbtree_get_into(db, "wb-0001", 7, got, sizeof(got), &gl));
    ASSERT_TRUE(gl == 7 && memcmp(got, "updated", 7) == 0);

    bool ex = true;
    ASSERT_OK(cbtree_exists(db, "wb-0002", 7, &ex));
    ASSERT_TRUE(!ex);
    ASSERT_OK(cbtree_exists(db, "wb-0003", 7, &ex));
    ASSERT_TRUE(ex);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_flock_readonly_and_api_ergonomics(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "ergo");
    CbtreeOptions opts = cbtree_options_default();
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    ASSERT_OK(cbtree_put(db, "alpha", 5, "0123456789", 10));
    ASSERT_OK(cbtree_sync(db));

    /* Second RW open on the same file must fail with CBTREE_ERR_LOCKED */
    CbtreeDB *db2 = NULL;
    ASSERT_TRUE(cbtree_open(path, &opts, &db2) == CBTREE_ERR_LOCKED);
    ASSERT_TRUE(db2 == NULL);

    /* cbtree_get_into truncation returns CBTREE_ERR_BUFFER_TOO_SMALL while setting true length */
    char small[4];
    size_t true_len = 0;
    ASSERT_TRUE(cbtree_get_into(db, "alpha", 5, small, sizeof(small), &true_len) == CBTREE_ERR_BUFFER_TOO_SMALL);
    ASSERT_TRUE(true_len == 10 && memcmp(small, "0123", 4) == 0);

    /* cbtree_exists */
    bool ex = false;
    ASSERT_OK(cbtree_exists(db, "alpha", 5, &ex));
    ASSERT_TRUE(ex);
    ASSERT_OK(cbtree_exists(db, "missing", 7, &ex));
    ASSERT_TRUE(!ex);

    /* cbtree_try_begin returns CBTREE_ERR_TX_ACTIVE when another tx is active */
    CbtreeTx *tx1 = NULL, *tx2 = NULL;
    ASSERT_OK(cbtree_try_begin(db, &tx1));
    ASSERT_TRUE(cbtree_try_begin(db, &tx2) == CBTREE_ERR_TX_ACTIVE);
    ASSERT_OK(cbtree_tx_put(tx1, "beta", 4, "hello", 5));
    ASSERT_OK(cbtree_tx_commit(tx1));

    ASSERT_OK(cbtree_close(db));

    /* Read-only mode allows multiple concurrent shared readers and rejects writes */
    CbtreeOptions ro = cbtree_options_default();
    ro.read_only = true;
    CbtreeDB *r1 = NULL, *r2 = NULL;
    ASSERT_OK(cbtree_open(path, &ro, &r1));
    ASSERT_OK(cbtree_open(path, &ro, &r2));
    ASSERT_TRUE(cbtree_open(path, &opts, &db2) == CBTREE_ERR_LOCKED);

    ASSERT_TRUE(cbtree_put(r1, "x", 1, "y", 1) == CBTREE_ERR_READ_ONLY);
    ASSERT_TRUE(cbtree_delete(r1, "alpha", 5, NULL) == CBTREE_ERR_READ_ONLY);
    ASSERT_TRUE(cbtree_checkpoint(r1) == CBTREE_ERR_READ_ONLY);
    ASSERT_TRUE(cbtree_sync(r1) == CBTREE_ERR_READ_ONLY);

    char got[32];
    size_t gl = 0;
    ASSERT_OK(cbtree_get_into(r2, "beta", 4, got, sizeof(got), &gl));
    ASSERT_TRUE(gl == 5 && memcmp(got, "hello", 5) == 0);

    ASSERT_OK(cbtree_close(r2));
    ASSERT_OK(cbtree_close(r1));
    cleanup_db_files(path);
    tests_run++;
}

static void test_online_backup_and_compact(void) {
    char path[256], bak_path[264];
    make_temp_db_path(path, sizeof(path), "comp");
    snprintf(bak_path, sizeof(bak_path), "%s.bak", path);
    unlink(bak_path);

    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 1024;
    opts.cache_size = 128;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    for (int i = 0; i < 400; i++) {
        char k[24], v[64];
        snprintf(k, sizeof(k), "ck-%04d", i);
        snprintf(v, sizeof(v), "compact-value-payload-%04d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    uint8_t big[3000];
    memset(big, 'Q', sizeof(big));
    ASSERT_OK(cbtree_put(db, "ck-big", 6, big, sizeof(big)));

    /* Delete 350 keys to leave substantial free pages */
    for (int i = 0; i < 350; i++) {
        char k[24];
        snprintf(k, sizeof(k), "ck-%04d", i);
        bool del = false;
        ASSERT_OK(cbtree_delete(db, k, strlen(k), &del));
        ASSERT_TRUE(del);
    }
    ASSERT_OK(cbtree_checkpoint(db));

    CbtreeStats before_st;
    ASSERT_OK(cbtree_stats(db, &before_st));
    ASSERT_TRUE(before_st.free_page_count > 0);

    /* Online backup produces a valid standalone copy */
    ASSERT_OK(cbtree_backup(db, bak_path));
    CbtreeDB *bdb = NULL;
    CbtreeOptions ro = cbtree_options_default();
    ro.read_only = true;
    ASSERT_OK(cbtree_open(bak_path, &ro, &bdb));
    char err[256];
    ASSERT_OK(cbtree_verify(bdb, err, sizeof(err)));
    CbtreeStats bak_st;
    ASSERT_OK(cbtree_stats(bdb, &bak_st));
    ASSERT_TRUE(bak_st.entry_count == 51);
    ASSERT_OK(cbtree_close(bdb));
    unlink(bak_path);

    /* Online compact reclaims free pages and shrinks DB file */
    ASSERT_OK(cbtree_compact(db));
    CbtreeStats after_st;
    ASSERT_OK(cbtree_stats(db, &after_st));
    ASSERT_TRUE(after_st.entry_count == 51);
    ASSERT_TRUE(after_st.free_page_count == 0);
    ASSERT_TRUE(after_st.db_file_bytes < before_st.db_file_bytes);
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));

    /* Reopen compacted DB and verify all remaining keys + overflow value */
    ASSERT_OK(cbtree_close(db));
    ASSERT_OK(cbtree_open(path, &opts, &db));
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    for (int i = 350; i < 400; i++) {
        char k[24], want[64], got[64];
        snprintf(k, sizeof(k), "ck-%04d", i);
        snprintf(want, sizeof(want), "compact-value-payload-%04d", i);
        size_t gl = 0;
        ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl));
        ASSERT_TRUE(gl == strlen(want) && memcmp(got, want, gl) == 0);
    }
    uint8_t *big_got = NULL;
    size_t big_len = 0;
    ASSERT_OK(cbtree_get(db, "ck-big", 6, &big_got, &big_len));
    ASSERT_TRUE(big_len == sizeof(big) && memcmp(big_got, big, sizeof(big)) == 0);
    free(big_got);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static int backup_self_count(CbtreeDB *db, const char *pfx, int n) {
    int c = 0;
    for (int i = 0; i < n; i++) {
        char k[32];
        snprintf(k, sizeof(k), "%s%04d", pfx, i);
        bool e = false;
        ASSERT_OK(cbtree_exists(db, k, strlen(k), &e));
        c += e;
    }
    return c;
}

static void backup_self_put(CbtreeDB *db, const char *pfx, int n) {
    for (int i = 0; i < n; i++) {
        char k[32];
        snprintf(k, sizeof(k), "%s%04d", pfx, i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "v", 1));
    }
}

/* cbtree_backup() onto the open database's own file (under any name) or its WAL replaced that
 * file with the copy and unlinked the WAL: the handle kept writing to unlinked files, every put
 * and the close returned OK, and all of it was gone on reopen. From a read-only handle it also
 * replaced the locked file, so a writer could then open the path. Such a destination is refused. */
static void test_backup_refuses_own_files(void) {
    char path[256], dot[300], wal[300], bak[300];
    make_temp_db_path(path, sizeof(path), "backup_self");
    snprintf(dot, sizeof(dot), "/tmp/opencode/./%s", strrchr(path, '/') + 1);
    snprintf(wal, sizeof(wal), "%s.wal", path);
    snprintf(bak, sizeof(bak), "%s.bak", path);
    cleanup_db_files(bak);
    CbtreeOptions o = cbtree_options_default();
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &o, &db));
    backup_self_put(db, "before", 100);
    ASSERT_TRUE(cbtree_backup(db, path) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_backup(db, dot) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_backup(db, wal) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_backup(db, bak));
    backup_self_put(db, "after", 1000);
    ASSERT_OK(cbtree_close(db));
    ASSERT_OK(cbtree_open(path, &o, &db));
    ASSERT_TRUE(backup_self_count(db, "before", 100) == 100);
    ASSERT_TRUE(backup_self_count(db, "after", 1000) == 1000);
    ASSERT_OK(cbtree_close(db));

    CbtreeOptions ro = o;
    ro.read_only = true;
    ASSERT_OK(cbtree_open(path, &ro, &db));
    ASSERT_TRUE(cbtree_backup(db, dot) == CBTREE_ERR_INVALID_ARG);
    CbtreeDB *w = NULL;
    ASSERT_TRUE(cbtree_open(path, &o, &w) == CBTREE_ERR_LOCKED);
    ASSERT_OK(cbtree_close(db));

    ASSERT_OK(cbtree_open(bak, &o, &db));
    ASSERT_TRUE(backup_self_count(db, "before", 100) == 100);
    ASSERT_TRUE(backup_self_count(db, "after", 1000) == 0);
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(bak);
    cleanup_db_files(path);
    tests_run++;
}

static void test_review_bug1_wall_walf_ordering(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "bug1");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 4096;
    opts.cache_size = 256;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    /* 1. WALL put keyA, then WALF explicit tx delete keyA */
    const void *ka[1] = {"keyA"}, *va[1] = {"v1"};
    size_t kla[1] = {4}, vla[1] = {2};
    ASSERT_OK(cbtree_put_batch(db, ka, kla, va, vla, 1));

    CbtreeTx *tx = NULL;
    ASSERT_OK(cbtree_begin(db, &tx));
    bool del = false;
    ASSERT_OK(cbtree_tx_delete(tx, "keyA", 4, &del));
    ASSERT_TRUE(del);
    ASSERT_OK(cbtree_tx_commit(tx));

    /* 2. WALL put keyB=small, then overflow put_batch keyB=8000B (WALF tx) */
    const void *kb[1] = {"keyB"}, *vb1[1] = {"small"};
    size_t klb[1] = {4}, vlb1[1] = {5};
    ASSERT_OK(cbtree_put_batch(db, kb, klb, vb1, vlb1, 1));

    uint8_t big[8000];
    memset(big, 'B', sizeof(big));
    const void *vb2[1] = {big};
    size_t vlb2[1] = {sizeof(big)};
    ASSERT_OK(cbtree_put_batch(db, kb, klb, vb2, vlb2, 1));

    /* Reopen without checkpoint (crash recovery path) */
    ASSERT_OK(cbtree_close(db));
    ASSERT_OK(cbtree_open(path, &opts, &db));

    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));

    bool ex = true;
    ASSERT_OK(cbtree_exists(db, "keyA", 4, &ex));
    ASSERT_TRUE(!ex);

    uint8_t *got = NULL;
    size_t gl = 0;
    ASSERT_OK(cbtree_get(db, "keyB", 4, &got, &gl));
    ASSERT_TRUE(gl == sizeof(big) && memcmp(got, big, sizeof(big)) == 0);
    free(got);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_review_bug2_batch_exceeds_cache_no_steal(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "bug2");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 1024;
    opts.cache_size = 64; /* Tiny cache << 512-key batch */
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    /* Populate 2,000 keys across many leaves */
    for (int i = 0; i < 2000; i++) {
        char k[24], v[32];
        snprintf(k, sizeof(k), "ns-%05d", i);
        snprintf(v, sizeof(v), "init-%05d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }

    /* Single 512-key uniform batch spanning > 64 leaves */
    const int BN = 512;
    char ks[512][24], vs[512][32];
    const void *kp[512], *vp[512];
    size_t kl[512], vl[512];
    for (int i = 0; i < BN; i++) {
        int id = (i * 2000) / BN;
        snprintf(ks[i], sizeof(ks[i]), "ns-%05d", id);
        snprintf(vs[i], sizeof(vs[i]), "batch2-%05d", id);
        kp[i] = ks[i]; kl[i] = strlen(ks[i]);
        vp[i] = vs[i]; vl[i] = strlen(vs[i]);
    }
    ASSERT_OK(cbtree_put_batch(db, kp, kl, vp, vl, (size_t)BN));

    for (int i = 0; i < BN; i++) {
        char got[64];
        size_t gl = 0;
        ASSERT_OK(cbtree_get_into(db, ks[i], kl[i], got, sizeof(got), &gl));
        ASSERT_TRUE(gl == vl[i] && memcmp(got, vs[i], gl) == 0);
    }
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_put(db, "after-batch", 11, "ok", 2));
    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    _Atomic int stop;
} Bug3WriterArg;

static void *bug3_writer_fn(void *arg) {
    Bug3WriterArg *a = (Bug3WriterArg *)arg;
    uint8_t *buf = malloc(40960);
    int iter = 0;
    while (!atomic_load_explicit(&a->stop, memory_order_acquire)) {
        memset(buf, 'A' + (iter % 26), 40960);
        if (cbtree_put(a->db, "big-aba", 7, buf, 40960) != CBTREE_OK) break;
        iter++;
    }
    free(buf);
    return NULL;
}

static void test_review_bug3_concurrent_overflow_aba(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "bug3");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 4096;
    opts.cache_size = 128;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    uint8_t *init_buf = malloc(40960);
    memset(init_buf, 'A', 40960);
    ASSERT_OK(cbtree_put(db, "big-aba", 7, init_buf, 40960));
    free(init_buf);

    Bug3WriterArg warg = {.db = db};
    atomic_init(&warg.stop, 0);
    pthread_t wt;
    ASSERT_TRUE(pthread_create(&wt, NULL, bug3_writer_fn, &warg) == 0);

    uint8_t *rbuf = malloc(40960);
    for (int i = 0; i < 4000; i++) {
        size_t rl = 0;
        CbtreeStatus st = cbtree_get_into(db, "big-aba", 7, rbuf, 40960, &rl);
        ASSERT_OK(st);
        ASSERT_TRUE(rl == 40960);
        uint8_t ch = rbuf[0];
        ASSERT_TRUE(ch >= 'A' && ch <= 'Z');
        for (size_t j = 0; j < 40960; j++) {
            ASSERT_TRUE(rbuf[j] == ch); /* Zero torn/mixed-version reads! */
        }
    }
    atomic_store_explicit(&warg.stop, 1, memory_order_release);
    pthread_join(wt, NULL);
    free(rbuf);

    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    int seen;
} NestedScanCtx;

static bool nested_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    NestedScanCtx *c = (NestedScanCtx *)ud;
    char got[64];
    size_t gl = 0;
    if (cbtree_get_into(c->db, k, kl, got, sizeof(got), &gl) != CBTREE_OK) return false;
    if (gl != vl || memcmp(got, v, vl) != 0) return false;
    c->seen++;
    return true;
}

static void *short_lived_reader_fn(void *arg) {
    CbtreeDB *db = (CbtreeDB *)arg;
    char got[32];
    size_t gl = 0;
    (void)cbtree_get_into(db, "ebr-0001", 8, got, sizeof(got), &gl);
    return NULL;
}

static void test_review_q3_ebr_nesting_and_300_threads(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "q3ebr");
    CbtreeOptions opts = cbtree_options_default();
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 50; i++) {
        char k[24], v[24];
        snprintf(k, sizeof(k), "ebr-%04d", i);
        snprintf(v, sizeof(v), "val-%04d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }

    /* 1. Nested cbtree_get_into inside cbtree_scan callback */
    NestedScanCtx nctx = {.db = db, .seen = 0};
    ASSERT_OK(cbtree_scan(db, NULL, 0, NULL, 0, 0, nested_scan_cb, &nctx));
    ASSERT_TRUE(nctx.seen == 50);

    /* 2. Spawn > 256 sequential lifetime threads to verify TLS slot recycling */
    for (int i = 0; i < 300; i++) {
        pthread_t th;
        ASSERT_TRUE(pthread_create(&th, NULL, short_lived_reader_fn, db) == 0);
        pthread_join(th, NULL);
    }

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #1: put_batch WALF fallback must not publish leaves carrying the integer parent hint. */
static void test_issue1_walf_fallback_clears_swizzle_hint(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue1");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 64;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    static uint8_t val[2000];
    memset(val, 'v', sizeof(val));
    for (int i = 0; i < 2000; i++) {
        char k[16];
        snprintf(k, sizeof(k), "k%06d", i * 10);
        ASSERT_OK(cbtree_put(db, k, strlen(k), val, 1000));
    }
    ASSERT_OK(cbtree_checkpoint(db));

    for (int round = 0; round < 6; round++) {
        /* 40 large values split ~20 leaves (> cache.cap dirty pages) + 7 small non-splitting puts. */
        enum { B = 47 };
        char kb[B][16];
        const void *ks[B], *vs[B];
        size_t kl[B], vl[B];
        for (int j = 0; j < B; j++) {
            if (j < 40) {
                int i = ((j / 2) * 80 + round * 3) % 2000;
                snprintf(kb[j], sizeof(kb[j]), "k%06d", i * 10 + 1 + (j % 2) + 2 * (round % 4));
                vl[j] = 1900;
            } else {
                snprintf(kb[j], sizeof(kb[j]), "k%06d", ((1000 + j * 70 + round * 7) % 2000) * 10);
                vl[j] = 20;
            }
            ks[j] = kb[j];
            kl[j] = strlen(kb[j]);
            vs[j] = val;
        }
        ASSERT_OK(cbtree_put_batch(db, ks, kl, vs, vl, B));
        /* Replacing the published leaves retires them (dereferenced the bogus hint before). */
        for (int j = 0; j < B; j++) ASSERT_OK(cbtree_put(db, ks[j], kl[j], "z", 1));
    }
    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #2: logical WAL batches written with a large cache must replay under a smaller cache. */
static void test_issue2_reopen_with_smaller_cache(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue2");
    CbtreeOptions big = cbtree_options_default();
    big.cache_size = 4096;
    big.auto_checkpoint_frames = -1;
    big.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &big, &db));
    enum { N = 20000 };
    static char kbuf[N][16];
    static const void *ks[N], *vs[N];
    static size_t kl[N], vl[N];
    for (int i = 0; i < N; i++) {
        snprintf(kbuf[i], sizeof(kbuf[i]), "k%08d", i);
        ks[i] = kbuf[i];
        kl[i] = strlen(kbuf[i]);
        vs[i] = "value_0123456789";
        vl[i] = 16;
    }
    ASSERT_OK(cbtree_put_batch(db, ks, kl, vs, vl, N));
    ASSERT_OK(cbtree_checkpoint(db));
    /* 20 logical batches of 100 keys spread over the keyspace: ~800 dirty leaves, no checkpoint. */
    for (int b = 0; b < 20; b++) {
        const void *bk[100], *bv[100];
        size_t bkl[100], bvl[100];
        for (int j = 0; j < 100; j++) {
            int i = (j * 200 + b * 7) % N;
            bk[j] = ks[i];
            bkl[j] = kl[i];
            bv[j] = "NEWVAL_abcdefghi";
            bvl[j] = 16;
        }
        ASSERT_OK(cbtree_put_batch(db, bk, bkl, bv, bvl, 100));
    }
    ASSERT_OK(cbtree_close(db));

    for (int ro = 0; ro < 2; ro++) {
        CbtreeOptions small = cbtree_options_default();
        small.cache_size = 64;
        small.disable_sync = true;
        small.read_only = (ro == 1);
        ASSERT_OK(cbtree_open(path, &small, &db));
        for (int b = 0; b < 20; b++) {
            for (int j = 0; j < 100; j++) {
                int i = (j * 200 + b * 7) % N;
                char got[32];
                size_t gl = 0;
                ASSERT_OK(cbtree_get_into(db, ks[i], kl[i], got, sizeof(got), &gl));
                ASSERT_TRUE(gl == 16 && memcmp(got, "NEWVAL_", 7) == 0);
            }
        }
        char err[256];
        ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
        ASSERT_OK(cbtree_close(db));
    }
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    _Atomic int stop;
} OverflowWriterArg;

static void *issue3_writer_fn(void *arg) {
    OverflowWriterArg *a = (OverflowWriterArg *)arg;
    uint8_t *buf = malloc(40000);
    for (int iter = 0; !atomic_load_explicit(&a->stop, memory_order_acquire); iter++) {
        memset(buf, 'A' + (iter % 26), 40000);
        if (cbtree_put(a->db, "big", 3, buf, 40000) != CBTREE_OK) break;
    }
    free(buf);
    return NULL;
}

typedef struct {
    int calls;
    bool torn;
} UniformCheck;

static bool issue3_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)k;
    (void)kl;
    UniformCheck *u = (UniformCheck *)ud;
    u->calls++;
    if (vl != 40000) u->torn = true;
    for (size_t j = 1; j < vl; j++) {
        if (v[j] != v[0]) {
            u->torn = true;
            break;
        }
    }
    return true;
}

/* Issue #3: lock-free scans, iterators and gets over a concurrently overwritten overflow value
 * never surface the private retry status or spurious corruption. */
static void test_issue3_concurrent_overflow_scan_iter_get(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue3");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 1024;
    opts.disable_sync = true;
    opts.auto_checkpoint_frames = -1;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 100; i++) {
        char k[16];
        snprintf(k, sizeof(k), "a%04d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "x", 1));
    }
    uint8_t *init = malloc(40000);
    memset(init, 'A', 40000);
    ASSERT_OK(cbtree_put(db, "big", 3, init, 40000));
    free(init);

    OverflowWriterArg warg = {.db = db};
    atomic_init(&warg.stop, 0);
    pthread_t wt;
    ASSERT_TRUE(pthread_create(&wt, NULL, issue3_writer_fn, &warg) == 0);

    uint8_t *rbuf = malloc(40000);
    CbtreeIter *it = cbtree_iter_new(db);
    ASSERT_TRUE(it != NULL);
    for (int i = 0; i < 1500; i++) {
        UniformCheck u = {0};
        ASSERT_OK(cbtree_prefix_scan(db, "big", 3, 0, issue3_scan_cb, &u));
        ASSERT_TRUE(u.calls == 1 && !u.torn);

        ASSERT_OK(cbtree_iter_seek(it, "big", 3));
        ASSERT_TRUE(cbtree_iter_valid(it));
        size_t ivl = 0;
        const uint8_t *iv = cbtree_iter_val(it, &ivl);
        UniformCheck ui = {0};
        issue3_scan_cb(NULL, 0, iv, ivl, &ui);
        ASSERT_TRUE(!ui.torn);
        ASSERT_OK(cbtree_iter_prev(it));
        ASSERT_OK(cbtree_iter_next(it));

        size_t rl = 0;
        ASSERT_OK(cbtree_get_into(db, "big", 3, rbuf, 40000, &rl));
        UniformCheck ug = {0};
        issue3_scan_cb(NULL, 0, rbuf, rl, &ug);
        ASSERT_TRUE(!ug.torn);
    }
    atomic_store_explicit(&warg.stop, 1, memory_order_release);
    pthread_join(wt, NULL);
    cbtree_iter_free(it);
    free(rbuf);

    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    pthread_barrier_t *barrier;
    _Atomic int *failures;
} LiveReaderArg;

static void *issue6_live_reader_fn(void *arg) {
    LiveReaderArg *a = (LiveReaderArg *)arg;
    pthread_barrier_wait(a->barrier); /* all readers alive at once */
    for (int i = 0; i < 50; i++) {
        char k[16], got[32];
        size_t gl = 0;
        snprintf(k, sizeof(k), "t%04d", i % 64);
        if (cbtree_get_into(a->db, k, strlen(k), got, sizeof(got), &gl) != CBTREE_OK) {
            atomic_fetch_add(a->failures, 1);
        }
    }
    pthread_barrier_wait(a->barrier);
    return NULL;
}

/* Issue #6: more than CBTREE_EBR_MAX_SLOTS (256) simultaneously live reader threads, with a
 * writer retiring nodes concurrently, must not share EBR slots (ASan catches the UAF). */
static void test_issue6_more_than_256_live_threads(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue6");
    CbtreeOptions opts = cbtree_options_default();
    opts.disable_sync = true;
    opts.ebr_reclaim_threshold = 1;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 64; i++) {
        char k[16];
        snprintf(k, sizeof(k), "t%04d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "v", 1));
    }

    enum { NT = 300 };
    pthread_t th[NT];
    pthread_barrier_t barrier;
    ASSERT_TRUE(pthread_barrier_init(&barrier, NULL, NT + 1) == 0);
    _Atomic int failures = 0;
    LiveReaderArg arg = {.db = db, .barrier = &barrier, .failures = &failures};
    for (int i = 0; i < NT; i++) {
        ASSERT_TRUE(pthread_create(&th[i], NULL, issue6_live_reader_fn, &arg) == 0);
    }
    pthread_barrier_wait(&barrier);
    for (int i = 0; i < 2000; i++) {
        char k[16];
        snprintf(k, sizeof(k), "t%04d", i % 64);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "w", 1));
    }
    pthread_barrier_wait(&barrier);
    for (int i = 0; i < NT; i++) pthread_join(th[i], NULL);
    pthread_barrier_destroy(&barrier);
    ASSERT_TRUE(atomic_load(&failures) == 0);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #7: single put/delete after put_batch stay on the logical WAL (no checkpoint) and
 * recover correctly. */
static void test_issue7_put_delete_after_batch_no_checkpoint(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue7");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 1024;
    opts.disable_sync = true;
    opts.auto_checkpoint_frames = -1;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 500; i++) {
        char k[16];
        snprintf(k, sizeof(k), "m%04d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "base", 4));
    }
    ASSERT_OK(cbtree_checkpoint(db));
    CbtreeStats st0;
    ASSERT_OK(cbtree_stats(db, &st0));

    for (int i = 0; i < 200; i++) {
        char k[16], k2[16], k3[16];
        snprintf(k, sizeof(k), "m%04d", i);
        snprintf(k2, sizeof(k2), "m%04d", i + 200);
        snprintf(k3, sizeof(k3), "n%04d", i);
        const void *kp[1] = {k}, *vp[1] = {"batch"};
        size_t klen[1] = {strlen(k)}, vlen[1] = {5};
        ASSERT_OK(cbtree_put_batch(db, kp, klen, vp, vlen, 1)); /* SET via logical WAL */
        bool del = false;
        ASSERT_OK(cbtree_delete(db, k2, strlen(k2), &del));     /* DEL */
        ASSERT_TRUE(del);
        ASSERT_OK(cbtree_delete(db, "absent", 6, &del));
        ASSERT_TRUE(!del);
        ASSERT_OK(cbtree_put(db, k3, strlen(k3), "single", 6)); /* plain put */
    }
    CbtreeStats st1;
    ASSERT_OK(cbtree_stats(db, &st1));
    ASSERT_TRUE(st1.checkpoint_epoch == st0.checkpoint_epoch); /* no forced checkpoints */

    ASSERT_OK(cbtree_close(db)); /* recover from the WAL */
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 200; i++) {
        char k[16], k2[16], k3[16], got[16];
        size_t gl = 0;
        snprintf(k, sizeof(k), "m%04d", i);
        snprintf(k2, sizeof(k2), "m%04d", i + 200);
        snprintf(k3, sizeof(k3), "n%04d", i);
        ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl));
        ASSERT_TRUE(gl == 5 && memcmp(got, "batch", 5) == 0);
        bool ex = true;
        ASSERT_OK(cbtree_exists(db, k2, strlen(k2), &ex));
        ASSERT_TRUE(!ex);
        ASSERT_OK(cbtree_get_into(db, k3, strlen(k3), got, sizeof(got), &gl));
        ASSERT_TRUE(gl == 6 && memcmp(got, "single", 6) == 0);
    }
    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #9: backups taken from a read-only handle include WAL-only data; stale WAL files next to
 * the destination never get replayed over a fresh backup. */
static void test_issue9_backup_read_only_and_stale_wal(void) {
    char path[256], bak[300], bak_wal[320];
    make_temp_db_path(path, sizeof(path), "issue9");
    snprintf(bak, sizeof(bak), "%s.bak", path);
    snprintf(bak_wal, sizeof(bak_wal), "%s.wal", bak);
    unlink(bak);
    unlink(bak_wal);

    CbtreeOptions opts = cbtree_options_default();
    opts.disable_sync = true;
    opts.auto_checkpoint_frames = -1;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    ASSERT_OK(cbtree_put(db, "ckpt", 4, "1", 1));
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_put(db, "walonly", 7, "2", 1)); /* lives only in the WAL */
    ASSERT_OK(cbtree_close(db));

    CbtreeOptions ro = opts;
    ro.read_only = true;
    ASSERT_OK(cbtree_open(path, &ro, &db));
    ASSERT_OK(cbtree_backup(db, bak));
    ASSERT_OK(cbtree_close(db));

    CbtreeDB *bdb = NULL;
    ASSERT_OK(cbtree_open(bak, &opts, &bdb));
    bool ex = false;
    ASSERT_OK(cbtree_exists(bdb, "walonly", 7, &ex));
    ASSERT_TRUE(ex);
    ASSERT_OK(cbtree_put(bdb, "bakonly", 7, "3", 1)); /* leaves a WAL next to the backup */
    ASSERT_OK(cbtree_close(bdb));

    /* A fresh read-write backup over the same destination must ignore the stale WAL. */
    ASSERT_OK(cbtree_open(path, &opts, &db));
    ASSERT_OK(cbtree_backup(db, bak));
    ASSERT_OK(cbtree_close(db));
    ASSERT_OK(cbtree_open(bak, &opts, &bdb));
    ASSERT_OK(cbtree_exists(bdb, "bakonly", 7, &ex));
    ASSERT_TRUE(!ex);
    ASSERT_OK(cbtree_exists(bdb, "walonly", 7, &ex));
    ASSERT_TRUE(ex);
    ASSERT_OK(cbtree_close(bdb));

    cleanup_db_files(bak);
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #10 helpers: key i holds a 6000-byte overflow value of byte (i % 251) when i % 10 == 0,
 * else "v<i>"; keys with i % 3 == 0 are deleted so compaction renumbers every page. */
enum { I10_N = 2000, I10_BIG = 6000 };

static bool issue10_live(int i) { return i % 3 != 0; }

static bool issue10_val_ok(int i, const uint8_t *v, size_t vl) {
    if (i % 10 == 0) {
        if (vl != I10_BIG) return false;
        for (size_t j = 0; j < vl; j++) {
            if (v[j] != (uint8_t)(i % 251)) return false;
        }
        return true;
    }
    char want[16];
    int wl = snprintf(want, sizeof(want), "v%05d", i);
    return vl == (size_t)wl && memcmp(v, want, vl) == 0;
}

static void issue10_fill(CbtreeDB *db) {
    uint8_t *big = malloc(I10_BIG);
    for (int i = 0; i < I10_N; i++) {
        char k[16], v[16];
        snprintf(k, sizeof(k), "k%05d", i);
        if (i % 10 == 0) {
            memset(big, i % 251, I10_BIG);
            ASSERT_OK(cbtree_put(db, k, strlen(k), big, I10_BIG));
        } else {
            snprintf(v, sizeof(v), "v%05d", i);
            ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        }
    }
    free(big);
    for (int i = 0; i < I10_N; i += 3) {
        char k[16];
        snprintf(k, sizeof(k), "k%05d", i);
        ASSERT_OK(cbtree_delete(db, k, strlen(k), NULL));
    }
    ASSERT_OK(cbtree_checkpoint(db));
}

typedef struct {
    CbtreeDB *db;
    int next;       /* smallest live index not yet seen */
    int seen;
    int bad;
    bool compact;   /* compact from inside the callback at a few points */
} Issue10Scan;

static bool issue10_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    Issue10Scan *s = (Issue10Scan *)ud;
    while (s->next < I10_N && !issue10_live(s->next)) s->next++;
    char want[16];
    int wl = snprintf(want, sizeof(want), "k%05d", s->next);
    if (kl != (size_t)wl || memcmp(k, want, kl) != 0 || !issue10_val_ok(s->next, v, vl)) {
        s->bad++;
        return false;
    }
    s->next++;
    s->seen++;
    if (s->compact && (s->seen == 50 || s->seen == 400 || s->seen == 1000)) {
        if (cbtree_compact(s->db) != CBTREE_OK) s->bad++;
    }
    return true;
}

static int issue10_live_count(void) {
    int n = 0;
    for (int i = 0; i < I10_N; i++) n += issue10_live(i);
    return n;
}

/* Issue #10: compaction renumbers pages while a lock-free scan (here: its own callback) and an
 * iterator still hold nodes from the old file; they must not follow old IDs into the new file. */
static void test_issue10_compact_under_reader(void) {
    for (int sw = 0; sw < 2; sw++) {
        char path[256];
        make_temp_db_path(path, sizeof(path), "issue10");
        CbtreeOptions opts = cbtree_options_default();
        opts.cache_size = 32;
        opts.disable_sync = true;
        opts.disable_pointer_swizzling = (sw == 0);

        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &opts, &db));
        issue10_fill(db);

        Issue10Scan s = {.db = db, .compact = true};
        ASSERT_OK(cbtree_scan(db, NULL, 0, NULL, 0, 0, issue10_scan_cb, &s));
        ASSERT_TRUE(s.bad == 0);
        ASSERT_TRUE(s.seen == issue10_live_count());

        /* Iterator positioned before a compaction keeps stepping correctly in both directions. */
        CbtreeIter *it = cbtree_iter_new(db);
        ASSERT_TRUE(it != NULL);
        ASSERT_OK(cbtree_iter_seek(it, "k01000", 6));
        ASSERT_TRUE(cbtree_iter_valid(it));
        ASSERT_OK(cbtree_compact(db));
        int expect[] = {1001, 1003, 1004, 1006};
        for (int j = 0; j < 4; j++) {
            ASSERT_OK(cbtree_iter_next(it));
            ASSERT_TRUE(cbtree_iter_valid(it));
            size_t kl = 0, vl = 0;
            const uint8_t *k = cbtree_iter_key(it, &kl);
            const uint8_t *v = cbtree_iter_val(it, &vl);
            char want[16];
            snprintf(want, sizeof(want), "k%05d", expect[j]);
            ASSERT_TRUE(kl == 6 && memcmp(k, want, 6) == 0 && issue10_val_ok(expect[j], v, vl));
            ASSERT_OK(cbtree_compact(db));
        }
        ASSERT_OK(cbtree_iter_prev(it));
        size_t kl = 0;
        const uint8_t *k = cbtree_iter_key(it, &kl);
        ASSERT_TRUE(cbtree_iter_valid(it) && kl == 6 && memcmp(k, "k01004", 6) == 0);
        cbtree_iter_free(it);

        char err[256];
        ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
        ASSERT_OK(cbtree_close(db));
        cleanup_db_files(path);
    }
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    _Atomic int *stop;
    _Atomic int *bad;
} Issue10Reader;

static void *issue10_reader_fn(void *arg) {
    Issue10Reader *a = (Issue10Reader *)arg;
    uint8_t *buf = malloc(I10_BIG);
    unsigned r = 1;
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        r = r * 1103515245u + 12345u;
        int i = (int)((r >> 8) % I10_N);
        char k[16];
        snprintf(k, sizeof(k), "k%05d", i);
        size_t vl = 0;
        CbtreeStatus st = cbtree_get_into(a->db, k, strlen(k), buf, I10_BIG, &vl);
        if (issue10_live(i) ? (st != CBTREE_OK || !issue10_val_ok(i, buf, vl))
                            : st != CBTREE_ERR_NOT_FOUND) {
            fprintf(stderr, "issue10 get %s: %s (len %zu)\n", k, cbtree_status_str(st), vl);
            atomic_fetch_add(a->bad, 1);
        }
        if ((r & 15u) == 0) {
            Issue10Scan s = {.db = a->db};
            CbtreeStatus sst = cbtree_scan(a->db, NULL, 0, NULL, 0, 0, issue10_scan_cb, &s);
            if (sst != CBTREE_OK || s.bad != 0 || s.seen != issue10_live_count()) {
                fprintf(stderr, "issue10 scan: %s bad=%d seen=%d next=%d\n", cbtree_status_str(sst), s.bad, s.seen, s.next);
                atomic_fetch_add(a->bad, 1);
            }
        }
    }
    free(buf);
    return NULL;
}

/* Issue #10 (concurrent): readers on other threads while the main thread compacts repeatedly. */
static void test_issue10_compact_concurrent_readers(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue10c");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 32;
    opts.disable_sync = true;
    opts.disable_pointer_swizzling = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    issue10_fill(db);

    enum { NR = 4 };
    pthread_t th[NR];
    _Atomic int stop = 0, bad = 0;
    Issue10Reader arg = {.db = db, .stop = &stop, .bad = &bad};
    for (int i = 0; i < NR; i++) ASSERT_TRUE(pthread_create(&th[i], NULL, issue10_reader_fn, &arg) == 0);
    for (int c = 0; c < 40; c++) {
        /* Rewrite a value in place so every compaction produces a differently laid out file. */
        char k[16], v[16];
        int i = 30 * c + 1; /* live, short value */
        snprintf(k, sizeof(k), "k%05d", i);
        snprintf(v, sizeof(v), "v%05d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        ASSERT_OK(cbtree_compact(db));
    }
    atomic_store_explicit(&stop, 1, memory_order_release);
    for (int i = 0; i < NR; i++) pthread_join(th[i], NULL);
    ASSERT_TRUE(atomic_load(&bad) == 0);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #8 (WAL prealloc tail): recovery stops at a corrupt frame, but frames with the current salt
 * may follow it. New appends that end exactly where such a frame starts must not resurrect it on
 * the next recovery (previously guaranteed by zeroing the whole tail on every open). */
static void test_prealloc_stale_tail_not_resurrected(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "prealloc_stale");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 512;
    opts.auto_checkpoint_frames = -1;
    opts.wal_prealloc_bytes = 256 * 1024;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    ASSERT_OK(cbtree_put(db, "k1", 2, "v1", 2));
    CbtreeWALInfo wi;
    ASSERT_OK(cbtree_wal_info(db, &wi));
    int64_t e1 = wi.valid_end_offset;
    cbtree_wal_info_free(&wi);
    ASSERT_OK(cbtree_put(db, "k2", 2, "v2", 2));
    ASSERT_OK(cbtree_wal_info(db, &wi));
    int64_t e2 = wi.valid_end_offset;
    cbtree_wal_info_free(&wi);
    ASSERT_OK(cbtree_put(db, "k3", 2, "v3", 2));
    ASSERT_OK(cbtree_close(db));

    /* Tear k2's frame: recovery keeps k1 only; k3's frame (current salt) stays past the tear. */
    char wal_path[600];
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    int wfd = open(wal_path, O_RDWR);
    ASSERT_TRUE(wfd >= 0);
    uint8_t b = 0;
    ASSERT_TRUE(pread(wfd, &b, 1, (off_t)(e1 + 60)) == 1);
    b ^= 0xFF;
    ASSERT_TRUE(test_pwrite_full(wfd, &b, 1, (off_t)(e1 + 60)) == 0);
    close(wfd);

    ASSERT_OK(cbtree_open(path, &opts, &db));
    bool ex = true;
    ASSERT_OK(cbtree_exists(db, "k1", 2, &ex));
    ASSERT_TRUE(ex);
    ASSERT_OK(cbtree_exists(db, "k2", 2, &ex));
    ASSERT_TRUE(!ex);
    /* Rewrite the same k2 so the WAL again ends at the start of k3's old frame. */
    ASSERT_OK(cbtree_put(db, "k2", 2, "v2", 2));
    ASSERT_OK(cbtree_wal_info(db, &wi));
    int64_t e2b = wi.valid_end_offset;
    cbtree_wal_info_free(&wi);
    ASSERT_OK(cbtree_close(db));

    ASSERT_OK(cbtree_open(path, &opts, &db));
    ASSERT_OK(cbtree_exists(db, "k3", 2, &ex));
    ASSERT_TRUE(!ex);
    ASSERT_OK(cbtree_exists(db, "k2", 2, &ex));
    ASSERT_TRUE(ex);
    (void)e2;
    (void)e2b;
    verify_db(db, "prealloc stale tail");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    int last;
    int calls;
    bool bad;
    bool seen[50];
} RepinScan;

static bool repin_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    RepinScan *s = (RepinScan *)ud;
    (void)v;
    int idx = -1;
    if (kl != 4 || sscanf((const char *)k, "s%03d", &idx) != 1 || idx <= s->last ||
        vl != (idx % 5 == 0 ? 40000u : 1500u)) {
        s->bad = true;
    }
    s->last = idx;
    if (idx >= 0 && idx < 50) s->seen[idx] = true;
    if (s->calls++ == 0) {
        /* Shrink the leaf being scanned: the scan must keep walking its own (EBR-protected) copy. */
        for (int i = 1; i <= 40; i++) {
            char key[16];
            snprintf(key, sizeof(key), "s%03d", i);
            if (cbtree_delete(s->db, key, 4, NULL) != CBTREE_OK) s->bad = true;
        }
    }
    return true;
}

/* A lock-free scan over a heap-layout leaf (arena > 64KB: 64KB pages + large arena headroom) used
 * to re-pin the leaf by ID after each overflow value's callback and keep indexing the new version
 * with the old entry count; a callback that deleted keys from that leaf made it read past it. */
static void test_scan_callback_shrinks_leaf(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "scan_repin");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 65536;
    opts.leaf_arena_headroom = 16384;
    opts.disable_sync = true;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    uint8_t *big = malloc(40000);
    memset(big, 'z', 40000);
    for (int i = 0; i < 50; i++) {
        char key[16];
        snprintf(key, sizeof(key), "s%03d", i);
        ASSERT_OK(cbtree_put(db, key, 4, big, i % 5 == 0 ? 40000 : 1500));
    }
    free(big);
    RepinScan s = {.db = db, .last = -1};
    ASSERT_OK(cbtree_scan(db, NULL, 0, NULL, 0, 0, repin_scan_cb, &s));
    ASSERT_TRUE(!s.bad);
    for (int i = 41; i < 50; i++) ASSERT_TRUE(s.seen[i]); /* never deleted: must be delivered */
    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeTx *tx;
    int mode; /* 0: the first call adds b and z00..z39; 1: delete each key; 2: at "a", delete "b" */
    int calls;
    bool bad;
    char out[2048]; /* keys delivered, each followed by ',' */
    size_t out_len;
} TxScanWrites;

static bool tx_scan_writes_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    TxScanWrites *s = (TxScanWrites *)ud;
    (void)v;
    (void)vl;
    if (s->out_len + kl + 2 > sizeof(s->out)) {
        s->bad = true;
        return false;
    }
    memcpy(s->out + s->out_len, k, kl);
    s->out_len += kl;
    s->out[s->out_len++] = ',';
    s->out[s->out_len] = '\0';
    if (s->mode == 0 && s->calls == 0) {
        if (cbtree_tx_put(s->tx, "b", 1, "v", 1) != CBTREE_OK) s->bad = true;
        for (int i = 0; i < 40; i++) {
            char key[16];
            snprintf(key, sizeof(key), "z%02d", i);
            if (cbtree_tx_put(s->tx, key, 3, "v", 1) != CBTREE_OK) s->bad = true;
        }
    } else if (s->mode == 1) {
        char key[16];
        bool deleted = false;
        memcpy(key, k, kl);
        if (cbtree_tx_delete(s->tx, key, kl, &deleted) != CBTREE_OK || !deleted) s->bad = true;
    } else if (s->mode == 2 && kl == 1 && k[0] == 'a') {
        if (cbtree_tx_delete(s->tx, "b", 1, NULL) != CBTREE_OK) s->bad = true;
    }
    s->calls++;
    return true;
}

/* A tx scan walked the transaction's private leaf with array pointers and an entry count taken
 * before the callback ran. A callback that wrote through the same transaction reallocated, split,
 * merged or freed that leaf: reads of freed memory, keys skipped or delivered twice, or
 * CBTREE_ERR_CORRUPT_PAGE. The scan must instead go on after the last key it delivered. */
static void test_tx_scan_callback_writes(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "tx_scan_writes");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 512;
    opts.disable_sync = true;
    opts.disable_background_checkpoint = true;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    char want[2048];
    size_t wl = (size_t)snprintf(want, sizeof(want), "a,b,c,");
    for (int i = 0; i < 40; i++) wl += (size_t)snprintf(want + wl, sizeof(want) - wl, "z%02d,", i);

    /* Keys added by the callback: after the current key they are delivered, once each. */
    for (size_t limit = 0; limit <= 3; limit += 3) {
        CbtreeTx *tx = NULL;
        ASSERT_OK(cbtree_begin(db, &tx));
        ASSERT_OK(cbtree_tx_put(tx, "a", 1, "v", 1));
        ASSERT_OK(cbtree_tx_put(tx, "c", 1, "v", 1));
        TxScanWrites s = {.tx = tx, .mode = 0};
        ASSERT_OK(cbtree_tx_scan(tx, NULL, 0, NULL, 0, limit, tx_scan_writes_cb, &s));
        ASSERT_TRUE(!s.bad);
        if (limit == 0) {
            ASSERT_TRUE(strcmp(s.out, want) == 0);
        } else {
            ASSERT_TRUE(strcmp(s.out, "a,b,c,") == 0);
        }
        cbtree_tx_rollback(tx);
    }

    /* A key the callback deletes before the scan reaches it is not delivered. */
    {
        CbtreeTx *tx = NULL;
        ASSERT_OK(cbtree_begin(db, &tx));
        ASSERT_OK(cbtree_tx_put(tx, "a", 1, "v", 1));
        ASSERT_OK(cbtree_tx_put(tx, "b", 1, "v", 1));
        ASSERT_OK(cbtree_tx_put(tx, "z", 1, "v", 1));
        TxScanWrites s = {.tx = tx, .mode = 2};
        ASSERT_OK(cbtree_tx_scan(tx, NULL, 0, NULL, 0, 0, tx_scan_writes_cb, &s));
        ASSERT_TRUE(!s.bad);
        ASSERT_TRUE(strcmp(s.out, "a,z,") == 0);
        cbtree_tx_rollback(tx);
    }

    /* Deleting each key as it is delivered (inline and overflow values) frees and merges leaves. */
    {
        uint8_t big[700];
        memset(big, 'o', sizeof(big));
        CbtreeTx *tx = NULL;
        ASSERT_OK(cbtree_begin(db, &tx));
        ASSERT_OK(cbtree_tx_put(tx, "j", 1, "v", 1));
        ASSERT_OK(cbtree_tx_put(tx, "l", 1, "v", 1));
        wl = 0;
        for (int i = 0; i < 200; i++) {
            char key[16];
            snprintf(key, sizeof(key), "k%03d", i);
            ASSERT_OK(cbtree_tx_put(tx, key, 4, big, i % 3 == 0 ? sizeof(big) : 1));
            wl += (size_t)snprintf(want + wl, sizeof(want) - wl, "%s,", key);
        }
        TxScanWrites s = {.tx = tx, .mode = 1};
        ASSERT_OK(cbtree_tx_prefix_scan(tx, "k", 1, 0, tx_scan_writes_cb, &s));
        ASSERT_TRUE(!s.bad);
        ASSERT_TRUE(strcmp(s.out, want) == 0);
        ASSERT_OK(cbtree_tx_commit(tx));
        size_t left = 0;
        ASSERT_OK(cbtree_scan(db, NULL, 0, NULL, 0, 0, count_scan_cb, &left));
        ASSERT_TRUE(left == 2);
    }

    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* WAL index entries packed the compact frame length into bits 48..63, so frames with >= 32768
 * payload bytes (32/64KB pages) became negative = "empty slot": reads missed them and checkpoints
 * never wrote them back. */
static void test_large_page_wal_frames_indexed(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "wal64k");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 65536;
    opts.disable_sync = true;
    opts.auto_checkpoint_frames = -1;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    uint8_t *big = malloc(60000), *got = malloc(60000);
    for (int i = 0; i < 6; i++) {
        char key[16];
        snprintf(key, sizeof(key), "big%d", i);
        memset(big, 'a' + i, 60000);
        ASSERT_OK(cbtree_put(db, key, strlen(key), big, 60000));
    }
    for (int pass = 0; pass < 3; pass++) {
        if (pass == 1) ASSERT_OK(cbtree_checkpoint(db));
        if (pass == 2) {
            ASSERT_OK(cbtree_close(db));
            ASSERT_OK(cbtree_open(path, &opts, &db));
        }
        for (int i = 0; i < 6; i++) {
            char key[16];
            snprintf(key, sizeof(key), "big%d", i);
            size_t gl = 0;
            ASSERT_OK(cbtree_get_into(db, key, strlen(key), got, 60000, &gl));
            memset(big, 'a' + i, 60000);
            ASSERT_TRUE(gl == 60000 && memcmp(got, big, gl) == 0);
        }
    }
    free(big);
    free(got);
    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    _Atomic int *stop;
    _Atomic int *bad;
    int seed;
} I13Reader;

static void *i13_reader_fn(void *arg) {
    I13Reader *a = (I13Reader *)arg;
    unsigned r = (unsigned)a->seed;
    char buf[64];
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        r = r * 1103515245u + 12345u;
        char k[16];
        snprintf(k, sizeof(k), "u%05u", (r >> 8) % 10000);
        size_t vl = 0;
        CbtreeStatus st = cbtree_get_into(a->db, k, strlen(k), buf, sizeof(buf), &vl);
        if (st != CBTREE_OK && st != CBTREE_ERR_NOT_FOUND) atomic_fetch_add(a->bad, 1);
    }
    return NULL;
}

/* Issue #13: write_mu paths (verify, explicit tx calls, put/delete slow paths) borrowed cached
 * nodes without an EBR guard, so readers missing in a tiny cache could evict and free them.
 * The race window is narrow, so this is a smoke test for ASan/TSan rather than a reliable repro. */
static void test_issue13_write_paths_hold_ebr(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue13");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 16;
    opts.disable_sync = true;
    opts.ebr_reclaim_threshold = 1;
    opts.disable_fast_put = true;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 10000; i += 2000) {
        char kb[1000][16];
        const void *k[1000];
        size_t kl[1000];
        const void *v[1000];
        size_t vl[1000];
        for (int j = 0; j < 1000; j++) {
            snprintf(kb[j], sizeof(kb[j]), "u%05d", i + 2 * j);
            k[j] = kb[j];
            kl[j] = strlen(kb[j]);
            v[j] = "value-0123456789";
            vl[j] = 16;
        }
        ASSERT_OK(cbtree_put_batch(db, k, kl, v, vl, 1000));
    }
    ASSERT_OK(cbtree_checkpoint(db));

    enum { NR = 8 };
    pthread_t th[NR];
    _Atomic int stop = 0, bad = 0;
    I13Reader ra[NR];
    for (int i = 0; i < NR; i++) {
        ra[i] = (I13Reader){.db = db, .stop = &stop, .bad = &bad, .seed = i + 1};
        ASSERT_TRUE(pthread_create(&th[i], NULL, i13_reader_fn, &ra[i]) == 0);
    }
    char err[256];
    for (int round = 0; round < 6; round++) {
        ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
        CbtreeTx *tx = NULL;
        ASSERT_OK(cbtree_begin(db, &tx));
        for (int i = 0; i < 40; i++) {
            char k[16];
            snprintf(k, sizeof(k), "u%05d", (round * 131 + i * 97) % 10000);
            uint8_t *v = NULL;
            size_t vl = 0;
            CbtreeStatus st = cbtree_tx_get(tx, k, strlen(k), &v, &vl);
            ASSERT_TRUE(st == CBTREE_OK || st == CBTREE_ERR_NOT_FOUND);
            free(v);
            ASSERT_OK(cbtree_tx_put(tx, k, strlen(k), "tx-value", 8));
        }
        ASSERT_OK(cbtree_tx_commit(tx));
        for (int i = 0; i < 60; i++) {
            char k[16];
            snprintf(k, sizeof(k), "u%05d", (round * 61 + i * 7) % 10000);
            if (i % 2) ASSERT_OK(cbtree_put(db, k, strlen(k), "slow-path-value", 15));
            else ASSERT_OK(cbtree_delete(db, k, strlen(k), NULL));
        }
    }
    atomic_store_explicit(&stop, 1, memory_order_release);
    for (int i = 0; i < NR; i++) pthread_join(th[i], NULL);
    ASSERT_TRUE(atomic_load(&bad) == 0);
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #14: compaction relied on cbtree_checkpoint(tmp_db) to persist the bumped epoch; when that
 * checkpoint had nothing to write (empty DB, or the copy just auto-checkpointed) the compacted
 * file kept its old epoch, the live WAL got the new salt, and later writes vanished on reopen. */
static void test_issue14_compact_persists_epoch(void) {
    for (int variant = 0; variant < 2; variant++) {
        char path[256];
        make_temp_db_path(path, sizeof(path), "issue14");
        CbtreeOptions opts = cbtree_options_default();
        opts.disable_sync = true;
        opts.auto_checkpoint_frames = 50;
        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &opts, &db));
        if (variant == 0) {
            /* Empty DB with a non-zero epoch. */
            ASSERT_OK(cbtree_put(db, "x", 1, "y", 1));
            ASSERT_OK(cbtree_delete(db, "x", 1, NULL));
            ASSERT_OK(cbtree_checkpoint(db));
        } else {
            /* Key count a multiple of auto_checkpoint_frames: the copy ends right after one. */
            for (int c = 0; c < 3; c++) ASSERT_OK(cbtree_checkpoint(db));
            for (int i = 0; i < 100; i++) {
                char k[16];
                snprintf(k, sizeof(k), "c%04d", i);
                ASSERT_OK(cbtree_put(db, k, strlen(k), "v", 1));
                ASSERT_OK(cbtree_checkpoint(db));
            }
        }
        ASSERT_OK(cbtree_compact(db));
        const void *k[1] = {"after"};
        size_t kl[1] = {5};
        const void *v[1] = {"val"};
        size_t vl[1] = {3};
        ASSERT_OK(cbtree_put_batch(db, k, kl, v, vl, 1));
        ASSERT_OK(cbtree_close(db));

        ASSERT_OK(cbtree_open(path, &opts, &db));
        bool ex = false;
        ASSERT_OK(cbtree_exists(db, "after", 5, &ex));
        ASSERT_TRUE(ex);
        if (variant == 1) {
            ASSERT_OK(cbtree_exists(db, "c0099", 5, &ex));
            ASSERT_TRUE(ex);
        }
        char err[256];
        ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
        ASSERT_OK(cbtree_close(db));
        cleanup_db_files(path);
    }
    tests_run++;
}

/* Issue #15: the single-key put_batch path published the new leaf and only then marked it
 * logically dirty, in separate cache_mu sections: a reader missing in a tiny cache could evict the
 * just-published page as clean, and the checkpoint then lost (or failed on) that write. */
static void test_issue15_single_put_batch_vs_eviction(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue15");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 64;
    opts.disable_sync = true;
    opts.auto_checkpoint_frames = -1;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 10000; i += 2) {
        char k[16];
        snprintf(k, sizeof(k), "u%05d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "base", 4));
    }
    ASSERT_OK(cbtree_checkpoint(db));

    enum { NR = 6 };
    pthread_t th[NR];
    _Atomic int stop = 0, bad = 0;
    I13Reader ra[NR];
    for (int i = 0; i < NR; i++) {
        ra[i] = (I13Reader){.db = db, .stop = &stop, .bad = &bad, .seed = 100 + i};
        ASSERT_TRUE(pthread_create(&th[i], NULL, i13_reader_fn, &ra[i]) == 0);
    }
    for (int i = 0; i < 3000; i++) {
        char kb[16], vb[16];
        snprintf(kb, sizeof(kb), "u%05d", (i * 7919) % 10000 / 2 * 2);
        snprintf(vb, sizeof(vb), "n%05d", i);
        const void *k[1] = {kb};
        size_t kl[1] = {strlen(kb)};
        const void *v[1] = {vb};
        size_t vl[1] = {strlen(vb)};
        ASSERT_OK(cbtree_put_batch(db, k, kl, v, vl, 1));
    }
    atomic_store_explicit(&stop, 1, memory_order_release);
    for (int i = 0; i < NR; i++) pthread_join(th[i], NULL);
    ASSERT_TRUE(atomic_load(&bad) == 0);
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));

    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 3000; i++) {
        char kb[16], want[16], got[16];
        snprintf(kb, sizeof(kb), "u%05d", (i * 7919) % 10000 / 2 * 2);
        /* The last write of each key wins. */
        int last = i;
        for (int j = i + 1; j < 3000; j++) {
            if ((j * 7919) % 10000 / 2 * 2 == (i * 7919) % 10000 / 2 * 2) last = j;
        }
        snprintf(want, sizeof(want), "n%05d", last);
        size_t gl = 0;
        ASSERT_OK(cbtree_get_into(db, kb, strlen(kb), got, sizeof(got), &gl));
        ASSERT_TRUE(gl == strlen(want) && memcmp(got, want, gl) == 0);
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static uint8_t *i16_read_file(const char *path, size_t *out_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return NULL;
    }
    uint8_t *buf = malloc((size_t)st.st_size + 1);
    ssize_t n = pread(fd, buf, (size_t)st.st_size, 0);
    close(fd);
    if (n != st.st_size) {
        free(buf);
        return NULL;
    }
    *out_len = (size_t)st.st_size;
    return buf;
}

static void i16_write_file(const char *path, const uint8_t *buf, size_t len) {
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    ASSERT_TRUE(fd >= 0);
    ASSERT_TRUE(test_pwrite_full(fd, buf, len, 0) == 0);
    close(fd);
}

/* Issue #16: a read-only open of a database whose WAL belongs to a superseded epoch (crash after
 * the checkpoint's meta write, before the WAL reset) overlaid and replayed that stale WAL; and it
 * ignored a pending doublewrite file (unfinished checkpoint, possibly torn pages). */
static void test_issue16_read_only_stale_wal_and_dw(void) {
    char path[256], wal_path[300], dw_path[300];
    make_temp_db_path(path, sizeof(path), "issue16");
    snprintf(wal_path, sizeof(wal_path), "%s.wal", path);
    snprintf(dw_path, sizeof(dw_path), "%s.dw", path);
    CbtreeOptions opts = cbtree_options_default();
    opts.disable_sync = true;
    opts.auto_checkpoint_frames = -1;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    ASSERT_OK(cbtree_put(db, "k", 1, "v1", 2));
    const void *bk[1] = {"lk"};
    size_t bkl[1] = {2};
    const void *bv[1] = {"v1"};
    size_t bvl[1] = {2};
    ASSERT_OK(cbtree_put_batch(db, bk, bkl, bv, bvl, 1));
    size_t old_wal_len = 0;
    uint8_t *old_wal = i16_read_file(wal_path, &old_wal_len);
    ASSERT_TRUE(old_wal != NULL);
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_delete(db, "lk", 2, NULL));
    ASSERT_OK(cbtree_put(db, "k", 1, "v2", 2));
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));
    i16_write_file(wal_path, old_wal, old_wal_len); /* WAL of an older epoch */
    free(old_wal);

    CbtreeOptions ro = opts;
    ro.read_only = true;
    for (int pass = 0; pass < 2; pass++) {
        ASSERT_OK(cbtree_open(path, pass == 0 ? &ro : &opts, &db));
        char got[8];
        size_t gl = 0;
        ASSERT_OK(cbtree_get_into(db, "k", 1, got, sizeof(got), &gl));
        ASSERT_TRUE(gl == 2 && memcmp(got, "v2", 2) == 0);
        bool ex = true;
        ASSERT_OK(cbtree_exists(db, "lk", 2, &ex));
        ASSERT_TRUE(!ex);
        ASSERT_OK(cbtree_close(db));
    }

    /* A valid doublewrite newer than the db meta: read-only must refuse, not open torn pages. */
    size_t db_len = 0;
    uint8_t *dbb = i16_read_file(path, &db_len);
    ASSERT_TRUE(dbb != NULL && db_len >= 4096);
    uint32_t ps = 4096;
    size_t body_sz = 8 + ps;
    uint8_t *dw = calloc(1, 32 + body_sz + 4);
    memcpy(dw, "CBTDWBUF", 8);
    memcpy(dw + 8, &ps, 4);
    uint32_t cnt = 1;
    memcpy(dw + 12, &cnt, 4);
    uint64_t ep = 1000;
    memcpy(dw + 16, &ep, 8);
    uint32_t hcrc = cbtree_crc32(dw, 28);
    memcpy(dw + 28, &hcrc, 4);
    memset(dw + 32, 0, 8); /* page 0 */
    memcpy(dw + 40, dbb, ps);
    uint32_t bcrc = cbtree_crc32(dw + 32, body_sz);
    memcpy(dw + 32 + body_sz, &bcrc, 4);
    i16_write_file(dw_path, dw, 32 + body_sz + 4);
    free(dw);
    free(dbb);

    ASSERT_TRUE(cbtree_open(path, &ro, &db) == CBTREE_ERR_READ_ONLY);
    ASSERT_TRUE(access(dw_path, F_OK) == 0);
    ASSERT_OK(cbtree_open(path, &opts, &db)); /* read-write open finishes the recovery */
    ASSERT_TRUE(access(dw_path, F_OK) != 0);
    char got[8];
    size_t gl = 0;
    ASSERT_OK(cbtree_get_into(db, "k", 1, got, sizeof(got), &gl));
    ASSERT_TRUE(gl == 2 && memcmp(got, "v2", 2) == 0);
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    _Atomic int *stop;
    _Atomic int *bad;
    int mode;
} I17Reader;

typedef struct {
    int next_even;
    bool bad;
} I17Scan;

static bool i17_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    I17Scan *s = (I17Scan *)ud;
    (void)v;
    (void)vl;
    int idx = -1;
    char tmp[16];
    if (kl >= sizeof(tmp)) {
        s->bad = true;
        return false;
    }
    memcpy(tmp, k, kl);
    tmp[kl] = '\0';
    if (sscanf(tmp, "m%05d", &idx) != 1) s->bad = true;
    if (idx % 2 == 0) {
        if (idx != s->next_even) s->bad = true;
        s->next_even = idx + 2;
    }
    return !s->bad;
}

static void *i17_reader_fn(void *arg) {
    I17Reader *a = (I17Reader *)arg;
    unsigned r = (unsigned)a->mode * 7 + 1;
    CbtreeIter *it = cbtree_iter_new(a->db);
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        if (a->mode == 0) {
            r = r * 1103515245u + 12345u;
            char k[16], buf[32];
            snprintf(k, sizeof(k), "m%05u", ((r >> 8) % 6000) * 2);
            size_t vl = 0;
            CbtreeStatus gst = cbtree_get_into(a->db, k, strlen(k), buf, sizeof(buf), &vl);
            if (gst != CBTREE_OK) {
                fprintf(stderr, "issue17 get %s: %s\n", k, cbtree_status_str(gst));
                atomic_fetch_add(a->bad, 1);
            }
        } else if (a->mode == 1) {
            I17Scan sc = {0};
            CbtreeStatus sst = cbtree_scan(a->db, NULL, 0, NULL, 0, 0, i17_scan_cb, &sc);
            if (sst != CBTREE_OK || sc.bad || sc.next_even != 12000) {
                fprintf(stderr, "issue17 scan: %s bad=%d next_even=%d\n", cbtree_status_str(sst), sc.bad, sc.next_even);
                atomic_fetch_add(a->bad, 1);
            }
        } else {
            /* Forward then backward over the whole tree: every even key exactly once, in order. */
            int want = 0;
            CbtreeStatus st = cbtree_iter_seek_first(it);
            while (st == CBTREE_OK && cbtree_iter_valid(it)) {
                size_t kl = 0;
                const uint8_t *k = cbtree_iter_key(it, &kl);
                int idx = -1;
                char tmp[16];
                memcpy(tmp, k, kl < 15 ? kl : 15);
                tmp[kl < 15 ? kl : 15] = '\0';
                sscanf(tmp, "m%05d", &idx);
                if (idx % 2 == 0) {
                    if (idx != want) break;
                    want += 2;
                }
                st = cbtree_iter_next(it);
            }
            if (st != CBTREE_OK || want != 12000) {
                fprintf(stderr, "issue17 iter fwd: %s want=%d\n", cbtree_status_str(st), want);
                atomic_fetch_add(a->bad, 1);
            }
            want = 11998;
            st = cbtree_iter_seek_last(it);
            while (st == CBTREE_OK && cbtree_iter_valid(it)) {
                size_t kl = 0;
                const uint8_t *k = cbtree_iter_key(it, &kl);
                int idx = -1;
                char tmp[16];
                memcpy(tmp, k, kl < 15 ? kl : 15);
                tmp[kl < 15 ? kl : 15] = '\0';
                sscanf(tmp, "m%05d", &idx);
                if (idx % 2 == 0) {
                    if (idx != want) break;
                    want -= 2;
                }
                st = cbtree_iter_prev(it);
            }
            if (st != CBTREE_OK || want != -2) {
                fprintf(stderr, "issue17 iter bwd: %s want=%d\n", cbtree_status_str(st), want);
                atomic_fetch_add(a->bad, 1);
            }
        }
    }
    cbtree_iter_free(it);
    return NULL;
}

/* Issue #17: lock-free readers that reach a node freed by a concurrent merge (unswizzled child,
 * next_page, prev_page) must re-descend instead of failing with CORRUPT_PAGE or walking the free
 * list. Even keys are never deleted; odd keys are deleted and re-inserted in bulk to force merges. */
/* Point reads that miss a tiny cache search the page image without caching it (read-through).
 * While a writer splits and merges leaves and checkpoints / compaction overwrite page images,
 * every stable key must stay visible with a value that belongs to it. */
typedef struct {
    CbtreeDB *db;
    _Atomic int *stop;
    _Atomic int *bad;
    unsigned seed;
} RtArgs;

static void *rt_reader(void *arg) {
    RtArgs *a = (RtArgs *)arg;
    unsigned s = a->seed;
    int *seen = calloc(3000, sizeof(int)); /* highest version seen per stable key */
    if (!seen) {
        atomic_store(a->bad, 1);
        return NULL;
    }
    while (!atomic_load(a->stop)) {
        s = s * 1103515245u + 12345u;
        char k[24], buf[96];
        int id = (int)((s >> 8) % 3000);
        snprintf(k, sizeof(k), "stable-%05d", id);
        size_t gl = 0;
        CbtreeStatus st = cbtree_get_into(a->db, k, strlen(k), buf, sizeof(buf), &gl);
        if (st != CBTREE_OK || gl < strlen(k) || gl >= sizeof(buf) || memcmp(buf, k, strlen(k)) != 0) {
            fprintf(stderr, "read-through: get_into %s -> %s (len %zu)\n", k, cbtree_status_str(st), gl);
            atomic_store(a->bad, 1);
        } else {
            buf[gl] = '\0';
            const char *eq = strstr(buf, "=v");
            int ver = eq ? atoi(eq + 2) : -1;
            if (ver < seen[id]) { /* an outdated image would return an older version */
                fprintf(stderr, "read-through: get_into %s -> v%d after v%d\n", k, ver, seen[id]);
                atomic_store(a->bad, 1);
            } else {
                seen[id] = ver;
            }
        }
        bool ex = false;
        if (cbtree_exists(a->db, k, strlen(k), &ex) != CBTREE_OK || !ex) {
            fprintf(stderr, "read-through: exists %s failed\n", k);
            atomic_store(a->bad, 1);
        }
        uint8_t *v = NULL;
        size_t vl = 0;
        if (cbtree_get(a->db, k, strlen(k), &v, &vl) != CBTREE_OK || vl < strlen(k) ||
            memcmp(v, k, strlen(k)) != 0) {
            fprintf(stderr, "read-through: get %s failed\n", k);
            atomic_store(a->bad, 1);
        }
        free(v);
    }
    free(seen);
    return NULL;
}

/* Scans read leaves the cache does not hold from their page images too, following next links of
 * those images. Every stable key in the scanned range must be delivered, in order, exactly once. */
typedef struct {
    int next_id;  /* stable id the next stable key must have */
    char prev[32];
    size_t prev_len;
    int n;
    int bad;
} RtScan;

static bool rt_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *u) {
    RtScan *s = (RtScan *)u;
    if (kl >= sizeof(s->prev) ||
        (s->n > 0 && (memcmp(k, s->prev, kl < s->prev_len ? kl : s->prev_len) < 0 ||
                      (memcmp(k, s->prev, kl < s->prev_len ? kl : s->prev_len) == 0 && kl <= s->prev_len)))) {
        s->bad = 1; /* not strictly ascending */
        return false;
    }
    memcpy(s->prev, k, kl);
    s->prev_len = kl;
    s->n++;
    char key[32];
    memcpy(key, k, kl);
    key[kl] = '\0';
    int id = -1, c = -1;
    if (sscanf(key, "stable-%05d-c%d", &id, &c) == 2) {
        bool ok = (vl == 27 && memcmp(v, "churn-value-padding-padding", 27) == 0) ||
                  (vl == 700 && v[0] == 'L' && v[699] == 'L');
        if (!ok) s->bad = 2;
        return !s->bad;
    }
    if (sscanf(key, "stable-%05d", &id) != 1 || id != s->next_id || vl < kl || memcmp(v, k, kl) != 0) {
        s->bad = 3; /* a stable key was skipped, repeated, or has a foreign value */
        return false;
    }
    s->next_id++;
    return true;
}

static void *rt_scanner(void *arg) {
    RtArgs *a = (RtArgs *)arg;
    unsigned s = a->seed;
    while (!atomic_load(a->stop)) {
        s = s * 1103515245u + 12345u;
        int id = (int)((s >> 8) % 3000);
        char k[24];
        snprintf(k, sizeof(k), "stable-%05d", id);
        bool full = (s & 15) == 0;
        RtScan sc = {.next_id = full ? 0 : id};
        CbtreeStatus st = full ? cbtree_scan(a->db, NULL, 0, NULL, 0, 0, rt_scan_cb, &sc)
                               : cbtree_scan(a->db, k, strlen(k), NULL, 0, 150, rt_scan_cb, &sc);
        int want_end = full ? 3000 : -1;
        if (st != CBTREE_OK || sc.bad || (want_end >= 0 && sc.next_id != want_end)) {
            fprintf(stderr, "read-through scan from %s: %s bad=%d next=%d\n", full ? "start" : k,
                    cbtree_status_str(st), sc.bad, sc.next_id);
            atomic_store(a->bad, 1);
        }
    }
    return NULL;
}

/* cbtree_get_batch answers keys from leaf images it does not cache, too (mapping, pread and
 * io_uring sources); every stable key must be found with its own value, absent keys not found,
 * and a key's version (rewritten with increasing rounds) never goes back: an outdated image
 * would return an older one. */
static void *rt_batch_reader(void *arg) {
    RtArgs *a = (RtArgs *)arg;
    unsigned s = a->seed;
    enum { N = 48 };
    char kb[N][24];
    const void *kp[N];
    size_t kl[N];
    uint8_t *vals[N];
    size_t vl[N];
    CbtreeStatus sts[N];
    int ids[N];
    int vers[N];
    int *seen = calloc(3000, sizeof(int)); /* highest version seen per stable key */
    if (!seen) {
        atomic_store(a->bad, 1);
        return NULL;
    }
    while (!atomic_load(a->stop)) {
        for (int i = 0; i < N; i++) {
            s = s * 1103515245u + 12345u;
            int id = (int)((s >> 8) % 3000);
            ids[i] = id;
            vers[i] = -1;
            if (i % 8 == 7) {
                snprintf(kb[i], sizeof(kb[i]), "stable-%05d-x", id); /* never written */
            } else {
                snprintf(kb[i], sizeof(kb[i]), "stable-%05d", id);
            }
            kp[i] = kb[i];
            kl[i] = strlen(kb[i]);
        }
        CbtreeStatus st = cbtree_get_batch(a->db, kp, kl, N, vals, vl, sts);
        for (int i = 0; i < N; i++) {
            bool absent = i % 8 == 7;
            bool ok = st == CBTREE_OK &&
                      (absent ? sts[i] == CBTREE_ERR_NOT_FOUND && vals[i] == NULL
                              : sts[i] == CBTREE_OK && vl[i] >= kl[i] && memcmp(vals[i], kb[i], kl[i]) == 0);
            if (ok && !absent) {
                int ver = -1;
                char vs[96];
                size_t n = vl[i] < sizeof(vs) - 1 ? vl[i] : sizeof(vs) - 1;
                memcpy(vs, vals[i], n);
                vs[n] = '\0';
                const char *eq = strstr(vs, "=v");
                if (!eq || sscanf(eq + 2, "%d", &ver) != 1 || ver < seen[ids[i]]) {
                    ok = false;
                } else {
                    vers[i] = ver;
                }
            }
            if (!ok) {
                fprintf(stderr, "read-through: get_batch %s -> %s / %s\n", kb[i], cbtree_status_str(st),
                        cbtree_status_str(sts[i]));
                atomic_store(a->bad, 1);
            }
            free(vals[i]);
        }
        /* Raise the floor only after the whole batch: a key listed twice may be answered at two
         * moments (in different waves), in either index order. */
        for (int i = 0; i < N; i++) {
            if (vers[i] > seen[ids[i]]) seen[ids[i]] = vers[i];
        }
    }
    free(seen);
    return NULL;
}

/* Iterators keep a private copy of a leaf the cache does not admit and re-validate it each step.
 * Forward and backward, every stable key between two positions must be returned exactly once, in
 * order, with its own value. */
static void *rt_iterator(void *arg) {
    RtArgs *a = (RtArgs *)arg;
    unsigned s = a->seed;
    CbtreeIter *it = cbtree_iter_new(a->db);
    if (!it) {
        atomic_store(a->bad, 1);
        return NULL;
    }
    while (!atomic_load(a->stop)) {
        s = s * 1103515245u + 12345u;
        int id = (int)((s >> 8) % 3000);
        bool fwd = (s >> 20) & 1;
        char k[24];
        snprintf(k, sizeof(k), "stable-%05d", id);
        CbtreeStatus st = cbtree_iter_seek(it, k, strlen(k));
        int expect = id;
        for (int step = 0; step < 120 && st == CBTREE_OK && cbtree_iter_valid(it); step++) {
            size_t kl = 0, vl = 0;
            const uint8_t *kp = cbtree_iter_key(it, &kl);
            const uint8_t *vp = cbtree_iter_val(it, &vl);
            char key[32];
            memcpy(key, kp, kl < 31 ? kl : 31);
            key[kl < 31 ? kl : 31] = '\0';
            int sid = -1, c = -1;
            bool churn = sscanf(key, "stable-%05d-c%d", &sid, &c) == 2;
            if (!churn) {
                if (sscanf(key, "stable-%05d", &sid) != 1 || sid != expect || vl < kl || memcmp(vp, kp, kl) != 0) {
                    fprintf(stderr, "read-through: iterator %s at %s, expected stable-%05d\n", fwd ? "next" : "prev",
                            key, expect);
                    atomic_store(a->bad, 1);
                    break;
                }
                expect += fwd ? 1 : -1;
            }
            st = fwd ? cbtree_iter_next(it) : cbtree_iter_prev(it);
        }
        if (st != CBTREE_OK) {
            fprintf(stderr, "read-through: iterator step -> %s\n", cbtree_status_str(st));
            atomic_store(a->bad, 1);
        }
    }
    cbtree_iter_free(it);
    return NULL;
}

/* An iterator positioned in a leaf it read without caching must see writes committed before each
 * step (here: its own), not its copy. */
static void test_iterator_read_through_sees_writes(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "iterrt");
    CbtreeOptions opts = {.page_size = 512, .cache_size = 8, .disable_sync = true};
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    char k[24];
    for (int i = 0; i < 4000; i++) {
        snprintf(k, sizeof(k), "it-%05d", i * 10);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "v", 1));
    }
    ASSERT_OK(cbtree_checkpoint(db));
    CbtreeIter *it = cbtree_iter_new(db);
    ASSERT_TRUE(it != NULL);
    unsigned s = 5;
    for (int round = 0; round < 400; round++) {
        /* Touch unrelated keys so the target leaf is unlikely to be cached. */
        for (int j = 0; j < 20; j++) {
            s = s * 1103515245u + 12345u;
            snprintf(k, sizeof(k), "it-%05d", (int)((s >> 8) % 4000) * 10);
            bool ex = false;
            ASSERT_OK(cbtree_exists(db, k, strlen(k), &ex));
        }
        s = s * 1103515245u + 12345u;
        int base = (int)((s >> 8) % 3990) * 10;
        snprintf(k, sizeof(k), "it-%05d", base);
        ASSERT_OK(cbtree_iter_seek(it, k, strlen(k)));
        ASSERT_TRUE(cbtree_iter_valid(it));
        size_t kl = 0;
        const uint8_t *kp = cbtree_iter_key(it, &kl);
        char cur[24];
        memcpy(cur, kp, kl);
        cur[kl] = '\0';
        int at = atoi(cur + 3);
        /* Delete the next key and insert one before it; the next step must see both. */
        char nk[24], ins[24];
        snprintf(nk, sizeof(nk), "it-%05d", at + 10);
        snprintf(ins, sizeof(ins), "it-%05d", at + 5);
        bool del = false;
        ASSERT_OK(cbtree_delete(db, nk, strlen(nk), &del));
        ASSERT_OK(cbtree_put(db, ins, strlen(ins), "w", 1));
        ASSERT_OK(cbtree_iter_next(it));
        ASSERT_TRUE(cbtree_iter_valid(it));
        kp = cbtree_iter_key(it, &kl);
        ASSERT_TRUE(kl == strlen(ins) && memcmp(kp, ins, kl) == 0);
        ASSERT_OK(cbtree_iter_next(it));
        if (cbtree_iter_valid(it)) {
            kp = cbtree_iter_key(it, &kl);
            ASSERT_TRUE(!(kl == strlen(nk) && memcmp(kp, nk, kl) == 0));
        }
        /* Restore for later rounds. */
        ASSERT_OK(cbtree_delete(db, ins, strlen(ins), &del));
        ASSERT_OK(cbtree_put(db, nk, strlen(nk), "v", 1));
    }
    cbtree_iter_free(it);
    verify_db(db, "iterator read-through");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_point_read_through_under_churn(void) {
    /* Both read paths: the db mapping, and pread on the db fd (which compaction swaps). */
    for (int no_mmap = 0; no_mmap < 2; no_mmap++) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "readthrough");
    CbtreeOptions opts = {.page_size = 512, .cache_size = 16, .auto_checkpoint_frames = 64, .disable_sync = true,
                          .disable_mmap = no_mmap};
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 3000; i++) {
        char k[24], v[64];
        snprintf(k, sizeof(k), "stable-%05d", i);
        snprintf(v, sizeof(v), "%s=v0", k);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    ASSERT_OK(cbtree_checkpoint(db));

    _Atomic int stop = 0, bad = 0;
    pthread_t th[11];
    RtArgs args[11];
    for (int t = 0; t < 11; t++) {
        args[t] = (RtArgs){.db = db, .stop = &stop, .bad = &bad, .seed = 77u + (unsigned)t};
        void *(*fn)(void *) = t < 4 ? rt_reader : t < 7 ? rt_scanner : t < 9 ? rt_batch_reader : rt_iterator;
        ASSERT_TRUE(pthread_create(&th[t], NULL, fn, &args[t]) == 0);
    }
    unsigned s = 4242;
    for (int round = 0; round < 6000 && !atomic_load(&bad); round++) {
        s = s * 1103515245u + 12345u;
        char k[24], v[64];
        int id = (int)((s >> 8) % 3000);
        if (round % 3 == 0) {
            snprintf(k, sizeof(k), "stable-%05d", id);
            snprintf(v, sizeof(v), "%s=v%d", k, round);
            ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        } else {
            /* Churn keys interleave with the stable ones: splits and merges move them around. */
            snprintf(k, sizeof(k), "stable-%05d-c%d", id, (int)((s >> 4) % 4));
            if (round % 3 == 1) {
                if ((s & 7) == 0) { /* overflow values: raw scans hand these to the cached path */
                    char big[700];
                    memset(big, 'L', sizeof(big));
                    ASSERT_OK(cbtree_put(db, k, strlen(k), big, sizeof(big)));
                } else {
                    ASSERT_OK(cbtree_put(db, k, strlen(k), "churn-value-padding-padding", 27));
                }
            } else {
                bool del = false;
                ASSERT_OK(cbtree_delete(db, k, strlen(k), &del));
            }
        }
        if (round % 1500 == 700) ASSERT_OK(cbtree_checkpoint(db));
        if (round % 3000 == 2900) ASSERT_OK(cbtree_compact(db));
    }
    atomic_store(&stop, 1);
    for (int t = 0; t < 11; t++) pthread_join(th[t], NULL);
    ASSERT_TRUE(!atomic_load(&bad));
    verify_db(db, "read-through churn");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    }
    tests_run++;
}

static void test_issue17_readers_vs_merges(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue17");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 64;
    opts.disable_sync = true;
    opts.disable_pointer_swizzling = true;
    opts.page_size = 512;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 12000; i++) {
        char k[16];
        snprintf(k, sizeof(k), "m%05d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), "value-value", 11));
    }

    enum { NR = 3 };
    pthread_t th[NR];
    _Atomic int stop = 0, bad = 0;
    I17Reader ra[NR];
    for (int i = 0; i < NR; i++) {
        ra[i] = (I17Reader){.db = db, .stop = &stop, .bad = &bad, .mode = i};
        ASSERT_TRUE(pthread_create(&th[i], NULL, i17_reader_fn, &ra[i]) == 0);
    }
    for (int round = 0; round < 4; round++) {
        for (int i = 1; i < 12000; i += 2) {
            char k[16];
            snprintf(k, sizeof(k), "m%05d", i);
            ASSERT_OK(cbtree_delete(db, k, strlen(k), NULL));
        }
        for (int i = 1; i < 12000; i += 2) {
            char k[16];
            snprintf(k, sizeof(k), "m%05d", i);
            ASSERT_OK(cbtree_put(db, k, strlen(k), "value-value", 11));
        }
    }
    atomic_store_explicit(&stop, 1, memory_order_release);
    for (int i = 0; i < NR; i++) pthread_join(th[i], NULL);
    ASSERT_TRUE(atomic_load(&bad) == 0);
    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #19: logical write paths (put_batch, batch_commit, put/delete while logical pages are
 * dirty) only checkpointed when the dirty set neared the cache size, so rewriting a small hot set
 * grew the WAL without bound. They now honour auto_checkpoint_frames as well. */
static void test_issue19_logical_paths_auto_checkpoint(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "issue19");
    CbtreeOptions opts = cbtree_options_default();
    opts.disable_sync = true;
    opts.cache_size = 4096;
    opts.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE; /* the file size below bounds the WAL */
    opts.auto_checkpoint_frames = 500;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    CbtreeStats st0;
    ASSERT_OK(cbtree_stats(db, &st0));
    CbtreeWriteBatch *b = cbtree_batch_new();
    ASSERT_TRUE(b != NULL);
    for (int i = 0; i < 3000; i++) {
        char kb[16], vb[16];
        snprintf(kb, sizeof(kb), "hot%02d", i % 20);
        snprintf(vb, sizeof(vb), "v%05d", i);
        if (i % 3 == 0) {
            const void *k[1] = {kb};
            size_t kl[1] = {strlen(kb)};
            const void *v[1] = {vb};
            size_t vl[1] = {strlen(vb)};
            ASSERT_OK(cbtree_put_batch(db, k, kl, v, vl, 1));
        } else if (i % 3 == 1) {
            cbtree_batch_clear(b);
            ASSERT_OK(cbtree_batch_put(b, kb, strlen(kb), vb, strlen(vb)));
            ASSERT_OK(cbtree_batch_commit(db, b));
        } else {
            ASSERT_OK(cbtree_put(db, kb, strlen(kb), vb, strlen(vb)));
        }
    }
    cbtree_batch_free(b);
    CbtreeStats st1;
    ASSERT_OK(cbtree_stats(db, &st1));
    /* 3000 frames at 500 per checkpoint; background checkpoints may each cover more frames
     * (up to the 4x backpressure bound) when the checkpointer lags. */
    ASSERT_TRUE(st1.checkpoint_epoch >= st0.checkpoint_epoch + 2);
    ASSERT_TRUE(st1.wal_frames <= 4 * 500 + 1);
    ASSERT_TRUE(st1.wal_file_bytes < 1024 * 1024);
    ASSERT_OK(cbtree_close(db));
    ASSERT_OK(cbtree_open(path, &opts, &db));
    char got[16];
    size_t gl = 0;
    ASSERT_OK(cbtree_get_into(db, "hot19", 5, got, sizeof(got), &gl));
    ASSERT_TRUE(gl == 6 && memcmp(got, "v02999", 6) == 0);
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_slot_only_flat_leaf_64k_and_updates(void) {
    uint32_t page_sizes[3] = {512, 4096, 65536};
    for (int p = 0; p < 3; p++) {
        char path[256];
        make_temp_db_path(path, sizeof(path), "flat64k");
        CbtreeOptions opts = cbtree_options_default();
        opts.page_size = page_sizes[p];
        opts.cache_size = 64;
        opts.disable_sync = true;

        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &opts, &db));

        /* Fill enough entries to exercise flat leaf creation, in-place shorter/equal/longer updates,
         * splits, merges, and 64 KiB arena_cap clamping (<= 65535). */
        int nkeys = (page_sizes[p] == 65536) ? 600 : 250;
        for (int i = 0; i < nkeys; i++) {
            char k[32], v[128];
            snprintf(k, sizeof(k), "flk-%05d", i);
            snprintf(v, sizeof(v), "initial-payload-value-for-slot-only-leaf-%05d", i);
            ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        }
        /* Overwrite shorter, equal, and longer values via both cbtree_put and cbtree_put_batch. */
        for (int i = 0; i < nkeys; i += 3) {
            char k[32], v[128];
            snprintf(k, sizeof(k), "flk-%05d", i);
            snprintf(v, sizeof(v), "s%d", i);
            ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        }
        const void *bk[32], *bv[32];
        size_t bkl[32], bvl[32];
        char bks[32][32], bvs[32][128];
        for (int i = 0; i < 32; i++) {
            snprintf(bks[i], sizeof(bks[i]), "flk-%05d", i * 5 + 1);
            snprintf(bvs[i], sizeof(bvs[i]), "batch-updated-longer-payload-value-%05d-tail", i);
            bk[i] = bks[i]; bkl[i] = strlen(bks[i]);
            bv[i] = bvs[i]; bvl[i] = strlen(bvs[i]);
        }
        ASSERT_OK(cbtree_put_batch(db, bk, bkl, bv, bvl, 32));

        /* Delete 40% to trigger merges/borrows on mutable clones reconstructed from slot-only leaves. */
        for (int i = 0; i < nkeys; i += 5) {
            char k[32];
            snprintf(k, sizeof(k), "flk-%05d", i);
            bool del = false;
            ASSERT_OK(cbtree_delete(db, k, strlen(k), &del));
            ASSERT_TRUE(del);
        }

        char err[256];
        ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
        ASSERT_OK(cbtree_checkpoint(db));
        ASSERT_OK(cbtree_close(db));

        /* Reopen (re-decodes every page via GF(2) CRC32 verification + slot-only decode). */
        ASSERT_OK(cbtree_open(path, &opts, &db));
        ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
        for (int i = 0; i < 32; i++) {
            int id = i * 5 + 1;
            char k[32], want[128], got[256];
            snprintf(k, sizeof(k), "flk-%05d", id);
            snprintf(want, sizeof(want), "batch-updated-longer-payload-value-%05d-tail", i);
            size_t gl = 0;
            ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl));
            ASSERT_TRUE(gl == strlen(want) && memcmp(got, want, gl) == 0);
        }
        ASSERT_OK(cbtree_close(db));
        cleanup_db_files(path);
    }
    tests_run++;
}

static void test_get_batch_cold_uring_and_overflow(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "gbatch");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 4096;
    opts.cache_size = 512;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    const int N = 3000;
    uint8_t *big = malloc(6000);
    for (int i = 0; i < N; i++) {
        char k[24], v[48];
        snprintf(k, sizeof(k), "gb-%05d", i);
        if (i % 50 == 0) {
            memset(big, (uint8_t)('A' + (i % 26)), 6000);
            ASSERT_OK(cbtree_put(db, k, strlen(k), big, 6000));
        } else {
            snprintf(v, sizeof(v), "gb-val-%05d", i);
            ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
        }
    }
    free(big);
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));

    /* Reopen with tiny cache + disable_mmap to force cold io_uring IORING_OP_READ waves! */
    CbtreeOptions cold_opts = cbtree_options_default();
    cold_opts.cache_size = 32;
    cold_opts.disable_mmap = true;
    cold_opts.disable_sync = true;
    ASSERT_OK(cbtree_open(path, &cold_opts, &db));

    const int Q = 200;
    char qks[200][24];
    const void *kp[200];
    size_t kl[200];
    uint8_t *ovals[200];
    size_t olens[200];
    CbtreeStatus ost[200];
    for (int i = 0; i < Q; i++) {
        if (i == 10) {
            kp[i] = ""; kl[i] = 0; /* empty key */
        } else if (i % 7 == 0) {
            snprintf(qks[i], sizeof(qks[i]), "gb-miss-%04d", i);
            kp[i] = qks[i]; kl[i] = strlen(qks[i]);
        } else {
            int id = (i % 5 == 0) ? 50 : ((i * 17) % N); /* deliberate duplicates + overflow + spread */
            snprintf(qks[i], sizeof(qks[i]), "gb-%05d", id);
            kp[i] = qks[i]; kl[i] = strlen(qks[i]);
        }
    }

    ASSERT_OK(cbtree_get_batch(db, kp, kl, (size_t)Q, ovals, olens, ost));
    for (int i = 0; i < Q; i++) {
        if (i == 10) {
            ASSERT_TRUE(ost[i] == CBTREE_ERR_KEY_EMPTY && ovals[i] == NULL);
        } else if (i % 7 == 0) {
            ASSERT_TRUE(ost[i] == CBTREE_ERR_NOT_FOUND && ovals[i] == NULL);
        } else {
            int id = (i % 5 == 0) ? 50 : ((i * 17) % N);
            ASSERT_OK(ost[i]);
            ASSERT_TRUE(ovals[i] != NULL);
            if (id % 50 == 0) {
                ASSERT_TRUE(olens[i] == 6000);
                uint8_t ch = (uint8_t)('A' + (id % 26));
                for (size_t j = 0; j < 6000; j++) ASSERT_TRUE(ovals[i][j] == ch);
            } else {
                char want[48];
                snprintf(want, sizeof(want), "gb-val-%05d", id);
                ASSERT_TRUE(olens[i] == strlen(want) && memcmp(ovals[i], want, olens[i]) == 0);
            }
            free(ovals[i]);
        }
    }

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    _Atomic int *stop;
    _Atomic int *bad;
} GetBatchRaceArg;

static void *get_batch_reader_fn(void *arg) {
    GetBatchRaceArg *a = (GetBatchRaceArg *)arg;
    const int Q = 80;
    char qks[80][16];
    const void *kp[80];
    size_t kl[80];
    uint8_t *ovals[80];
    size_t olens[80];
    CbtreeStatus ost[80];
    unsigned r = (unsigned)(uintptr_t)&arg;
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        for (int i = 0; i < Q; i++) {
            r = r * 1103515245u + 12345u;
            int id = (int)((r >> 8) % I10_N);
            snprintf(qks[i], sizeof(qks[i]), "k%05d", id);
            kp[i] = qks[i];
            kl[i] = strlen(qks[i]);
        }
        if (cbtree_get_batch(a->db, kp, kl, (size_t)Q, ovals, olens, ost) != CBTREE_OK) {
            atomic_fetch_add(a->bad, 1);
            break;
        }
        for (int i = 0; i < Q; i++) {
            if (ost[i] == CBTREE_OK) {
                if (!ovals[i]) {
                    atomic_fetch_add(a->bad, 1);
                } else if (olens[i] == I10_BIG) {
                    /* Verify no torn/mixed-version overflow value! */
                    uint8_t ch = ovals[i][0];
                    for (size_t j = 0; j < olens[i]; j++) {
                        if (ovals[i][j] != ch) { atomic_fetch_add(a->bad, 1); break; }
                    }
                }
                free(ovals[i]);
            } else if (ost[i] != CBTREE_ERR_NOT_FOUND) {
                atomic_fetch_add(a->bad, 1);
            }
        }
    }
    return NULL;
}

/* A batch larger than one internal chunk (256 keys): every result must match cbtree_get(). */
static void test_get_batch_spans_chunks(void) {
    /* With the db mapping get_batch answers key by key; without it, in io_uring waves. */
    for (int no_mmap = 0; no_mmap < 2; no_mmap++) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "gbatch_chunks");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 16;
    opts.disable_sync = true;
    opts.disable_mmap = no_mmap;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 4000; i += 2) {
        char k[24], v[32];
        snprintf(k, sizeof(k), "ck-%05d", i);
        snprintf(v, sizeof(v), "val-%05d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    ASSERT_OK(cbtree_checkpoint(db));

    enum { Q = 700 };
    static char qks[Q][24];
    const void *kp[Q];
    size_t kl[Q];
    uint8_t *ovals[Q];
    size_t olens[Q];
    CbtreeStatus ost[Q];
    for (int i = 0; i < Q; i++) {
        snprintf(qks[i], sizeof(qks[i]), "ck-%05d", (i * 37) % 4000); /* odd ids are absent */
        kp[i] = qks[i];
        kl[i] = (i % 97 == 5) ? 0 : strlen(qks[i]);
    }
    ASSERT_OK(cbtree_get_batch(db, kp, kl, Q, ovals, olens, ost));
    for (int i = 0; i < Q; i++) {
        if (kl[i] == 0) {
            ASSERT_TRUE(ost[i] == CBTREE_ERR_KEY_EMPTY && ovals[i] == NULL);
            continue;
        }
        uint8_t *want = NULL;
        size_t wl = 0;
        CbtreeStatus ws = cbtree_get(db, kp[i], kl[i], &want, &wl);
        ASSERT_TRUE(ost[i] == ws);
        if (ws == CBTREE_OK) {
            ASSERT_TRUE(olens[i] == wl && memcmp(ovals[i], want, wl) == 0);
        } else {
            ASSERT_TRUE(ovals[i] == NULL);
        }
        free(want);
        free(ovals[i]);
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    }
    tests_run++;
}

/* ---- cbtree_get_batch_visit: interleaved zero-copy batch get ---- */

typedef struct {
    CbtreeDB *db;
    const void *const *kp;
    const size_t *kl;
    size_t next_idx;   /* callbacks must arrive in index order, exactly once each */
    int bad;
} VisitCheck;

static void visit_check_cb(void *ud, size_t idx, CbtreeStatus st, const void *val, size_t vlen) {
    VisitCheck *vc = (VisitCheck *)ud;
    if (idx != vc->next_idx++) { vc->bad++; return; }
    uint8_t *want = NULL;
    size_t wl = 0;
    CbtreeStatus ws = cbtree_get(vc->db, vc->kp[idx], vc->kl[idx], &want, &wl);
    if (ws != st) vc->bad++;
    else if (st == CBTREE_OK && (vlen != wl || memcmp(val, want, wl) != 0)) vc->bad++;
    else if (st != CBTREE_OK && (val != NULL || vlen != 0)) vc->bad++;
    free(want);
}

/* Hot (cached) and cold (read-through / fallback) trees, overflow values, misses, an empty key,
 * duplicates and more keys than one chunk: every answer must equal cbtree_get(), in order. */
static void test_get_batch_visit_matches_get(void) {
    const uint32_t caches[] = {16, 4096};
    for (int ci = 0; ci < 2; ci++) {
        char path[256];
        make_temp_db_path(path, sizeof(path), "gvisit");
        CbtreeOptions opts = cbtree_options_default();
        opts.cache_size = caches[ci];
        opts.disable_sync = true;
        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &opts, &db));
        uint8_t *big = malloc(6000);
        for (int i = 0; i < 4000; i += 2) {
            char k[24], v[32];
            snprintf(k, sizeof(k), "gv-%05d", i);
            if (i % 98 == 0) {
                memset(big, (uint8_t)('a' + i % 26), 6000);
                ASSERT_OK(cbtree_put(db, k, strlen(k), big, 6000));
            } else {
                snprintf(v, sizeof(v), "value-%05d", i);
                ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
            }
        }
        free(big);
        if (ci == 0) ASSERT_OK(cbtree_checkpoint(db));
        else { /* warm the cache: the hot path is the swizzled descent */
            for (int i = 0; i < 4000; i++) {
                char k[24];
                snprintf(k, sizeof(k), "gv-%05d", i);
                bool ex = false;
                ASSERT_OK(cbtree_exists(db, k, strlen(k), &ex));
            }
        }

        enum { Q = 700 };
        static char qks[Q][24];
        const void *kp[Q];
        size_t kl[Q];
        for (int i = 0; i < Q; i++) {
            if (i == 5) { kp[i] = ""; kl[i] = 0; continue; }
            if (i % 11 == 0) snprintf(qks[i], sizeof(qks[i]), "gv-%05d", 42); /* duplicates */
            else if (i % 13 == 0) snprintf(qks[i], sizeof(qks[i]), "zz-%05d", i); /* past the last key */
            else if (i % 17 == 0) snprintf(qks[i], sizeof(qks[i]), "a"); /* before the first key */
            else snprintf(qks[i], sizeof(qks[i]), "gv-%05d", (i * 37) % 4000); /* odd ids absent */
            kp[i] = qks[i];
            kl[i] = strlen(qks[i]);
        }
        VisitCheck vc = {.db = db, .kp = kp, .kl = kl};
        ASSERT_OK(cbtree_get_batch_visit(db, kp, kl, Q, visit_check_cb, &vc));
        ASSERT_TRUE(vc.bad == 0 && vc.next_idx == Q);
        /* Small batches too (window not full). */
        for (size_t off = 0; off < 40; off += 3) {
            VisitCheck v2 = {.db = db, .kp = kp + off, .kl = kl + off};
            ASSERT_OK(cbtree_get_batch_visit(db, kp + off, kl + off, 3, visit_check_cb, &v2));
            ASSERT_TRUE(v2.bad == 0 && v2.next_idx == 3);
        }
        ASSERT_TRUE(cbtree_get_batch_visit(db, kp, kl, Q, NULL, NULL) == CBTREE_ERR_INVALID_ARG);
        ASSERT_OK(cbtree_get_batch_visit(db, kp, kl, 0, visit_check_cb, &vc));
        ASSERT_OK(cbtree_close(db));
        cleanup_db_files(path);
    }
    /* Empty tree: every key absent. */
    {
        char path[256];
        make_temp_db_path(path, sizeof(path), "gvisit_empty");
        CbtreeOptions opts = cbtree_options_default();
        opts.disable_sync = true;
        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &opts, &db));
        const void *kp[2] = {"x", "y"};
        size_t kl[2] = {1, 1};
        VisitCheck vc = {.db = db, .kp = kp, .kl = kl};
        ASSERT_OK(cbtree_get_batch_visit(db, kp, kl, 2, visit_check_cb, &vc));
        ASSERT_TRUE(vc.bad == 0 && vc.next_idx == 2);
        ASSERT_OK(cbtree_close(db));
        cleanup_db_files(path);
    }
    tests_run++;
}

typedef struct {
    size_t next_idx;
    const char (*qks)[16];
    int bad;
} VisitRaceCheck;

static void visit_race_cb(void *ud, size_t idx, CbtreeStatus st, const void *val, size_t vlen) {
    VisitRaceCheck *vc = (VisitRaceCheck *)ud;
    if (idx != vc->next_idx++) { vc->bad++; return; }
    if (st == CBTREE_ERR_NOT_FOUND) return;
    if (st != CBTREE_OK || !val) { vc->bad++; return; }
    const uint8_t *v = (const uint8_t *)val;
    if (vlen == I10_BIG) {
        for (size_t j = 1; j < vlen; j++) if (v[j] != v[0]) { vc->bad++; return; } /* torn overflow */
    } else {
        /* Small values are "v<id>" for key "k<id>": never another key's value or a torn one. */
        const char *k = vc->qks[idx];
        if (vlen != strlen(k) || v[0] != 'v' || memcmp(v + 1, k + 1, vlen - 1) != 0) vc->bad++;
    }
}

static void *get_visit_reader_fn(void *arg) {
    GetBatchRaceArg *a = (GetBatchRaceArg *)arg;
    enum { Q = 80 };
    char qks[Q][16];
    const void *kp[Q];
    size_t kl[Q];
    unsigned r = (unsigned)(uintptr_t)&arg;
    while (!atomic_load_explicit(a->stop, memory_order_acquire)) {
        for (int i = 0; i < Q; i++) {
            r = r * 1103515245u + 12345u;
            snprintf(qks[i], sizeof(qks[i]), "k%05d", (int)((r >> 8) % I10_N));
            kp[i] = qks[i];
            kl[i] = strlen(qks[i]);
        }
        VisitRaceCheck vc = {.qks = (const char (*)[16])qks};
        if (cbtree_get_batch_visit(a->db, kp, kl, Q, visit_race_cb, &vc) != CBTREE_OK || vc.bad || vc.next_idx != Q) {
            atomic_fetch_add(a->bad, 1);
            break;
        }
    }
    return NULL;
}

/* Readers on the lock-free hot path while a writer puts, deletes, rewrites overflow values and
 * compacts (cache large enough that most lookups stay on the swizzled fast path). */
static void test_get_batch_visit_concurrent_writes(void) {
    for (int small_cache = 0; small_cache < 2; small_cache++) {
        char path[256];
        make_temp_db_path(path, sizeof(path), "gvrace");
        CbtreeOptions opts = cbtree_options_default();
        opts.cache_size = small_cache ? 32 : 4096;
        opts.disable_sync = true;
        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &opts, &db));
        issue10_fill(db);

        enum { NR = 4 };
        pthread_t th[NR];
        _Atomic int stop = 0, bad = 0;
        GetBatchRaceArg arg = {.db = db, .stop = &stop, .bad = &bad};
        for (int i = 0; i < NR; i++) ASSERT_TRUE(pthread_create(&th[i], NULL, get_visit_reader_fn, &arg) == 0);

        uint8_t *big = malloc(I10_BIG);
        for (int round = 0; round < 30; round++) {
            for (int j = 0; j < 40; j++) {
                int id = (round * 37 + j * 13) % I10_N;
                char k[16], v[16];
                snprintf(k, sizeof(k), "k%05d", id);
                if (id % 10 == 0) {
                    memset(big, (uint8_t)((id + round) % 251), I10_BIG);
                    ASSERT_OK(cbtree_put(db, k, strlen(k), big, I10_BIG));
                } else if ((j & 3) == 0) {
                    ASSERT_OK(cbtree_delete(db, k, strlen(k), NULL));
                } else {
                    snprintf(v, sizeof(v), "v%05d", id);
                    ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
                }
            }
            if ((round % 10) == 9) ASSERT_OK(cbtree_compact(db));
        }
        free(big);
        atomic_store_explicit(&stop, 1, memory_order_release);
        for (int i = 0; i < NR; i++) pthread_join(th[i], NULL);
        ASSERT_TRUE(atomic_load(&bad) == 0);
        ASSERT_OK(cbtree_close(db));
        cleanup_db_files(path);
    }
    tests_run++;
}

static void test_get_batch_concurrent_writes_and_compact(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "gbrace");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 32;
    opts.disable_mmap = true;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    issue10_fill(db);

    enum { NR = 4 };
    pthread_t th[NR];
    _Atomic int stop = 0, bad = 0;
    GetBatchRaceArg arg = {.db = db, .stop = &stop, .bad = &bad};
    for (int i = 0; i < NR; i++) ASSERT_TRUE(pthread_create(&th[i], NULL, get_batch_reader_fn, &arg) == 0);

    uint8_t *big = malloc(I10_BIG);
    for (int round = 0; round < 20; round++) {
        for (int j = 0; j < 20; j++) {
            int id = (round * 37 + j * 13) % I10_N;
            char k[16], v[16];
            snprintf(k, sizeof(k), "k%05d", id);
            if (id % 10 == 0) {
                memset(big, (uint8_t)((id + round) % 251), I10_BIG);
                ASSERT_OK(cbtree_put(db, k, strlen(k), big, I10_BIG));
            } else if ((j & 3) == 0) {
                ASSERT_OK(cbtree_delete(db, k, strlen(k), NULL));
            } else {
                snprintf(v, sizeof(v), "v%05d", id);
                ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
            }
        }
        if ((round & 3) == 0) ASSERT_OK(cbtree_compact(db));
    }
    free(big);

    atomic_store_explicit(&stop, 1, memory_order_release);
    for (int i = 0; i < NR; i++) pthread_join(th[i], NULL);
    ASSERT_TRUE(atomic_load(&bad) == 0);

    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void test_large_batch_stays_on_logical_wal(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "bigwall");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 4096;
    opts.cache_size = 256; /* 3/4 * 256 = 192 < count(1000), yet 1000 keys only dirty ~16 leaves! */
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    const int BN = 1000;
    char ks[1000][24], vs[1000][32];
    const void *kp[1000], *vp[1000];
    size_t kl[1000], vl[1000];
    for (int i = 0; i < BN; i++) {
        snprintf(ks[i], sizeof(ks[i]), "lw-%05d", i);
        snprintf(vs[i], sizeof(vs[i]), "logical-batch-%05d", i);
        kp[i] = ks[i]; kl[i] = strlen(ks[i]);
        vp[i] = vs[i]; vl[i] = strlen(vs[i]);
    }
    ASSERT_OK(cbtree_put_batch(db, kp, kl, vp, vl, (size_t)BN));

    /* Must have used ONE compact WALL frame, NOT physical WALF fallback! */
    CbtreeWALInfo wi;
    ASSERT_OK(cbtree_wal_info(db, &wi));
    ASSERT_TRUE(wi.committed_frames == 1);
    ASSERT_TRUE(wi.dirty_page_count == 0);
    cbtree_wal_info_free(&wi);

    /* Reopen without checkpoint and verify all 1,000 keys recover cleanly. */
    ASSERT_OK(cbtree_close(db));
    ASSERT_OK(cbtree_open(path, &opts, &db));
    char err[256];
    ASSERT_OK(cbtree_verify(db, err, sizeof(err)));
    for (int i = 0; i < BN; i++) {
        char got[64];
        size_t gl = 0;
        ASSERT_OK(cbtree_get_into(db, ks[i], kl[i], got, sizeof(got), &gl));
        ASSERT_TRUE(gl == vl[i] && memcmp(got, vs[i], gl) == 0);
    }

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #24: background checkpoints. A crash can hit while the frozen WAL is being flushed, leaving
 * two live WAL files (frozen + active) or a half-written db file. The hidden checkpoint hook copies
 * the files at each crash point while writers keep going; every write acknowledged before the copy
 * must survive recovery of the copy, read-only (both WALs overlaid) and read-write (folded). */
extern void (*_Atomic cbtree_test_ckpt_hook)(int stage);

static char g_snap_src[256], g_snap_dst[256];
static _Atomic int g_snap_stage = 0;
static _Atomic int g_snap_done = 0;
static _Atomic uint64_t g_snap_acked = 0;
static uint64_t g_snap_acked_at_copy = 0;

static void snap_copy(const char *src_db, const char *dst_db, const char *suffix) {
    char src[300], dst[300];
    snprintf(src, sizeof(src), "%s%s", src_db, suffix);
    snprintf(dst, sizeof(dst), "%s%s", dst_db, suffix);
    unlink(dst);
    int in = open(src, O_RDONLY);
    if (in < 0) return;
    int out = open(dst, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    ASSERT_TRUE(out >= 0);
    char buf[65536];
    ssize_t n;
    while ((n = read(in, buf, sizeof(buf))) > 0) ASSERT_TRUE(write(out, buf, (size_t)n) == n);
    close(in);
    close(out);
}

static void snap_hook(int stage) {
    if (stage != atomic_load(&g_snap_stage) || atomic_load(&g_snap_done)) return;
    g_snap_acked_at_copy = atomic_load(&g_snap_acked);
    /* The active WAL keeps growing: copy it last (a torn tail is what a crash leaves too). */
    snap_copy(g_snap_src, g_snap_dst, ".dw");
    snap_copy(g_snap_src, g_snap_dst, "");
    snap_copy(g_snap_src, g_snap_dst, ".wal-old");
    snap_copy(g_snap_src, g_snap_dst, ".wal");
    atomic_store(&g_snap_done, 1);
}

static void snap_check_keys(const char *path, bool read_only, uint64_t acked, int round) {
    CbtreeOptions o = {.page_size = 512, .cache_size = 64, .disable_sync = true, .read_only = read_only};
    CbtreeDB *db = NULL;
    CbtreeStatus ost = cbtree_open(path, &o, &db);
    char dw[300];
    snprintf(dw, sizeof(dw), "%s.dw", path);
    if (read_only && ost == CBTREE_ERR_READ_ONLY && access(dw, F_OK) == 0) return; /* see issue #16 */
    ASSERT_OK(ost);
    for (uint64_t i = 0; i < acked; i++) {
        char k[32], want[32], got[32];
        snprintf(k, sizeof(k), "k%06llu", (unsigned long long)i);
        int wl = snprintf(want, sizeof(want), "v%06llu-%d", (unsigned long long)i, round);
        size_t gl = 0;
        CbtreeStatus st = cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl);
        if (st != CBTREE_OK || gl != (size_t)wl || memcmp(got, want, gl) != 0) {
            fprintf(stderr, "bg ckpt round %d (%s): key %s -> %s\n", round, read_only ? "ro" : "rw", k,
                    cbtree_status_str(st));
            exit(1);
        }
    }
    verify_db(db, "bg checkpoint crash snapshot");
    ASSERT_OK(cbtree_close(db));
}

static void test_issue24_background_checkpoint_crash_points(void) {
    for (int round = 0; round < 6; round++) {
        int stage = 1 + round % 3;
        bool logical = round >= 3;
        make_temp_db_path(g_snap_src, sizeof(g_snap_src), "bgckpt_src");
        make_temp_db_path(g_snap_dst, sizeof(g_snap_dst), "bgckpt_dst");
        char dw[300];
        snprintf(dw, sizeof(dw), "%s.dw", g_snap_dst);
        unlink(dw);
        atomic_store(&g_snap_stage, stage);
        atomic_store(&g_snap_done, 0);
        atomic_store(&g_snap_acked, 0);
        atomic_store(&cbtree_test_ckpt_hook, snap_hook);

        CbtreeOptions o = {.page_size = 512, .cache_size = 64, .auto_checkpoint_frames = 64, .disable_sync = true,
                           .wal_prealloc_bytes = (round % 2) ? 128 * 1024 : CBTREE_WAL_PREALLOC_NONE};
        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(g_snap_src, &o, &db));
        uint64_t i = 0;
        for (; i < 200000 && (i < 600 || !atomic_load(&g_snap_done)); i++) {
            char k[32], v[32];
            snprintf(k, sizeof(k), "k%06llu", (unsigned long long)i);
            snprintf(v, sizeof(v), "v%06llu-%d", (unsigned long long)i, round);
            if (logical) {
                const void *kp[1] = {k}, *vp[1] = {v};
                size_t kl[1] = {strlen(k)}, vl[1] = {strlen(v)};
                ASSERT_OK(cbtree_put_batch(db, kp, kl, vp, vl, 1));
            } else {
                ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
            }
            atomic_store(&g_snap_acked, i + 1);
        }
        ASSERT_TRUE(atomic_load(&g_snap_done));
        ASSERT_OK(cbtree_close(db));
        atomic_store(&cbtree_test_ckpt_hook, NULL);

        snap_check_keys(g_snap_dst, true, g_snap_acked_at_copy, round);
        snap_check_keys(g_snap_dst, false, g_snap_acked_at_copy, round);
        snap_check_keys(g_snap_dst, false, g_snap_acked_at_copy, round);
        snap_check_keys(g_snap_src, false, i, round);
        cleanup_db_files(g_snap_src);
        cleanup_db_files(g_snap_dst);
        unlink(dw);
    }
    tests_run++;
}

/* A preallocated WAL keeps its body across resets. Next to a db file of another timeline (the db
 * deleted, or restored from a backup) that body can hold frames with the salt the reset picks:
 * recovery must not chain the new database's frames into them after a crash. */
static void tl_put(CbtreeDB *db, const char *pfx, int i) {
    char k[32], v[32];
    snprintf(k, sizeof(k), "%s%06d", pfx, i);
    snprintf(v, sizeof(v), "val%06d", i);
    ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
}

static int tl_count(CbtreeDB *db, const char *pfx, int n) {
    int c = 0;
    for (int i = 0; i < n; i++) {
        char k[32];
        snprintf(k, sizeof(k), "%s%06d", pfx, i);
        bool e = false;
        ASSERT_OK(cbtree_exists(db, k, strlen(k), &e));
        c += e;
    }
    return c;
}

/* Child writes `n` keys and exits without closing (a crash after the acknowledged writes). */
static void tl_crash_after_puts(const char *path, const CbtreeOptions *o, const char *pfx, int n) {
    pid_t pid = fork();
    ASSERT_TRUE(pid >= 0);
    if (pid == 0) {
        CbtreeDB *d = NULL;
        if (cbtree_open(path, o, &d) != CBTREE_OK) _exit(3);
        for (int i = 0; i < n; i++) {
            char k[32], v[32];
            snprintf(k, sizeof(k), "%s%06d", pfx, i);
            snprintf(v, sizeof(v), "val%06d", i);
            if (cbtree_put(d, k, strlen(k), v, strlen(v)) != CBTREE_OK) _exit(4);
        }
        _exit(0);
    }
    int stt = 0;
    ASSERT_TRUE(waitpid(pid, &stt, 0) == pid && WIFEXITED(stt) && WEXITSTATUS(stt) == 0);
}

static void test_prealloc_wal_from_other_timeline(void) {
    char path[256], bak[300];
    make_temp_db_path(path, sizeof(path), "timeline");
    snprintf(bak, sizeof(bak), "%s.bak", path);
    unlink(bak);
    CbtreeOptions o = cbtree_options_default(); /* default: preallocated WAL */
    o.auto_checkpoint_frames = -1;
    o.disable_background_checkpoint = true;

    /* 1. A backup restored by copying the db file over; the newer WAL stays in place. */
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &o, &db));
    for (int i = 0; i < 100; i++) tl_put(db, "base", i);
    ASSERT_OK(cbtree_backup(db, bak));
    for (int i = 0; i < 300; i++) tl_put(db, "later", i);
    ASSERT_OK(cbtree_checkpoint(db));
    for (int i = 0; i < 10; i++) tl_put(db, "more", i);
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));
    size_t blen = 0;
    uint8_t *bdata = i16_read_file(bak, &blen);
    ASSERT_TRUE(bdata != NULL);
    i16_write_file(path, bdata, blen);
    free(bdata);
    tl_crash_after_puts(path, &o, "after", 150);
    ASSERT_OK(cbtree_open(path, &o, &db));
    verify_db(db, "restored backup + crash");
    ASSERT_TRUE(tl_count(db, "base", 100) == 100);
    ASSERT_TRUE(tl_count(db, "later", 300) == 0);
    ASSERT_TRUE(tl_count(db, "after", 150) == 150);
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    unlink(bak);

    /* 2. A checkpointed database deleted with its WAL left behind, then a new one created. */
    ASSERT_OK(cbtree_open(path, &o, &db));
    for (int i = 0; i < 500; i++) tl_put(db, "old", i);
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));
    unlink(path);
    tl_crash_after_puts(path, &o, "new", 333);
    ASSERT_OK(cbtree_open(path, &o, &db));
    verify_db(db, "new db over old WAL + crash");
    ASSERT_TRUE(tl_count(db, "old", 500) == 0);
    ASSERT_TRUE(tl_count(db, "new", 333) == 333);
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* An empty db file was opened as a database whose Meta Page might still be in the WAL: recovery
 * replayed <db>.wal without a db_id check. A database deleted without its WAL (not checkpointed
 * since its last writes) then came back at that path: its records reappeared in the new database,
 * or, when part of its tree had been checkpointed into the deleted file, the new database adopted
 * a tree it does not hold and every write failed with CBTREE_ERR_CORRUPT_PAGE. */
static void test_new_db_ignores_deleted_dbs_wal(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "deleted_db_wal");
    CbtreeOptions o = cbtree_options_default();
    o.auto_checkpoint_frames = -1;
    o.disable_background_checkpoint = true;
    for (int mode = 0; mode < 2; mode++) { /* 1: half of the old tree checkpointed into <db> */
        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &o, &db));
        for (int i = 0; i < 1000; i++) {
            if (mode == 1 && i == 500) ASSERT_OK(cbtree_checkpoint(db));
            tl_put(db, "old", i);
        }
        ASSERT_OK(cbtree_close(db)); /* the WAL still holds the old database's last writes */
        ASSERT_TRUE(unlink(path) == 0);

        ASSERT_OK(cbtree_open(path, &o, &db));
        ASSERT_TRUE(tl_count(db, "old", 1000) == 0);
        for (int i = 0; i < 300; i++) tl_put(db, "new", i);
        verify_db(db, "new db next to a deleted db's WAL");
        ASSERT_OK(cbtree_close(db));
        ASSERT_OK(cbtree_open(path, &o, &db));
        ASSERT_TRUE(tl_count(db, "old", 1000) == 0);
        ASSERT_TRUE(tl_count(db, "new", 300) == 300);
        verify_db(db, "reopened new db");
        ASSERT_OK(cbtree_close(db));

        /* A read-only open of an empty file finds no database, whatever WAL lies next to it. */
        ASSERT_TRUE(unlink(path) == 0);
        int fd = open(path, O_CREAT | O_RDWR, 0644);
        ASSERT_TRUE(fd >= 0);
        close(fd);
        CbtreeOptions ro = o;
        ro.read_only = true;
        ASSERT_TRUE(cbtree_open(path, &ro, &db) == CBTREE_ERR_CORRUPT_META);
        cleanup_db_files(path);
    }
    tests_run++;
}

/* Durable puts from many threads are combined: whichever writer holds write_mu runs the queued
 * puts. Interleaved logical batches (which route queued puts through cbtree_put_batch) and
 * explicit transactions (which hold write_mu) must not lose or reorder any of them. */
typedef struct {
    CbtreeDB *db;
    int tid;
} CombArgs;

static void *comb_writer(void *arg) {
    CombArgs *a = (CombArgs *)arg;
    for (int i = 0; i < 150; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "c%02d-%04d", a->tid, i % 50); /* rewrites: last value must win */
        snprintf(v, sizeof(v), "v%02d-%04d", a->tid, i);
        if (a->tid == 0 && i % 10 == 0) {
            const void *kp[1] = {k}, *vp[1] = {v};
            size_t kl[1] = {strlen(k)}, vl[1] = {strlen(v)};
            ASSERT_OK(cbtree_put_batch(a->db, kp, kl, vp, vl, 1));
        } else if (a->tid == 1 && i % 25 == 0) {
            CbtreeTx *tx = NULL;
            ASSERT_OK(cbtree_begin(a->db, &tx));
            ASSERT_OK(cbtree_tx_put(tx, k, strlen(k), v, strlen(v)));
            ASSERT_OK(cbtree_tx_commit(tx));
        } else {
            ASSERT_OK(cbtree_put(a->db, k, strlen(k), v, strlen(v)));
        }
    }
    return NULL;
}

static void test_combined_durable_puts(void) {
    /* Durable and no-sync puts are both combined (and coalesced) under contention. */
    for (int nosync = 0; nosync < 2; nosync++) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "combine");
    CbtreeOptions opts = cbtree_options_default();
    opts.auto_checkpoint_frames = 200;
    opts.disable_sync = nosync;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    enum { T = 8 };
    pthread_t th[T];
    CombArgs args[T];
    for (int t = 0; t < T; t++) {
        args[t] = (CombArgs){.db = db, .tid = t};
        ASSERT_TRUE(pthread_create(&th[t], NULL, comb_writer, &args[t]) == 0);
    }
    for (int t = 0; t < T; t++) pthread_join(th[t], NULL);
    for (int pass = 0; pass < 2; pass++) {
        for (int t = 0; t < T; t++) {
            for (int j = 0; j < 50; j++) {
                char k[32], want[32], got[32];
                snprintf(k, sizeof(k), "c%02d-%04d", t, j);
                snprintf(want, sizeof(want), "v%02d-%04d", t, 100 + j);
                size_t gl = 0;
                ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl));
                ASSERT_TRUE(gl == strlen(want) && memcmp(got, want, gl) == 0);
            }
        }
        verify_db(db, "combined durable puts");
        ASSERT_OK(cbtree_close(db));
        ASSERT_OK(cbtree_open(path, &opts, &db)); /* and again after recovery */
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    }
    tests_run++;
}

/* A combined put that is done (committed, visible) must return even while another thread holds
 * write_mu: e.g. a thread that saw the value and began a transaction that waits for the putter. */
typedef struct {
    CbtreeDB *db;
    _Atomic int *stop;
} HostageBg;

static void *hostage_bg(void *arg) {
    HostageBg *a = (HostageBg *)arg;
    unsigned s = (unsigned)(uintptr_t)a ^ 99u;
    while (!atomic_load(a->stop)) {
        s = s * 1103515245u + 12345u;
        char k[24];
        snprintf(k, sizeof(k), "bg-%06u", (s >> 8) % 5000);
        ASSERT_OK(cbtree_put(a->db, k, strlen(k), "x", 1));
    }
    return NULL;
}

typedef struct {
    CbtreeDB *db;
    _Atomic int round;    /* probe round the prober is on */
    _Atomic int returned; /* last round whose put returned */
} HostageProbe;

static void *hostage_prober(void *arg) {
    HostageProbe *h = (HostageProbe *)arg;
    for (int r = 1; r <= 40; r++) {
        atomic_store(&h->round, r);
        char v[16];
        snprintf(v, sizeof(v), "%d", r);
        ASSERT_OK(cbtree_put(h->db, "probe", 5, v, strlen(v)));
        atomic_store(&h->returned, r);
        while (atomic_load(&h->round) == r) sched_yield(); /* the checker advances it */
    }
    return NULL;
}

static void test_combined_put_returns_while_write_mu_held(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "hostage");
    CbtreeOptions opts = cbtree_options_default(); /* durable: puts are combined */
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    _Atomic int stop = 0;
    HostageBg bg[6];
    pthread_t bgt[6];
    for (int i = 0; i < 6; i++) {
        bg[i] = (HostageBg){.db = db, .stop = &stop};
        ASSERT_TRUE(pthread_create(&bgt[i], NULL, hostage_bg, &bg[i]) == 0);
    }
    HostageProbe h = {.db = db};
    atomic_init(&h.round, 0);
    atomic_init(&h.returned, 0);
    pthread_t pt;
    ASSERT_TRUE(pthread_create(&pt, NULL, hostage_prober, &h) == 0);
    int stuck = 0;
    for (int r = 1; r <= 40; r++) {
        char want[16];
        snprintf(want, sizeof(want), "%d", r);
        for (;;) { /* wait until round r's value is visible */
            char got[16];
            size_t gl = 0;
            if (cbtree_get_into(db, "probe", 5, got, sizeof(got), &gl) == CBTREE_OK && gl == strlen(want) &&
                memcmp(got, want, gl) == 0) {
                break;
            }
            sched_yield();
        }
        CbtreeTx *tx = NULL;
        ASSERT_OK(cbtree_begin(db, &tx)); /* holds write_mu until commit */
        int waited_ms = 0;
        while (atomic_load(&h.returned) < r && waited_ms < 2000) {
            nanosleep(&(struct timespec){.tv_nsec = 1000000}, NULL);
            waited_ms++;
        }
        if (atomic_load(&h.returned) < r) stuck++;
        ASSERT_OK(cbtree_tx_commit(tx));
        while (atomic_load(&h.returned) < r) sched_yield();
        atomic_store(&h.round, r + 1);
    }
    pthread_join(pt, NULL);
    atomic_store(&stop, 1);
    for (int i = 0; i < 6; i++) pthread_join(bgt[i], NULL);
    ASSERT_TRUE(stuck == 0);
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Cold loads drop cache_mu while they read: a page whose image was replaced meanwhile (compaction
 * renumbering the file, or a checkpoint flushing a newer version and resetting the WAL) must not
 * be cached from the old image. Iterators re-pin pages by ID with no source node to re-check, so
 * they would then skip or reorder keys; cbtree_stats must not touch nodes freed under it. */
#define CL_N 600
typedef struct {
    CbtreeDB *db;
    _Atomic int *stop;
    _Atomic int *bad;
    unsigned seed;
} ClArgs;

static size_t cl_val(char *b, int i) {
    size_t n = (i % 37 == 0) ? 1500 : (size_t)(8 + i % 20);
    for (size_t j = 0; j < n; j++) b[j] = (char)('A' + (i + (int)j) % 26);
    return n;
}

static int cl_stable(const uint8_t *k, size_t kl) {
    if (kl != 8 || k[0] != 'k' || k[6] != '_' || k[7] != 'a') return -1;
    return atoi((const char *)k + 1);
}

static void cl_fail(ClArgs *a, const char *what, int i, int st) {
    fprintf(stderr, "stale cold load: %s i=%d st=%d\n", what, i, st);
    atomic_store(a->bad, 1);
}

static void *cl_iter(void *arg) {
    ClArgs *a = (ClArgs *)arg;
    unsigned s = a->seed;
    CbtreeIter *it = cbtree_iter_new(a->db);
    char kb[32], want[2048];
    uint8_t prev[64];
    while (!atomic_load(a->stop) && !atomic_load(a->bad)) {
        s = s * 1103515245u + 12345u;
        int start = (int)((s >> 8) % CL_N);
        bool fwd = (s >> 20) & 1;
        snprintf(kb, sizeof(kb), "k%05d_a", start);
        CbtreeStatus st = cbtree_iter_seek(it, kb, strlen(kb));
        size_t kl = 0;
        const uint8_t *k = st == CBTREE_OK && cbtree_iter_valid(it) ? cbtree_iter_key(it, &kl) : NULL;
        if (!k || cl_stable(k, kl) != start) {
            cl_fail(a, "seek", start, st);
            break;
        }
        int expect = start;
        memcpy(prev, k, kl);
        size_t pl = kl;
        for (int step = 0; step < 150; step++) {
            st = fwd ? cbtree_iter_next(it) : cbtree_iter_prev(it);
            if (st != CBTREE_OK) {
                cl_fail(a, fwd ? "next" : "prev", expect, st);
                break;
            }
            if (!cbtree_iter_valid(it)) {
                if (expect != (fwd ? CL_N - 1 : 0)) cl_fail(a, "ended early", expect, 0);
                break;
            }
            k = cbtree_iter_key(it, &kl);
            int c = memcmp(k, prev, kl < pl ? kl : pl);
            if (c == 0) c = kl < pl ? -1 : kl > pl;
            if (fwd ? c <= 0 : c >= 0) {
                cl_fail(a, "order", expect, c);
                break;
            }
            memcpy(prev, k, kl);
            pl = kl;
            int si = cl_stable(k, kl);
            if (si < 0) continue;
            if (si != (fwd ? expect + 1 : expect - 1)) {
                cl_fail(a, "skipped stable key", expect, si);
                break;
            }
            expect = si;
            size_t vl = 0;
            const uint8_t *v = cbtree_iter_val(it, &vl);
            size_t wl = cl_val(want, si);
            if (vl != wl || memcmp(v, want, wl) != 0) cl_fail(a, "value", si, 0);
        }
    }
    cbtree_iter_free(it);
    return NULL;
}

static void *cl_get(void *arg) {
    ClArgs *a = (ClArgs *)arg;
    unsigned s = a->seed;
    char kb[32], want[2048];
    while (!atomic_load(a->stop) && !atomic_load(a->bad)) {
        s = s * 1103515245u + 12345u;
        int i = (int)((s >> 8) % CL_N);
        snprintf(kb, sizeof(kb), "k%05d_a", i);
        uint8_t *v = NULL;
        size_t vl = 0;
        CbtreeStatus st = cbtree_get(a->db, kb, strlen(kb), &v, &vl);
        size_t wl = cl_val(want, i);
        if (st != CBTREE_OK || vl != wl || memcmp(v, want, wl) != 0) cl_fail(a, "get", i, st);
        free(v);
    }
    return NULL;
}

static void test_stale_cold_load_under_compaction(void) {
    for (int swz = 0; swz < 2; swz++) {
        char path[256];
        make_temp_db_path(path, sizeof(path), "coldload");
        CbtreeOptions opts = {.page_size = 512, .cache_size = 8, .disable_sync = true,
                              .disable_pointer_swizzling = (swz == 0)};
        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &opts, &db));
        char kb[32], vb[2048];
        for (int i = 0; i < CL_N; i++) {
            snprintf(kb, sizeof(kb), "k%05d_a", i);
            size_t vl = cl_val(vb, i);
            ASSERT_OK(cbtree_put(db, kb, strlen(kb), vb, vl));
        }
        _Atomic int stop = 0, bad = 0;
        pthread_t th[6];
        ClArgs args[6];
        for (int t = 0; t < 6; t++) {
            args[t] = (ClArgs){.db = db, .stop = &stop, .bad = &bad, .seed = 31u * (unsigned)t + 5u};
            ASSERT_TRUE(pthread_create(&th[t], NULL, t < 4 ? cl_iter : cl_get, &args[t]) == 0);
        }
        memset(vb, 'z', sizeof(vb));
        unsigned s = 777;
        struct timespec t0;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (;;) {
            struct timespec t1;
            clock_gettime(CLOCK_MONOTONIC, &t1);
            if ((t1.tv_sec - t0.tv_sec) * 1000 + (t1.tv_nsec - t0.tv_nsec) / 1000000 > 2500 || atomic_load(&bad)) break;
            s = s * 1103515245u + 12345u;
            unsigned r = (s >> 8) % 1000;
            int i = (int)((s >> 4) % CL_N);
            snprintf(kb, sizeof(kb), "k%05d_b%02d", i, (int)((s >> 18) % 16));
            if (r < 4) {
                ASSERT_OK(cbtree_checkpoint(db));
            } else if (r < 6) {
                ASSERT_OK(cbtree_compact(db));
            } else if (r < 20) {
                CbtreeStats st;
                ASSERT_OK(cbtree_stats(db, &st));
            } else if (r < 600) {
                ASSERT_OK(cbtree_put(db, kb, strlen(kb), vb, 1 + (s >> 20) % 300));
            } else {
                bool del = false;
                ASSERT_OK(cbtree_delete(db, kb, strlen(kb), &del));
            }
        }
        atomic_store(&stop, 1);
        for (int t = 0; t < 6; t++) pthread_join(th[t], NULL);
        ASSERT_TRUE(!atomic_load(&bad));
        verify_db(db, "stale cold load");
        ASSERT_OK(cbtree_close(db));
        cleanup_db_files(path);
    }
    tests_run++;
}

/* Overflow chains are freed last page first (so the free list keeps chains contiguous) and read
 * back in contiguous runs. Overwrites, deletes, rolled-back transactions, checkpoints, compaction
 * and reopening must never free a live page: every value and the page accounting stay intact. */
static void ovf_test_val(char *v, size_t len, int key, int ver) {
    for (size_t i = 0; i < len; i++) v[i] = (char)('a' + (key * 7 + ver * 13 + (int)i) % 26);
}

static void test_overflow_chain_free_and_runs(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "ovfruns");
    CbtreeOptions opts = {.page_size = 512, .cache_size = 32, .disable_sync = true};
    enum { NK = 120 };
    int ver[NK];
    size_t len[NK];
    memset(ver, 0, sizeof(ver));
    memset(len, 0, sizeof(len)); /* 0: absent */
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    unsigned s = 9001;
    char v[3000];
    for (int round = 0; round < 6000; round++) {
        s = s * 1103515245u + 12345u;
        int k = (int)((s >> 8) % NK);
        char key[16];
        snprintf(key, sizeof(key), "ovf-%04d", k);
        unsigned op = (s >> 4) % 10;
        size_t vl = 300 + (s >> 12) % 2400; /* 1 to 6 overflow pages */
        if (op < 6) {
            ovf_test_val(v, vl, k, round);
            ASSERT_OK(cbtree_put(db, key, strlen(key), v, vl));
            ver[k] = round;
            len[k] = vl;
        } else if (op < 8) {
            bool del = false;
            ASSERT_OK(cbtree_delete(db, key, strlen(key), &del));
            ASSERT_TRUE(del == (len[k] != 0));
            len[k] = 0;
        } else {
            /* Rolled back: creates and frees chains that never commit. */
            CbtreeTx *tx = NULL;
            ASSERT_OK(cbtree_begin(db, &tx));
            for (int j = 0; j < 3; j++) {
                char k2[16];
                snprintf(k2, sizeof(k2), "ovf-%04d", (k + j * 17) % NK);
                ovf_test_val(v, vl, k, -round);
                ASSERT_OK(cbtree_tx_put(tx, k2, strlen(k2), v, vl));
            }
            bool del = false;
            ASSERT_OK(cbtree_tx_delete(tx, key, strlen(key), &del));
            cbtree_tx_rollback(tx);
        }
        if (round % 1000 == 500) ASSERT_OK(cbtree_checkpoint(db));
        if (round % 2000 == 1500) ASSERT_OK(cbtree_compact(db));
        if (round % 3000 == 2999) {
            ASSERT_OK(cbtree_close(db));
            ASSERT_OK(cbtree_open(path, &opts, &db));
        }
    }
    for (int k = 0; k < NK; k++) {
        char key[16];
        snprintf(key, sizeof(key), "ovf-%04d", k);
        uint8_t *got = NULL;
        size_t gl = 0;
        CbtreeStatus st = cbtree_get(db, key, strlen(key), &got, &gl);
        if (len[k] == 0) {
            ASSERT_TRUE(st == CBTREE_ERR_NOT_FOUND);
        } else {
            ASSERT_OK(st);
            ovf_test_val(v, len[k], k, ver[k]);
            ASSERT_TRUE(gl == len[k] && memcmp(got, v, gl) == 0);
        }
        free(got);
    }
    verify_db(db, "overflow chain free");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Regression: cbtree_get_batch() Phase C must not swizzle leaves evicted earlier in the same wave
 * into a live parent (on a fresh open where publish_seq == 0, evict_seq == 0 aliased swizzle_parent
 * == NULL, creating dangling swizzle pointers that silently lost keys or caused UAF). */
static void test_get_batch_phase_c_no_evicted_swizzle(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "gbswiz");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 4096;
    opts.cache_size = 512;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    uint8_t val[2500];
    memset(val, 'A', sizeof(val));
    for (int i = 0; i < 8000; i++) {
        char k[24];
        snprintf(k, sizeof(k), "k-%08d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), val, sizeof(val)));
    }
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));

    /* Reopen with cache_size = 40 (< 64 wave) and disable_mmap: publish_seq == 0. */
    CbtreeOptions ropts = cbtree_options_default();
    ropts.cache_size = 40;
    ropts.disable_mmap = true;
    ropts.disable_sync = true;
    ropts.ebr_reclaim_threshold = 1;
    ASSERT_OK(cbtree_open(path, &ropts, &db));

    char ks[64][24];
    const void *kp[64];
    size_t kl[64];
    uint8_t *ov[64];
    size_t ol[64];
    CbtreeStatus os[64];
    for (int i = 0; i < 64; i++) {
        snprintf(ks[i], sizeof(ks[i]), "k-%08d", i * 124);
        kp[i] = ks[i];
        kl[i] = strlen(ks[i]);
    }
    /* Pin root with CLOCK ref=1 so it survives Phase C evictions while early misses get evicted. */
    {
        uint8_t b[2500];
        size_t l = 0;
        ASSERT_OK(cbtree_get_into(db, kp[0], kl[0], b, sizeof(b), &l));
        ASSERT_OK(cbtree_get_into(db, kp[0], kl[0], b, sizeof(b), &l));
    }

    ASSERT_OK(cbtree_get_batch(db, kp, kl, 64, ov, ol, os));
    for (int i = 0; i < 64; i++) {
        ASSERT_OK(os[i]);
        ASSERT_TRUE(ol[i] == sizeof(val));
        free(ov[i]);
    }

    /* Advance EBR & recycle slabs on one unrelated key; every original key must remain intact. */
    for (int r = 0; r < 600; r++) {
        char v[16];
        snprintf(v, sizeof(v), "v%d", r);
        ASSERT_OK(cbtree_put(db, "000-hot-inline", 14, v, strlen(v)));
    }
    for (int i = 0; i < 64; i++) {
        uint8_t buf[2500];
        size_t len = 0;
        ASSERT_OK(cbtree_get_into(db, kp[i], kl[i], buf, sizeof(buf), &len));
        ASSERT_TRUE(len == sizeof(val) && buf[0] == 'A' && buf[sizeof(val) - 1] == 'A');
    }

    verify_db(db, "get_batch phase C swizzle");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    _Atomic int *stop;
} StatsRaceReader;

static void *stats_race_reader_fn(void *arg) {
    StatsRaceReader *a = (StatsRaceReader *)arg;
    char k[24], v[64];
    size_t vl = 0;
    for (int i = 0; i < 2000 && !atomic_load_explicit(a->stop, memory_order_acquire); i++) {
        snprintf(k, sizeof(k), "sr-%05d", i);
        (void)cbtree_get_into(a->db, k, strlen(k), v, sizeof(v), &vl);
    }
    return NULL;
}

/* Regression: cbtree_stats() must read cache.count under cache_mu (TSan caught a data race
 * against concurrent readers warming the cache). */
static void test_stats_concurrent_cache_fill_no_race(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "statrace");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 512;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 2000; i++) {
        char k[24], v[32];
        snprintf(k, sizeof(k), "sr-%05d", i);
        snprintf(v, sizeof(v), "val-%05d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));

    ASSERT_OK(cbtree_open(path, &opts, &db));
    _Atomic int stop = 0;
    StatsRaceReader ra = {.db = db, .stop = &stop};
    pthread_t th;
    ASSERT_TRUE(pthread_create(&th, NULL, stats_race_reader_fn, &ra) == 0);
    for (int i = 0; i < 1500; i++) {
        CbtreeStats st;
        ASSERT_OK(cbtree_stats(db, &st));
        ASSERT_TRUE(st.entry_count == 2000);
    }
    atomic_store_explicit(&stop, 1, memory_order_release);
    pthread_join(th, NULL);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    int tid;
    int ops;
} LogicalCombineArg;

static void *logical_combine_writer_fn(void *arg) {
    LogicalCombineArg *a = (LogicalCombineArg *)arg;
    for (int i = 0; i < a->ops; i++) {
        char k[32], v[32];
        snprintf(k, sizeof(k), "lc-%02d-%04d", a->tid, i);
        snprintf(v, sizeof(v), "v-%02d-%04d", a->tid, i);
        ASSERT_OK(cbtree_put(a->db, k, strlen(k), v, strlen(v)));
    }
    return NULL;
}

/* Tests flat-combined logical puts when logical_dirty_count > 0, plus cbtree_sync() and
 * cbtree_wal_info() consistency across background checkpoints. */
static void test_combined_logical_puts_and_sync(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "logcomb");
    CbtreeOptions opts = cbtree_options_default();
    opts.cache_size = 512;
    opts.auto_checkpoint_frames = 200;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));

    /* Seed logical_dirty_count > 0 via cbtree_put_batch(). */
    const void *sk[1] = {"seed"}, *sv[1] = {"val"};
    size_t skl[1] = {4}, svl[1] = {3};
    ASSERT_OK(cbtree_put_batch(db, sk, skl, sv, svl, 1));

    enum { NW = 6, NOPS = 150 };
    pthread_t th[NW];
    LogicalCombineArg args[NW];
    for (int t = 0; t < NW; t++) {
        args[t] = (LogicalCombineArg){.db = db, .tid = t, .ops = NOPS};
        ASSERT_TRUE(pthread_create(&th[t], NULL, logical_combine_writer_fn, &args[t]) == 0);
    }
    for (int t = 0; t < NW; t++) pthread_join(th[t], NULL);

    /* cbtree_sync() must wait for any background checkpoint and sync cleanly; wal_info must succeed. */
    ASSERT_OK(cbtree_sync(db));
    CbtreeWALInfo wi;
    ASSERT_OK(cbtree_wal_info(db, &wi));
    cbtree_wal_info_free(&wi);

    /* Reopen without explicit checkpoint and verify every single combined logical put survived. */
    ASSERT_OK(cbtree_close(db));
    ASSERT_OK(cbtree_open(path, &opts, &db));
    verify_db(db, "combined logical puts");
    for (int t = 0; t < NW; t++) {
        for (int i = 0; i < NOPS; i++) {
            char k[32], want[32], got[64];
            snprintf(k, sizeof(k), "lc-%02d-%04d", t, i);
            snprintf(want, sizeof(want), "v-%02d-%04d", t, i);
            size_t gl = 0;
            ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl));
            ASSERT_TRUE(gl == strlen(want) && memcmp(got, want, gl) == 0);
        }
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

/* Verifies that header bytes 24..27 carry the used_len hint on LEAF/INTERNAL pages and that
 * legacy pages with bytes 24..27 == 0 still verify cleanly via page_verify_ex() fallback. */
static void test_page_verify_legacy_zero_hint_and_used_hint(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "usedhint");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 4096;
    opts.cache_size = 64;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    for (int i = 0; i < 600; i++) {
        char k[24], v[48];
        snprintf(k, sizeof(k), "key:%08d", i);
        snprintf(v, sizeof(v), "value-payload-%08d", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_close(db));

    /* Inspect on-disk LEAF/INTERNAL pages: non-zero used hint must be present, then zero it out
     * and recompute the full-page CRC32 to simulate a legacy pre-hint DB file. */
    int fd = open(path, O_RDWR);
    ASSERT_TRUE(fd >= 0);
    struct stat st;
    ASSERT_TRUE(fstat(fd, &st) == 0);
    size_t npages = (size_t)st.st_size / 4096U;
    uint8_t page[4096];
    int hinted_pages = 0;
    for (size_t pid = 1; pid < npages; pid++) {
        ASSERT_TRUE(pread(fd, page, 4096, (off_t)(pid * 4096U)) == 4096);
        if (page[0] == 1 || page[0] == 2) { /* LEAF or INTERNAL */
            uint32_t hint = (uint32_t)page[24] | ((uint32_t)page[25] << 8) |
                            ((uint32_t)page[26] << 16) | ((uint32_t)page[27] << 24);
            ASSERT_TRUE(hint >= 32U && hint <= 4096U);
            hinted_pages++;
            page[24] = page[25] = page[26] = page[27] = 0;
            page[4] = page[5] = page[6] = page[7] = 0;
            uint32_t crc = cbtree_crc32(page, 4096);
            page[4] = (uint8_t)(crc & 0xFFU);
            page[5] = (uint8_t)((crc >> 8) & 0xFFU);
            page[6] = (uint8_t)((crc >> 16) & 0xFFU);
            page[7] = (uint8_t)((crc >> 24) & 0xFFU);
            ASSERT_TRUE(pwrite(fd, page, 4096, (off_t)(pid * 4096U)) == 4096);
        }
    }
    ASSERT_TRUE(hinted_pages >= 4);
    close(fd);

    /* Reopen with tiny cache so both read-through and cached paths read the zero-hint legacy pages. */
    CbtreeOptions ropts = cbtree_options_default();
    ropts.cache_size = 4;
    ropts.disable_sync = true;
    ASSERT_OK(cbtree_open(path, &ropts, &db));
    for (int i = 0; i < 600; i++) {
        char k[24], want[48], got[64];
        snprintf(k, sizeof(k), "key:%08d", i);
        snprintf(want, sizeof(want), "value-payload-%08d", i);
        size_t gl = 0;
        ASSERT_OK(cbtree_get_into(db, k, strlen(k), got, sizeof(got), &gl));
        ASSERT_TRUE(gl == strlen(want) && memcmp(got, want, gl) == 0);
    }
    verify_db(db, "legacy zero-hint pages");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    _Atomic int *stop;
    _Atomic int *bad;
} OvfMmapReaderArg;

static void *ovf_mmap_reader_fn(void *arg) {
    OvfMmapReaderArg *a = (OvfMmapReaderArg *)arg;
    uint8_t *buf = malloc(12288);
    ASSERT_TRUE(buf != NULL);
    for (int iter = 0; !atomic_load_explicit(a->stop, memory_order_acquire); iter++) {
        int id = (iter * 13) % 64;
        char k[24];
        snprintf(k, sizeof(k), "ovfm:%04d", id);
        size_t vl = 0;
        CbtreeStatus st = cbtree_get_into(a->db, k, strlen(k), buf, 12288, &vl);
        if (st != CBTREE_OK || vl < 4096 || vl > 12288) {
            atomic_fetch_add(a->bad, 1);
            break;
        }
        /* Every byte of one written value shares the same fill pattern. */
        uint8_t fill = buf[0];
        if (buf[vl - 1] != fill || buf[vl / 2] != fill) {
            atomic_fetch_add(a->bad, 1);
            break;
        }
    }
    free(buf);
    return NULL;
}

/* Exercises lock-free optimistic mmap overflow runs/pages, FREE-page LRU bypass, and zero-copy
 * borrowed overflow batches under concurrent reads, overwrites, checkpoints, and compaction. */
static void test_overflow_mmap_optimistic_and_free_reuse(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "ovfmmap");
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = 4096;
    opts.cache_size = 64;
    opts.auto_checkpoint_frames = 80;
    opts.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &opts, &db));
    uint8_t *val = malloc(10000);
    ASSERT_TRUE(val != NULL);
    for (int i = 0; i < 64; i++) {
        char k[24];
        snprintf(k, sizeof(k), "ovfm:%04d", i);
        size_t len = (i % 2 == 0) ? 4096 : 9000;
        memset(val, (uint8_t)(0x20 + (i % 60)), len);
        ASSERT_OK(cbtree_put(db, k, strlen(k), val, len));
    }
    ASSERT_OK(cbtree_checkpoint(db));

    _Atomic int stop = 0, bad = 0;
    OvfMmapReaderArg ra = {.db = db, .stop = &stop, .bad = &bad};
    pthread_t th[4];
    for (int t = 0; t < 4; t++) ASSERT_TRUE(pthread_create(&th[t], NULL, ovf_mmap_reader_fn, &ra) == 0);

    /* Batch overwrite overflow keys (triggers borrow_overflow_vals + FREE reuse + checkpoints). */
    const void *kp[16], *vp[16];
    size_t kl[16], vl[16];
    char ks[16][24];
    uint8_t *vbufs[16];
    for (int j = 0; j < 16; j++) vbufs[j] = malloc(9000);
    for (int round = 0; round < 12; round++) {
        for (int j = 0; j < 16; j++) {
            int id = (round * 7 + j) % 64;
            snprintf(ks[j], sizeof(ks[j]), "ovfm:%04d", id);
            size_t len = ((round + j) % 2 == 0) ? 4096 : 8500;
            memset(vbufs[j], (uint8_t)(0x30 + ((round + j) % 50)), len);
            kp[j] = ks[j];
            kl[j] = strlen(ks[j]);
            vp[j] = vbufs[j];
            vl[j] = len;
        }
        ASSERT_OK(cbtree_put_batch(db, kp, kl, vp, vl, 16));
        if (round == 5) ASSERT_OK(cbtree_compact(db));
        if (round == 9) ASSERT_OK(cbtree_checkpoint(db));
    }

    atomic_store_explicit(&stop, 1, memory_order_release);
    for (int t = 0; t < 4; t++) pthread_join(th[t], NULL);
    ASSERT_TRUE(atomic_load(&bad) == 0);

    for (int j = 0; j < 16; j++) free(vbufs[j]);
    free(val);
    verify_db(db, "overflow mmap optimistic");
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static void expect_value(CbtreeDB *db, const char *key, const char *val, int line) {
    uint8_t *v = NULL;
    size_t vl = 0;
    CbtreeStatus st = cbtree_get(db, key, strlen(key), &v, &vl);
    if (st != CBTREE_OK || vl != strlen(val) || memcmp(v, val, vl) != 0) {
        fprintf(stderr, "FAIL %s:%d: get \"%s\" returned %s (%zu bytes)\n", __FILE__, line, key,
                cbtree_status_str(st), vl);
        exit(1);
    }
    free(v);
}

/* WAL paths were built from the path string given to cbtree_open(), while the file opened is the
 * one a symlink points to. Opened through a symlink, the database got a second, empty WAL: writes
 * still in the first WAL were missing, and a checkpoint through the symlink advanced the epoch so
 * that the next open discarded them for good. Compaction through it replaced the symlink. */
static void test_symlink_open_uses_target_wal(void) {
    char path[256], link_path[256], side[300];
    make_temp_db_path(path, sizeof(path), "symlink_target");
    make_temp_db_path(link_path, sizeof(link_path), "symlink_alias");
    unlink(link_path);
    CbtreeOptions o = cbtree_options_default();
    o.disable_background_checkpoint = true;
    o.auto_checkpoint_frames = -1;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &o, &db));
    ASSERT_OK(cbtree_put(db, "old-key", 7, "old-value", 9));
    ASSERT_OK(cbtree_close(db)); /* "old-key" is still only in <path>.wal */
    ASSERT_TRUE(symlink(path, link_path) == 0);

    ASSERT_OK(cbtree_open(link_path, &o, &db));
    expect_value(db, "old-key", "old-value", __LINE__);
    ASSERT_OK(cbtree_put(db, "new-key", 7, "new-value", 9));
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_put(db, "wal-key", 7, "wal-value", 9));
    ASSERT_OK(cbtree_close(db));
    snprintf(side, sizeof(side), "%s.wal", link_path);
    ASSERT_TRUE(access(side, F_OK) != 0); /* no second WAL next to the symlink */

    ASSERT_OK(cbtree_open(path, &o, &db));
    expect_value(db, "old-key", "old-value", __LINE__);
    expect_value(db, "new-key", "new-value", __LINE__);
    expect_value(db, "wal-key", "wal-value", __LINE__);
    ASSERT_OK(cbtree_close(db));

    /* Compaction through the symlink replaces the file it points to, not the symlink. */
    ASSERT_OK(cbtree_open(link_path, &o, &db));
    ASSERT_OK(cbtree_compact(db));
    ASSERT_OK(cbtree_close(db));
    struct stat lst;
    ASSERT_TRUE(lstat(link_path, &lst) == 0 && S_ISLNK(lst.st_mode));
    ASSERT_OK(cbtree_open(path, &o, &db));
    expect_value(db, "old-key", "old-value", __LINE__);
    expect_value(db, "wal-key", "wal-value", __LINE__);
    ASSERT_OK(cbtree_verify(db, NULL, 0));
    ASSERT_OK(cbtree_close(db));

    cleanup_db_files(link_path);
    cleanup_db_files(path);
    tests_run++;
}

/* A WAL header with a valid CRC but a version or page size this build does not support is not "no
 * header": both opens must fail and leave the WAL as it is, as it may hold the only copy of commits. */
static void test_unknown_wal_version_not_truncated(void) {
    static const struct { const char *what; int off; uint32_t val; } edits[] = {
        {"unchanged version (control)", 8, CBTREE_FORMAT_VERSION},
        {"unknown version", 8, CBTREE_FORMAT_VERSION + 1U},
        {"unsupported page size", 12, 2U * CBTREE_MAX_PAGE_SIZE},
    };
    enum { LIVE = 40 };
    for (int c = 0; c < 6; c++) {
        bool control = c / 2 == 0;
        const char *what = edits[c / 2].what, *suffix = (c % 2) ? ".wal-old" : ".wal";
        char path[512], wal[600], file[600];
        make_temp_db_path(path, sizeof(path), "unknown_wal_version");
        snprintf(wal, sizeof(wal), "%s.wal", path);
        snprintf(file, sizeof(file), "%s%s", path, suffix);
        CbtreeOptions o = cbtree_options_default();
        o.auto_checkpoint_frames = -1;
        o.disable_background_checkpoint = true;

        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &o, &db));
        for (int i = 0; i < LIVE; i++) tl_put(db, "live", i);
        ASSERT_OK(cbtree_close(db)); /* does not checkpoint: the keys exist only in the WAL */
        ASSERT_TRUE(rename(wal, file) == 0);

        size_t len = 0, after_len = 0;
        uint8_t *patched = i16_read_file(file, &len), orig_hdr[TEST_WAL_HEADER_SIZE];
        ASSERT_TRUE(patched != NULL && len > sizeof(orig_hdr));
        memcpy(orig_hdr, patched, sizeof(orig_hdr));
        test_put_u32(patched + edits[c / 2].off, edits[c / 2].val);
        test_put_u32(patched + 28, cbtree_crc32(patched, 28));
        ASSERT_TRUE(!control || memcmp(patched, orig_hdr, sizeof(orig_hdr)) == 0);
        i16_write_file(file, patched, len);

        CbtreeStatus st[2]; /* read-only, then read-write */
        int seen[2] = {0, 0};
        for (int rw = 0; rw < 2; rw++) {
            o.read_only = !rw;
            st[rw] = cbtree_open(path, &o, &db);
            if (st[rw] != CBTREE_OK) continue;
            seen[rw] = tl_count(db, "live", LIVE);
            ASSERT_OK(cbtree_close(db));
        }
        uint8_t *after = i16_read_file(file, &after_len);
        ASSERT_TRUE(after != NULL);
        bool same = after_len == len && memcmp(after, patched, len) == 0;
        free(after);
        free(patched);

        int fd = open(file, O_WRONLY);
        ASSERT_TRUE(fd >= 0 && test_pwrite_full(fd, orig_hdr, sizeof(orig_hdr), 0) == 0);
        close(fd);
        o.read_only = true;
        ASSERT_OK(cbtree_open(path, &o, &db));
        int restored = tl_count(db, "live", LIVE);
        ASSERT_OK(cbtree_close(db));

        bool good = control ? st[0] == CBTREE_OK && st[1] == CBTREE_OK && seen[0] == LIVE && seen[1] == LIVE
                            : st[0] == CBTREE_ERR_CORRUPT_WAL && st[1] == CBTREE_ERR_CORRUPT_WAL && same;
        if (!good || restored != LIVE) {
            fprintf(stderr, "FAIL %s: %s in %s: read-only open -> %s (%d/%d keys), read-write open -> %s "
                    "(%d/%d keys), WAL %s, original header put back -> %d/%d keys\n",
                    __func__, what, suffix, cbtree_status_str(st[0]), seen[0], LIVE, cbtree_status_str(st[1]),
                    seen[1], LIVE, same ? "unchanged" : "MODIFIED", restored, LIVE);
            exit(1);
        }
        cleanup_db_files(path);
    }

    /* Page 0 is damaged, but .wal alone could still serve the open. An unknown .wal-old must stop it
     * before recovery trims the torn last frame of .wal. */
    char path[512], wal[600], alt[600];
    make_temp_db_path(path, sizeof(path), "unknown_wal_old");
    snprintf(wal, sizeof(wal), "%s.wal", path);
    snprintf(alt, sizeof(alt), "%s.wal-old", path);
    CbtreeOptions o = {.auto_checkpoint_frames = -1, .disable_background_checkpoint = true,
                       .wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE};
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &o, &db));
    for (int i = 0; i < LIVE; i++) tl_put(db, "live", i);
    ASSERT_OK(cbtree_close(db));

    size_t len = 0, wal_len = 0, alt_len = 0;
    uint8_t *img = i16_read_file(wal, &len);
    ASSERT_TRUE(img != NULL && len > TEST_WAL_HEADER_SIZE);
    len--;
    i16_write_file(wal, img, len);
    test_put_u32(img + 8, CBTREE_FORMAT_VERSION + 1U);
    test_put_u32(img + 28, cbtree_crc32(img, 28));
    i16_write_file(alt, img, len);
    int fd = open(path, O_WRONLY);
    uint8_t bad_meta[16] = {0xFF};
    ASSERT_TRUE(fd >= 0 && test_pwrite_full(fd, bad_meta, sizeof(bad_meta), 0) == 0);
    close(fd);

    for (int rw = 0; rw < 2; rw++) {
        o.read_only = !rw;
        ASSERT_TRUE(cbtree_open(path, &o, &db) == CBTREE_ERR_CORRUPT_WAL);
    }
    uint8_t *wal_after = i16_read_file(wal, &wal_len), *alt_after = i16_read_file(alt, &alt_len);
    ASSERT_TRUE(wal_after != NULL && wal_len == len &&
                memcmp(wal_after + TEST_WAL_HEADER_SIZE, img + TEST_WAL_HEADER_SIZE, len - TEST_WAL_HEADER_SIZE) == 0);
    ASSERT_TRUE(alt_after != NULL && alt_len == len && memcmp(alt_after, img, len) == 0);
    free(wal_after);
    free(alt_after);
    free(img);
    cleanup_db_files(path);
    tests_run++;
}

/* Issue #31: restoring a backup db file next to a later, non-checkpointed WAL (both appending
 * and preallocated, with 0 or multiple intervening checkpoints, and even raw OS copies) must
 * NEVER corrupt the database by overlaying mismatched WAL frames onto the older tree. */
static void test_issue31_restore_backup_next_to_uncheckpointed_wal(void) {
    for (int mode = 0; mode < 2; mode++) {
        char path[256], bak[300];
        make_temp_db_path(path, sizeof(path), mode == 0 ? "i31_pre" : "i31_app");
        snprintf(bak, sizeof(bak), "%s.bak", path);
        unlink(bak);

        CbtreeOptions o = cbtree_options_default();
        o.page_size = 512;
        o.cache_size = 128;
        o.auto_checkpoint_frames = -1;
        o.disable_background_checkpoint = true;
        o.disable_sync = true;
        o.wal_prealloc_bytes = (mode == 0) ? (128U * 1024U) : CBTREE_WAL_PREALLOC_NONE;

        /* Variant 1 (restore2/restore3): backup at E=1, 2 checkpoints (E=2, E=3), then MORE
         * uncheckpointed physical + logical writes (salt = 4), close without final checkpoint,
         * copy backup over <db> leaving <db>.wal intact! */
        CbtreeDB *db = NULL;
        ASSERT_OK(cbtree_open(path, &o, &db));
        for (int i = 0; i < 100; i++) tl_put(db, "base", i);
        ASSERT_OK(cbtree_backup(db, bak)); /* stamps fresh db_id on bak */

        for (int i = 0; i < 200; i++) tl_put(db, "later", i);
        ASSERT_OK(cbtree_checkpoint(db));
        for (int i = 0; i < 100; i++) tl_put(db, "more", i);
        ASSERT_OK(cbtree_checkpoint(db));
        for (int i = 0; i < 80; i++) tl_put(db, "unckpt", i);
        const void *lk[2] = {"unckpt_l0", "unckpt_l1"};
        const void *lv[2] = {"v0", "v1"};
        size_t lkl[2] = {9, 9}, lvl[2] = {2, 2};
        ASSERT_OK(cbtree_put_batch(db, lk, lkl, lv, lvl, 2));
        ASSERT_OK(cbtree_close(db)); /* no final checkpoint: non-empty WAL stays on disk! */

        size_t blen = 0;
        uint8_t *bdata = i16_read_file(bak, &blen);
        ASSERT_TRUE(bdata != NULL);
        i16_write_file(path, bdata, blen);
        free(bdata);

        /* Read-only open first: must ignore foreign WAL and see ONLY "base". */
        CbtreeOptions ro = o;
        ro.read_only = true;
        ASSERT_OK(cbtree_open(path, &ro, &db));
        verify_db(db, "issue31 ro restored backup");
        ASSERT_TRUE(tl_count(db, "base", 100) == 100);
        ASSERT_TRUE(tl_count(db, "later", 200) == 0);
        ASSERT_TRUE(tl_count(db, "more", 100) == 0);
        ASSERT_TRUE(tl_count(db, "unckpt", 80) == 0);
        bool ex = true;
        ASSERT_OK(cbtree_exists(db, "unckpt_l0", 9, &ex));
        ASSERT_TRUE(!ex);
        ASSERT_OK(cbtree_close(db));

        /* Read-write open: truncates foreign WAL, accepts new writes, survives crash + reopen. */
        ASSERT_OK(cbtree_open(path, &o, &db));
        verify_db(db, "issue31 rw restored backup");
        ASSERT_TRUE(tl_count(db, "base", 100) == 100);
        ASSERT_TRUE(tl_count(db, "later", 200) == 0);
        ASSERT_TRUE(tl_count(db, "unckpt", 80) == 0);
        for (int i = 0; i < 60; i++) tl_put(db, "fresh", i);
        ASSERT_OK(cbtree_close(db));

        ASSERT_OK(cbtree_open(path, &o, &db));
        verify_db(db, "issue31 reopened after fresh writes");
        ASSERT_TRUE(tl_count(db, "base", 100) == 100);
        ASSERT_TRUE(tl_count(db, "fresh", 60) == 60);
        ASSERT_TRUE(tl_count(db, "unckpt", 80) == 0);
        ASSERT_OK(cbtree_close(db));

        /* Variant 2: 0 checkpoints between cbtree_backup() and uncheckpointed writes (salt = E+1). */
        ASSERT_OK(cbtree_open(path, &o, &db));
        ASSERT_OK(cbtree_backup(db, bak));
        for (int i = 0; i < 40; i++) tl_put(db, "zero_ckpt", i);
        ASSERT_OK(cbtree_close(db)); /* non-empty WAL at salt = E+1 with old db_id */

        bdata = i16_read_file(bak, &blen);
        ASSERT_TRUE(bdata != NULL);
        i16_write_file(path, bdata, blen);
        free(bdata);

        ASSERT_OK(cbtree_open(path, &o, &db));
        verify_db(db, "issue31 zero-ckpt restore");
        ASSERT_TRUE(tl_count(db, "base", 100) == 100);
        ASSERT_TRUE(tl_count(db, "fresh", 60) == 60);
        ASSERT_TRUE(tl_count(db, "zero_ckpt", 40) == 0);
        ASSERT_OK(cbtree_close(db));

        /* Variant 3: raw OS file copy (identical db_id!) restored next to non-empty salt >= E+3 WAL
         * must be rejected with CBTREE_ERR_CORRUPT_WAL rather than silently corrupting the tree. */
        ASSERT_OK(cbtree_open(path, &o, &db));
        ASSERT_OK(cbtree_checkpoint(db));
        ASSERT_OK(cbtree_close(db));
        size_t raw_len = 0;
        uint8_t *raw_bak = i16_read_file(path, &raw_len);
        ASSERT_TRUE(raw_bak != NULL);

        ASSERT_OK(cbtree_open(path, &o, &db));
        for (int i = 0; i < 60; i++) tl_put(db, "r1", i);
        ASSERT_OK(cbtree_checkpoint(db));
        for (int i = 0; i < 60; i++) tl_put(db, "r2", i);
        ASSERT_OK(cbtree_checkpoint(db));
        for (int i = 0; i < 40; i++) tl_put(db, "r3_unckpt", i);
        ASSERT_OK(cbtree_close(db)); /* salt == raw_epoch + 3, same db_id, non-empty! */

        i16_write_file(path, raw_bak, raw_len);
        free(raw_bak);
        ASSERT_TRUE(cbtree_open(path, &o, &db) == CBTREE_ERR_CORRUPT_WAL);

        /* Variant 4: legacy db_id == 0 DB + WAL remains 100% readable and recoverable. */
        cleanup_db_files(path);
        ASSERT_OK(cbtree_open(path, &o, &db));
        for (int i = 0; i < 30; i++) tl_put(db, "leg", i);
        ASSERT_OK(cbtree_checkpoint(db));
        for (int i = 30; i < 60; i++) tl_put(db, "leg", i);
        ASSERT_OK(cbtree_close(db));

        char walp[300];
        snprintf(walp, sizeof(walp), "%s.wal", path);
        int dfd = open(path, O_RDWR);
        ASSERT_TRUE(dfd >= 0);
        uint8_t z8[8] = {0};
        ASSERT_TRUE(pwrite(dfd, z8, 8, 84) == 8); /* clear meta db_id trailer */
        close(dfd);
        int wfd = open(walp, O_RDWR);
        ASSERT_TRUE(wfd >= 0);
        uint8_t whdr[32];
        ASSERT_TRUE(pread(wfd, whdr, 32, 0) == 32);
        memset(whdr + 24, 0, 4); /* clear WAL db_id */
        uint32_t wcrc = cbtree_crc32(whdr, 28);
        whdr[28] = (uint8_t)(wcrc & 0xFFU);
        whdr[29] = (uint8_t)((wcrc >> 8) & 0xFFU);
        whdr[30] = (uint8_t)((wcrc >> 16) & 0xFFU);
        whdr[31] = (uint8_t)((wcrc >> 24) & 0xFFU);
        ASSERT_TRUE(pwrite(wfd, whdr, 32, 0) == 32);
        close(wfd);

        ASSERT_OK(cbtree_open(path, &o, &db));
        verify_db(db, "issue31 legacy zero db_id");
        ASSERT_TRUE(tl_count(db, "leg", 60) == 60);
        ASSERT_OK(cbtree_close(db));

        cleanup_db_files(path);
        unlink(bak);
    }
    tests_run++;
}

static char g_i24_src[256];
static char g_i24_snap4[256];
static char g_i24_snap5[256];
static _Atomic uint32_t g_i24_dw_count = 0;
static _Atomic uint64_t g_i24_dw_first_pid = 0;
static _Atomic int g_i24_stage4_had_dw = -1;
static _Atomic int g_i24_saw4 = 0;
static _Atomic int g_i24_saw5 = 0;

static void issue24_logical_dw_hook(int stage) {
    char dw[300];
    snprintf(dw, sizeof(dw), "%s.dw", g_i24_src);
    if (stage == 4) {
        /* Phase 1 finished (W flushed to <db>): <db>.dw must NOT exist yet! */
        atomic_store(&g_i24_stage4_had_dw, access(dw, F_OK) == 0 ? 1 : 0);
        snap_copy(g_i24_src, g_i24_snap4, "");
        snap_copy(g_i24_src, g_i24_snap4, ".wal");
        atomic_store(&g_i24_saw4, 1);
    } else if (stage == 5) {
        /* Phase 2 finished: <db>.dw must hold ONLY logical-dirty pages + Meta! */
        int fd = open(dw, O_RDONLY);
        if (fd >= 0) {
            uint8_t hdr[40];
            if (pread(fd, hdr, 40, 0) == 40) {
                uint32_t cnt = (uint32_t)hdr[12] | ((uint32_t)hdr[13] << 8) |
                               ((uint32_t)hdr[14] << 16) | ((uint32_t)hdr[15] << 24);
                uint64_t fpid = 0;
                for (int b = 0; b < 8; b++) fpid |= ((uint64_t)hdr[32 + b]) << (b * 8);
                atomic_store(&g_i24_dw_count, cnt);
                atomic_store(&g_i24_dw_first_pid, fpid);
            }
            close(fd);
        }
        snap_copy(g_i24_src, g_i24_snap5, "");
        snap_copy(g_i24_src, g_i24_snap5, ".dw");
        snap_copy(g_i24_src, g_i24_snap5, ".wal");
        atomic_store(&g_i24_saw5, 1);
    }
}

/* Issue #24: in a mixed WALF + WALL checkpoint, <db>.dw must contain ONLY the logical-dirty
 * pages (+ Meta), never the WALF-backed pages; and crashing after Phase 1 (torn W page, no .dw)
 * or after Phase 2 (torn L page + torn Page 0 with logical-only .dw) must recover 100% of data. */
static void test_issue24_logical_only_doublewrite_and_crash_points(void) {
    make_temp_db_path(g_i24_src, sizeof(g_i24_src), "i24_ldw_src");
    make_temp_db_path(g_i24_snap4, sizeof(g_i24_snap4), "i24_ldw_s4");
    make_temp_db_path(g_i24_snap5, sizeof(g_i24_snap5), "i24_ldw_s5");
    cleanup_db_files(g_i24_src);
    cleanup_db_files(g_i24_snap4);
    cleanup_db_files(g_i24_snap5);

    CbtreeOptions o = cbtree_options_default();
    o.page_size = 512;
    o.cache_size = 256;
    o.auto_checkpoint_frames = -1;
    o.disable_background_checkpoint = true;
    o.disable_sync = true;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(g_i24_src, &o, &db));
    for (int i = 0; i < 400; i++) tl_put(db, "init", i);
    ASSERT_OK(cbtree_checkpoint(db));

    /* Create many WALF-backed dirty pages (inline puts + 10 4KB overflow values = ~100+ W pages). */
    for (int i = 0; i < 120; i++) tl_put(db, "walf", i);
    uint8_t bigv[2048];
    for (int i = 0; i < 10; i++) {
        char k[24];
        snprintf(k, sizeof(k), "ovf%04d", i);
        memset(bigv, (uint8_t)('A' + i), sizeof(bigv));
        ASSERT_OK(cbtree_put(db, k, strlen(k), bigv, sizeof(bigv)));
    }
    /* Now add ONE tiny logical batch touching just 1 leaf (L = 1 logical-dirty page!). */
    const void *lk[1] = {"init000200"};
    const void *lv[1] = {"logical_updated"};
    size_t lkl[1] = {10}, lvl[1] = {15};
    ASSERT_OK(cbtree_put_batch(db, lk, lkl, lv, lvl, 1));

    atomic_store(&g_i24_dw_count, 0);
    atomic_store(&g_i24_dw_first_pid, 0);
    atomic_store(&g_i24_stage4_had_dw, -1);
    atomic_store(&g_i24_saw4, 0);
    atomic_store(&g_i24_saw5, 0);
    atomic_store(&cbtree_test_ckpt_hook, issue24_logical_dw_hook);
    ASSERT_OK(cbtree_checkpoint(db));
    atomic_store(&cbtree_test_ckpt_hook, NULL);
    ASSERT_OK(cbtree_close(db));

    ASSERT_TRUE(atomic_load(&g_i24_saw4) == 1);
    ASSERT_TRUE(atomic_load(&g_i24_saw5) == 1);
    ASSERT_TRUE(atomic_load(&g_i24_stage4_had_dw) == 0); /* Phase 1: no .dw yet */
    /* Crucial Issue #24 check: <db>.dw holds ONLY the 1 logical-dirty page + Meta (<= 3 pages),
     * NOT the 100+ WALF-backed / overflow pages! */
    uint32_t dw_cnt = atomic_load(&g_i24_dw_count);
    ASSERT_TRUE(dw_cnt >= 2 && dw_cnt <= 4);

    /* Crash Point 1 (Stage 4): simulate torn W page in snap4 (no .dw exists); WAL must heal it! */
    {
        int fd = open(g_i24_snap4, O_RDWR);
        ASSERT_TRUE(fd >= 0);
        struct stat st;
        ASSERT_TRUE(fstat(fd, &st) == 0);
        /* Tear the last page of snap4 (one of the newly written overflow pages in W!). */
        uint8_t trash[512];
        memset(trash, 0xCC, sizeof(trash));
        ASSERT_TRUE(pwrite(fd, trash, sizeof(trash), st.st_size - 512) == 512);
        close(fd);

        ASSERT_OK(cbtree_open(g_i24_snap4, &o, &db));
        verify_db(db, "issue24 stage4 torn W recovery");
        ASSERT_TRUE(tl_count(db, "walf", 120) == 120);
        char got[64];
        size_t gl = 0;
        ASSERT_OK(cbtree_get_into(db, "init000200", 10, got, sizeof(got), &gl));
        ASSERT_TRUE(gl == 15 && memcmp(got, "logical_updated", 15) == 0);
        for (int i = 0; i < 10; i++) {
            char k[24];
            snprintf(k, sizeof(k), "ovf%04d", i);
            uint8_t ob[2048];
            size_t ol = 0;
            ASSERT_OK(cbtree_get_into(db, k, strlen(k), ob, sizeof(ob), &ol));
            ASSERT_TRUE(ol == sizeof(ob) && ob[0] == (uint8_t)('A' + i) && ob[2047] == (uint8_t)('A' + i));
        }
        ASSERT_OK(cbtree_close(db));
    }

    /* Crash Point 2 (Stage 5): tear BOTH Page 0 (Meta) AND the L page in snap5 while logical-only
     * <db>.dw is on disk; W is already durable from Phase 1, and <db>.dw heals L + Page 0! */
    {
        uint64_t lpid = atomic_load(&g_i24_dw_first_pid);
        ASSERT_TRUE(lpid > 0);
        int fd = open(g_i24_snap5, O_RDWR);
        ASSERT_TRUE(fd >= 0);
        uint8_t trash[512];
        memset(trash, 0xEE, sizeof(trash));
        ASSERT_TRUE(pwrite(fd, trash, sizeof(trash), 0) == 512); /* tear Page 0 */
        ASSERT_TRUE(pwrite(fd, trash, sizeof(trash), (off_t)(lpid * 512ULL)) == 512); /* tear L page */
        close(fd);

        CbtreeOptions ro = o;
        ro.read_only = true;
        ASSERT_TRUE(cbtree_open(g_i24_snap5, &ro, &db) == CBTREE_ERR_READ_ONLY);

        ASSERT_OK(cbtree_open(g_i24_snap5, &o, &db));
        verify_db(db, "issue24 stage5 logical-only dw recovery");
        ASSERT_TRUE(tl_count(db, "init", 400) == 400);
        ASSERT_TRUE(tl_count(db, "walf", 120) == 120);
        char got[64];
        size_t gl = 0;
        ASSERT_OK(cbtree_get_into(db, "init000200", 10, got, sizeof(got), &gl));
        ASSERT_TRUE(gl == 15 && memcmp(got, "logical_updated", 15) == 0);
        for (int i = 0; i < 10; i++) {
            char k[24];
            snprintf(k, sizeof(k), "ovf%04d", i);
            uint8_t ob[2048];
            size_t ol = 0;
            ASSERT_OK(cbtree_get_into(db, k, strlen(k), ob, sizeof(ob), &ol));
            ASSERT_TRUE(ol == sizeof(ob) && ob[0] == (uint8_t)('A' + i) && ob[2047] == (uint8_t)('A' + i));
        }
        ASSERT_OK(cbtree_close(db));
    }

    cleanup_db_files(g_i24_src);
    cleanup_db_files(g_i24_snap4);
    cleanup_db_files(g_i24_snap5);
    tests_run++;
}

static int64_t test_wal_end(CbtreeDB *db) {
    CbtreeWALInfo wi;
    ASSERT_OK(cbtree_wal_info(db, &wi));
    int64_t end = wi.valid_end_offset;
    cbtree_wal_info_free(&wi);
    return end;
}

/* Reject val == NULL with val_len > 0 across all write APIs (batch_put, put, put_batch, tx_put)
 * with no state or WAL change, while keeping (NULL, 0) valid for empty values. */
static void test_null_value_nonzero_len_rejected(void) {
    char path[512];
    make_temp_db_path(path, sizeof(path), "null_val_nonzero_len");

    CbtreeOptions o = cbtree_options_default();
    o.disable_background_checkpoint = true;
    o.auto_checkpoint_frames = -1;
    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &o, &db));
    ASSERT_OK(cbtree_put(db, "seed", 4, "keep", 4));

    uint8_t *v = NULL;
    size_t n = 0;

    /* 1. batch_put: must reject (NULL, >0) without aliasing the following op's bytes. */
    CbtreeWriteBatch *b = cbtree_batch_new();
    ASSERT_TRUE(b != NULL);
    CbtreeStatus st = cbtree_batch_put(b, "k1", 2, NULL, 5);
    size_t bcnt = cbtree_batch_count(b);
    ASSERT_OK(cbtree_batch_put(b, "k2", 2, "SECRET", 6));
    ASSERT_OK(cbtree_batch_commit(db, b));
    cbtree_batch_free(b);
    CbtreeStatus g = cbtree_get(db, "k1", 2, &v, &n);
    if (g == CBTREE_OK) {
        fprintf(stderr, "batch_put leaked k1=\"%.*s\"\n", (int)n, (char *)v);
        free(v);
    }
    ASSERT_TRUE(st == CBTREE_ERR_INVALID_ARG && bcnt == 0 && g == CBTREE_ERR_NOT_FOUND);
    ASSERT_OK(cbtree_get(db, "k2", 2, &v, &n));
    ASSERT_TRUE(n == 6 && memcmp(v, "SECRET", 6) == 0);
    free(v);

    /* 2. All four write APIs reject (NULL, >0) atomically and write no WAL. */
    ASSERT_OK(cbtree_checkpoint(db));
    CbtreeStats s0, s1;
    ASSERT_OK(cbtree_stats(db, &s0));
    int64_t w0 = test_wal_end(db);

    b = cbtree_batch_new();
    ASSERT_TRUE(b != NULL);
    ASSERT_TRUE(cbtree_batch_put(b, "k1", 2, NULL, 5) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_batch_count(b) == 0);
    ASSERT_OK(cbtree_batch_commit(db, b));
    cbtree_batch_free(b);

    ASSERT_TRUE(cbtree_put(db, "k1", 2, NULL, 5) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_put(db, "seed", 4, NULL, 5) == CBTREE_ERR_INVALID_ARG);

    const void *bk[] = {"ok0", "ok1", "k1", "ok3"}, *bv[] = {"v0", "v1", NULL, "v3"};
    size_t bkl[] = {3, 3, 2, 3}, bvl[] = {2, 2, 5, 2};
    ASSERT_TRUE(cbtree_put_batch(db, bk, bkl, bv, bvl, 4) == CBTREE_ERR_INVALID_ARG);

    CbtreeTx *tx = NULL;
    ASSERT_OK(cbtree_begin(db, &tx));
    ASSERT_TRUE(cbtree_tx_put(tx, "k1", 2, NULL, 5) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_tx_commit(tx));

    ASSERT_OK(cbtree_stats(db, &s1));
    ASSERT_TRUE(s1.entry_count == s0.entry_count && s1.last_lsn == s0.last_lsn &&
                test_wal_end(db) == w0);
    ASSERT_TRUE(cbtree_get(db, "k1", 2, &v, &n) == CBTREE_ERR_NOT_FOUND);
    ASSERT_TRUE(cbtree_get(db, "ok0", 3, &v, &n) == CBTREE_ERR_NOT_FOUND);
    ASSERT_OK(cbtree_get(db, "seed", 4, &v, &n));
    ASSERT_TRUE(n == 4 && memcmp(v, "keep", 4) == 0);
    free(v);

    /* 3. Rejected tx_put leaves the transaction usable for surrounding writes. */
    ASSERT_OK(cbtree_begin(db, &tx));
    ASSERT_OK(cbtree_tx_put(tx, "before", 6, "1", 1));
    ASSERT_TRUE(cbtree_tx_put(tx, "k1", 2, NULL, 5) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_tx_put(tx, "after", 5, "2", 1));
    ASSERT_OK(cbtree_tx_commit(tx));
    ASSERT_TRUE(cbtree_get(db, "k1", 2, &v, &n) == CBTREE_ERR_NOT_FOUND);
    ASSERT_OK(cbtree_get(db, "before", 6, &v, &n));
    ASSERT_TRUE(n == 1 && v[0] == '1');
    free(v);
    ASSERT_OK(cbtree_get(db, "after", 5, &v, &n));
    ASSERT_TRUE(n == 1 && v[0] == '2');
    free(v);

    /* 4. (NULL, 0) remains valid for empty values across all four write APIs. */
    ASSERT_OK(cbtree_put(db, "e_put", 5, NULL, 0));
    const void *ek[] = {"e_pb0", "e_pb1", "e_pb2", "e_pb3"}, *ev[] = {NULL, "x", NULL, "y"};
    size_t ekl[] = {5, 5, 5, 5}, evl[] = {0, 1, 0, 1};
    ASSERT_OK(cbtree_put_batch(db, ek, ekl, ev, evl, 4));
    ASSERT_OK(cbtree_begin(db, &tx));
    ASSERT_OK(cbtree_tx_put(tx, "e_tx", 4, NULL, 0));
    ASSERT_OK(cbtree_tx_commit(tx));
    b = cbtree_batch_new();
    ASSERT_TRUE(b != NULL);
    ASSERT_OK(cbtree_batch_put(b, "e_bp", 4, NULL, 0));
    ASSERT_OK(cbtree_batch_commit(db, b));
    cbtree_batch_free(b);

    verify_db(db, "null_val");
    ASSERT_OK(cbtree_close(db));
    ASSERT_OK(cbtree_open(path, &o, &db));
    ASSERT_TRUE(cbtree_get(db, "k1", 2, &v, &n) == CBTREE_ERR_NOT_FOUND);
    static const char *empty_keys[] = {"e_put", "e_pb0", "e_pb2", "e_tx", "e_bp"};
    for (size_t i = 0; i < sizeof(empty_keys) / sizeof(empty_keys[0]); i++) {
        ASSERT_OK(cbtree_get(db, empty_keys[i], strlen(empty_keys[i]), &v, &n));
        ASSERT_TRUE(v != NULL && n == 0 && v[0] == '\0');
        free(v);
    }
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

static bool boundary_noop_scan(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)k; (void)kl; (void)v; (void)vl;
    if (ud) (*(size_t *)ud)++;
    return true;
}

static void boundary_noop_visit(void *ud, size_t idx, CbtreeStatus st, const void *val, size_t vlen) {
    (void)idx; (void)st; (void)val; (void)vlen;
    if (ud) (*(size_t *)ud)++;
}

/* Comprehensive boundary & malformed-argument coverage for all 56 exported cbtree_* symbols. */
static void test_all_56_api_boundaries(void) {
    /* 1-6: Utility, version & default helpers (no DB needed) */
    ASSERT_TRUE(strcmp(cbtree_version(), "1.0.0") == 0);
    ASSERT_TRUE(cbtree_status_str(CBTREE_OK) != NULL);
    ASSERT_TRUE(cbtree_status_str((CbtreeStatus)999) != NULL);
    ASSERT_TRUE(cbtree_op_str(CBTREE_OP_PUT) != NULL);
    ASSERT_TRUE(cbtree_op_str((CbtreeOpType)999) != NULL);
    CbtreeOptions def = cbtree_options_default();
    ASSERT_TRUE(def.page_size == 0 && def.cache_size == CBTREE_DEFAULT_CACHE_SIZE);
    ASSERT_TRUE(cbtree_max_key_size(0) == 0);
    ASSERT_TRUE(cbtree_max_key_size(32) == 0);
    ASSERT_TRUE(cbtree_max_key_size(4096) == 512);
    ASSERT_TRUE(cbtree_max_leaf_record_size(0) == 0);
    ASSERT_TRUE(cbtree_max_leaf_record_size(32) == 0);
    ASSERT_TRUE(cbtree_max_leaf_record_size(4096) == (4096 - 32) / 2);
    ASSERT_TRUE(cbtree_crc32(NULL, 0) == 0);
    ASSERT_TRUE(cbtree_crc32(NULL, 16) == 0);
    ASSERT_TRUE(cbtree_crc32("abc", 0) == 0);
    ASSERT_TRUE(cbtree_crc32("abc", 3) != 0);

    /* 6-7: Lifecycle NULL / invalid args */
    CbtreeDB *db = NULL;
    ASSERT_TRUE(cbtree_open(NULL, &def, &db) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_open("", &def, &db) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_open("/tmp/opencode/unused.db", &def, NULL) == CBTREE_ERR_INVALID_ARG);
    char over_path[520];
    memset(over_path, 'a', 515);
    over_path[515] = '\0';
    ASSERT_TRUE(cbtree_open(over_path, &def, &db) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_close(NULL));

    /* NULL handle checks across remaining APIs */
    uint8_t *gv = NULL;
    size_t gl = 0;
    bool ex = false, del = false;
    CbtreeStats st_out;
    CbtreeMetrics mt_out;
    CbtreeWALInfo wi_out;
    CbtreeTx *tx = NULL;
    int last_err = 0;
    ASSERT_TRUE(cbtree_put(NULL, "k", 1, "v", 1) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_put_batch(NULL, NULL, NULL, NULL, NULL, 1) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_get(NULL, "k", 1, &gv, &gl) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_get_into(NULL, "k", 1, NULL, 0, &gl) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_get_batch(NULL, NULL, NULL, 1, NULL, NULL, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_get_batch_visit(NULL, NULL, NULL, 1, boundary_noop_visit, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_exists(NULL, "k", 1, &ex) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_delete(NULL, "k", 1, &del) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_scan(NULL, NULL, 0, NULL, 0, 0, boundary_noop_scan, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_prefix_scan(NULL, NULL, 0, 0, boundary_noop_scan, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_checkpoint(NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_sync(NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_backup(NULL, "/tmp/opencode/x") == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_compact(NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_stats(NULL, &st_out) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_metrics(NULL, &mt_out) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_last_error(NULL, &last_err) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_wal_info(NULL, &wi_out) == CBTREE_ERR_INVALID_ARG);
    cbtree_wal_info_free(NULL);
    ASSERT_TRUE(cbtree_dump_tree(NULL, stdout) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_verify(NULL, NULL, 0) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_begin(NULL, &tx) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_try_begin(NULL, &tx) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_tx_put(NULL, "k", 1, "v", 1) == CBTREE_ERR_TX_ACTIVE);
    ASSERT_TRUE(cbtree_tx_get(NULL, "k", 1, &gv, &gl) == CBTREE_ERR_TX_ACTIVE);
    ASSERT_TRUE(cbtree_tx_delete(NULL, "k", 1, &del) == CBTREE_ERR_TX_ACTIVE);
    ASSERT_TRUE(cbtree_tx_scan(NULL, NULL, 0, NULL, 0, 0, boundary_noop_scan, NULL) == CBTREE_ERR_TX_ACTIVE);
    ASSERT_TRUE(cbtree_tx_prefix_scan(NULL, NULL, 0, 0, boundary_noop_scan, NULL) == CBTREE_ERR_TX_ACTIVE);
    ASSERT_TRUE(cbtree_tx_commit(NULL) == CBTREE_ERR_TX_ACTIVE);
    cbtree_tx_rollback(NULL);

    /* WriteBatch & Iterator NULL checks */
    cbtree_batch_clear(NULL);
    cbtree_batch_free(NULL);
    ASSERT_TRUE(cbtree_batch_count(NULL) == 0);
    ASSERT_TRUE(cbtree_batch_put(NULL, "k", 1, "v", 1) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_batch_delete(NULL, "k", 1) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_batch_commit(NULL, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_iter_new(NULL) == NULL);
    cbtree_iter_free(NULL);
    ASSERT_TRUE(!cbtree_iter_valid(NULL));
    ASSERT_TRUE(cbtree_iter_key(NULL, &gl) == NULL && gl == 0);
    ASSERT_TRUE(cbtree_iter_val(NULL, &gl) == NULL && gl == 0);
    ASSERT_TRUE(cbtree_iter_seek_first(NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_iter_seek_last(NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_iter_seek(NULL, "k", 1) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_iter_next(NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_iter_prev(NULL) == CBTREE_ERR_INVALID_ARG);

    /* Open a live DB and test every per-API boundary condition */
    char path[256], bak[300];
    make_temp_db_path(path, sizeof(path), "api53");
    snprintf(bak, sizeof(bak), "%s.bak", path);
    unlink(bak);
    CbtreeOptions o = cbtree_options_default();
    o.disable_sync = true;
    o.disable_background_checkpoint = true;
    ASSERT_OK(cbtree_open(path, &o, &db));
    ASSERT_OK(cbtree_put(db, "a", 1, "valA", 4));
    ASSERT_OK(cbtree_put(db, "b", 1, "valB", 4));

    /* Point read / write / batch boundaries */
    ASSERT_TRUE(cbtree_get(db, "a", 1, NULL, &gl) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_get(db, NULL, 1, &gv, &gl) == CBTREE_ERR_KEY_EMPTY);
    ASSERT_TRUE(cbtree_get(db, "a", 0, &gv, &gl) == CBTREE_ERR_KEY_EMPTY);
    ASSERT_TRUE(cbtree_get_into(db, "a", 1, NULL, 4, &gl) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_get_into(db, "a", 1, NULL, 0, &gl) == CBTREE_ERR_BUFFER_TOO_SMALL && gl == 4);
    ASSERT_TRUE(cbtree_get_into(db, NULL, 1, NULL, 0, &gl) == CBTREE_ERR_KEY_EMPTY);
    ASSERT_TRUE(cbtree_exists(db, "a", 1, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_exists(db, NULL, 1, &ex) == CBTREE_ERR_KEY_EMPTY);
    ASSERT_TRUE(cbtree_delete(db, NULL, 1, &del) == CBTREE_ERR_KEY_EMPTY && !del);
    ASSERT_TRUE(cbtree_delete(db, "a", 0, &del) == CBTREE_ERR_KEY_EMPTY && !del);

    const void *bk[2] = {NULL, "a"};
    size_t bkl[2] = {1, 1};
    uint8_t *bv_out[2] = {NULL, NULL};
    size_t bl_out[2] = {0, 0};
    CbtreeStatus bst[2] = {CBTREE_OK, CBTREE_OK};
    ASSERT_TRUE(cbtree_get_batch(db, NULL, bkl, 1, bv_out, bl_out, bst) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_get_batch(db, NULL, NULL, 0, bv_out, bl_out, bst));
    ASSERT_OK(cbtree_get_batch(db, bk, bkl, 2, bv_out, bl_out, bst));
    ASSERT_TRUE(bst[0] == CBTREE_ERR_KEY_EMPTY && bv_out[0] == NULL);
    ASSERT_OK(bst[1]);
    free(bv_out[1]);

    size_t visits = 0;
    ASSERT_TRUE(cbtree_get_batch_visit(db, bk, bkl, 2, NULL, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_get_batch_visit(db, NULL, NULL, 0, boundary_noop_visit, &visits));
    ASSERT_TRUE(visits == 0);
    ASSERT_OK(cbtree_get_batch_visit(db, bk, bkl, 2, boundary_noop_visit, &visits));
    ASSERT_TRUE(visits == 2);

    /* Scan / prefix_scan NULL+nonzero-len boundaries */
    ASSERT_TRUE(cbtree_scan(db, NULL, 0, NULL, 0, 0, NULL, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_scan(db, NULL, 3, NULL, 0, 0, boundary_noop_scan, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_scan(db, NULL, 0, NULL, 3, 0, boundary_noop_scan, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_prefix_scan(db, NULL, 3, 0, boundary_noop_scan, NULL) == CBTREE_ERR_INVALID_ARG);
    size_t scnt = 0;
    ASSERT_OK(cbtree_prefix_scan(db, NULL, 0, 0, boundary_noop_scan, &scnt));
    ASSERT_TRUE(scnt == 2);

    /* Iterator seek / next / prev boundaries */
    CbtreeIter *it = cbtree_iter_new(db);
    ASSERT_TRUE(it != NULL);
    ASSERT_TRUE(cbtree_iter_seek(it, NULL, 4) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_iter_seek(it, NULL, 0));
    ASSERT_TRUE(cbtree_iter_valid(it));
    ASSERT_OK(cbtree_iter_seek_last(it));
    ASSERT_TRUE(cbtree_iter_valid(it));
    ASSERT_OK(cbtree_iter_prev(it));
    ASSERT_TRUE(cbtree_iter_valid(it));
    ASSERT_OK(cbtree_iter_next(it));
    ASSERT_TRUE(cbtree_iter_valid(it));
    cbtree_iter_free(it);

    /* WriteBatch boundaries */
    CbtreeWriteBatch *wb = cbtree_batch_new();
    ASSERT_TRUE(wb != NULL);
    ASSERT_TRUE(cbtree_batch_put(wb, NULL, 1, "v", 1) == CBTREE_ERR_KEY_EMPTY);
    ASSERT_TRUE(cbtree_batch_delete(wb, NULL, 1) == CBTREE_ERR_KEY_EMPTY);
    ASSERT_OK(cbtree_batch_put(wb, "c", 1, "v", 1));
    cbtree_batch_clear(wb);
    ASSERT_TRUE(cbtree_batch_count(wb) == 0);
    ASSERT_TRUE(cbtree_batch_commit(db, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_batch_commit(db, wb));
    cbtree_batch_free(wb);

    /* Transaction boundaries (try_begin, tx_scan/prefix_scan invalid args & active-tx guards) */
    ASSERT_TRUE(cbtree_begin(db, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_try_begin(db, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_try_begin(db, &tx));
    ASSERT_TRUE(cbtree_tx_scan(tx, NULL, 2, NULL, 0, 0, boundary_noop_scan, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_tx_scan(tx, NULL, 0, NULL, 2, 0, boundary_noop_scan, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_tx_prefix_scan(tx, NULL, 2, 0, boundary_noop_scan, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_tx_get(tx, NULL, 1, &gv, &gl) == CBTREE_ERR_KEY_EMPTY);
    ASSERT_TRUE(cbtree_tx_delete(tx, NULL, 1, &del) == CBTREE_ERR_KEY_EMPTY);
    ASSERT_TRUE(cbtree_close(db) == CBTREE_ERR_TX_ACTIVE);
    ASSERT_OK(cbtree_tx_commit(tx));

    /* Maintenance boundaries */
    ASSERT_TRUE(cbtree_stats(db, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_wal_info(db, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_dump_tree(db, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_backup(db, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_TRUE(cbtree_backup(db, "") == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_sync(db));
    ASSERT_OK(cbtree_backup(db, bak));
    ASSERT_OK(cbtree_compact(db));
    FILE *devnull = fopen("/dev/null", "w");
    if (devnull) {
        ASSERT_OK(cbtree_dump_tree(db, devnull));
        fclose(devnull);
    }
    ASSERT_TRUE(cbtree_metrics(db, NULL) == CBTREE_ERR_INVALID_ARG);
    ASSERT_OK(cbtree_metrics(db, &mt_out));
    ASSERT_TRUE(mt_out.struct_size == sizeof(mt_out));
    ASSERT_TRUE(mt_out.compact_count == 1);
    ASSERT_TRUE(mt_out.last_bg_error == CBTREE_OK && !mt_out.wal_poisoned);
    ASSERT_OK(cbtree_last_error(db, &last_err));
    ASSERT_TRUE(last_err == 0);
    ASSERT_OK(cbtree_verify(db, NULL, 0));
    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    unlink(bak);
    tests_run++;
}

typedef struct {
    CbtreeDB *db;
    _Atomic bool stop;
} MetricsPollCtx;

static void *metrics_poll_thread(void *arg) {
    MetricsPollCtx *ctx = (MetricsPollCtx *)arg;
    while (!atomic_load_explicit(&ctx->stop, memory_order_acquire)) {
        CbtreeMetrics m;
        ASSERT_OK(cbtree_metrics(ctx->db, &m));
        ASSERT_TRUE(m.struct_size == sizeof(m));
        int eno = 0;
        ASSERT_OK(cbtree_last_error(ctx->db, &eno));
        ASSERT_TRUE(eno == 0);
    }
    return NULL;
}

static void test_metrics_observability_and_concurrent_poll(void) {
    char path[256];
    make_temp_db_path(path, sizeof(path), "metrics");
    CbtreeOptions o = cbtree_options_default();
    o.page_size = 1024;
    o.cache_size = 16; /* tiny cache to force evictions & TinyLFU rejections */
    o.auto_checkpoint_frames = 25;
    o.disable_sync = false;
    o.wal_prealloc_bytes = CBTREE_WAL_PREALLOC_NONE;

    CbtreeDB *db = NULL;
    ASSERT_OK(cbtree_open(path, &o, &db));

    MetricsPollCtx pctx = {.db = db};
    atomic_init(&pctx.stop, false);
    pthread_t poller;
    ASSERT_TRUE(pthread_create(&poller, NULL, metrics_poll_thread, &pctx) == 0);

    for (int i = 0; i < 200; i++) {
        char k[32], v[64];
        snprintf(k, sizeof(k), "mk-%04d", i);
        snprintf(v, sizeof(v), "mv-%04d-payload-0123456789abcdef", i);
        ASSERT_OK(cbtree_put(db, k, strlen(k), v, strlen(v)));
    }
    const void *bk[20];
    size_t bkl[20], bvl[20];
    const void *bv[20];
    char kb[20][32], vb[20][64];
    for (int i = 0; i < 20; i++) {
        snprintf(kb[i], sizeof(kb[i]), "mb-%04d", i);
        snprintf(vb[i], sizeof(vb[i]), "mvb-%04d-0123456789", i);
        bk[i] = kb[i];
        bkl[i] = strlen(kb[i]);
        bv[i] = vb[i];
        bvl[i] = strlen(vb[i]);
    }
    ASSERT_OK(cbtree_put_batch(db, bk, bkl, bv, bvl, 20));
    /* Force cold misses across a small cache. */
    for (int r = 0; r < 3; r++) {
        for (int i = 0; i < 200; i++) {
            char k[32], buf[128];
            size_t len = 0;
            snprintf(k, sizeof(k), "mk-%04d", i);
            ASSERT_OK(cbtree_get_into(db, k, strlen(k), buf, sizeof(buf), &len));
        }
    }
    ASSERT_OK(cbtree_checkpoint(db));
    ASSERT_OK(cbtree_compact(db));

    atomic_store_explicit(&pctx.stop, true, memory_order_release);
    pthread_join(poller, NULL);

    CbtreeMetrics m;
    ASSERT_OK(cbtree_metrics(db, &m));
    ASSERT_TRUE(m.struct_size == sizeof(m));
    ASSERT_TRUE(m.cache_misses > 0);
    ASSERT_TRUE(m.cache_evictions > 0);
    ASSERT_TRUE(m.wal_sync_count > 0);
    ASSERT_TRUE(m.wal_sync_max_ns > 0);
    ASSERT_TRUE(m.wal_sync_total_ns >= m.wal_sync_max_ns);
    ASSERT_TRUE(m.wal_bytes_written > 0);
    ASSERT_TRUE(m.ckpt_count > 0);
    ASSERT_TRUE(m.compact_count == 1);
    ASSERT_TRUE(m.last_bg_error == CBTREE_OK && m.last_bg_errno == 0 && !m.wal_poisoned);

    ASSERT_OK(cbtree_close(db));
    cleanup_db_files(path);
    tests_run++;
}

int main(void) {
    test_crc32_pclmul_matches_reference();
    test_basic_crud_and_validation();
    test_overflow_large_values();
    test_concurrent_readers_and_writers();
    test_tuning_knobs_validation_and_behavior();
    test_binary_keys_with_embedded_nulls();
    test_long_common_prefix_keys();
    test_disk_spill_tiny_cache_out_of_core();
    test_overflow_with_splits_merges_and_tx_rollback();
    test_corrupt_page_and_meta_detection();
    test_concurrent_scans_overflow_and_eviction();
    test_multi_restart_durability_cycle();
    test_nvme_prealloc_wal_crash_recovery();
    test_concurrent_sync_group_commit();
    test_logical_wal_batch_crash_recovery();
    test_multi_level_split_merge_and_freelist();
    test_variable_size_keys_and_parent_split_on_borrow();
    test_scan_and_prefix_scan();
    test_persistence_wal_recovery_and_checkpoint();
    test_wal_crash_torn_write_and_uncommitted();
    test_mid_checkpoint_crash_recovery();
    test_checkpoint_crash_before_wal_reset();
    test_explicit_tx_commit_and_rollback();
    test_auto_checkpoint();
    test_randomized_differential_fuzz();
    test_bidirectional_iterator();
    test_write_batch_mixed_and_recovery();
    test_flock_readonly_and_api_ergonomics();
    test_online_backup_and_compact();
    test_backup_refuses_own_files();
    test_review_bug1_wall_walf_ordering();
    test_review_bug2_batch_exceeds_cache_no_steal();
    test_review_bug3_concurrent_overflow_aba();
    test_review_q3_ebr_nesting_and_300_threads();
    test_issue1_walf_fallback_clears_swizzle_hint();
    test_issue2_reopen_with_smaller_cache();
    test_issue3_concurrent_overflow_scan_iter_get();
    test_issue6_more_than_256_live_threads();
    test_issue7_put_delete_after_batch_no_checkpoint();
    test_issue9_backup_read_only_and_stale_wal();
    test_issue10_compact_under_reader();
    test_issue10_compact_concurrent_readers();
    test_prealloc_stale_tail_not_resurrected();
    test_scan_callback_shrinks_leaf();
    test_tx_scan_callback_writes();
    test_large_page_wal_frames_indexed();
    test_issue13_write_paths_hold_ebr();
    test_issue14_compact_persists_epoch();
    test_issue15_single_put_batch_vs_eviction();
    test_issue16_read_only_stale_wal_and_dw();
    test_issue17_readers_vs_merges();
    test_point_read_through_under_churn();
    test_iterator_read_through_sees_writes();
    test_issue19_logical_paths_auto_checkpoint();
    test_slot_only_flat_leaf_64k_and_updates();
    test_get_batch_cold_uring_and_overflow();
    test_get_batch_visit_matches_get();
    test_get_batch_visit_concurrent_writes();
    test_get_batch_spans_chunks();
    test_get_batch_concurrent_writes_and_compact();
    test_large_batch_stays_on_logical_wal();
    test_issue24_background_checkpoint_crash_points();
    test_prealloc_wal_from_other_timeline();
    test_new_db_ignores_deleted_dbs_wal();
    test_combined_durable_puts();
    test_combined_put_returns_while_write_mu_held();
    test_overflow_chain_free_and_runs();
    test_stale_cold_load_under_compaction();
    test_get_batch_phase_c_no_evicted_swizzle();
    test_stats_concurrent_cache_fill_no_race();
    test_combined_logical_puts_and_sync();
    test_page_verify_legacy_zero_hint_and_used_hint();
    test_overflow_mmap_optimistic_and_free_reuse();
    test_issue31_restore_backup_next_to_uncheckpointed_wal();
    test_symlink_open_uses_target_wal();
    test_unknown_wal_version_not_truncated();
    test_issue24_logical_only_doublewrite_and_crash_points();
    test_null_value_nonzero_len_rejected();
    test_all_56_api_boundaries();
    test_metrics_observability_and_concurrent_poll();

    printf("ALL %d CBTREE LIBRARY TESTS PASSED!\n", tests_run);
    return 0;
}
