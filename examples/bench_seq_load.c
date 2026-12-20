/* Sequential-key load: N keys "key%016d" in ascending order through cbtree_put_batch. */
#include "cbtree.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
int main(int argc, char **argv) {
    int N = argc > 1 ? atoi(argv[1]) : 1000000;
    int B = argc > 2 ? atoi(argv[2]) : 50000;
    const char *path = "/tmp/cbtree_seq_load.db";
    unlink(path);
    unlink("/tmp/cbtree_seq_load.db.wal");
    CbtreeOptions o = cbtree_options_default();
    o.disable_sync = true;
    o.cache_size = 16384;
    CbtreeDB *db = NULL;
    if (cbtree_open(path, &o, &db) != CBTREE_OK) return 2;
    char (*keys)[24] = malloc((size_t)N * 24);
    const void **kp = malloc((size_t)N * sizeof(void *));
    const void **vp = malloc((size_t)N * sizeof(void *));
    size_t *kl = malloc((size_t)N * sizeof(size_t)), *vl = malloc((size_t)N * sizeof(size_t));
    static char val[32];
    memset(val, 'V', sizeof val);
    for (int i = 0; i < N; i++) {
        snprintf(keys[i], 24, "key%016d", i);
        kp[i] = keys[i]; kl[i] = 19; vp[i] = val; vl[i] = sizeof val;
    }
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int base = 0; base < N; base += B) {
        size_t cnt = (size_t)(base + B < N ? B : N - base);
        if (cbtree_put_batch(db, kp + base, kl + base, vp + base, vl + base, cnt) != CBTREE_OK) return 3;
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    double s = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    printf("sequential batch load: %d keys, %.0f keys/s\n", N, N / s);
    char err[128];
    if (cbtree_verify(db, err, sizeof err) != CBTREE_OK) { printf("verify failed: %s\n", err); return 4; }
    cbtree_close(db);
    unlink(path);
    unlink("/tmp/cbtree_seq_load.db.wal");
    return 0;
}
