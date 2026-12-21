/* Trace shared batches or inject faults on the single test worker. */
#include "cbtree.h"
#include <stdio.h>
#include <stdlib.h>

CbtreeStatus __real_cbtree_put_batch(CbtreeDB *, const void *const *, const size_t *,
                                     const void *const *, const size_t *, size_t);

CbtreeStatus __wrap_cbtree_put_batch(CbtreeDB *db, const void *const *keys, const size_t *klens,
                                     const void *const *vals, const size_t *vlens, size_t count) {
    static bool failed;
    if (!getenv("CBTREE_TEST_FAULT")) {
        fprintf(stderr, "batch %zu\n", count);
        if (count == 2) fprintf(stderr, "%zu %zu\n", klens[0], klens[1]);
    } else if (!failed) {
        failed = true;
        return CBTREE_ERR_IO;
    }
    return __real_cbtree_put_batch(db, keys, klens, vals, vlens, count);
}

CbtreeStatus __real_cbtree_stats(CbtreeDB *, CbtreeStats *);

/* A tree-height read can fail before stats supplies the page size. */
CbtreeStatus __wrap_cbtree_stats(CbtreeDB *db, CbtreeStats *stats) {
    if (getenv("CBTREE_TEST_FAULT")) return CBTREE_ERR_CORRUPT_PAGE;
    return __real_cbtree_stats(db, stats);
}
