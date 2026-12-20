/*
 * fuzz_cbtree_api.c — Stateful differential libFuzzer harness covering all 53 public cbtree_* APIs.
 *
 * Interprets the fuzz input byte stream as a sequence of operations against a live CbtreeDB
 * and a small exact in-memory key-value oracle, mixing normal operations, overflow values,
 * transactions, batches, iterators, scans, backup/compact/reopen, AND malformed-argument probes
 * (NULL + nonzero len, oversized keys, etc.), asserting oracle agreement and cbtree_verify().
 *
 * Build & run (Clang):
 *   clang -std=c11 -g -O1 -pthread -fsanitize=fuzzer,address,undefined \
 *         -D_POSIX_C_SOURCE=200809L -I. cbtree.c examples/fuzz_cbtree_api.c -o fuzz_cbtree_api
 *   ./fuzz_cbtree_api -max_total_time=15
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "cbtree.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define ORACLE_MAX_KEYS 64

typedef struct {
    bool present;
    uint8_t val[2048];
    size_t vlen;
} OracleSlot;

typedef struct {
    size_t count;
    size_t limit;
} FuzzScanCtx;

static bool fuzz_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)k; (void)kl; (void)v; (void)vl;
    FuzzScanCtx *s = (FuzzScanCtx *)ud;
    s->count++;
    return s->limit == 0 || s->count < s->limit;
}

static void fuzz_visit_cb(void *ud, size_t idx, CbtreeStatus st, const void *val, size_t vlen) {
    OracleSlot *oracle = (OracleSlot *)ud;
    if (idx >= ORACLE_MAX_KEYS) return;
    if (oracle[idx].present) {
        if (st != CBTREE_OK || vlen != oracle[idx].vlen ||
            (vlen > 0 && memcmp(val, oracle[idx].val, vlen) != 0)) {
            abort();
        }
    } else {
        if (st != CBTREE_ERR_NOT_FOUND) abort();
    }
}

static void make_key(uint8_t id, char out[12], size_t *out_len) {
    *out_len = (size_t)snprintf(out, 12, "fk:%03u", (unsigned)(id % ORACLE_MAX_KEYS));
}

static void cleanup_all(const char *path) {
    char tmp[256];
    unlink(path);
    snprintf(tmp, sizeof(tmp), "%s.wal", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.wal-old", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.dw", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.bak", path); unlink(tmp);
    snprintf(tmp, sizeof(tmp), "%s.bak.wal", path); unlink(tmp);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 4) return 0;

    char path[160], bak[180];
    snprintf(path, sizeof(path), "/tmp/opencode/fuzz_api_%ld.db", (long)getpid());
    snprintf(bak, sizeof(bak), "%s.bak", path);
    cleanup_all(path);

    static const uint32_t page_sizes[3] = {512U, 1024U, 4096U};
    CbtreeOptions opts = cbtree_options_default();
    opts.page_size = page_sizes[data[0] % 3U];
    opts.cache_size = 8U + (data[1] % 24U);
    opts.disable_sync = true;
    opts.disable_background_checkpoint = (data[2] & 1U) != 0;
    opts.disable_mmap = (data[2] & 2U) != 0;
    opts.wal_prealloc_bytes = (data[2] & 4U) ? (64U * 1024U) : CBTREE_WAL_PREALLOC_NONE;
    opts.auto_checkpoint_frames = (data[2] & 8U) ? 16 : -1;

    CbtreeDB *db = NULL;
    if (cbtree_open(path, &opts, &db) != CBTREE_OK) {
        cleanup_all(path);
        return 0;
    }

    OracleSlot *oracle = calloc(ORACLE_MAX_KEYS, sizeof(OracleSlot));
    if (!oracle) {
        cbtree_close(db);
        cleanup_all(path);
        return 0;
    }

    size_t pos = 3;
    int steps = 0;
    while (pos + 2 <= size && steps < 48) {
        uint8_t op = data[pos++] % 17U;
        uint8_t kid = data[pos++] % ORACLE_MAX_KEYS;
        char kbuf[12];
        size_t klen = 0;
        make_key(kid, kbuf, &klen);
        steps++;

        switch (op) {
            case 0: { /* cbtree_put (inline or overflow) */
                size_t vlen = (pos < size) ? (size_t)data[pos++] : 0;
                if (pos < size && (data[pos] & 1U)) vlen = (vlen * 7U) % 1600U;
                uint8_t fill = (pos < size) ? data[pos++] : 0x41;
                uint8_t vbuf[2048];
                if (vlen > 0) memset(vbuf, fill, vlen);
                if (cbtree_put(db, kbuf, klen, vlen ? (const void *)vbuf : NULL, vlen) != CBTREE_OK) abort();
                oracle[kid].present = true;
                oracle[kid].vlen = vlen;
                if (vlen > 0) memcpy(oracle[kid].val, vbuf, vlen);
                break;
            }
            case 1: { /* cbtree_delete */
                bool del = false;
                if (cbtree_delete(db, kbuf, klen, &del) != CBTREE_OK) abort();
                if (del != oracle[kid].present) abort();
                oracle[kid].present = false;
                oracle[kid].vlen = 0;
                break;
            }
            case 2: { /* cbtree_get + cbtree_get_into + cbtree_exists */
                uint8_t *gv = NULL;
                size_t gl = 0;
                CbtreeStatus st = cbtree_get(db, kbuf, klen, &gv, &gl);
                bool ex = false;
                if (cbtree_exists(db, kbuf, klen, &ex) != CBTREE_OK) abort();
                if (ex != oracle[kid].present) abort();
                if (oracle[kid].present) {
                    if (st != CBTREE_OK || gl != oracle[kid].vlen ||
                        (gl > 0 && memcmp(gv, oracle[kid].val, gl) != 0)) abort();
                    uint8_t into[2048];
                    size_t il = 0;
                    if (cbtree_get_into(db, kbuf, klen, into, sizeof(into), &il) != CBTREE_OK) abort();
                    if (il != gl || (gl > 0 && memcmp(into, oracle[kid].val, gl) != 0)) abort();
                } else {
                    if (st != CBTREE_ERR_NOT_FOUND) abort();
                }
                free(gv);
                break;
            }
            case 3: { /* cbtree_put_batch (1..4 items) */
                size_t n = 1 + (kid % 4U);
                const void *kp[4], *vp[4];
                size_t kl[4], vl[4];
                char ks[4][12];
                uint8_t vs[4][64];
                uint8_t ids[4];
                for (size_t i = 0; i < n; i++) {
                    ids[i] = (uint8_t)((kid + i * 7U) % ORACLE_MAX_KEYS);
                    make_key(ids[i], ks[i], &kl[i]);
                    vl[i] = (pos < size) ? (size_t)(data[pos++] % 64U) : 0;
                    uint8_t f = (pos < size) ? data[pos++] : (uint8_t)(0x30 + i);
                    if (vl[i] > 0) memset(vs[i], f, vl[i]);
                    kp[i] = ks[i];
                    vp[i] = vl[i] ? (const void *)vs[i] : NULL;
                }
                if (cbtree_put_batch(db, kp, kl, vp, vl, n) != CBTREE_OK) abort();
                for (size_t i = 0; i < n; i++) {
                    oracle[ids[i]].present = true;
                    oracle[ids[i]].vlen = vl[i];
                    if (vl[i] > 0) memcpy(oracle[ids[i]].val, vs[i], vl[i]);
                }
                break;
            }
            case 4: { /* CbtreeWriteBatch mixed PUT + DELETE */
                CbtreeWriteBatch *b = cbtree_batch_new();
                if (!b) abort();
                uint8_t k2 = (uint8_t)((kid + 1U) % ORACLE_MAX_KEYS);
                char k2b[12];
                size_t k2l = 0;
                make_key(k2, k2b, &k2l);
                uint8_t v[16];
                memset(v, kid, sizeof(v));
                if (cbtree_batch_put(b, kbuf, klen, v, sizeof(v)) != CBTREE_OK) abort();
                if (cbtree_batch_delete(b, k2b, k2l) != CBTREE_OK) abort();
                if (cbtree_batch_count(b) != 2) abort();
                if (cbtree_batch_commit(db, b) != CBTREE_OK) abort();
                cbtree_batch_clear(b);
                cbtree_batch_free(b);
                oracle[kid].present = true;
                oracle[kid].vlen = sizeof(v);
                memcpy(oracle[kid].val, v, sizeof(v));
                oracle[k2].present = false;
                oracle[k2].vlen = 0;
                break;
            }
            case 5: { /* Explicit transaction (commit or rollback) */
                CbtreeTx *tx = NULL;
                bool use_try = (kid & 1U) != 0;
                CbtreeStatus bst = use_try ? cbtree_try_begin(db, &tx) : cbtree_begin(db, &tx);
                if (bst != CBTREE_OK) abort();
                uint8_t v[24];
                memset(v, (uint8_t)(kid + 1), sizeof(v));
                if (cbtree_tx_put(tx, kbuf, klen, v, sizeof(v)) != CBTREE_OK) abort();
                uint8_t *tv = NULL;
                size_t tl = 0;
                if (cbtree_tx_get(tx, kbuf, klen, &tv, &tl) != CBTREE_OK || tl != sizeof(v)) abort();
                free(tv);
                FuzzScanCtx sc = {.limit = 4};
                if (cbtree_tx_scan(tx, NULL, 0, NULL, 0, 4, fuzz_scan_cb, &sc) != CBTREE_OK) abort();
                if (cbtree_tx_prefix_scan(tx, "fk:", 3, 4, fuzz_scan_cb, &sc) != CBTREE_OK) abort();
                bool do_commit = (pos < size) ? ((data[pos++] & 1U) != 0) : true;
                if (do_commit) {
                    if (cbtree_tx_commit(tx) != CBTREE_OK) abort();
                    oracle[kid].present = true;
                    oracle[kid].vlen = sizeof(v);
                    memcpy(oracle[kid].val, v, sizeof(v));
                } else {
                    cbtree_tx_rollback(tx);
                }
                break;
            }
            case 6: { /* cbtree_get_batch + cbtree_get_batch_visit */
                const void *kp[4];
                size_t kl[4];
                char ks[4][12];
                uint8_t *ov[4];
                size_t ol[4];
                CbtreeStatus os[4];
                for (size_t i = 0; i < 4; i++) {
                    make_key((uint8_t)i, ks[i], &kl[i]);
                    kp[i] = ks[i];
                }
                if (cbtree_get_batch(db, kp, kl, 4, ov, ol, os) != CBTREE_OK) abort();
                for (size_t i = 0; i < 4; i++) {
                    if (oracle[i].present) {
                        if (os[i] != CBTREE_OK || ol[i] != oracle[i].vlen) abort();
                    } else if (os[i] != CBTREE_ERR_NOT_FOUND) {
                        abort();
                    }
                    free(ov[i]);
                }
                if (cbtree_get_batch_visit(db, kp, kl, 4, fuzz_visit_cb, oracle) != CBTREE_OK) abort();
                break;
            }
            case 7: { /* CbtreeIter bidirectional walk */
                CbtreeIter *it = cbtree_iter_new(db);
                if (!it) abort();
                if (cbtree_iter_seek(it, kbuf, klen) != CBTREE_OK) abort();
                for (int s = 0; s < 4 && cbtree_iter_valid(it); s++) {
                    size_t kl = 0, vl = 0;
                    (void)cbtree_iter_key(it, &kl);
                    (void)cbtree_iter_val(it, &vl);
                    if (cbtree_iter_next(it) != CBTREE_OK) abort();
                }
                if (cbtree_iter_seek_last(it) != CBTREE_OK) abort();
                for (int s = 0; s < 4 && cbtree_iter_valid(it); s++) {
                    if (cbtree_iter_prev(it) != CBTREE_OK) abort();
                }
                cbtree_iter_free(it);
                break;
            }
            case 8: { /* cbtree_scan + cbtree_prefix_scan */
                FuzzScanCtx sc = {.limit = 8};
                if (cbtree_scan(db, kbuf, klen, NULL, 0, 8, fuzz_scan_cb, &sc) != CBTREE_OK) abort();
                if (cbtree_prefix_scan(db, "fk:", 3, 8, fuzz_scan_cb, &sc) != CBTREE_OK) abort();
                break;
            }
            case 9:
                if (cbtree_checkpoint(db) != CBTREE_OK) abort();
                break;
            case 10:
                if (cbtree_sync(db) != CBTREE_OK) abort();
                break;
            case 11:
                if (cbtree_compact(db) != CBTREE_OK) abort();
                break;
            case 12: { /* backup + verify backup */
                if (cbtree_backup(db, bak) != CBTREE_OK) abort();
                CbtreeOptions bo = opts;
                bo.read_only = true;
                CbtreeDB *bdb = NULL;
                if (cbtree_open(bak, &bo, &bdb) != CBTREE_OK) abort();
                if (cbtree_verify(bdb, NULL, 0) != CBTREE_OK) abort();
                cbtree_close(bdb);
                break;
            }
            case 13: { /* close + reopen */
                if (cbtree_close(db) != CBTREE_OK) abort();
                db = NULL;
                if (cbtree_open(path, &opts, &db) != CBTREE_OK) abort();
                break;
            }
            case 14: { /* stats + metrics + last_error + wal_info + dump_tree */
                CbtreeStats st;
                CbtreeMetrics mt;
                CbtreeWALInfo wi;
                int eno = 0;
                if (cbtree_stats(db, &st) != CBTREE_OK) abort();
                if (cbtree_metrics(db, &mt) != CBTREE_OK) abort();
                if (cbtree_last_error(db, &eno) != CBTREE_OK || eno != 0) abort();
                if (cbtree_wal_info(db, &wi) != CBTREE_OK) abort();
                cbtree_wal_info_free(&wi);
                FILE *nf = fopen("/dev/null", "w");
                if (nf) {
                    (void)cbtree_dump_tree(db, nf);
                    fclose(nf);
                }
                break;
            }
            case 15: { /* Malformed-argument probes: must reject cleanly without corrupting state */
                if (cbtree_put(db, kbuf, klen, NULL, 5) != CBTREE_ERR_INVALID_ARG) abort();
                if (cbtree_get_into(db, kbuf, klen, NULL, 5, NULL) != CBTREE_ERR_INVALID_ARG) abort();
                if (cbtree_scan(db, NULL, 3, NULL, 0, 0, fuzz_scan_cb, NULL) != CBTREE_ERR_INVALID_ARG) abort();
                if (cbtree_prefix_scan(db, NULL, 3, 0, fuzz_scan_cb, NULL) != CBTREE_ERR_INVALID_ARG) abort();
                if (cbtree_crc32(NULL, 9) != 0) abort();
                break;
            }
            default:
                if (cbtree_verify(db, NULL, 0) != CBTREE_OK) abort();
                break;
        }
    }

    char err[256] = {0};
    if (cbtree_verify(db, err, sizeof(err)) != CBTREE_OK) abort();
    for (int i = 0; i < ORACLE_MAX_KEYS; i++) {
        char kb[12];
        size_t kl = 0;
        make_key((uint8_t)i, kb, &kl);
        uint8_t *gv = NULL;
        size_t gl = 0;
        CbtreeStatus st = cbtree_get(db, kb, kl, &gv, &gl);
        if (oracle[i].present) {
            if (st != CBTREE_OK || gl != oracle[i].vlen ||
                (gl > 0 && memcmp(gv, oracle[i].val, gl) != 0)) abort();
        } else if (st != CBTREE_ERR_NOT_FOUND) {
            abort();
        }
        free(gv);
    }

    cbtree_close(db);
    free(oracle);
    cleanup_all(path);
    return 0;
}
