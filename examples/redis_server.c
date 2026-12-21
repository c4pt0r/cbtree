/*
 * redis_server.c — Multi-threaded Redis (RESP2) protocol server example built on libcbtree.
 *
 * Architecture:
 *   - Multi-worker Linux epoll event loops using SO_REUSEPORT (zero accept lock contention)
 *   - Full streaming RESP2 multibulk + inline command parser with pipelining support
 *   - Automatic pipeline SET coalescing into cbtree_put_batch() (compact Logical WAL)
 *   - Lock-free concurrent GET/MGET/RANGE/KEYS leveraging cbtree's RCU pointer swizzling
 *   - Zero external dependencies (C11 + POSIX + Linux epoll + libcbtree.a)
 *
 * Supported commands:
 *   PING, ECHO, QUIT, COMMAND, CLIENT, HELLO, INFO, DBSIZE,
 *   SET, GET, MGET, MSET, DEL, EXISTS, INCR, DECR, INCRBY,
 *   KEYS, RANGE, SAVE, BGSAVE, CHECKPOINT, VERIFY
 *
 * Usage:
 *   ./cbtree-redis --port 6379 --db data.db --threads 8 --wal-prealloc 16
 *   redis-cli -p 6379 PING
 *   redis-benchmark -p 6379 -t set,get -n 100000 -P 16 -q
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "cbtree.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>

#define MAX_EVENTS 128
#define INIT_BUF_CAP 16384
#define MAX_ARGS 2048
#define MAX_INLINE_VAL 4096
#define DEFAULT_MAX_CLIENTS 10000
#define DEFAULT_MAX_BUF_BYTES (64U * 1024U * 1024U)

static _Atomic int g_stop = 0;
static _Atomic int g_active_clients = 0;
static pthread_mutex_t g_incr_mu = PTHREAD_MUTEX_INITIALIZER;
static const char *g_requirepass = NULL;
static size_t g_requirepass_len = 0;
static int g_maxclients = DEFAULT_MAX_CLIENTS;
static size_t g_max_buf_bytes = DEFAULT_MAX_BUF_BYTES;

static bool ct_password_match(const uint8_t *cand, size_t clen) {
    if (!g_requirepass) return true;
    volatile uint8_t diff = (uint8_t)(clen != g_requirepass_len);
    size_t n = clen < g_requirepass_len ? clen : g_requirepass_len;
    for (size_t i = 0; i < n; i++) {
        diff |= (uint8_t)(cand[i] ^ (uint8_t)g_requirepass[i]);
    }
    return diff == 0 && clen == g_requirepass_len;
}

static void on_signal(int sig) {
    (void)sig;
    atomic_store_explicit(&g_stop, 1, memory_order_release);
}

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} DynBuf;

static bool dbuf_reserve(DynBuf *b, size_t add) {
    if (b->len + add <= b->cap) return true;
    size_t ncap = b->cap == 0 ? INIT_BUF_CAP : b->cap * 2;
    while (ncap < b->len + add) ncap *= 2;
    uint8_t *nd = realloc(b->data, ncap);
    if (!nd) return false;
    b->data = nd;
    b->cap = ncap;
    return true;
}

static void dbuf_append(DynBuf *b, const void *src, size_t n) {
    if (n == 0 || !dbuf_reserve(b, n)) return;
    memcpy(b->data + b->len, src, n);
    b->len += n;
}

static void dbuf_append_str(DynBuf *b, const char *s) {
    dbuf_append(b, s, strlen(s));
}

static void dbuf_append_bulk(DynBuf *b, const void *data, size_t len) {
    char hdr[24];
    char digits[20];
    size_t n = len;
    int d = 0;
    do {
        digits[d++] = (char)('0' + (n % 10));
        n /= 10;
    } while (n > 0);
    int hl = 0;
    hdr[hl++] = '$';
    for (int i = d - 1; i >= 0; i--) hdr[hl++] = digits[i];
    hdr[hl++] = '\r';
    hdr[hl++] = '\n';

    size_t total = (size_t)hl + len + 2;
    if (!dbuf_reserve(b, total)) return;
    memcpy(b->data + b->len, hdr, (size_t)hl);
    b->len += (size_t)hl;
    if (len > 0) {
        memcpy(b->data + b->len, data, len);
        b->len += len;
    }
    b->data[b->len++] = '\r';
    b->data[b->len++] = '\n';
}

static void dbuf_append_int(DynBuf *b, int64_t v) {
    char buf[32];
    int n = snprintf(buf, sizeof(buf), ":%lld\r\n", (long long)v);
    dbuf_append(b, buf, (size_t)n);
}

static void dbuf_append_err(DynBuf *b, const char *msg) {
    dbuf_append_str(b, "-ERR ");
    dbuf_append_str(b, msg);
    dbuf_append(b, "\r\n", 2);
}

static inline bool cmd_eq(const uint8_t *arg, size_t len, const char *lit) {
    size_t llen = strlen(lit);
    if (len != llen) return false;
    for (size_t i = 0; i < len; i++) {
        uint8_t ch = arg[i];
        if (ch >= 'a' && ch <= 'z') ch = (uint8_t)(ch - 32);
        if (ch != (uint8_t)lit[i]) return false;
    }
    return true;
}

typedef struct {
    const uint8_t *ptr;
    size_t len;
} RespArg;

typedef struct {
    RespArg args[MAX_ARGS];
    int argc;
} RespCmd;

/*
 * Parses one RESP2 multibulk or inline command from buf[0..len).
 * Returns:
 *   > 0 : bytes consumed for one complete command
 *     0 : incomplete frame, wait for more data
 *    -1 : protocol error
 */
static ssize_t parse_resp_cmd(const uint8_t *buf, size_t len, RespCmd *out) {
    if (len == 0) return 0;
    out->argc = 0;

    if (buf[0] != '*') {
        /* Inline command (e.g. telnet / redis-cli simple PING) */
        const uint8_t *nl = memchr(buf, '\n', len);
        if (!nl) return 0;
        size_t line_len = (size_t)(nl - buf);
        size_t consumed = line_len + 1;
        if (line_len > 0 && buf[line_len - 1] == '\r') line_len--;

        size_t i = 0;
        while (i < line_len) {
            while (i < line_len && (buf[i] == ' ' || buf[i] == '\t')) i++;
            if (i >= line_len) break;
            size_t start = i;
            while (i < line_len && buf[i] != ' ' && buf[i] != '\t') i++;
            if (out->argc >= MAX_ARGS) return -1;
            out->args[out->argc++] = (RespArg){.ptr = buf + start, .len = i - start};
        }
        return (ssize_t)consumed;
    }

    /* Multibulk array: *<argc>\r\n$<len>\r\n<bytes>\r\n... */
    const uint8_t *p = buf + 1;
    const uint8_t *end = buf + len;
    const uint8_t *cr = memchr(p, '\r', (size_t)(end - p));
    if (!cr || cr + 1 >= end) return 0;
    if (cr[1] != '\n') return -1;

    long argc = 0;
    if (cr == p) return -1;
    for (const uint8_t *q = p; q < cr; q++) {
        if (*q < '0' || *q > '9') return -1;
        argc = argc * 10 + (*q - '0');
        if (argc > MAX_ARGS) return -1;
    }
    p = cr + 2;

    for (long a = 0; a < argc; a++) {
        if (p >= end) return 0;
        if (*p != '$') return -1;
        p++;
        cr = memchr(p, '\r', (size_t)(end - p));
        if (!cr || cr + 1 >= end) return 0;
        if (cr[1] != '\n') return -1;

        size_t blen = 0;
        if (cr == p) return -1;
        for (const uint8_t *q = p; q < cr; q++) {
            if (*q < '0' || *q > '9') return -1;
            blen = blen * 10 + (size_t)(*q - '0');
            if (blen > 64U * 1024U * 1024U) return -1;
        }
        p = cr + 2;
        if ((size_t)(end - p) < blen + 2) return 0;
        if (p[blen] != '\r' || p[blen + 1] != '\n') return -1;

        out->args[out->argc++] = (RespArg){.ptr = p, .len = blen};
        p += blen + 2;
    }

    return (ssize_t)(p - buf);
}

/* Scan helper for KEYS / RANGE commands */
typedef struct {
    DynBuf items;
    size_t count;
    bool include_vals;
} ScanRespCtx;

static bool scan_resp_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    ScanRespCtx *c = (ScanRespCtx *)ud;
    dbuf_append_bulk(&c->items, k, kl);
    c->count++;
    if (c->include_vals) {
        dbuf_append_bulk(&c->items, v, vl);
        c->count++;
    }
    return true;
}

static bool parse_int64_slice(const uint8_t *s, size_t len, int64_t *out) {
    if (len == 0 || len > 24) return false;
    char tmp[32];
    memcpy(tmp, s, len);
    tmp[len] = '\0';
    char *ep = NULL;
    errno = 0;
    long long v = strtoll(tmp, &ep, 10);
    if (errno != 0 || ep != tmp + len) return false;
    *out = (int64_t)v;
    return true;
}

/* Executes a single parsed RESP command and appends reply to `out`. Returns false on QUIT. */
static bool exec_resp_cmd(CbtreeDB *db, const RespCmd *c, DynBuf *out) {
    if (c->argc == 0) return true;
    const uint8_t *name = c->args[0].ptr;
    size_t nlen = c->args[0].len;

    if (cmd_eq(name, nlen, "GET")) {
        if (c->argc != 2) { dbuf_append_err(out, "wrong number of arguments for 'get'"); return true; }
        uint8_t stack_buf[MAX_INLINE_VAL];
        size_t vlen = 0;
        CbtreeStatus st = cbtree_get_into(db, c->args[1].ptr, c->args[1].len,
                                          stack_buf, sizeof(stack_buf), &vlen);
        if (st == CBTREE_ERR_NOT_FOUND) {
            dbuf_append_str(out, "$-1\r\n");
        } else if (st == CBTREE_OK) {
            dbuf_append_bulk(out, stack_buf, vlen);
        } else if (st == CBTREE_ERR_BUFFER_TOO_SMALL) {
            uint8_t *big = NULL;
            st = cbtree_get(db, c->args[1].ptr, c->args[1].len, &big, &vlen);
            if (st == CBTREE_OK) {
                dbuf_append_bulk(out, big, vlen);
                free(big);
            } else if (st == CBTREE_ERR_NOT_FOUND) {
                dbuf_append_str(out, "$-1\r\n"); /* deleted between the two reads */
            } else {
                dbuf_append_err(out, cbtree_status_str(st));
            }
        } else {
            dbuf_append_err(out, cbtree_status_str(st));
        }
        return true;
    }

    if (cmd_eq(name, nlen, "SET")) {
        if (c->argc < 3) { dbuf_append_err(out, "wrong number of arguments for 'set'"); return true; }
        CbtreeStatus st = cbtree_put(db, c->args[1].ptr, c->args[1].len,
                                     c->args[2].ptr, c->args[2].len);
        if (st == CBTREE_OK) dbuf_append_str(out, "+OK\r\n");
        else dbuf_append_err(out, cbtree_status_str(st));
        return true;
    }

    if (cmd_eq(name, nlen, "MGET")) {
        if (c->argc < 2) { dbuf_append_err(out, "wrong number of arguments for 'mget'"); return true; }
        char hdr[32];
        int hl = snprintf(hdr, sizeof(hdr), "*%d\r\n", c->argc - 1);
        dbuf_append(out, hdr, (size_t)hl);
        uint8_t stack_buf[MAX_INLINE_VAL];
        for (int i = 1; i < c->argc; i++) {
            size_t vlen = 0;
            CbtreeStatus st = cbtree_get_into(db, c->args[i].ptr, c->args[i].len,
                                              stack_buf, sizeof(stack_buf), &vlen);
            if (st == CBTREE_OK) {
                dbuf_append_bulk(out, stack_buf, vlen);
            } else if (st == CBTREE_ERR_BUFFER_TOO_SMALL) {
                uint8_t *big = NULL;
                if (cbtree_get(db, c->args[i].ptr, c->args[i].len, &big, &vlen) == CBTREE_OK) {
                    dbuf_append_bulk(out, big, vlen);
                    free(big);
                } else {
                    dbuf_append_str(out, "$-1\r\n");
                }
            } else {
                dbuf_append_str(out, "$-1\r\n");
            }
        }
        return true;
    }

    if (cmd_eq(name, nlen, "MSET")) {
        if (c->argc < 3 || ((c->argc - 1) % 2) != 0) {
            dbuf_append_err(out, "wrong number of arguments for 'mset'");
            return true;
        }
        size_t pairs = (size_t)(c->argc - 1) / 2;
        const void *kp[MAX_ARGS / 2], *vp[MAX_ARGS / 2];
        size_t kl[MAX_ARGS / 2], vl[MAX_ARGS / 2];
        for (size_t i = 0; i < pairs; i++) {
            kp[i] = c->args[1 + i * 2].ptr;
            kl[i] = c->args[1 + i * 2].len;
            vp[i] = c->args[2 + i * 2].ptr;
            vl[i] = c->args[2 + i * 2].len;
        }
        CbtreeStatus st = cbtree_put_batch(db, kp, kl, vp, vl, pairs);
        if (st == CBTREE_OK) dbuf_append_str(out, "+OK\r\n");
        else dbuf_append_err(out, cbtree_status_str(st));
        return true;
    }

    if (cmd_eq(name, nlen, "DEL") || cmd_eq(name, nlen, "UNLINK")) {
        if (c->argc < 2) { dbuf_append_err(out, "wrong number of arguments for 'del'"); return true; }
        int64_t removed = 0;
        for (int i = 1; i < c->argc; i++) {
            bool del = false;
            CbtreeStatus st = cbtree_delete(db, c->args[i].ptr, c->args[i].len, &del);
            if (st != CBTREE_OK) { dbuf_append_err(out, cbtree_status_str(st)); return true; }
            if (del) removed++;
        }
        dbuf_append_int(out, removed);
        return true;
    }

    if (cmd_eq(name, nlen, "EXISTS")) {
        if (c->argc < 2) { dbuf_append_err(out, "wrong number of arguments for 'exists'"); return true; }
        int64_t found = 0;
        for (int i = 1; i < c->argc; i++) {
            bool ex = false;
            if (cbtree_exists(db, c->args[i].ptr, c->args[i].len, &ex) == CBTREE_OK && ex) {
                found++;
            }
        }
        dbuf_append_int(out, found);
        return true;
    }

    if (cmd_eq(name, nlen, "INCR") || cmd_eq(name, nlen, "DECR") || cmd_eq(name, nlen, "INCRBY")) {
        int64_t delta = 1;
        if (cmd_eq(name, nlen, "DECR")) {
            if (c->argc != 2) { dbuf_append_err(out, "wrong number of arguments for 'decr'"); return true; }
            delta = -1;
        } else if (cmd_eq(name, nlen, "INCRBY")) {
            if (c->argc != 3 || !parse_int64_slice(c->args[2].ptr, c->args[2].len, &delta)) {
                dbuf_append_err(out, "value is not an integer or out of range");
                return true;
            }
        } else {
            if (c->argc != 2) { dbuf_append_err(out, "wrong number of arguments for 'incr'"); return true; }
        }

        pthread_mutex_lock(&g_incr_mu);
        char vbuf[64];
        size_t vlen = 0;
        int64_t cur = 0;
        CbtreeStatus st = cbtree_get_into(db, c->args[1].ptr, c->args[1].len, vbuf, sizeof(vbuf), &vlen);
        if (st == CBTREE_OK) {
            if (!parse_int64_slice((const uint8_t *)vbuf, vlen, &cur)) {
                pthread_mutex_unlock(&g_incr_mu);
                dbuf_append_err(out, "value is not an integer or out of range");
                return true;
            }
        } else if (st == CBTREE_ERR_BUFFER_TOO_SMALL) {
            /* Longer than any int64 rendering: cannot be an integer. */
            pthread_mutex_unlock(&g_incr_mu);
            dbuf_append_err(out, "value is not an integer or out of range");
            return true;
        } else if (st != CBTREE_ERR_NOT_FOUND) {
            pthread_mutex_unlock(&g_incr_mu);
            dbuf_append_err(out, cbtree_status_str(st));
            return true;
        }
        if (__builtin_add_overflow(cur, delta, &cur)) {
            pthread_mutex_unlock(&g_incr_mu);
            dbuf_append_err(out, "increment or decrement would overflow");
            return true;
        }
        char nbuf[32];
        int nl = snprintf(nbuf, sizeof(nbuf), "%lld", (long long)cur);
        st = cbtree_put(db, c->args[1].ptr, c->args[1].len, nbuf, (size_t)nl);
        pthread_mutex_unlock(&g_incr_mu);

        if (st == CBTREE_OK) dbuf_append_int(out, cur);
        else dbuf_append_err(out, cbtree_status_str(st));
        return true;
    }

    if (cmd_eq(name, nlen, "KEYS")) {
        const uint8_t *pfx = NULL;
        size_t pfx_len = 0;
        if (c->argc >= 2) {
            pfx = c->args[1].ptr;
            pfx_len = c->args[1].len;
            if (pfx_len > 0 && pfx[pfx_len - 1] == '*') pfx_len--;
        }
        ScanRespCtx sctx = {.include_vals = false};
        CbtreeStatus st = cbtree_prefix_scan(db, pfx, pfx_len, 10000, scan_resp_cb, &sctx);
        if (st != CBTREE_OK) {
            free(sctx.items.data);
            dbuf_append_err(out, cbtree_status_str(st));
            return true;
        }
        char hdr[32];
        int hl = snprintf(hdr, sizeof(hdr), "*%zu\r\n", sctx.count);
        dbuf_append(out, hdr, (size_t)hl);
        dbuf_append(out, sctx.items.data, sctx.items.len);
        free(sctx.items.data);
        return true;
    }

    if (cmd_eq(name, nlen, "RANGE")) {
        /* Custom B+Tree extension: RANGE <start|*> <end|*> [LIMIT n] -> [k1, v1, k2, v2, ...] */
        if (c->argc < 3) { dbuf_append_err(out, "usage: RANGE <start|*> <end|*> [limit]"); return true; }
        const void *s = (c->args[1].len == 1 && c->args[1].ptr[0] == '*') ? NULL : c->args[1].ptr;
        size_t sl = s ? c->args[1].len : 0;
        const void *e = (c->args[2].len == 1 && c->args[2].ptr[0] == '*') ? NULL : c->args[2].ptr;
        size_t el = e ? c->args[2].len : 0;
        size_t limit = 1000;
        if (c->argc >= 4) {
            int64_t lv = 0;
            int lim_arg = (c->argc >= 5 && cmd_eq(c->args[3].ptr, c->args[3].len, "LIMIT")) ? 4 : 3;
            if (parse_int64_slice(c->args[lim_arg].ptr, c->args[lim_arg].len, &lv) && lv >= 0) {
                limit = (size_t)lv;
            }
        }
        ScanRespCtx sctx = {.include_vals = true};
        CbtreeStatus st = cbtree_scan(db, s, sl, e, el, limit, scan_resp_cb, &sctx);
        if (st != CBTREE_OK) {
            free(sctx.items.data);
            dbuf_append_err(out, cbtree_status_str(st));
            return true;
        }
        char hdr[32];
        int hl = snprintf(hdr, sizeof(hdr), "*%zu\r\n", sctx.count);
        dbuf_append(out, hdr, (size_t)hl);
        dbuf_append(out, sctx.items.data, sctx.items.len);
        free(sctx.items.data);
        return true;
    }

    if (cmd_eq(name, nlen, "PING")) {
        if (c->argc >= 2) dbuf_append_bulk(out, c->args[1].ptr, c->args[1].len);
        else dbuf_append_str(out, "+PONG\r\n");
        return true;
    }

    if (cmd_eq(name, nlen, "ECHO")) {
        if (c->argc != 2) dbuf_append_err(out, "wrong number of arguments for 'echo'");
        else dbuf_append_bulk(out, c->args[1].ptr, c->args[1].len);
        return true;
    }

    if (cmd_eq(name, nlen, "DBSIZE")) {
        CbtreeStats st;
        if (cbtree_stats(db, &st) == CBTREE_OK) dbuf_append_int(out, (int64_t)st.entry_count);
        else dbuf_append_err(out, "stats failed");
        return true;
    }

    if (cmd_eq(name, nlen, "INFO")) {
        CbtreeStats st;
        CbtreeMetrics mt;
        if (cbtree_stats(db, &st) != CBTREE_OK || cbtree_metrics(db, &mt) != CBTREE_OK) {
            dbuf_append_err(out, "stats failed");
            return true;
        }
        char info[1536];
        int il = snprintf(info, sizeof(info),
                          "# Server\r\n"
                          "engine:cbtree\r\n"
                          "version:%s\r\n"
                          "page_size:%u\r\n"
                          "connected_clients:%d\r\n"
                          "# Keyspace\r\n"
                          "entries:%llu\r\n"
                          "tree_height:%d\r\n"
                          "pages_total:%llu\r\n"
                          "pages_free:%llu\r\n"
                          "cache_entries:%u\r\n"
                          "cache_capacity:%u\r\n"
                          "cache_misses:%llu\r\n"
                          "cache_evictions:%llu\r\n"
                          "tinylfu_rejects:%llu\r\n"
                          "# Persistence\r\n"
                          "last_lsn:%llu\r\n"
                          "checkpoint_lsn:%llu\r\n"
                          "checkpoint_epoch:%llu\r\n"
                          "db_bytes:%lld\r\n"
                          "wal_bytes:%lld\r\n"
                          "wal_pending_frames:%u\r\n"
                          "wal_sync_count:%llu\r\n"
                          "wal_sync_ewma_ns:%llu\r\n"
                          "wal_sync_max_ns:%llu\r\n"
                          "wal_bytes_written:%llu\r\n"
                          "ckpt_count:%llu\r\n"
                          "ckpt_bg_count:%llu\r\n"
                          "compact_count:%llu\r\n"
                          "wal_poisoned:%d\r\n"
                          "last_bg_error:%s\r\n"
                          "last_bg_errno:%d\r\n",
                          cbtree_version(),
                          st.page_size,
                          atomic_load_explicit(&g_active_clients, memory_order_relaxed),
                          (unsigned long long)st.entry_count,
                          st.tree_height,
                          (unsigned long long)st.page_count,
                          (unsigned long long)st.free_page_count,
                          st.cache_entries,
                          st.cache_capacity,
                          (unsigned long long)mt.cache_misses,
                          (unsigned long long)mt.cache_evictions,
                          (unsigned long long)mt.tinylfu_rejects,
                          (unsigned long long)st.last_lsn,
                          (unsigned long long)st.checkpoint_lsn,
                          (unsigned long long)st.checkpoint_epoch,
                          (long long)st.db_file_bytes,
                          (long long)st.wal_file_bytes,
                          st.wal_frames,
                          (unsigned long long)mt.wal_sync_count,
                          (unsigned long long)mt.wal_sync_ewma_ns,
                          (unsigned long long)mt.wal_sync_max_ns,
                          (unsigned long long)mt.wal_bytes_written,
                          (unsigned long long)mt.ckpt_count,
                          (unsigned long long)mt.ckpt_bg_count,
                          (unsigned long long)mt.compact_count,
                          mt.wal_poisoned ? 1 : 0,
                          cbtree_status_str(mt.last_bg_error),
                          mt.last_bg_errno);
        dbuf_append_bulk(out, info, (size_t)il);
        return true;
    }

    if (cmd_eq(name, nlen, "SAVE") || cmd_eq(name, nlen, "BGSAVE") || cmd_eq(name, nlen, "CHECKPOINT")) {
        CbtreeStatus st = cbtree_checkpoint(db);
        if (st == CBTREE_OK) dbuf_append_str(out, "+OK\r\n");
        else dbuf_append_err(out, cbtree_status_str(st));
        return true;
    }

    if (cmd_eq(name, nlen, "VERIFY")) {
        char err[256] = {0};
        CbtreeStatus st = cbtree_verify(db, err, sizeof(err));
        if (st == CBTREE_OK) dbuf_append_str(out, "+OK\r\n");
        else dbuf_append_err(out, err[0] ? err : cbtree_status_str(st));
        return true;
    }

    if (cmd_eq(name, nlen, "COMMAND")) {
        dbuf_append_str(out, "*0\r\n");
        return true;
    }

    if (cmd_eq(name, nlen, "SELECT")) {
        if (c->argc != 2) {
            dbuf_append_err(out, "wrong number of arguments for 'select'");
            return true;
        }
        int64_t db_idx = -1;
        if (!parse_int64_slice(c->args[1].ptr, c->args[1].len, &db_idx) || db_idx != 0) {
            dbuf_append_err(out, "DB index is out of range (only DB 0 is supported)");
            return true;
        }
        dbuf_append_str(out, "+OK\r\n");
        return true;
    }

    if (cmd_eq(name, nlen, "CLIENT")) {
        dbuf_append_str(out, "+OK\r\n");
        return true;
    }

    if (cmd_eq(name, nlen, "HELLO")) {
        dbuf_append_str(out, "*4\r\n$6\r\nserver\r\n$6\r\ncbtree\r\n$5\r\nproto\r\n:2\r\n");
        return true;
    }

    if (cmd_eq(name, nlen, "QUIT")) {
        dbuf_append_str(out, "+OK\r\n");
        return false;
    }

    dbuf_append_err(out, "unknown command");
    return true;
}

/* ==================== Per-Connection & Epoll Worker Loop ==================== */

typedef struct Conn {
    int fd;
    DynBuf rbuf;
    size_t rpos;
    DynBuf wbuf;
    size_t woff;
    bool authed;
    bool want_out;
    bool closing;
    bool dead;
    struct Conn *next;
    struct Conn *prev;
} Conn;

#define WB_CAP 2048

typedef struct {
    const void *keys[WB_CAP];
    const void *vals[WB_CAP];
    size_t klens[WB_CAP];
    size_t vlens[WB_CAP];
    Conn *conns[WB_CAP];
    size_t cnt;
    /* Pending GETs (never pending together with SETs): answered by one interleaved
     * cbtree_get_batch_visit() so the cache misses of independent keys overlap. */
    const void *gkeys[WB_CAP];
    size_t gklens[WB_CAP];
    Conn *gconns[WB_CAP];
    size_t gcnt;
} WorkerBatch;

static void get_batch_reply(void *ud, size_t idx, CbtreeStatus st, const void *val, size_t vlen) {
    WorkerBatch *wb = (WorkerBatch *)ud;
    DynBuf *out = &wb->gconns[idx]->wbuf;
    if (st == CBTREE_OK && vlen < 100) {
        /* `$<1-2 digits>\r\n<val>\r\n` written in one reserve. */
        if (!dbuf_reserve(out, vlen + 7)) return;
        uint8_t *w = out->data + out->len;
        *w++ = '$';
        if (vlen >= 10) *w++ = (uint8_t)('0' + vlen / 10);
        *w++ = (uint8_t)('0' + vlen % 10);
        *w++ = '\r';
        *w++ = '\n';
        memcpy(w, val, vlen);
        w += vlen;
        *w++ = '\r';
        *w++ = '\n';
        out->len = (size_t)(w - out->data);
    } else if (st == CBTREE_OK) dbuf_append_bulk(out, val, vlen);
    else if (st == CBTREE_ERR_NOT_FOUND) dbuf_append(out, "$-1\r\n", 5);
    else dbuf_append_err(out, cbtree_status_str(st));
}

static void worker_get_flush(CbtreeDB *db, WorkerBatch *wb) {
    if (wb->gcnt == 0) return;
    CbtreeStatus st = cbtree_get_batch_visit(db, wb->gkeys, wb->gklens, wb->gcnt, get_batch_reply, wb);
    if (st != CBTREE_OK) {
        for (size_t i = 0; i < wb->gcnt; i++) dbuf_append_err(&wb->gconns[i]->wbuf, cbtree_status_str(st));
    }
    wb->gcnt = 0;
}

static const char g_ok_bulk[32 * 5 + 1] =
    "+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n"
    "+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n"
    "+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n"
    "+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n+OK\r\n";

/* Validation failed before any writes. Filter valid SETs in order so they
 * commit in one batch while preserving each connection's reply sequence. */
static void worker_retry_sets(CbtreeDB *db, WorkerBatch *wb) {
    CbtreeStatus status[WB_CAP];
    CbtreeStats stats;
    size_t count = 0;
    CbtreeStatus st = cbtree_stats(db, &stats);
    if (st != CBTREE_OK) {
        for (size_t i = 0; i < wb->cnt; i++) dbuf_append_err(&wb->conns[i]->wbuf, cbtree_status_str(st));
        return;
    }
    size_t max_key = cbtree_max_key_size(stats.page_size);
    for (size_t i = 0; i < wb->cnt; i++) {
        /* Both parsers return slices of rbuf. Unlike RESP bulk strings,
         * inline values can exceed validate_kv()'s limit with a large --max-buf. */
        if (wb->klens[i] == 0) status[i] = CBTREE_ERR_KEY_EMPTY;
        else if (wb->klens[i] > max_key) status[i] = CBTREE_ERR_KEY_TOO_LARGE;
        else if (wb->vlens[i] > 0x3FFFFFFFU) status[i] = CBTREE_ERR_VALUE_TOO_LARGE;
        else {
            status[i] = CBTREE_OK;
            wb->keys[count] = wb->keys[i];
            wb->klens[count] = wb->klens[i];
            wb->vals[count] = wb->vals[i];
            wb->vlens[count] = wb->vlens[i];
            count++;
        }
    }
    if (count) st = cbtree_put_batch(db, wb->keys, wb->klens, wb->vals, wb->vlens, count);
    for (size_t i = 0; i < wb->cnt; i++) {
        DynBuf *out = &wb->conns[i]->wbuf;
        CbtreeStatus result = status[i] == CBTREE_OK ? st : status[i];
        if (result == CBTREE_OK) dbuf_append_str(out, "+OK\r\n");
        else dbuf_append_err(out, cbtree_status_str(result));
    }
}

static void worker_batch_flush(CbtreeDB *db, WorkerBatch *wb) {
    worker_get_flush(db, wb);
    if (wb->cnt == 0) return;
    CbtreeStatus st = cbtree_put_batch(db, wb->keys, wb->klens, wb->vals, wb->vlens, wb->cnt);
    if (st == CBTREE_OK) {
        size_t i = 0;
        while (i < wb->cnt) {
            Conn *c = wb->conns[i];
            size_t j = i + 1;
            while (j < wb->cnt && wb->conns[j] == c) j++;
            size_t run = j - i;
            if (dbuf_reserve(&c->wbuf, run * 5)) {
                uint8_t *dst = c->wbuf.data + c->wbuf.len;
                c->wbuf.len += run * 5;
                while (run >= 32) {
                    memcpy(dst, g_ok_bulk, 32 * 5);
                    dst += 32 * 5;
                    run -= 32;
                }
                if (run > 0) memcpy(dst, g_ok_bulk, run * 5);
            }
            i = j;
        }
    } else if (wb->cnt > 1 &&
               (st == CBTREE_ERR_KEY_EMPTY || st == CBTREE_ERR_KEY_TOO_LARGE ||
                st == CBTREE_ERR_VALUE_TOO_LARGE)) {
        worker_retry_sets(db, wb);
    } else {
        const char *emsg = cbtree_status_str(st);
        for (size_t i = 0; i < wb->cnt; i++) {
            dbuf_append_err(&wb->conns[i]->wbuf, emsg);
        }
    }
    wb->cnt = 0;
}

/* Inline parser for one RESP bulk string "$<len>\r\n<bytes>\r\n".
 * Returns pointer past trailing \r\n on success, NULL if incomplete or malformed (caller falls back). */
static inline const uint8_t *fast_parse_bulk(const uint8_t *p, const uint8_t *end,
                                             const uint8_t **out_ptr, size_t *out_len) {
    if (p + 4 > end || *p != '$') return NULL;
    p++;
    if (*p < '0' || *p > '9') return NULL;
    size_t blen = (size_t)(*p++ - '0');
    while (p < end && *p >= '0' && *p <= '9') {
        blen = blen * 10 + (size_t)(*p++ - '0');
        if (blen > 64U * 1024U * 1024U) return NULL;
    }
    if (p + 2 > end || p[0] != '\r' || p[1] != '\n') return NULL;
    p += 2;
    if ((size_t)(end - p) < blen + 2) return NULL;
    if (p[blen] != '\r' || p[blen + 1] != '\n') return NULL;
    *out_ptr = p;
    *out_len = blen;
    return p + blen + 2;
}

static void conn_free(Conn *c) {
    if (!c) return;
    atomic_fetch_sub_explicit(&g_active_clients, 1, memory_order_relaxed);
    if (c->fd >= 0) close(c->fd);
    free(c->rbuf.data);
    free(c->wbuf.data);
    free(c);
}

static int set_nonblocking(int fd) {
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0) return -1;
    return fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

static int create_reuseport_listener(const char *host, int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
    set_nonblocking(fd);

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        close(fd);
        return -1;
    }
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 1024) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

/* Parses all complete pipelined RESP commands in c->rbuf, coalescing SETs into worker-wide batch! */
/* Fast path for the dominant frame `*2\r\n$3\r\nGET\r\n$<len>\r\n<key>\r\n` (any case of GET).
 * Returns bytes consumed and the key slice, or 0 when the frame is not exactly that (or incomplete):
 * the general parser then decides. */
static inline size_t parse_get_fast(const uint8_t *p, size_t len, const uint8_t **key, size_t *klen) {
    if (len < 18 || memcmp(p, "*2\r\n$3\r\n", 8) != 0) return 0;
    if ((p[8] | 0x20) != 'g' || (p[9] | 0x20) != 'e' || (p[10] | 0x20) != 't') return 0;
    if (p[11] != '\r' || p[12] != '\n' || p[13] != '$') return 0;
    size_t i = 14, kl = 0;
    while (i < len && p[i] >= '0' && p[i] <= '9' && i < 14 + 9) kl = kl * 10 + (size_t)(p[i++] - '0');
    if (i == 14 || i + 2 > len || p[i] != '\r' || p[i + 1] != '\n') return 0;
    i += 2;
    if (len - i < kl + 2 || p[i + kl] != '\r' || p[i + kl + 1] != '\n') return 0;
    *key = p + i;
    *klen = kl;
    return i + kl + 2;
}

static void process_conn_buffer(CbtreeDB *db, Conn *c, WorkerBatch *wb) {
    const uint8_t *base = c->rbuf.data;
    const uint8_t *end = base + c->rbuf.len;
    size_t pos = c->rpos;
    while (pos < c->rbuf.len) {
        const uint8_t *p = base + pos;
        if (c->authed) {
            const uint8_t *fkey;
            size_t fklen;
            size_t fn = parse_get_fast(p, (size_t)(end - p), &fkey, &fklen);
            if (fn > 0) {
                pos += fn;
                if (wb->cnt > 0) worker_batch_flush(db, wb);
                wb->gkeys[wb->gcnt] = fkey;
                wb->gklens[wb->gcnt] = fklen;
                wb->gconns[wb->gcnt] = c;
                wb->gcnt++;
                if (wb->gcnt == WB_CAP) worker_get_flush(db, wb);
                continue;
            }
            /* Fast path for pipelined SET (*3\r\n$3\r\nSET\r\n...): avoids 32 KiB RespCmd frame & 4x memchr. */
            if (p + 13 <= end && memcmp(p, "*3\r\n$3\r\n", 8) == 0 &&
                (p[8] | 0x20) == 's' && (p[9] | 0x20) == 'e' && (p[10] | 0x20) == 't' &&
                p[11] == '\r' && p[12] == '\n') {
                const uint8_t *kp = NULL, *vp = NULL;
                size_t kl = 0, vl = 0;
                const uint8_t *q = fast_parse_bulk(p + 13, end, &kp, &kl);
                if (q) q = fast_parse_bulk(q, end, &vp, &vl);
                if (q) {
                    pos = (size_t)(q - base);
                    if (wb->gcnt > 0) worker_get_flush(db, wb);
                    wb->keys[wb->cnt] = kp;
                    wb->klens[wb->cnt] = kl;
                    wb->vals[wb->cnt] = vp;
                    wb->vlens[wb->cnt] = vl;
                    wb->conns[wb->cnt] = c;
                    wb->cnt++;
                    if (wb->cnt == WB_CAP) worker_batch_flush(db, wb);
                    continue;
                }
            }
        }
        RespCmd cmd;
        ssize_t n = parse_resp_cmd(p, (size_t)(end - p), &cmd);
        if (n == 0) break; /* Need more bytes */
        if (n < 0) {
            worker_batch_flush(db, wb);
            dbuf_append_err(&c->wbuf, "protocol error");
            c->closing = true;
            pos = c->rbuf.len;
            break;
        }
        pos += (size_t)n;

        if (cmd.argc >= 1 && cmd_eq(cmd.args[0].ptr, cmd.args[0].len, "AUTH")) {
            if (wb->cnt > 0 || wb->gcnt > 0) worker_batch_flush(db, wb);
            if (cmd.argc != 2 && cmd.argc != 3) {
                dbuf_append_err(&c->wbuf, "wrong number of arguments for 'auth'");
            } else if (!g_requirepass) {
                dbuf_append_err(&c->wbuf, "Client sent AUTH, but no password is set");
            } else {
                const RespArg *pw = (cmd.argc == 3) ? &cmd.args[2] : &cmd.args[1];
                if (ct_password_match(pw->ptr, pw->len)) {
                    c->authed = true;
                    dbuf_append_str(&c->wbuf, "+OK\r\n");
                } else {
                    dbuf_append_str(&c->wbuf, "-WRONGPASS invalid username-password pair or user is disabled.\r\n");
                }
            }
            continue;
        }

        if (!c->authed) {
            if (wb->cnt > 0 || wb->gcnt > 0) worker_batch_flush(db, wb);
            if (cmd.argc >= 1 && cmd_eq(cmd.args[0].ptr, cmd.args[0].len, "QUIT")) {
                dbuf_append_str(&c->wbuf, "+OK\r\n");
                c->closing = true;
                break;
            }
            if (cmd.argc >= 5 && cmd_eq(cmd.args[0].ptr, cmd.args[0].len, "HELLO")) {
                bool ok = false;
                for (int ai = 2; ai + 2 < cmd.argc; ai++) {
                    if (cmd_eq(cmd.args[ai].ptr, cmd.args[ai].len, "AUTH")) {
                        ok = ct_password_match(cmd.args[ai + 2].ptr, cmd.args[ai + 2].len);
                        break;
                    }
                }
                if (ok) {
                    c->authed = true;
                    dbuf_append_str(&c->wbuf, "*4\r\n$6\r\nserver\r\n$6\r\ncbtree\r\n$5\r\nproto\r\n:2\r\n");
                } else {
                    dbuf_append_str(&c->wbuf, "-WRONGPASS invalid username-password pair or user is disabled.\r\n");
                }
                continue;
            }
            dbuf_append_str(&c->wbuf, "-NOAUTH Authentication required.\r\n");
            continue;
        }

        /* Coalesce consecutive `GET key` commands across pipelines & connections into one interleaved
         * batch lookup. Pending SETs are committed first, so a GET still sees every earlier SET. */
        if (cmd.argc == 2 && cmd_eq(cmd.args[0].ptr, cmd.args[0].len, "GET")) {
            if (wb->cnt > 0) worker_batch_flush(db, wb);
            wb->gkeys[wb->gcnt] = cmd.args[1].ptr;
            wb->gklens[wb->gcnt] = cmd.args[1].len;
            wb->gconns[wb->gcnt] = c;
            wb->gcnt++;
            if (wb->gcnt == WB_CAP) worker_get_flush(db, wb);
            continue;
        }

        /* Coalesce consecutive `SET key val` commands across pipelines & connections into cbtree_put_batch! */
        if (cmd.argc == 3 && cmd_eq(cmd.args[0].ptr, cmd.args[0].len, "SET")) {
            /* Pending GETs must read before this SET applies. */
            if (wb->gcnt > 0) worker_get_flush(db, wb);
            wb->keys[wb->cnt] = cmd.args[1].ptr;
            wb->klens[wb->cnt] = cmd.args[1].len;
            wb->vals[wb->cnt] = cmd.args[2].ptr;
            wb->vlens[wb->cnt] = cmd.args[2].len;
            wb->conns[wb->cnt] = c;
            wb->cnt++;
            if (wb->cnt == WB_CAP) {
                worker_batch_flush(db, wb);
            }
            continue;
        }

        /* Flush pending GETs/SETs before executing any other command to preserve strict reply order. */
        if (wb->cnt > 0 || wb->gcnt > 0) {
            worker_batch_flush(db, wb);
        }

        if (!exec_resp_cmd(db, &cmd, &c->wbuf)) {
            c->closing = true;
            break;
        }
    }
    c->rpos = pos;
}

static void conn_compact_rbuf(Conn *c) {
    if (c->rpos == 0) return;
    if (c->rpos < c->rbuf.len) {
        memmove(c->rbuf.data, c->rbuf.data + c->rpos, c->rbuf.len - c->rpos);
        c->rbuf.len -= c->rpos;
    } else {
        c->rbuf.len = 0;
    }
    c->rpos = 0;
}

static bool flush_conn_write(Conn *c) {
    while (c->woff < c->wbuf.len) {
        ssize_t n = write(c->fd, c->wbuf.data + c->woff, c->wbuf.len - c->woff);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return true;
            return false;
        }
        if (n == 0) return false;
        c->woff += (size_t)n;
    }
    c->wbuf.len = 0;
    c->woff = 0;
    return true;
}

typedef struct {
    CbtreeDB *db;
    const char *host;
    int port;
    int worker_id;
    bool use_logical_single;
} WorkerArg;

static void *worker_loop(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    int lfd = create_reuseport_listener(wa->host, wa->port);
    if (lfd < 0) {
        fprintf(stderr, "worker %d: failed to listen on %s:%d: %s\n",
                wa->worker_id, wa->host, wa->port, strerror(errno));
        return NULL;
    }

    int epfd = epoll_create1(0);
    if (epfd < 0) {
        close(lfd);
        return NULL;
    }

    struct epoll_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.events = EPOLLIN;
    ev.data.ptr = NULL; /* NULL data.ptr marks the listener fd */
    epoll_ctl(epfd, EPOLL_CTL_ADD, lfd, &ev);

    struct epoll_event events[MAX_EVENTS];
    int idle_spins = 0;
    Conn *conns_head = NULL;
    while (!atomic_load_explicit(&g_stop, memory_order_acquire)) {
        /* Adaptive brief busy-poll (eliminates kernel wakeup latency on P=1 workloads). */
        int timeout_ms = (idle_spins < 64) ? 0 : 50;
        int nfds = epoll_wait(epfd, events, MAX_EVENTS, timeout_ms);
        if (nfds < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (nfds == 0) {
            if (idle_spins < 64) idle_spins++;
            continue;
        }
        idle_spins = 0;
        Conn *active[MAX_EVENTS];
        int nactive = 0;

        /* Phase 1: Accept new connections & drain all EPOLLIN sockets into their rbufs. */
        for (int i = 0; i < nfds; i++) {
            if (events[i].data.ptr == NULL) {
                for (;;) {
                    int cfd = accept(lfd, NULL, NULL);
                    if (cfd < 0) {
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        break;
                    }
                    int cur = atomic_load_explicit(&g_active_clients, memory_order_relaxed);
                    if (cur >= g_maxclients) {
                        static const char err_mc[] = "-ERR max number of clients reached\r\n";
                        ssize_t wr = write(cfd, err_mc, sizeof(err_mc) - 1);
                        (void)wr;
                        close(cfd);
                        continue;
                    }
                    int one = 1;
                    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    set_nonblocking(cfd);

                    Conn *c = calloc(1, sizeof(Conn));
                    if (!c) { close(cfd); continue; }
                    c->fd = cfd;
                    c->authed = (g_requirepass == NULL);
                    atomic_fetch_add_explicit(&g_active_clients, 1, memory_order_relaxed);
                    struct epoll_event cev;
                    memset(&cev, 0, sizeof(cev));
                    cev.events = EPOLLIN;
                    cev.data.ptr = c;
                    if (epoll_ctl(epfd, EPOLL_CTL_ADD, cfd, &cev) != 0) {
                        conn_free(c);
                    } else {
                        c->next = conns_head;
                        if (conns_head) conns_head->prev = c;
                        conns_head = c;
                    }
                }
                continue;
            }

            Conn *c = (Conn *)events[i].data.ptr;
            uint32_t e = events[i].events;
            if (e & (EPOLLERR | EPOLLHUP)) {
                c->dead = true;
            } else if (e & EPOLLIN) {
                for (;;) {
                    if (c->rbuf.len + 8192 > g_max_buf_bytes || !dbuf_reserve(&c->rbuf, 8192)) {
                        c->dead = true;
                        break;
                    }
                    size_t avail = c->rbuf.cap - c->rbuf.len;
                    ssize_t nr = read(c->fd, c->rbuf.data + c->rbuf.len, avail);
                    if (nr < 0) {
                        if (errno == EINTR) continue;
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        c->dead = true;
                        break;
                    }
                    if (nr == 0) { c->dead = true; break; }
                    c->rbuf.len += (size_t)nr;
                    if ((size_t)nr < avail) break;
                }
            }
            active[nactive++] = c;
        }

        /* Phase 2: Parse & execute commands, coalescing SETs across ALL ready connections! */
        WorkerBatch wb;
        wb.cnt = 0;
        wb.gcnt = 0;
        for (int i = 0; i < nactive; i++) {
            Conn *c = active[i];
            if (!c->dead && c->rbuf.len > 0) {
                process_conn_buffer(wa->db, c, &wb);
            }
        }
        worker_batch_flush(wa->db, &wb);

        /* Phase 3: Compact rbufs, flush wbufs, update EPOLLOUT on transition, reap dead conns. */
        for (int i = 0; i < nactive; i++) {
            Conn *c = active[i];
            if (!c->dead) {
                conn_compact_rbuf(c);
                if (c->woff < c->wbuf.len) {
                    if (!flush_conn_write(c)) c->dead = true;
                }
                if (!c->dead && (c->wbuf.len - c->woff) > g_max_buf_bytes) {
                    c->dead = true; /* disconnect slow consumer before OOM */
                }
                if (!c->dead && c->closing && c->woff == c->wbuf.len) {
                    c->dead = true;
                }
                if (!c->dead) {
                    bool need_out = (c->woff < c->wbuf.len);
                    if (need_out != c->want_out) {
                        c->want_out = need_out;
                        struct epoll_event mev;
                        memset(&mev, 0, sizeof(mev));
                        mev.events = EPOLLIN | (need_out ? EPOLLOUT : 0);
                        mev.data.ptr = c;
                        epoll_ctl(epfd, EPOLL_CTL_MOD, c->fd, &mev);
                    }
                }
            }
            if (c->dead) {
                epoll_ctl(epfd, EPOLL_CTL_DEL, c->fd, NULL);
                if (c->prev) c->prev->next = c->next;
                else conns_head = c->next;
                if (c->next) c->next->prev = c->prev;
                conn_free(c);
            }
        }
    }

    while (conns_head) {
        Conn *nxt = conns_head->next;
        epoll_ctl(epfd, EPOLL_CTL_DEL, conns_head->fd, NULL);
        conn_free(conns_head);
        conns_head = nxt;
    }

    close(epfd);
    close(lfd);
    return NULL;
}

static void print_usage(void) {
    puts("cbtree-redis — Multi-threaded Redis (RESP2) server powered by libcbtree\n\n"
         "Usage: cbtree-redis [options]\n"
         "  --host <ip>               Bind address (default 127.0.0.1)\n"
         "  --port <port>             Listen port (default 6379)\n"
         "  --db <path>               Database file path (default cbtree_redis.db)\n"
         "  --threads <N>             Number of epoll SO_REUSEPORT workers (default 8)\n"
         "  --page-size <bytes>       Page size for new DB (default 4096)\n"
         "  --cache-size <pages>      LRU cache capacity in pages (default 16384)\n"
         "  --wal-prealloc <MB>       Preallocate WAL in MB for fast NVMe sync (default 16)\n"
         "  --requirepass <password>  Require AUTH password before commands\n"
         "  --maxclients <N>          Max concurrent client connections (default 10000)\n"
         "  --max-buf <MB>            Per-connection rbuf/wbuf limit in MB (default 64)\n"
         "  --no-sync                 Disable fsync on commit (unsafe on power loss)\n"
         "  -h, --help                Show this help");
}

static void redis_log_cb(CbtreeLogLevel level, const char *msg, void *ud) {
    (void)ud;
    const char *tag = level == CBTREE_LOG_ERROR ? "ERROR" : (level == CBTREE_LOG_WARN ? "WARN" : "INFO");
    fprintf(stderr, "[cbtree %s] %s\n", tag, msg);
}

int main(int argc, char **argv) {
    const char *host = "127.0.0.1";
    int port = 6379;
    const char *db_path = "cbtree_redis.db";
    int nthreads = 8;
    CbtreeOptions opts = {
        .page_size = 4096,
        .cache_size = 16384,
        .auto_checkpoint_frames = 20000,
        .wal_prealloc_bytes = 16U * 1024U * 1024U,
        .disable_sync = false,
        .log_fn = redis_log_cb,
    };

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--db") == 0 && i + 1 < argc) db_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--page-size") == 0 && i + 1 < argc) opts.page_size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--cache-size") == 0 && i + 1 < argc) opts.cache_size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--wal-prealloc") == 0 && i + 1 < argc) opts.wal_prealloc_bytes = (uint32_t)atoi(argv[++i]) * 1024U * 1024U;
        else if (strcmp(argv[i], "--requirepass") == 0 && i + 1 < argc) {
            g_requirepass = argv[++i];
            g_requirepass_len = strlen(g_requirepass);
        } else if (strcmp(argv[i], "--maxclients") == 0 && i + 1 < argc) {
            g_maxclients = atoi(argv[++i]);
            if (g_maxclients < 1) g_maxclients = 1;
        } else if (strcmp(argv[i], "--max-buf") == 0 && i + 1 < argc) {
            int mb = atoi(argv[++i]);
            if (mb < 1) mb = 1;
            g_max_buf_bytes = (size_t)mb * 1024U * 1024U;
        } else if (strcmp(argv[i], "--no-sync") == 0) opts.disable_sync = true;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(); return 0; }
        else { fprintf(stderr, "Unknown option: %s\n", argv[i]); print_usage(); return 2; }
    }
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 32) nthreads = 32;

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    CbtreeDB *db = NULL;
    CbtreeStatus st = cbtree_open(db_path, &opts, &db);
    if (st != CBTREE_OK) {
        fprintf(stderr, "Failed to open DB '%s': %s\n", db_path, cbtree_status_str(st));
        return 1;
    }

    printf("cbtree-redis v%s listening on %s:%d | db=%s | workers=%d | page=%uB | cache=%u pages | sync=%s | auth=%s\n",
           cbtree_version(), host, port, db_path, nthreads, opts.page_size, opts.cache_size,
           opts.disable_sync ? "off" : "on", g_requirepass ? "on" : "off");
    fflush(stdout);

    pthread_t workers[32];
    WorkerArg wargs[32];
    int created = 0;
    for (int i = 0; i < nthreads; i++) {
        wargs[i] = (WorkerArg){
            .db = db, .host = host, .port = port, .worker_id = i,
            .use_logical_single = opts.disable_sync,
        };
        if (pthread_create(&workers[i], NULL, worker_loop, &wargs[i]) != 0) {
            fprintf(stderr, "Failed to create worker %d\n", i);
            atomic_store(&g_stop, 1);
            break;
        }
        created++;
    }
    for (int i = 0; i < created; i++) {
        pthread_join(workers[i], NULL);
    }

    printf("\nShutting down cbtree-redis gracefully...\n");
    CbtreeMetrics mt;
    if (cbtree_metrics(db, &mt) == CBTREE_OK) {
        printf("Final metrics: wal_syncs=%llu ckpts=%llu (bg=%llu) misses=%llu evictions=%llu poisoned=%d\n",
               (unsigned long long)mt.wal_sync_count, (unsigned long long)mt.ckpt_count,
               (unsigned long long)mt.ckpt_bg_count, (unsigned long long)mt.cache_misses,
               (unsigned long long)mt.cache_evictions, mt.wal_poisoned ? 1 : 0);
    }
    CbtreeStatus cst = cbtree_close(db);
    if (cst != CBTREE_OK) {
        fprintf(stderr, "Error closing DB: %s\n", cbtree_status_str(cst));
        return 1;
    }
    return 0;
}
