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
 *   Connection: AUTH, HELLO (RESP2), PING, ECHO, QUIT, SELECT, CLIENT, COMMAND
 *   Strings:    GET, SET [NX|XX|IFEQ v|IFNE v] [GET], MGET, MSET, DEL, UNLINK, EXISTS, TYPE,
 *               INCR, DECR, INCRBY
 *   Hashes:     HSET, HMSET, HSETNX, HGET, HMGET, HGETALL, HKEYS, HVALS, HLEN, HEXISTS, HDEL
 *   Transactions: MULTI, EXEC, DISCARD, WATCH, UNWATCH (EXEC runs as one cbtree transaction)
 *   Keyspace & admin: KEYS <prefix>*, RANGE, DBSIZE, INFO, SAVE, BGSAVE, CHECKPOINT, VERIFY
 *   Tooling stubs: CONFIG GET, SLOWLOG, LATENCY (empty replies)
 *
 * Not supported: key expiry (SET EX/PX is rejected, not ignored), Lua, lists, sets, sorted sets,
 * streams, pub/sub, RESP3. WATCH compares values, not modifications: a key that is changed and then
 * changed back before EXEC does not abort the transaction.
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

static _Atomic int g_stop = 0;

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

/* ==================== Key Space: Strings, Hashes & Transactions ==================== */

static void dbuf_append_array_hdr(DynBuf *b, size_t n) {
    char hdr[32];
    int hl = snprintf(hdr, sizeof(hdr), "*%zu\r\n", n);
    dbuf_append(b, hdr, (size_t)hl);
}

static void dbuf_append_nil(DynBuf *b) { dbuf_append(b, "$-1\r\n", 5); }

static void dbuf_append_wrongtype(DynBuf *b) {
    dbuf_append_str(b, "-WRONGTYPE Operation against a key holding the wrong kind of value\r\n");
}

/* Reads and writes either directly on the DB (lock-free reads, auto-commit writes) or inside one
 * explicit cbtree transaction, which holds the DB's single write lock until commit: everything a
 * command or a MULTI/EXEC block does through a transactional Kv is atomic and serializable. */
typedef struct {
    CbtreeDB *db;
    CbtreeTx *tx;
} Kv;

static CbtreeStatus kv_get(Kv *kv, const void *k, size_t kl, uint8_t **v, size_t *vl) {
    *v = NULL;
    *vl = 0;
    return kv->tx ? cbtree_tx_get(kv->tx, k, kl, v, vl) : cbtree_get(kv->db, k, kl, v, vl);
}

static CbtreeStatus kv_put(Kv *kv, const void *k, size_t kl, const void *v, size_t vl) {
    return kv->tx ? cbtree_tx_put(kv->tx, k, kl, v, vl) : cbtree_put(kv->db, k, kl, v, vl);
}

static CbtreeStatus kv_del(Kv *kv, const void *k, size_t kl, bool *deleted) {
    return kv->tx ? cbtree_tx_delete(kv->tx, k, kl, deleted) : cbtree_delete(kv->db, k, kl, deleted);
}

static CbtreeStatus kv_pscan(Kv *kv, const void *p, size_t pl, size_t limit, CbtreeScanCallback cb, void *ud) {
    return kv->tx ? cbtree_tx_prefix_scan(kv->tx, p, pl, limit, cb, ud)
                  : cbtree_prefix_scan(kv->db, p, pl, limit, cb, ud);
}

/* 1 = present, 0 = absent, <0 = -(CbtreeStatus) on error. */
static int kv_exists(Kv *kv, const void *k, size_t kl) {
    if (!kv->tx) {
        bool ex = false;
        CbtreeStatus st = cbtree_exists(kv->db, k, kl, &ex);
        return st == CBTREE_OK ? (ex ? 1 : 0) : -(int)st;
    }
    uint8_t *v = NULL;
    size_t vl = 0;
    CbtreeStatus st = kv_get(kv, k, kl, &v, &vl);
    free(v);
    if (st == CBTREE_OK) return 1;
    return st == CBTREE_ERR_NOT_FOUND ? 0 : -(int)st;
}

/*
 * Hash encoding: every field is its own B+Tree entry under a reserved key space,
 *     0xFF 'H' <escaped name> 0x00 0x01 <field>
 * where the name escapes each 0x00 byte as 0x00 0xFF. All fields of one hash are therefore one
 * contiguous, order-preserving key range (HGETALL = one prefix scan), and a name prefix is a key
 * prefix too (KEYS). String keys may not start with 0xFF, so the two spaces never collide.
 */
#define HKEY_MAX 2048
#define HKEY_TAG0 0xFFu
#define HKEY_TAG1 'H'

static inline bool key_reserved(const uint8_t *k, size_t kl) { return kl > 0 && k[0] == HKEY_TAG0; }

static size_t hkey_prefix(uint8_t *dst, const uint8_t *name, size_t nl, bool terminate) {
    size_t o = 0;
    dst[o++] = HKEY_TAG0;
    dst[o++] = HKEY_TAG1;
    for (size_t i = 0; i < nl; i++) {
        if (o + 4 > HKEY_MAX) return 0;
        if (name[i] == 0) {
            dst[o++] = 0;
            dst[o++] = 0xFF;
        } else {
            dst[o++] = name[i];
        }
    }
    if (terminate) {
        dst[o++] = 0;
        dst[o++] = 1;
    }
    return o;
}

static size_t hkey_field(uint8_t *dst, const uint8_t *name, size_t nl, const uint8_t *f, size_t fl) {
    size_t o = hkey_prefix(dst, name, nl, true);
    if (o == 0 || o + fl > HKEY_MAX) return 0;
    memcpy(dst + o, f, fl);
    return o + fl;
}

/* Decodes the hash name of an encoded field key into `out`; false if `k` is not one. */
static bool hkey_decode_name(const uint8_t *k, size_t kl, DynBuf *out) {
    out->len = 0;
    if (kl < 4 || k[0] != HKEY_TAG0 || k[1] != HKEY_TAG1) return false;
    for (size_t i = 2; i + 1 < kl; i++) {
        if (k[i] != 0) {
            dbuf_append(out, &k[i], 1);
        } else if (k[i + 1] == 0xFF) {
            uint8_t z = 0;
            dbuf_append(out, &z, 1);
            i++;
        } else {
            return k[i + 1] == 1;
        }
    }
    return false;
}

/* KEYS: string keys first (stopping at the reserved space), then each hash name once. */
typedef struct {
    DynBuf items;
    DynBuf last;
    bool have_last;
    size_t count;
    size_t limit;
} KeysCtx;

static bool keys_string_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)v;
    (void)vl;
    KeysCtx *c = (KeysCtx *)ud;
    if (key_reserved(k, kl)) return false;
    dbuf_append_bulk(&c->items, k, kl);
    return ++c->count < c->limit;
}

static bool keys_hash_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)v;
    (void)vl;
    KeysCtx *c = (KeysCtx *)ud;
    DynBuf name = {0};
    if (!hkey_decode_name(k, kl, &name)) {
        free(name.data);
        return true;
    }
    bool same = c->have_last && name.len == c->last.len && (name.len == 0 || memcmp(name.data, c->last.data, name.len) == 0);
    if (!same) {
        dbuf_append_bulk(&c->items, name.data, name.len);
        c->last.len = 0;
        dbuf_append(&c->last, name.data, name.len);
        c->have_last = true;
        c->count++;
    }
    free(name.data);
    return c->count < c->limit;
}

/* Collects the fields of one hash (prefix-stripped) as RESP bulks, or counts them. */
typedef struct {
    DynBuf items;
    size_t skip;
    size_t count;
    bool fields, vals;
} HashScan;

static bool hash_scan_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    HashScan *h = (HashScan *)ud;
    if (h->fields) dbuf_append_bulk(&h->items, k + h->skip, kl - h->skip);
    if (h->vals) dbuf_append_bulk(&h->items, v, vl);
    h->count++;
    return true;
}

/* Collects whole keys ([u32 len][bytes]...) so they can be deleted after the scan. */
typedef struct {
    DynBuf keys;
    size_t count;
} KeyList;

static bool keylist_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    (void)v;
    (void)vl;
    KeyList *l = (KeyList *)ud;
    uint32_t n = (uint32_t)kl;
    dbuf_append(&l->keys, &n, sizeof(n));
    dbuf_append(&l->keys, k, kl);
    l->count++;
    return true;
}

/* 1 = the hash has at least one field, 0 = none, <0 = -(CbtreeStatus). */
static int hash_exists(Kv *kv, const uint8_t *name, size_t nl) {
    uint8_t hp[HKEY_MAX];
    size_t hpl = hkey_prefix(hp, name, nl, true);
    if (hpl == 0) return 0;
    HashScan h = {.skip = hpl};
    CbtreeStatus st = kv_pscan(kv, hp, hpl, 1, hash_scan_cb, &h);
    return st == CBTREE_OK ? (h.count > 0 ? 1 : 0) : -(int)st;
}

/* Deletes every field of a hash. */
static CbtreeStatus hash_delete_all(Kv *kv, const uint8_t *name, size_t nl, bool *removed) {
    *removed = false;
    uint8_t hp[HKEY_MAX];
    size_t hpl = hkey_prefix(hp, name, nl, true);
    if (hpl == 0) return CBTREE_OK;
    KeyList l = {0};
    CbtreeStatus st = kv_pscan(kv, hp, hpl, 0, keylist_cb, &l);
    for (size_t off = 0; st == CBTREE_OK && off < l.keys.len;) {
        uint32_t n;
        memcpy(&n, l.keys.data + off, sizeof(n));
        off += sizeof(n);
        bool d = false;
        st = kv_del(kv, l.keys.data + off, n, &d);
        if (d) *removed = true;
        off += n;
    }
    free(l.keys.data);
    return st;
}

/* WATCH: a 64-bit FNV-1a digest of everything stored under a name (string value and hash fields). */
static inline uint64_t fnv_mix(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static bool digest_cb(const uint8_t *k, size_t kl, const uint8_t *v, size_t vl, void *ud) {
    uint64_t *h = (uint64_t *)ud;
    uint64_t lens[2] = {kl, vl};
    *h = fnv_mix(*h, lens, sizeof(lens));
    *h = fnv_mix(*h, k, kl);
    *h = fnv_mix(*h, v, vl);
    return true;
}

static CbtreeStatus key_digest(Kv *kv, const uint8_t *k, size_t kl, uint64_t *out) {
    uint64_t h = 0xcbf29ce484222325ULL;
    uint8_t *v = NULL;
    size_t vl = 0;
    CbtreeStatus st = kl > 0 ? kv_get(kv, k, kl, &v, &vl) : CBTREE_ERR_NOT_FOUND;
    if (st == CBTREE_OK) {
        h = fnv_mix(h, "s", 1);
        h = fnv_mix(h, &vl, sizeof(vl));
        h = fnv_mix(h, v, vl);
        free(v);
    } else if (st == CBTREE_ERR_NOT_FOUND) {
        h = fnv_mix(h, "n", 1);
    } else {
        return st;
    }
    uint8_t hp[HKEY_MAX];
    size_t hpl = hkey_prefix(hp, k, kl, true);
    if (hpl > 0) {
        st = kv_pscan(kv, hp, hpl, 0, digest_cb, &h);
        if (st != CBTREE_OK) return st;
    }
    *out = h;
    return CBTREE_OK;
}

/* Executes a non-data command (admin, scans, introspection) and appends its reply to `out`.
 * Returns false on QUIT. */
static bool exec_basic_cmd(CbtreeDB *db, const RespCmd *c, DynBuf *out) {
    if (c->argc == 0) return true;
    const uint8_t *name = c->args[0].ptr;
    size_t nlen = c->args[0].len;

    if (cmd_eq(name, nlen, "KEYS")) {
        /* Only `*` and `<prefix>*` patterns: a B+Tree prefix scan. Lists string keys, then hash names. */
        const uint8_t *pfx = NULL;
        size_t pfx_len = 0;
        if (c->argc >= 2) {
            pfx = c->args[1].ptr;
            pfx_len = c->args[1].len;
            if (pfx_len > 0 && pfx[pfx_len - 1] == '*') pfx_len--;
        }
        KeysCtx kc = {.limit = 10000};
        CbtreeStatus st = cbtree_prefix_scan(db, pfx, pfx_len, 0, keys_string_cb, &kc);
        uint8_t hp[HKEY_MAX];
        size_t hpl = hkey_prefix(hp, pfx, pfx_len, false);
        if (st == CBTREE_OK && hpl > 0 && kc.count < kc.limit) {
            st = cbtree_prefix_scan(db, hp, hpl, 0, keys_hash_cb, &kc);
        }
        free(kc.last.data);
        if (st != CBTREE_OK) {
            free(kc.items.data);
            dbuf_append_err(out, cbtree_status_str(st));
            return true;
        }
        dbuf_append_array_hdr(out, kc.count);
        dbuf_append(out, kc.items.data, kc.items.len);
        free(kc.items.data);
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
        if (cbtree_stats(db, &st) != CBTREE_OK) { dbuf_append_err(out, "stats failed"); return true; }
        char info[1024];
        int il = snprintf(info, sizeof(info),
                          "# Server\r\n"
                          "engine:cbtree\r\n"
                          "page_size:%u\r\n"
                          "# Keyspace\r\n"
                          "entries:%llu\r\n"
                          "tree_height:%d\r\n"
                          "pages_total:%llu\r\n"
                          "pages_free:%llu\r\n"
                          "cache_entries:%u\r\n"
                          "cache_capacity:%u\r\n"
                          "# Persistence\r\n"
                          "last_lsn:%llu\r\n"
                          "checkpoint_lsn:%llu\r\n"
                          "checkpoint_epoch:%llu\r\n"
                          "db_bytes:%lld\r\n"
                          "wal_bytes:%lld\r\n"
                          "wal_pending_frames:%u\r\n",
                          st.page_size,
                          (unsigned long long)st.entry_count,
                          st.tree_height,
                          (unsigned long long)st.page_count,
                          (unsigned long long)st.free_page_count,
                          st.cache_entries,
                          st.cache_capacity,
                          (unsigned long long)st.last_lsn,
                          (unsigned long long)st.checkpoint_lsn,
                          (unsigned long long)st.checkpoint_epoch,
                          (long long)st.db_file_bytes,
                          (long long)st.wal_file_bytes,
                          st.wal_frames);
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

    /* Introspection that Redis tooling (e.g. redis_exporter) polls: answered empty instead of failing. */
    if (cmd_eq(name, nlen, "CONFIG")) {
        if (c->argc >= 2 && cmd_eq(c->args[1].ptr, c->args[1].len, "GET")) dbuf_append_str(out, "*0\r\n");
        else dbuf_append_err(out, "CONFIG SET/REWRITE/RESETSTAT are not supported");
        return true;
    }
    if (cmd_eq(name, nlen, "SLOWLOG")) {
        if (c->argc >= 2 && cmd_eq(c->args[1].ptr, c->args[1].len, "LEN")) dbuf_append_str(out, ":0\r\n");
        else if (c->argc >= 2 && cmd_eq(c->args[1].ptr, c->args[1].len, "RESET")) dbuf_append_str(out, "+OK\r\n");
        else dbuf_append_str(out, "*0\r\n");
        return true;
    }
    if (cmd_eq(name, nlen, "LATENCY")) {
        if (c->argc >= 2 && cmd_eq(c->args[1].ptr, c->args[1].len, "RESET")) dbuf_append_str(out, ":0\r\n");
        else dbuf_append_str(out, "*0\r\n");
        return true;
    }

    if (cmd_eq(name, nlen, "COMMAND")) {
        dbuf_append_str(out, "*0\r\n");
        return true;
    }

    if (cmd_eq(name, nlen, "CLIENT") || cmd_eq(name, nlen, "SELECT")) {
        dbuf_append_str(out, "+OK\r\n");
        return true;
    }

    if (cmd_eq(name, nlen, "QUIT")) {
        dbuf_append_str(out, "+OK\r\n");
        return false;
    }

    dbuf_append_err(out, "unknown command");
    return true;
}

/* ==================== Data Commands (strings & hashes, transactional) ==================== */

typedef enum { DC_NONE = 0, DC_READ, DC_WRITE } DataKind;

/* Which commands the data executor serves; `*plain` marks writes that are atomic on their own
 * (a single put or one put_batch) and need no explicit transaction outside MULTI. */
static DataKind data_cmd_kind(const RespCmd *c, bool *plain) {
    const uint8_t *n = c->args[0].ptr;
    size_t l = c->args[0].len;
    *plain = false;
    if (cmd_eq(n, l, "GET") || cmd_eq(n, l, "MGET") || cmd_eq(n, l, "EXISTS") || cmd_eq(n, l, "TYPE") ||
        cmd_eq(n, l, "HGET") || cmd_eq(n, l, "HMGET") || cmd_eq(n, l, "HGETALL") || cmd_eq(n, l, "HLEN") ||
        cmd_eq(n, l, "HEXISTS") || cmd_eq(n, l, "HKEYS") || cmd_eq(n, l, "HVALS")) {
        return DC_READ;
    }
    if (cmd_eq(n, l, "SET")) {
        *plain = (c->argc == 3);
        return DC_WRITE;
    }
    if (cmd_eq(n, l, "MSET")) {
        *plain = true;
        return DC_WRITE;
    }
    if (cmd_eq(n, l, "DEL") || cmd_eq(n, l, "UNLINK") || cmd_eq(n, l, "INCR") || cmd_eq(n, l, "DECR") ||
        cmd_eq(n, l, "INCRBY") || cmd_eq(n, l, "HSET") || cmd_eq(n, l, "HMSET") || cmd_eq(n, l, "HSETNX") ||
        cmd_eq(n, l, "HDEL")) {
        return DC_WRITE;
    }
    return DC_NONE;
}

static void reply_status_err(DynBuf *out, CbtreeStatus st) { dbuf_append_err(out, cbtree_status_str(st)); }

static void reply_reserved(DynBuf *out) {
    dbuf_append_err(out, "keys starting with byte 0xFF are reserved by cbtree-redis");
}

static void reply_get(Kv *kv, const RespArg *key, DynBuf *out) {
    uint8_t *v = NULL;
    size_t vl = 0;
    CbtreeStatus st = kv_get(kv, key->ptr, key->len, &v, &vl);
    if (st == CBTREE_OK) dbuf_append_bulk(out, v, vl);
    else if (st == CBTREE_ERR_NOT_FOUND) dbuf_append_nil(out);
    else reply_status_err(out, st);
    free(v);
}

#define HKEY_OR_ERR(buf, outlen, name, field)                                                \
    size_t outlen = hkey_field(buf, (name)->ptr, (name)->len, (field)->ptr, (field)->len);   \
    if (outlen == 0) { dbuf_append_err(out, "hash name or field too large"); return; }

/* SET key value [NX | XX | IFEQ v | IFNE v] [GET]. Key expiry is not supported, and saying so
 * beats silently ignoring EX/PX (a lock taken with SET NX PX would never expire). */
static void cmd_set(Kv *kv, const RespCmd *c, DynBuf *out) {
    if (c->argc < 3) { dbuf_append_err(out, "wrong number of arguments for 'set'"); return; }
    const RespArg *k = &c->args[1], *val = &c->args[2], *cmp = NULL;
    bool nx = false, xx = false, ifeq = false, ifne = false, getold = false;
    for (int i = 3; i < c->argc; i++) {
        const RespArg *o = &c->args[i];
        if (cmd_eq(o->ptr, o->len, "NX")) nx = true;
        else if (cmd_eq(o->ptr, o->len, "XX")) xx = true;
        else if (cmd_eq(o->ptr, o->len, "GET")) getold = true;
        else if ((cmd_eq(o->ptr, o->len, "IFEQ") || cmd_eq(o->ptr, o->len, "IFNE")) && i + 1 < c->argc) {
            if (cmd_eq(o->ptr, o->len, "IFEQ")) ifeq = true; else ifne = true;
            cmp = &c->args[++i];
        } else if (cmd_eq(o->ptr, o->len, "EX") || cmd_eq(o->ptr, o->len, "PX") || cmd_eq(o->ptr, o->len, "EXAT") ||
                   cmd_eq(o->ptr, o->len, "PXAT") || cmd_eq(o->ptr, o->len, "KEEPTTL")) {
            dbuf_append_err(out, "key expiry (EX/PX/EXAT/PXAT/KEEPTTL) is not supported by cbtree-redis");
            return;
        } else {
            dbuf_append_err(out, "syntax error");
            return;
        }
    }
    if ((int)nx + (int)xx + (int)ifeq + (int)ifne > 1) { dbuf_append_err(out, "syntax error"); return; }
    if (key_reserved(k->ptr, k->len)) { reply_reserved(out); return; }
    if (!nx && !xx && !ifeq && !ifne && !getold) {
        CbtreeStatus st = kv_put(kv, k->ptr, k->len, val->ptr, val->len);
        if (st == CBTREE_OK) dbuf_append_str(out, "+OK\r\n");
        else reply_status_err(out, st);
        return;
    }
    uint8_t *cur = NULL;
    size_t cl = 0;
    CbtreeStatus st = kv_get(kv, k->ptr, k->len, &cur, &cl);
    if (st != CBTREE_OK && st != CBTREE_ERR_NOT_FOUND) { reply_status_err(out, st); return; }
    bool exists = (st == CBTREE_OK);
    bool equal = exists && cmp && cl == cmp->len && (cl == 0 || memcmp(cur, cmp->ptr, cl) == 0);
    bool apply = nx ? !exists : xx ? exists : ifeq ? equal : ifne ? !equal : true;
    if (apply) {
        st = kv_put(kv, k->ptr, k->len, val->ptr, val->len);
        if (st != CBTREE_OK) { free(cur); reply_status_err(out, st); return; }
    }
    if (getold) {
        if (exists) dbuf_append_bulk(out, cur, cl);
        else dbuf_append_nil(out);
    } else if (apply) {
        dbuf_append_str(out, "+OK\r\n");
    } else {
        dbuf_append_nil(out);
    }
    free(cur);
}

static void cmd_incrby(Kv *kv, const RespCmd *c, int64_t delta, DynBuf *out) {
    const RespArg *k = &c->args[1];
    if (key_reserved(k->ptr, k->len)) { reply_reserved(out); return; }
    uint8_t *cur = NULL;
    size_t cl = 0;
    int64_t v = 0;
    CbtreeStatus st = kv_get(kv, k->ptr, k->len, &cur, &cl);
    if (st == CBTREE_OK) {
        bool ok = parse_int64_slice(cur, cl, &v);
        free(cur);
        if (!ok) { dbuf_append_err(out, "value is not an integer or out of range"); return; }
    } else if (st != CBTREE_ERR_NOT_FOUND) {
        reply_status_err(out, st);
        return;
    }
    if (__builtin_add_overflow(v, delta, &v)) { dbuf_append_err(out, "increment or decrement would overflow"); return; }
    char nb[32];
    int nl = snprintf(nb, sizeof(nb), "%lld", (long long)v);
    st = kv_put(kv, k->ptr, k->len, nb, (size_t)nl);
    if (st == CBTREE_OK) dbuf_append_int(out, v);
    else reply_status_err(out, st);
}

static void cmd_hset(Kv *kv, const RespCmd *c, bool nx, bool hmset, DynBuf *out) {
    if (c->argc < 4 || (nx ? c->argc != 4 : (c->argc % 2) != 0)) {
        dbuf_append_err(out, nx ? "wrong number of arguments for 'hsetnx'" : "wrong number of arguments for 'hset'");
        return;
    }
    const RespArg *name = &c->args[1];
    int ex = kv_exists(kv, name->ptr, name->len);
    if (ex < 0) { reply_status_err(out, (CbtreeStatus)-ex); return; }
    if (ex > 0) { dbuf_append_wrongtype(out); return; }
    int64_t added = 0;
    for (int i = 2; i + 1 < c->argc; i += 2) {
        uint8_t fk[HKEY_MAX];
        HKEY_OR_ERR(fk, fkl, name, &c->args[i]);
        int had = kv_exists(kv, fk, fkl);
        if (had < 0) { reply_status_err(out, (CbtreeStatus)-had); return; }
        if (nx && had) { dbuf_append_int(out, 0); return; }
        CbtreeStatus st = kv_put(kv, fk, fkl, c->args[i + 1].ptr, c->args[i + 1].len);
        if (st != CBTREE_OK) { reply_status_err(out, st); return; }
        if (!had) added++;
    }
    if (hmset) dbuf_append_str(out, "+OK\r\n");
    else dbuf_append_int(out, added);
}

static void cmd_hscan(Kv *kv, const RespArg *name, bool fields, bool vals, bool count_only, DynBuf *out) {
    uint8_t hp[HKEY_MAX];
    size_t hpl = hkey_prefix(hp, name->ptr, name->len, true);
    if (hpl == 0) { dbuf_append_err(out, "hash name too large"); return; }
    HashScan h = {.skip = hpl, .fields = fields && !count_only, .vals = vals && !count_only};
    CbtreeStatus st = kv_pscan(kv, hp, hpl, 0, hash_scan_cb, &h);
    if (st != CBTREE_OK) {
        reply_status_err(out, st);
    } else if (count_only) {
        dbuf_append_int(out, (int64_t)h.count);
    } else {
        dbuf_append_array_hdr(out, h.count * ((fields ? 1 : 0) + (vals ? 1 : 0)));
        dbuf_append(out, h.items.data, h.items.len);
    }
    free(h.items.data);
}

/* Executes one string/hash command through `kv` and appends its reply. */
static void exec_data_cmd(Kv *kv, const RespCmd *c, DynBuf *out) {
    const uint8_t *n = c->args[0].ptr;
    size_t l = c->args[0].len;

    if (cmd_eq(n, l, "GET")) {
        if (c->argc != 2) dbuf_append_err(out, "wrong number of arguments for 'get'");
        else reply_get(kv, &c->args[1], out);
        return;
    }
    if (cmd_eq(n, l, "SET")) { cmd_set(kv, c, out); return; }
    if (cmd_eq(n, l, "MGET")) {
        if (c->argc < 2) { dbuf_append_err(out, "wrong number of arguments for 'mget'"); return; }
        dbuf_append_array_hdr(out, (size_t)(c->argc - 1));
        for (int i = 1; i < c->argc; i++) reply_get(kv, &c->args[i], out);
        return;
    }
    if (cmd_eq(n, l, "MSET")) {
        if (c->argc < 3 || ((c->argc - 1) % 2) != 0) { dbuf_append_err(out, "wrong number of arguments for 'mset'"); return; }
        for (int i = 1; i < c->argc; i += 2) {
            if (key_reserved(c->args[i].ptr, c->args[i].len)) { reply_reserved(out); return; }
        }
        CbtreeStatus st = CBTREE_OK;
        if (kv->tx) {
            for (int i = 1; i < c->argc && st == CBTREE_OK; i += 2) {
                st = kv_put(kv, c->args[i].ptr, c->args[i].len, c->args[i + 1].ptr, c->args[i + 1].len);
            }
        } else {
            size_t pairs = (size_t)(c->argc - 1) / 2;
            const void *kp[MAX_ARGS / 2], *vp[MAX_ARGS / 2];
            size_t kl[MAX_ARGS / 2], vl[MAX_ARGS / 2];
            for (size_t i = 0; i < pairs; i++) {
                kp[i] = c->args[1 + i * 2].ptr;
                kl[i] = c->args[1 + i * 2].len;
                vp[i] = c->args[2 + i * 2].ptr;
                vl[i] = c->args[2 + i * 2].len;
            }
            st = cbtree_put_batch(kv->db, kp, kl, vp, vl, pairs);
        }
        if (st == CBTREE_OK) dbuf_append_str(out, "+OK\r\n");
        else reply_status_err(out, st);
        return;
    }
    if (cmd_eq(n, l, "DEL") || cmd_eq(n, l, "UNLINK")) {
        if (c->argc < 2) { dbuf_append_err(out, "wrong number of arguments for 'del'"); return; }
        int64_t removed = 0;
        for (int i = 1; i < c->argc; i++) {
            bool ds = false, dh = false;
            CbtreeStatus st = key_reserved(c->args[i].ptr, c->args[i].len)
                                  ? CBTREE_OK : kv_del(kv, c->args[i].ptr, c->args[i].len, &ds);
            if (st == CBTREE_OK) st = hash_delete_all(kv, c->args[i].ptr, c->args[i].len, &dh);
            if (st != CBTREE_OK) { reply_status_err(out, st); return; }
            if (ds || dh) removed++;
        }
        dbuf_append_int(out, removed);
        return;
    }
    if (cmd_eq(n, l, "EXISTS")) {
        if (c->argc < 2) { dbuf_append_err(out, "wrong number of arguments for 'exists'"); return; }
        int64_t found = 0;
        for (int i = 1; i < c->argc; i++) {
            int e = key_reserved(c->args[i].ptr, c->args[i].len) ? 0 : kv_exists(kv, c->args[i].ptr, c->args[i].len);
            if (e == 0) e = hash_exists(kv, c->args[i].ptr, c->args[i].len);
            if (e < 0) { reply_status_err(out, (CbtreeStatus)-e); return; }
            found += e;
        }
        dbuf_append_int(out, found);
        return;
    }
    if (cmd_eq(n, l, "TYPE")) {
        if (c->argc != 2) { dbuf_append_err(out, "wrong number of arguments for 'type'"); return; }
        int e = key_reserved(c->args[1].ptr, c->args[1].len) ? 0 : kv_exists(kv, c->args[1].ptr, c->args[1].len);
        int h = e == 0 ? hash_exists(kv, c->args[1].ptr, c->args[1].len) : 0;
        if (e < 0 || h < 0) reply_status_err(out, (CbtreeStatus)-(e < 0 ? e : h));
        else dbuf_append_str(out, e > 0 ? "+string\r\n" : h > 0 ? "+hash\r\n" : "+none\r\n");
        return;
    }
    if (cmd_eq(n, l, "INCR") || cmd_eq(n, l, "DECR")) {
        if (c->argc != 2) { dbuf_append_err(out, "wrong number of arguments"); return; }
        cmd_incrby(kv, c, cmd_eq(n, l, "INCR") ? 1 : -1, out);
        return;
    }
    if (cmd_eq(n, l, "INCRBY")) {
        int64_t d = 0;
        if (c->argc != 3 || !parse_int64_slice(c->args[2].ptr, c->args[2].len, &d)) {
            dbuf_append_err(out, "value is not an integer or out of range");
            return;
        }
        cmd_incrby(kv, c, d, out);
        return;
    }
    if (cmd_eq(n, l, "HSET")) { cmd_hset(kv, c, false, false, out); return; }
    if (cmd_eq(n, l, "HMSET")) { cmd_hset(kv, c, false, true, out); return; }
    if (cmd_eq(n, l, "HSETNX")) { cmd_hset(kv, c, true, false, out); return; }
    if (cmd_eq(n, l, "HGET") || cmd_eq(n, l, "HEXISTS")) {
        if (c->argc != 3) { dbuf_append_err(out, "wrong number of arguments"); return; }
        uint8_t fk[HKEY_MAX];
        HKEY_OR_ERR(fk, fkl, &c->args[1], &c->args[2]);
        if (cmd_eq(n, l, "HGET")) {
            reply_get(kv, &(RespArg){.ptr = fk, .len = fkl}, out);
        } else {
            int e = kv_exists(kv, fk, fkl);
            if (e < 0) reply_status_err(out, (CbtreeStatus)-e);
            else dbuf_append_int(out, e);
        }
        return;
    }
    if (cmd_eq(n, l, "HMGET")) {
        if (c->argc < 3) { dbuf_append_err(out, "wrong number of arguments for 'hmget'"); return; }
        DynBuf tmp = {0};
        for (int i = 2; i < c->argc; i++) {
            uint8_t fk[HKEY_MAX];
            size_t fkl = hkey_field(fk, c->args[1].ptr, c->args[1].len, c->args[i].ptr, c->args[i].len);
            if (fkl == 0) dbuf_append_nil(&tmp);
            else reply_get(kv, &(RespArg){.ptr = fk, .len = fkl}, &tmp);
        }
        dbuf_append_array_hdr(out, (size_t)(c->argc - 2));
        dbuf_append(out, tmp.data, tmp.len);
        free(tmp.data);
        return;
    }
    if (cmd_eq(n, l, "HGETALL") || cmd_eq(n, l, "HKEYS") || cmd_eq(n, l, "HVALS") || cmd_eq(n, l, "HLEN")) {
        if (c->argc != 2) { dbuf_append_err(out, "wrong number of arguments"); return; }
        bool all = cmd_eq(n, l, "HGETALL");
        cmd_hscan(kv, &c->args[1], all || cmd_eq(n, l, "HKEYS"), all || cmd_eq(n, l, "HVALS"), cmd_eq(n, l, "HLEN"), out);
        return;
    }
    if (cmd_eq(n, l, "HDEL")) {
        if (c->argc < 3) { dbuf_append_err(out, "wrong number of arguments for 'hdel'"); return; }
        int64_t removed = 0;
        for (int i = 2; i < c->argc; i++) {
            uint8_t fk[HKEY_MAX];
            size_t fkl = hkey_field(fk, c->args[1].ptr, c->args[1].len, c->args[i].ptr, c->args[i].len);
            if (fkl == 0) continue;
            bool d = false;
            CbtreeStatus st = kv_del(kv, fk, fkl, &d);
            if (st != CBTREE_OK) { reply_status_err(out, st); return; }
            if (d) removed++;
        }
        dbuf_append_int(out, removed);
        return;
    }
    dbuf_append_err(out, "unknown command");
}

/* Runs one write command in its own transaction: its reply is sent only if the commit succeeds. */
static void exec_data_in_tx(CbtreeDB *db, const RespCmd *c, DynBuf *out) {
    CbtreeTx *tx = NULL;
    CbtreeStatus st = cbtree_begin(db, &tx);
    if (st != CBTREE_OK) { reply_status_err(out, st); return; }
    DynBuf tmp = {0};
    Kv kv = {.db = db, .tx = tx};
    exec_data_cmd(&kv, c, &tmp);
    st = cbtree_tx_commit(tx);
    if (st == CBTREE_OK) dbuf_append(out, tmp.data, tmp.len);
    else reply_status_err(out, st);
    free(tmp.data);
}

/* ==================== Per-Connection & Epoll Worker Loop ==================== */

static const uint8_t *g_requirepass = NULL; /* NULL: no AUTH needed */
static size_t g_requirepass_len = 0;

#define MAX_WATCH 64
#define MAX_MULTI_BYTES (64U * 1024U * 1024U)

typedef struct {
    uint8_t *key;
    size_t len;
    uint64_t digest;
} Watch;

typedef struct {
    int fd;
    DynBuf rbuf;
    size_t rpos;
    DynBuf wbuf;
    size_t woff;
    bool want_out;
    bool closing;
    bool dead;
    bool authed;
    /* MULTI: raw frames queued for EXEC; multi_err is set by a command refused while queuing. */
    bool in_multi;
    bool multi_err;
    DynBuf mq;
    size_t mq_count;
    Watch *watches; /* MAX_WATCH slots, allocated on first WATCH */
    size_t nwatch;
} Conn;

static void conn_unwatch(Conn *c) {
    for (size_t i = 0; i < c->nwatch; i++) free(c->watches[i].key);
    c->nwatch = 0;
}

static void conn_free_watches(Conn *c) {
    conn_unwatch(c);
    free(c->watches);
    c->watches = NULL;
}

static void conn_reset_multi(Conn *c) {
    c->in_multi = false;
    c->multi_err = false;
    c->mq.len = 0;
    c->mq_count = 0;
    conn_unwatch(c);
}

/* Constant-time password check; `user` (AUTH user pass) must be "default". */
static bool auth_check(const RespArg *user, const RespArg *pass) {
    if (user && !(user->len == 7 && memcmp(user->ptr, "default", 7) == 0)) return false;
    size_t n = pass->len > g_requirepass_len ? pass->len : g_requirepass_len;
    unsigned diff = (unsigned)(pass->len != g_requirepass_len);
    for (size_t i = 0; i < n; i++) {
        uint8_t a = i < pass->len ? pass->ptr[i] : 0;
        uint8_t b = i < g_requirepass_len ? g_requirepass[i] : 0;
        diff |= (unsigned)(a ^ b);
    }
    return diff == 0;
}

static void reply_auth(Conn *c, const RespArg *user, const RespArg *pass, DynBuf *out, bool *ok) {
    *ok = false;
    if (!g_requirepass) {
        dbuf_append_err(out, "AUTH <password> called without any password configured for the default user. "
                             "Are you sure your configuration is correct?");
    } else if (auth_check(user, pass)) {
        c->authed = true;
        *ok = true;
    } else {
        dbuf_append_str(out, "-WRONGPASS invalid username-password pair or user is disabled.\r\n");
    }
}

/* EXEC: one cbtree transaction validates the WATCHed keys, then runs every queued command. */
static void exec_multi(CbtreeDB *db, Conn *c, DynBuf *out) {
    if (c->multi_err) {
        conn_reset_multi(c);
        dbuf_append_str(out, "-EXECABORT Transaction discarded because of previous errors.\r\n");
        return;
    }
    CbtreeTx *tx = NULL;
    CbtreeStatus st = cbtree_begin(db, &tx);
    if (st != CBTREE_OK) {
        conn_reset_multi(c);
        reply_status_err(out, st);
        return;
    }
    Kv kv = {.db = db, .tx = tx};
    for (size_t i = 0; i < c->nwatch; i++) {
        uint64_t d = 0;
        st = key_digest(&kv, c->watches[i].key, c->watches[i].len, &d);
        if (st != CBTREE_OK || d != c->watches[i].digest) {
            cbtree_tx_rollback(tx);
            conn_reset_multi(c);
            if (st != CBTREE_OK) reply_status_err(out, st);
            else dbuf_append_str(out, "*-1\r\n"); /* a watched key changed: aborted */
            return;
        }
    }
    RespCmd *qc = malloc(sizeof(RespCmd));
    if (!qc) {
        cbtree_tx_rollback(tx);
        conn_reset_multi(c);
        dbuf_append_err(out, "out of memory");
        return;
    }
    DynBuf tmp = {0};
    size_t done = 0;
    for (size_t off = 0; off < c->mq.len;) {
        ssize_t n = parse_resp_cmd(c->mq.data + off, c->mq.len - off, qc);
        if (n <= 0) break;
        off += (size_t)n;
        bool plain;
        if (data_cmd_kind(qc, &plain) != DC_NONE) exec_data_cmd(&kv, qc, &tmp);
        else exec_basic_cmd(db, qc, &tmp); /* PING / ECHO */
        done++;
    }
    free(qc);
    st = cbtree_tx_commit(tx);
    if (st == CBTREE_OK) {
        dbuf_append_array_hdr(out, done);
        dbuf_append(out, tmp.data, tmp.len);
    } else {
        reply_status_err(out, st);
    }
    free(tmp.data);
    conn_reset_multi(c);
}

/* Executes one command for connection `c` (`raw` is its frame, queued verbatim inside MULTI).
 * Returns false on QUIT. */
static bool exec_conn_cmd(CbtreeDB *db, Conn *c, const RespCmd *cmd, const uint8_t *raw, size_t raw_len, DynBuf *out) {
    if (cmd->argc == 0) return true;
    const uint8_t *n = cmd->args[0].ptr;
    size_t l = cmd->args[0].len;

    if (cmd_eq(n, l, "QUIT")) {
        dbuf_append_str(out, "+OK\r\n");
        return false;
    }
    if (cmd_eq(n, l, "AUTH")) {
        if (cmd->argc != 2 && cmd->argc != 3) { dbuf_append_err(out, "wrong number of arguments for 'auth'"); return true; }
        bool ok;
        reply_auth(c, cmd->argc == 3 ? &cmd->args[1] : NULL, &cmd->args[cmd->argc - 1], out, &ok);
        if (ok) dbuf_append_str(out, "+OK\r\n");
        return true;
    }
    if (cmd_eq(n, l, "HELLO")) {
        /* HELLO [2 [AUTH user pass] [SETNAME name]]: RESP2 only. */
        if (cmd->argc >= 2 && !(cmd->args[1].len == 1 && cmd->args[1].ptr[0] == '2')) {
            dbuf_append_str(out, "-NOPROTO sorry, this protocol version is not supported.\r\n");
            return true;
        }
        for (int i = 2; i < cmd->argc; i++) {
            if (cmd_eq(cmd->args[i].ptr, cmd->args[i].len, "AUTH") && i + 2 < cmd->argc) {
                bool ok;
                reply_auth(c, &cmd->args[i + 1], &cmd->args[i + 2], out, &ok);
                if (!ok) return true;
                i += 2;
            } else if (cmd_eq(cmd->args[i].ptr, cmd->args[i].len, "SETNAME") && i + 1 < cmd->argc) {
                i += 1;
            } else {
                dbuf_append_err(out, "syntax error in HELLO option");
                return true;
            }
        }
        if (!c->authed) {
            dbuf_append_str(out, "-NOAUTH HELLO must be called with the client already authenticated, otherwise the HELLO <proto> AUTH <user> <pass> option can be used to authenticate the client and select the RESP protocol version at the same time\r\n");
            return true;
        }
        dbuf_append_str(out, "*4\r\n$6\r\nserver\r\n$6\r\ncbtree\r\n$5\r\nproto\r\n:2\r\n");
        return true;
    }
    if (!c->authed) {
        dbuf_append_str(out, "-NOAUTH Authentication required.\r\n");
        return true;
    }

    if (cmd_eq(n, l, "MULTI")) {
        if (c->in_multi) { dbuf_append_err(out, "MULTI calls can not be nested"); return true; }
        c->in_multi = true;
        c->multi_err = false;
        c->mq.len = 0;
        c->mq_count = 0;
        dbuf_append_str(out, "+OK\r\n");
        return true;
    }
    if (cmd_eq(n, l, "EXEC")) {
        if (!c->in_multi) dbuf_append_err(out, "EXEC without MULTI");
        else exec_multi(db, c, out);
        return true;
    }
    if (cmd_eq(n, l, "DISCARD")) {
        if (!c->in_multi) { dbuf_append_err(out, "DISCARD without MULTI"); return true; }
        conn_reset_multi(c);
        dbuf_append_str(out, "+OK\r\n");
        return true;
    }
    if (cmd_eq(n, l, "WATCH")) {
        if (c->in_multi) { dbuf_append_err(out, "WATCH inside MULTI is not allowed"); return true; }
        if (cmd->argc < 2) { dbuf_append_err(out, "wrong number of arguments for 'watch'"); return true; }
        if (c->nwatch + (size_t)(cmd->argc - 1) > MAX_WATCH) { dbuf_append_err(out, "too many watched keys"); return true; }
        if (!c->watches && !(c->watches = calloc(MAX_WATCH, sizeof(Watch)))) {
            dbuf_append_err(out, "out of memory");
            return true;
        }
        Kv kv = {.db = db, .tx = NULL};
        for (int i = 1; i < cmd->argc; i++) {
            uint64_t d = 0;
            CbtreeStatus st = key_digest(&kv, cmd->args[i].ptr, cmd->args[i].len, &d);
            if (st != CBTREE_OK) { reply_status_err(out, st); return true; }
            uint8_t *k = malloc(cmd->args[i].len ? cmd->args[i].len : 1);
            if (!k) { dbuf_append_err(out, "out of memory"); return true; }
            memcpy(k, cmd->args[i].ptr, cmd->args[i].len);
            c->watches[c->nwatch++] = (Watch){.key = k, .len = cmd->args[i].len, .digest = d};
        }
        dbuf_append_str(out, "+OK\r\n");
        return true;
    }
    if (cmd_eq(n, l, "UNWATCH")) {
        conn_unwatch(c);
        dbuf_append_str(out, "+OK\r\n");
        return true;
    }

    bool plain = false;
    DataKind kind = data_cmd_kind(cmd, &plain);
    if (c->in_multi) {
        if (kind == DC_NONE && !cmd_eq(n, l, "PING") && !cmd_eq(n, l, "ECHO")) {
            c->multi_err = true;
            dbuf_append_err(out, "command not supported inside MULTI");
        } else if (c->mq.len + raw_len > MAX_MULTI_BYTES) {
            c->multi_err = true;
            dbuf_append_err(out, "MULTI queue too large");
        } else {
            dbuf_append(&c->mq, raw, raw_len);
            c->mq_count++;
            dbuf_append_str(out, "+QUEUED\r\n");
        }
        return true;
    }
    if (kind == DC_WRITE && !plain) {
        exec_data_in_tx(db, cmd, out);
        return true;
    }
    if (kind != DC_NONE) {
        Kv kv = {.db = db, .tx = NULL};
        exec_data_cmd(&kv, cmd, out);
        return true;
    }
    return exec_basic_cmd(db, cmd, out);
}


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
    if (c->fd >= 0) close(c->fd);
    free(c->rbuf.data);
    free(c->wbuf.data);
    free(c->mq.data);
    conn_free_watches(c);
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
        const uint8_t *fkey;
        size_t fklen;
        /* Batching fast paths only for authenticated connections outside MULTI. */
        const bool plain = c->authed && !c->in_multi;
        size_t fn = plain ? parse_get_fast(p, (size_t)(end - p), &fkey, &fklen) : 0;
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
        if (plain && p + 13 <= end && memcmp(p, "*3\r\n$3\r\n", 8) == 0 &&
            (p[8] | 0x20) == 's' && (p[9] | 0x20) == 'e' && (p[10] | 0x20) == 't' &&
            p[11] == '\r' && p[12] == '\n') {
            const uint8_t *kp = NULL, *vp = NULL;
            size_t kl = 0, vl = 0;
            const uint8_t *q = fast_parse_bulk(p + 13, end, &kp, &kl);
            if (q) q = fast_parse_bulk(q, end, &vp, &vl);
            if (q && !key_reserved(kp, kl)) {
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

        /* Coalesce consecutive `GET key` commands across pipelines & connections into one interleaved
         * batch lookup. Pending SETs are committed first, so a GET still sees every earlier SET. */
        if (plain && cmd.argc == 2 && cmd_eq(cmd.args[0].ptr, cmd.args[0].len, "GET")) {
            if (wb->cnt > 0) worker_batch_flush(db, wb);
            wb->gkeys[wb->gcnt] = cmd.args[1].ptr;
            wb->gklens[wb->gcnt] = cmd.args[1].len;
            wb->gconns[wb->gcnt] = c;
            wb->gcnt++;
            if (wb->gcnt == WB_CAP) worker_get_flush(db, wb);
            continue;
        }

        /* Coalesce consecutive `SET key val` commands across pipelines & connections into cbtree_put_batch! */
        if (plain && cmd.argc == 3 && cmd_eq(cmd.args[0].ptr, cmd.args[0].len, "SET") &&
            !key_reserved(cmd.args[1].ptr, cmd.args[1].len)) {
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

        if (!exec_conn_cmd(db, c, &cmd, p, (size_t)n, &c->wbuf)) {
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
                    int one = 1;
                    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    set_nonblocking(cfd);

                    Conn *c = calloc(1, sizeof(Conn));
                    if (!c) { close(cfd); continue; }
                    c->fd = cfd;
                    c->authed = (g_requirepass == NULL);
                    struct epoll_event cev;
                    memset(&cev, 0, sizeof(cev));
                    cev.events = EPOLLIN;
                    cev.data.ptr = c;
                    if (epoll_ctl(epfd, EPOLL_CTL_ADD, cfd, &cev) != 0) {
                        conn_free(c);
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
                    if (!dbuf_reserve(&c->rbuf, 8192)) { c->dead = true; break; }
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
                conn_free(c);
            }
        }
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
         "  --no-sync                 Disable fsync on commit (unsafe on power loss)\n"
         "  --requirepass <password>  Require AUTH (also: env CBTREE_REDIS_PASSWORD)\n"
         "  -h, --help                Show this help");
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
    };

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--db") == 0 && i + 1 < argc) db_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--page-size") == 0 && i + 1 < argc) opts.page_size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--cache-size") == 0 && i + 1 < argc) opts.cache_size = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--wal-prealloc") == 0 && i + 1 < argc) opts.wal_prealloc_bytes = (uint32_t)atoi(argv[++i]) * 1024U * 1024U;
        else if (strcmp(argv[i], "--no-sync") == 0) opts.disable_sync = true;
        else if (strcmp(argv[i], "--requirepass") == 0 && i + 1 < argc) g_requirepass = (const uint8_t *)argv[++i];
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(); return 0; }
        else { fprintf(stderr, "Unknown option: %s\n", argv[i]); print_usage(); return 2; }
    }
    if (!g_requirepass) {
        const char *env = getenv("CBTREE_REDIS_PASSWORD");
        if (env && env[0]) g_requirepass = (const uint8_t *)env;
    }
    if (g_requirepass && g_requirepass[0] == '\0') g_requirepass = NULL;
    if (g_requirepass) g_requirepass_len = strlen((const char *)g_requirepass);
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

    printf("cbtree-redis listening on %s:%d | db=%s | workers=%d | page=%uB | cache=%u pages | sync=%s\n",
           host, port, db_path, nthreads, opts.page_size, opts.cache_size,
           opts.disable_sync ? "off" : "on");
    printf("auth=%s\n", g_requirepass ? "required" : "off");
    fflush(stdout);

    pthread_t workers[32];
    WorkerArg wargs[32];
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
    }
    for (int i = 0; i < nthreads; i++) {
        pthread_join(workers[i], NULL);
    }

    printf("\nShutting down cbtree-redis gracefully...\n");
    cbtree_close(db);
    return 0;
}
