/*
 * fuzz_cbtree_decode.c — White-box libFuzzer harness for untrusted on-disk byte parsers:
 *   - bt_meta_decode()
 *   - page_verify_ex(), bt_node_decode_ex(), raw_leaf_find(), raw_internal_find_child(),
 *     bt_node_encode_state() round-trip
 *   - decode_wal_header(), bt_wal_recover() (both WALF physical and WALL logical frames)
 *   - pager_recover_doublewrite()
 *
 * Includes cbtree.c directly so internal static parsers are exercised at full speed with zero
 * runtime hooks added to production builds. When bit 0 of the selector byte is set, the harness
 * recomputes valid header/page/frame CRCs so libFuzzer bypasses the checksum barrier and reaches
 * deep structural bounds checks.
 *
 * Build & run (Clang):
 *   clang -std=c11 -g -O1 -pthread -fsanitize=fuzzer,address,undefined \
 *         -D_POSIX_C_SOURCE=200809L -I. examples/fuzz_cbtree_decode.c -o fuzz_cbtree_decode
 *   ./fuzz_cbtree_decode -max_total_time=15
 */

#include "cbtree.c"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint32_t pick_page_size(uint8_t sel) {
    static const uint32_t sizes[4] = {256U, 512U, 1024U, 4096U};
    return sizes[sel & 3U];
}

static void fuzz_meta(const uint8_t *data, size_t size, bool fix_crc) {
    uint8_t buf[256];
    size_t n = size < sizeof(buf) ? size : sizeof(buf);
    memset(buf, 0, sizeof(buf));
    if (n > 0) memcpy(buf, data, n);
    if (fix_crc && n >= CBTREE_META_LEGACY_SIZE) {
        memcpy(buf, META_MAGIC, 8);
        bt_put_u32(buf + 8, CBTREE_FORMAT_VERSION);
        bt_put_u32(buf + 80, cbtree_crc32(buf, 80));
        if (n >= CBTREE_META_ENCODED_SIZE && bt_get_u32(buf + 84) != 0) {
            bt_put_u32(buf + 88, cbtree_crc32(buf + 84, 4));
        }
    }
    BtMetaPage m;
    (void)bt_meta_decode(buf, n, &m);
}

static void fuzz_page_decode(const uint8_t *data, size_t size, uint32_t ps, bool fix_crc) {
    uint8_t page[4096];
    memset(page, 0, ps);
    size_t copy_n = size < ps ? size : ps;
    if (copy_n > 0) memcpy(page, data, copy_n);
    if (fix_crc) {
        bt_put_u32(page + 4, 0);
        uint32_t sum = page_checksum(page, ps);
        bt_put_u32(page + 4, sum);
    }

    uint32_t used = 0;
    bool ok = page_verify_ex(page, ps, &used);
    if (ok) {
        const uint8_t probe[8] = {'k', 'e', 'y', '0', '0', '0', '0', '1'};
        const uint8_t *val = NULL;
        uint16_t rvl = 0;
        if ((BtPageType)page[0] == CBTREE_PAGE_LEAF) {
            (void)raw_leaf_find(page, ps, probe, sizeof(probe), &val, &rvl);
        } else if ((BtPageType)page[0] == CBTREE_PAGE_INTERNAL) {
            CbtreePageID cid = 0;
            (void)raw_internal_find_child(page, ps, probe, sizeof(probe), &cid);
        }
    }

    BtNode *nd = NULL;
    if (bt_node_decode_ex(1, page, ps, 0, CBTREE_HEADROOM_ZERO, &nd) == CBTREE_OK && nd) {
        uint8_t reenc[4096];
        uint32_t ulen = 0;
        uint64_t state = 0;
        (void)bt_node_encode_state(nd, ps, reenc, &ulen, &state);
        bt_node_free(nd);
    }
}

static void fuzz_wal_recover(const uint8_t *data, size_t size, uint32_t ps, bool fix_crc) {
    char path[128];
    snprintf(path, sizeof(path), "/tmp/opencode/fuzz_wal_%ld.wal", (long)getpid());
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return;

    size_t cap = size < 16384 ? size : 16384;
    uint8_t buf[16384];
    if (cap > 0) memcpy(buf, data, cap);

    if (fix_crc && cap >= CBTREE_WAL_HEADER_SIZE) {
        uint64_t salt = bt_get_u64(buf + 16);
        uint32_t db_id = bt_get_u32(buf + 24);
        encode_wal_header(buf, ps, salt, db_id);
        /* Optionally stamp a valid first WALF or WALL header CRC to reach body parsing. */
        if (cap >= CBTREE_WAL_HEADER_SIZE + CBTREE_WAL_FRAME_HEADER_SIZE) {
            uint8_t *fh = buf + CBTREE_WAL_HEADER_SIZE;
            if ((data[0] & 2U) == 0) {
                bt_put_u32(fh + 0, CBTREE_WAL_FRAME_MAGIC);
                bt_put_u64(fh + 4, salt);
                bt_put_u32(fh + 40, ps);
                uint16_t enc_plen = bt_get_u16(fh + 38);
                uint32_t plen = (enc_plen == 0) ? ps : (uint32_t)enc_plen;
                if (plen <= ps && CBTREE_WAL_HEADER_SIZE + CBTREE_WAL_FRAME_HEADER_SIZE + plen <= cap) {
                    uint8_t *pay = fh + CBTREE_WAL_FRAME_HEADER_SIZE;
                    bt_put_u32(fh + 44, wal_frame_checksum(fh, pay, plen));
                }
            } else {
                bt_put_u32(fh + 0, CBTREE_WAL_LOGICAL_MAGIC);
                bt_put_u64(fh + 4, salt);
                uint32_t avail = (uint32_t)(cap - CBTREE_WAL_HEADER_SIZE - CBTREE_WAL_LOGICAL_HDR_SIZE);
                uint32_t plen = bt_get_u32(fh + 24);
                if (plen > avail) plen = avail;
                bt_put_u32(fh + 24, plen);
                uint32_t c = bt_crc32_init();
                c = bt_crc32_update(c, fh, 28);
                c = bt_crc32_update(c, fh + CBTREE_WAL_LOGICAL_HDR_SIZE, plen);
                bt_put_u32(fh + 28, bt_crc32_final(c));
            }
        }
    }

    if (cap > 0) (void)bt_pwrite_full(fd, buf, cap, 0);
    close(fd);

    BtWAL *w = NULL;
    if (bt_wal_open(path, true, &w) == CBTREE_OK && w) {
        bool has_hdr = false;
        (void)bt_wal_recover(w, 0, 0, &has_hdr);
        bt_wal_close(w);
    }
    unlink(path);
}

static void fuzz_doublewrite(const uint8_t *data, size_t size, uint32_t ps, bool fix_crc, bool read_only) {
    char db_path[128], dw_path[144];
    snprintf(db_path, sizeof(db_path), "/tmp/opencode/fuzz_dw_%ld.db", (long)getpid());
    snprintf(dw_path, sizeof(dw_path), "%s.dw", db_path);

    int dfd = open(db_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (dfd < 0) return;
    BtMetaPage m;
    memset(&m, 0, sizeof(m));
    m.version = CBTREE_FORMAT_VERSION;
    m.page_size = ps;
    m.page_count = 1;
    m.db_id = 0x12345678U;
    uint8_t mbuf[4096];
    bt_meta_encode(&m, ps, mbuf);
    (void)bt_pwrite_full(dfd, mbuf, ps, 0);

    size_t cap = size < 16384 ? size : 16384;
    uint8_t dw[16384];
    if (cap > 0) memcpy(dw, data, cap);

    if (fix_crc && cap >= 36U + 8U + ps) {
        size_t entry_sz = 8U + (size_t)ps;
        uint32_t max_cnt = (uint32_t)((cap - 36U) / entry_sz);
        if (max_cnt > 4) max_cnt = 4;
        if (max_cnt > 0) {
            size_t body_sz = (size_t)max_cnt * entry_sz;
            /* Clamp page IDs so the fuzzer never creates huge sparse files. */
            for (uint32_t i = 0; i < max_cnt; i++) {
                uint8_t *rec = dw + 32U + (size_t)i * entry_sz;
                uint64_t pid = bt_get_u64(rec) % 8ULL;
                bt_put_u64(rec, pid);
            }
            memcpy(dw, DW_MAGIC, 8);
            bt_put_u32(dw + 8, ps);
            bt_put_u32(dw + 12, max_cnt);
            bt_put_u64(dw + 16, 1); /* dw_epoch > db_meta.checkpoint_epoch (0) */
            bt_put_u32(dw + 24, m.db_id);
            bt_put_u32(dw + 28, cbtree_crc32(dw, 28));
            bt_put_u32(dw + 32U + body_sz, cbtree_crc32(dw + 32U, body_sz));
            cap = 32U + body_sz + 4U;
        }
    }

    int wfd = open(dw_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (wfd >= 0) {
        if (cap > 0) (void)bt_pwrite_full(wfd, dw, cap, 0);
        close(wfd);
    }

    BtPager fake;
    memset(&fake, 0, sizeof(fake));
    snprintf(fake.db_path, sizeof(fake.db_path), "%s", db_path);
    fake.db_fd = dfd;
    bool meta_synced;
    (void)pager_recover_doublewrite(&fake, read_only, &meta_synced);

    close(dfd);
    unlink(dw_path);
    unlink(db_path);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 2) return 0;
    uint8_t mode = data[0];
    uint32_t ps = pick_page_size(data[1]);
    bool fix_crc = (mode & 1U) != 0;
    const uint8_t *payload = data + 2;
    size_t plen = size - 2;

    switch ((mode >> 4) & 3U) {
        case 0:
            fuzz_meta(payload, plen, fix_crc);
            break;
        case 1:
            fuzz_page_decode(payload, plen, ps, fix_crc);
            break;
        case 2:
            fuzz_wal_recover(payload, plen, ps, fix_crc);
            break;
        default:
            fuzz_doublewrite(payload, plen, ps, fix_crc, (mode & 4U) != 0);
            break;
    }
    return 0;
}
