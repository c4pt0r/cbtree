# cbtree Production Operations & Runbook

This guide covers deploying, monitoring, backing up, compacting, and burn-in testing **`libcbtree`** and **`cbtree-redis`** in production.

---

## 1. Deployment & Filesystem Checklist

- **Supported filesystems:** Local POSIX filesystems with reliable `flock(2)`, `fdatasync(2)`, and atomic `rename(2)` semantics (`ext4`, `xfs`, `APFS`). **Do not** place database files on NFS, SMB/CIFS, or network FUSE mounts.
- **Keep all sidecar files together:** A database `<db>` uses up to four files in the same directory:
  - `<db>` (page file)
  - `<db>.wal` (active WAL)
  - `<db>.wal-old` (spare / frozen WAL for background checkpoints)
  - `<db>.dw` (transient doublewrite guard created only during checkpoints)
  - Never delete `<db>.wal`, `<db>.wal-old`, or `<db>.dw` while the database is open or after an unclean shutdown.
- **Path length limit:** `db_path` (after `realpath()` symlink resolution) must be `<= 507` bytes so `.wal-old` fits cleanly inside internal 520-byte buffers.
- **Durability configuration:**
  - Leave `disable_sync = false` in production (`cbtree_options_default()`).
  - Keep `wal_prealloc_bytes` at its `4 MiB` default (or set `16–64 MiB` for write-heavy NVMe workloads) to avoid ext4 `jbd2` `i_size` journal overhead on `fdatasync()`.
  - Keep `disable_background_checkpoint = false` unless single-writer inline checkpointing is explicitly desired.
- **Process locking:** `cbtree_open()` acquires an exclusive non-blocking `flock(LOCK_EX | LOCK_NB)` for read-write handles and `LOCK_SH | LOCK_NB` for `read_only` handles. Opening a second RW handle on the same inode returns `CBTREE_ERR_LOCKED`.

---

## 2. Monitoring & Alerting (`cbtree_metrics()` & `cbtree_last_error()`)

Poll `cbtree_metrics(db, &m)` and `cbtree_stats(db, &st)` periodically from a metrics/health thread:
- `cbtree_metrics()` is **wait-free** (reads atomic counters only; safe even while `cbtree_compact()` or `cbtree_checkpoint()` holds `write_mu`).
- `cbtree_stats()` acquires `write_mu` briefly to snapshot structural tree counters (`page_count`, `free_page_count`, `entry_count`, `tree_height`).
- Configure `CbtreeOptions.log_fn` and `log_user_data` to route fail-stop and background checkpoint errors directly to structured application logs.

### Recommended Alerts

| Metric / Signal | Condition | Severity | Action |
|---|---|---|---|
| `m.wal_poisoned` | `true` | **CRITICAL** | Handle entered fail-stop (`fsyncgate`) after a write/sync I/O error. Check `m.last_bg_errno` (`ENOSPC`, `EIO`), fix disk/storage, and reopen the handle cleanly to recover from last durable state. |
| `m.last_bg_error` | `!= CBTREE_OK` | **CRITICAL** | Background checkpoint or WAL flush failed; inspect `m.last_bg_errno` and `log_fn` output. |
| `m.wal_sync_max_ns` / `ewma_ns` | Sustained spike (`> 50 ms` NVMe) | **WARN** | Storage latency degradation or noisy neighbor on block device. |
| `st.free_page_count / st.page_count` | `> 0.35` with `page_count > 1024` | **INFO / SCHED** | Schedule `cbtree_compact()` during a low-traffic window once free disk headroom is verified. |
| `m.cache_misses` / `m.tinylfu_rejects` | Rising miss rate under steady working set | **INFO** | Increase `CbtreeOptions.cache_size` (pages). |

---

## 3. Online Backup & Restore Runbook

### Taking a Backup
- Always use **`cbtree_backup(db, dst_path)`** (never `cp` `<db>` directly while an RW handle is active).
- `cbtree_backup()` checkpoints, stamps a fresh `db_id` into the backup's Page 0 (`!read_only`), copies via `<dst_path>.tmp`, calls `fdatasync()`, and atomically renames into `dst_path`.
- Destinations resolving by `(st_dev, st_ino)` to the live DB or its WALs (`.tmp`, `.wal`, `.wal-old`, `.dw`) are rejected with `CBTREE_ERR_INVALID_ARG`.
- If taking a backup from a `read_only` handle, `<dst_path>.wal` (and `<dst_path>.wal-old` if present) are copied alongside `dst_path`; keep those sidecars together with the restored file.

### Restoring from Backup
1. Stop the process holding `flock()` on the target `<db>`.
2. Remove any leftover `<db>.wal`, `<db>.wal-old`, and `<db>.dw` from the target directory before placing the restored `<db>` file (and copy `<bak>.wal*` if restoring a read-only backup).
3. Open `<db>` and optionally run `cbtree_verify(db, err, sizeof(err))` before serving traffic.

---

## 4. Compaction Scheduling Runbook

- `cbtree_delete()` returns freed pages to the internal freelist (`free_page_count`) for future reuse without shrinking `<db>` on disk.
- Run **`cbtree_compact(db)`** during off-peak hours when `free_page_count / page_count` exceeds your threshold (e.g. `35%`).
- **Disk headroom:** `cbtree_compact()` builds `<db>.compact` next to `<db>` before atomically swapping it into place; ensure free filesystem space is at least **`1.2x` the live data size** (keep disk usage below ~45% for large single-file databases).
- **Failure behavior:** Under `ENOSPC` or `EIO` during compaction, temporary files (`.compact`, `.compact.wal`, `.compact.wal-old`, `.compact.dw`) are unlinked and the original `<db>` stays intact.

---

## 5. Burn-In Soak & Block-Level Crash Testing

### Unprivileged Multi-Hour Soak Test (`examples/soak_cbtree.c`)
Build and run the production soak harness on the target storage volume:
```bash
make soak
./soak_cbtree --seconds 3600 --crash-rounds 50 --writers 4 --readers 8
```
This tests concurrent point/batch/tx/overflow writes, lock-free reads/scans/iterators, online `cbtree_compact()`, online `cbtree_backup()` + `read_only` verify, live RSS & FD leak assertions, `SIGKILL` during active background checkpoints & compaction, and real kernel `RLIMIT_FSIZE` (`EFBIG`) fail-stop recovery.

### Staging Block-Level Power-Loss Test (`dm-flakey`, requires root)
To validate real kernel page cache + filesystem journal (`ext4`/`xfs`) crash recovery on a loopback device:
```bash
truncate -s 2G /tmp/cbtree_loop.img
LOOP=$(losetup -f --show /tmp/cbtree_loop.img)
SECTORS=$(blockdev --getsz "$LOOP")
echo "0 $SECTORS flakey $LOOP 0 20 1 1 drop_writes" | dmsetup create cbtree_flakey
mkfs.ext4 -F /dev/mapper/cbtree_flakey
mkdir -p /mnt/cbtree_test && mount /dev/mapper/cbtree_flakey /mnt/cbtree_test
# Run soak / chaos against /mnt/cbtree_test, then umount, verify fsck & cbtree_verify()
```

---

## 6. `cbtree-redis` Server Production Flags

When running `cbtree-redis` in production:
```bash
./cbtree-redis \
  --host 0.0.0.0 \
  --port 6379 \
  --db /var/lib/cbtree/data.db \
  --threads 8 \
  --cache-size 65536 \
  --wal-prealloc 32 \
  --requirepass "<strong-password>" \
  --maxclients 4096 \
  --max-buf 64
```
- **Security:** Always pass `--requirepass` when bound beyond `127.0.0.1`. Unauthenticated clients receive `-NOAUTH Authentication required.` until `AUTH` (or `HELLO ... AUTH ...`) succeeds.
- **Memory bounds:** `--max-buf` (default `64 MB`) caps per-client `rbuf` and `wbuf` backlog, disconnecting abusive or slow consumers before exhausting RAM.
- **Graceful shutdown:** Send `SIGTERM` or `SIGINT`; workers stop accepting, close client sockets cleanly, log final `cbtree_metrics()`, and close `CbtreeDB` via `cbtree_close()`.
- **Monitoring:** Query `INFO` to inspect `wal_poisoned`, `last_bg_error`, `last_bg_errno`, `wal_sync_ewma_ns`, `wal_sync_max_ns`, `ckpt_count`, and `connected_clients`.
