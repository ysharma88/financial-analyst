"""Mirror cache/*.db between the container disk and the Cloud Storage mount.

SQLite on a Cloud Storage FUSE mount is unsafe (no file locking, WAL unsupported),
so the live DBs stay on the container's local disk. They are restored from the
mount at startup and copied back with SQLite's backup API (consistent even while
the app is writing). Deploy with max-instances=1 so only one container writes.

Usage: python deploy/db_sync.py restore|backup|loop
"""
import glob
import os
import shutil
import sqlite3
import sys
import tempfile
import time

LOCAL = "/app/cache"
MIRROR = os.environ.get("DB_MIRROR", "/mnt/data/cache")
EVERY = int(os.environ.get("DB_SYNC_SECONDS", "300"))

_last = {}  # db path -> mtime at last backup


def _mtime(db):
    return max((os.path.getmtime(p) for p in (db, db + "-wal") if os.path.exists(p)), default=0)


def restore():
    os.makedirs(LOCAL, exist_ok=True)
    for src in glob.glob(os.path.join(MIRROR, "*.db")):
        dst = os.path.join(LOCAL, os.path.basename(src))
        shutil.copyfile(src, dst)
        _last[dst] = _mtime(dst)
        print(f"[db_sync] restored {os.path.basename(src)}", flush=True)


def backup():
    if not os.path.isdir(MIRROR):
        return
    for db in glob.glob(os.path.join(LOCAL, "*.db")):
        m = _mtime(db)
        if _last.get(db) == m:
            continue
        # back up to a local temp file, then copy that single file onto the mount
        fd, tmp = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            src, dst = sqlite3.connect(db), sqlite3.connect(tmp)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
            shutil.copyfile(tmp, os.path.join(MIRROR, os.path.basename(db)))
            _last[db] = m
            print(f"[db_sync] backed up {os.path.basename(db)}", flush=True)
        finally:
            os.remove(tmp)


def loop():
    for db in glob.glob(os.path.join(LOCAL, "*.db")):
        _last.setdefault(db, _mtime(db))
    while True:
        time.sleep(EVERY)
        try:
            backup()
        except Exception as e:  # keep mirroring on the next tick
            print(f"[db_sync] backup failed: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    {"restore": restore, "backup": backup, "loop": loop}[sys.argv[1]]()
