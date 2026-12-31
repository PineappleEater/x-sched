"""Sequential page-cache warming for mmap datasets on rotational (ROTA=1) disks.

Prevents multi-worker random mmap page-fault seek storms on HDDs (e.g. 0.47 MB/s
random IOPS at 99% disk util vs 150-220 MB/s single-stream sequential read) by
performing a single-stream 16 MiB sequential pre-read serialized per block device
via flock whenever the target device is rotational (ROTA=1) and host MemAvailable
safely exceeds the dataset size.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterable

DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024
DEFAULT_MIN_FREE_RATIO = 2.0
DEFAULT_MIN_HEADROOM_BYTES = 16 * 1024**3
DEFAULT_TTL_S = 900.0


def _dev_major_minor(st_dev: int) -> tuple[int, int] | None:
    if not hasattr(os, 'major') or not hasattr(os, 'minor'):
        return None
    try:
        return int(os.major(st_dev)), int(os.minor(st_dev))
    except OSError:
        return None


def is_rotational_device(path: str | os.PathLike[str], *, sys_dev_block: str = '/sys/dev/block') -> bool | None:
    """Return True if path resides on a rotational disk (ROTA=1), False for SSD/NVMe, or None if unknown."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    mm = _dev_major_minor(st.st_dev)
    if mm is None:
        return None
    maj, min_ = mm
    dev_node = os.path.join(sys_dev_block, f'{maj}:{min_}')
    candidates = [
        os.path.join(dev_node, 'queue', 'rotational'),
        os.path.join(dev_node, '..', 'queue', 'rotational'),
    ]
    try:
        real_node = os.path.realpath(dev_node)
        candidates.append(os.path.join(real_node, 'queue', 'rotational'))
        candidates.append(os.path.join(os.path.dirname(real_node), 'queue', 'rotational'))
    except OSError:
        pass
    seen: set[str] = set()
    for cand in candidates:
        norm = os.path.normpath(cand)
        if norm in seen:
            continue
        seen.add(norm)
        try:
            with open(norm, 'r', encoding='utf-8') as f:
                val = f.read().strip()
            if val == '1':
                return True
            if val == '0':
                return False
        except OSError:
            continue
    return None


def host_mem_available_bytes(*, meminfo_path: str = '/proc/meminfo') -> int | None:
    """Return Linux MemAvailable in bytes from /proc/meminfo, or None if unavailable."""
    try:
        with open(meminfo_path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def _collect_files(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    extensions: tuple[str, ...] | list[str] | set[str] | None = None,
) -> list[tuple[str, os.stat_result]]:
    items = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
    ext_set = {e.lower() if e.startswith('.') else '.' + e.lower() for e in extensions} if extensions else None
    out: list[tuple[str, os.stat_result]] = []
    seen_ino: set[tuple[int, int]] = set()

    def _add_file(fp: str) -> None:
        if ext_set is not None and os.path.splitext(fp)[1].lower() not in ext_set:
            return
        try:
            st = os.stat(fp)
        except OSError:
            return
        if not os.path.isfile(fp) or st.st_size <= 0:
            return
        key = (st.st_dev, st.st_ino)
        if key in seen_ino:
            return
        seen_ino.add(key)
        out.append((fp, st))

    for raw in items:
        p = os.fspath(raw)
        if os.path.isfile(p):
            _add_file(p)
        elif os.path.isdir(p):
            for root, dirs, files in sorted(os.walk(p)):
                dirs.sort()
                for name in sorted(files):
                    _add_file(os.path.join(root, name))
    return out


def _read_file_sequential(path: str, chunk_bytes: int) -> int:
    total = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_SEQUENTIAL'):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass
        while True:
            buf = os.read(fd, chunk_bytes)
            if not buf:
                break
            total += len(buf)
    finally:
        os.close(fd)
    return total


def _load_stamp(stamp_path: str) -> dict[str, float]:
    try:
        with open(stamp_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))}
    except (OSError, ValueError, TypeError):
        pass
    return {}


def _save_stamp(stamp_path: str, stamp: dict[str, float], cutoff_ts: float) -> None:
    pruned = {k: v for k, v in stamp.items() if v >= cutoff_ts}
    tmp = f'{stamp_path}.{os.getpid()}.tmp'
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(pruned, f, sort_keys=True)
        os.replace(tmp, stamp_path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def warm_mmap_pagecache(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    min_free_ratio: float = DEFAULT_MIN_FREE_RATIO,
    min_headroom_bytes: int = DEFAULT_MIN_HEADROOM_BYTES,
    only_rotational: bool = True,
    ttl_s: float = DEFAULT_TTL_S,
    lock_dir: str = '/tmp',
    extensions: tuple[str, ...] | list[str] | set[str] | None = None,
    sys_dev_block: str = '/sys/dev/block',
    meminfo_path: str = '/proc/meminfo',
    now_fn=None,
) -> dict:
    """Single-stream sequential page-cache warm for mmap datasets on rotational disks.

    Serializes per block device via flock and skips files already warmed within ttl_s,
    so concurrent multi-job launches read a shared dataset once sequentially instead of
    causing an HDD random-seek storm.
    """
    clock = now_fn or time.time
    t0 = time.monotonic()
    chunk = max(1024 * 1024, int(chunk_bytes))
    files = _collect_files(paths, extensions=extensions)
    if not files:
        return dict(
            status='empty', warmed_files=0, warmed_bytes=0, already_warm_files=0,
            already_warm_bytes=0, skipped_files=0, elapsed_s=0.0,
            throughput_mib_s=None, mem_available_gib=None,
        )

    rot_cache: dict[int, bool | None] = {}
    eligible: list[tuple[str, os.stat_result, tuple[int, int]]] = []
    skipped_non_rot = 0
    for fp, st in files:
        if st.st_dev not in rot_cache:
            rot_cache[st.st_dev] = is_rotational_device(fp, sys_dev_block=sys_dev_block)
        is_rot = rot_cache[st.st_dev]
        if only_rotational and is_rot is not True:
            skipped_non_rot += 1
            continue
        mm = _dev_major_minor(st.st_dev) or (int(st.st_dev), 0)
        eligible.append((fp, st, mm))

    if not eligible:
        return dict(
            status='skipped_non_rotational', warmed_files=0, warmed_bytes=0,
            already_warm_files=0, already_warm_bytes=0, skipped_files=skipped_non_rot,
            elapsed_s=round(time.monotonic() - t0, 3), throughput_mib_s=None, mem_available_gib=None,
        )

    total_bytes = sum(st.st_size for _, st, _ in eligible)
    mem_avail = host_mem_available_bytes(meminfo_path=meminfo_path)
    mem_gib = round(mem_avail / (1024**3), 2) if mem_avail is not None else None
    need_mem = max(int(total_bytes * float(min_free_ratio)), total_bytes + int(min_headroom_bytes))
    if mem_avail is None or mem_avail < need_mem:
        return dict(
            status='skipped_low_mem', warmed_files=0, warmed_bytes=0,
            already_warm_files=0, already_warm_bytes=0, skipped_files=skipped_non_rot + len(eligible),
            elapsed_s=round(time.monotonic() - t0, 3), throughput_mib_s=None, mem_available_gib=mem_gib,
        )

    by_dev: dict[tuple[int, int], list[tuple[str, os.stat_result]]] = {}
    for fp, st, mm in eligible:
        by_dev.setdefault(mm, []).append((fp, st))

    warmed_files = 0
    warmed_bytes = 0
    already_warm_files = 0
    already_warm_bytes = 0
    os.makedirs(lock_dir, exist_ok=True)
    for (maj, min_), dev_files in sorted(by_dev.items()):
        lock_path = os.path.join(lock_dir, f'xk_pagecache_warm_{maj}_{min_}.lock')
        stamp_path = os.path.join(lock_dir, f'xk_pagecache_warm_{maj}_{min_}.json')
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            now_ts = float(clock())
            stamp = _load_stamp(stamp_path)
            dirty = False
            for fp, st in dev_files:
                key = f'{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}'
                prev_ts = stamp.get(key)
                if prev_ts is not None and ttl_s > 0 and (now_ts - prev_ts) < ttl_s:
                    already_warm_files += 1
                    already_warm_bytes += st.st_size
                    continue
                n = _read_file_sequential(fp, chunk)
                warmed_files += 1
                warmed_bytes += n
                stamp[key] = float(clock())
                dirty = True
            if dirty:
                _save_stamp(stamp_path, stamp, now_ts - max(float(ttl_s) * 2.0, 3600.0))
        finally:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(lock_fd)

    elapsed = max(0.0, time.monotonic() - t0)
    status = 'warmed' if warmed_files > 0 else 'already_warm'
    mib_s = round((warmed_bytes / (1024**2)) / elapsed, 2) if (warmed_bytes > 0 and elapsed > 0) else None
    return dict(
        status=status,
        warmed_files=warmed_files,
        warmed_bytes=warmed_bytes,
        already_warm_files=already_warm_files,
        already_warm_bytes=already_warm_bytes,
        skipped_files=skipped_non_rot,
        elapsed_s=round(elapsed, 3),
        throughput_mib_s=mib_s,
        mem_available_gib=mem_gib,
    )


def apply_idle_ionice_if_rotational(path: str | os.PathLike[str], *, sys_dev_block: str = '/sys/dev/block') -> bool:
    """Best-effort lower current process I/O priority to idle (ionice -c3) when path is on ROTA=1 disk."""
    if is_rotational_device(path, sys_dev_block=sys_dev_block) is not True:
        return False
    applied = False
    ionice_bin = shutil.which('ionice')
    if ionice_bin:
        try:
            r = subprocess.run([ionice_bin, '-c3', '-p', str(os.getpid())], capture_output=True, timeout=5)
            applied = (r.returncode == 0)
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        os.nice(10)
    except OSError:
        pass
    return applied


__all__ = (
    'DEFAULT_CHUNK_BYTES',
    'DEFAULT_MIN_FREE_RATIO',
    'DEFAULT_MIN_HEADROOM_BYTES',
    'DEFAULT_TTL_S',
    'apply_idle_ionice_if_rotational',
    'host_mem_available_bytes',
    'is_rotational_device',
    'warm_mmap_pagecache',
)
