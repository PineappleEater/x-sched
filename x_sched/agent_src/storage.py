"""Is shared storage (NFS, Lustre and the like) so slow that no new job should start?"""
from __future__ import annotations

import itertools
import os
import re
import time

from .files import _safe_log
from .processes import _read_proc

NET_FS_TYPES = frozenset({'nfs', 'nfs4', 'lustre', 'gpfs', 'ceph', 'beegfs', 'glusterfs', 'panfs', 'wekafs', 'cifs', 'smb3'})


def network_paths(paths, mounts='/proc/mounts'):
    """Those of `paths` that are on network storage, one for each mount."""
    types = {}              # {mount point: file system}
    for line in _read_proc(mounts).splitlines():
        where, kind = ([*line.split(), '', '', ''])[1:3]
        where = where.replace('\\040', ' ').rstrip('/') or '/'
        if kind and (kind != 'autofs' or where not in types):           # autofs is listed again next to what it has mounted
            types[where] = kind
    found = {}
    for path in (os.path.realpath(os.path.expanduser(str(path))) for path in paths if path):
        mount = max((where for where in types if where in ('/', path) or path.startswith(where + '/')), key=len, default=None)
        if types.get(mount) in NET_FS_TYPES:
            found.setdefault(mount, path)
    return list(found.values())


def _is_missing(path):
    """Whether there is nothing at this path. Storage that is broken says something else, such as `Stale file handle`."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        pass
    return False


def _uncache(fd):
    """Let the next read of this file ask the storage, and not the memory of this node."""
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):       # a Mac cannot do that
        pass


def _probe_file(folder, kind, host):
    return os.path.join(folder, f'.xk_io_{kind}.' + re.sub(r'[^A-Za-z0-9_.-]+', '_', host))


def read_mb_s(folder, host, size):
    """How fast this node reads `size` bytes from a directory. It keeps a file there for this, or takes another one if it may not write."""
    path = _probe_file(folder, 'probe', host) + '.bin'
    try:
        if not os.path.isfile(path) or os.path.getsize(path) < size:
            new = f'{path}.tmp.{os.getpid()}'
            with open(new, 'wb') as file:
                file.write((b'XKIO' * (size // 4 + 1))[:size])
                file.flush()
                os.fsync(file.fileno())
            os.replace(new, path)
    except OSError:
        path = next((entry.path for entry in os.scandir(folder) if entry.is_file() and entry.stat().st_size >= 2**20), None)
        if path is None:
            raise
    fd = os.open(path, os.O_RDONLY)
    try:
        _uncache(fd)
        begin, done = time.monotonic(), 0
        while done < size and (block := os.read(fd, min(2**20, size - done))):
            done += len(block)
        return round(done / 2**20 / max(time.monotonic() - begin, 1e-4), 2)
    finally:
        os.close(fd)


def small_files_ms(folder, host, count):
    """How long this node takes to find, open and read `count` small files in a directory. Imports and datasets of images do that all the time."""
    own = _probe_file(folder, 'meta', host)
    paths = [os.path.join(own, f'f{i:02d}.bin') for i in range(count)]
    try:
        os.makedirs(own, exist_ok=True)
        for path in paths:
            if not os.path.isfile(path) or os.path.getsize(path) < 4096:
                with open(path, 'wb') as file:
                    file.write(b'XKM0' * 1024)
    except OSError:
        paths = list(itertools.islice((entry.path for entry in os.scandir(folder) if entry.is_file()), count))
    begin = time.monotonic()
    for path in paths:
        os.stat(path)
        fd = os.open(path, os.O_RDONLY)
        try:
            _uncache(fd)
            os.read(fd, 4096)
        finally:
            os.close(fd)
    return round((time.monotonic() - begin) * 1000, 1)


def storage_limits(cfg):
    """From which speed on storage is slow (min, max), does hardly work (stall) or is good again (resume), and how many measurements in a row count."""
    least, most = float(cfg.get('min_mb_s', 12.0)), float(cfg.get('meta_max_ms', 800.0))
    speeds = dict(min_mb_s=least, stall_mb_s=min(2.0, least), resume_mb_s=max(least * 1.5, 20.0),
                  meta_max_ms=most, meta_stall_ms=max(2000.0, most * 2), meta_resume_ms=min(400.0, most * 0.6))
    return {**{key: float(cfg.get(key, value)) for key, value in speeds.items()},
            **{key: max(1, int(cfg.get(key, 2))) for key in ('pause_rounds', 'resume_rounds')}}


def judge_storage(seen, before, limits):
    """Whether the node should start no more jobs (`paused`), and why. `seen`: the last measurement. `before`: the last judgment.
    It pauses at once if the storage hardly works, and after `pause_rounds` slow measurements. It goes on after `resume_rounds` good ones in a row."""
    mb_s, meta_ms = seen['mb_s'], seen['meta_ms'] or 0.0
    why = [seen['err']] if seen['err'] else []
    if not why and mb_s < limits['min_mb_s']:
        why.append(f"read {mb_s} MB/s < {limits['min_mb_s']:g} MB/s")
    if not seen['err'] and meta_ms > limits['meta_max_ms']:
        why.append(f"meta {meta_ms} ms > {limits['meta_max_ms']:g} ms")
    stalled = bool(seen['err']) or mb_s < limits['stall_mb_s'] or meta_ms >= limits['meta_stall_ms']
    good = not why and meta_ms <= limits['meta_resume_ms']
    good_streak = before.get('good_streak', 0) + 1 if good else 0
    bad_streak = before.get('bad_streak', 0)
    if why:
        bad_streak += 1
    elif good and mb_s >= limits['resume_mb_s']:        # a storage that goes up and down does not get here, and is paused in the end
        bad_streak = 0
    if stalled or why and bad_streak >= limits['pause_rounds']:
        paused = True
    else:
        paused = bool(before.get('paused')) and good_streak < limits['resume_rounds']
    return dict(seen, **limits, ok=not why, stalled=stalled, paused=paused, status='IO_DEGRADED' if paused else 'degraded' if why else 'ok',
                err='; '.join(why)[:160], bad_streak=bad_streak, good_streak=good_streak)


class StorageMixin:
    def _io_probe(self):
        """`io_probe` of the node: a table of settings, only the directories, or false to measure nothing."""
        given = self.cfg.get('io_probe')
        if isinstance(given, dict):
            return given
        return dict(enabled=given is not False, paths=given if isinstance(given, list) else [], interval_s=self.cfg.get('io_probe_interval_s', 30))

    def _storage_paths(self):
        """The directories to measure: those in `io_probe`, or the workspace and the data directory if they are on network storage."""
        cfg = self._io_probe()
        named = [os.path.expanduser(str(path)) for path in (*(cfg.get('paths') or ()), cfg.get('path')) if path]
        if named:
            return list(dict.fromkeys(named))
        own = (os.path.expanduser(os.path.expandvars(str(path))) for path in (self.work, (self.cfg.get('env') or {}).get('XP_DATA')) if path)
        return network_paths(path for path in own if not _is_missing(path))     # a missing workspace is made again when a job needs it

    def _measure_storage(self, seen):
        """Put the slowest answers of all directories into `seen`, and while one of them hangs, its path. Leaves it empty if there are none."""
        cfg, mb_s, meta_ms, slowest, err = self._io_probe(), None, None, '', ''
        size, files = max(2**20, int(float(cfg.get('probe_mb', 4.0)) * 2**20)), int(cfg.get('meta_files', 16))
        for path in self._storage_paths():
            seen['path'] = path
            try:
                speed = read_mb_s(path, self.host, size)
                ms = small_files_ms(path, self.host, max(4, files)) if files > 0 else None
            except Exception as exc:  # noqa: BLE001
                mb_s, slowest, err = 0.0, path, f'{type(exc).__name__}: {exc}'
                break
            if mb_s is None or speed < mb_s:
                mb_s, slowest = speed, path
            if ms is not None and (meta_ms is None or ms > meta_ms):
                meta_ms = ms
                if mb_s >= float(cfg.get('min_mb_s', 12.0)):
                    slowest = path
        if slowest:
            seen.update(mb_s=mb_s, meta_ms=meta_ms, path=slowest, err=err)
        else:
            seen.clear()

    def probe_storage(self, now):
        """Measure shared storage, and say in self.io_health whether the node should start no more jobs until it is faster."""
        cfg, before = self._io_probe(), self.io_health or {}
        if cfg.get('enabled') is False:
            return
        timeout_s = float(cfg.get('timeout_s', 6.0))
        seen = dict(mb_s=0.0, meta_ms=None, path=before.get('path') or '', err=f'no answer within {timeout_s:g} s')
        self._probe_thread.run(lambda: self._measure_storage(seen), timeout_s)
        if not seen:                # there is no shared storage
            return
        self.io_health = found = dict(judge_storage(dict(seen), before, storage_limits(cfg)), ts=round(now, 1))
        if found['paused'] != bool(before.get('paused')):
            _safe_log(dict(found, event='NAS_IO_STALL' if found['paused'] else 'NAS_IO_RECOVERED', host=self.host))
