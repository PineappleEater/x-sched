"""Is shared storage (NFS, Lustre and the like) so slow that no new job should start?"""
from __future__ import annotations

import json
import os
import re
import threading
import time


NET_FS_TYPES = frozenset({'nfs', 'nfs4', 'lustre', 'gpfs', 'ceph', 'beegfs', 'glusterfs', 'panfs', 'wekafs', 'cifs', 'smb3'})


def detect_net_fs_paths(candidates, mounts_path='/proc/mounts', dedup_mount=False):
    """Return directories residing on network/shared filesystems (NFS/Lustre/GPFS/Ceph, etc.); real mounts override autofs."""
    by_mp = {}
    try:
        with open(mounts_path, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:
                    mp = parts[1].replace('\\040', ' ').rstrip('/') or '/'
                    fstype = parts[2].lower()
                    if fstype == 'autofs' and mp in by_mp:
                        continue
                    by_mp[mp] = fstype
    except OSError:
        return []
    if not by_mp:
        return []
    mounts = sorted(((0 if mp == '/' else len(mp), mp, ft) for mp, ft in by_mp.items()), key=lambda x: -x[0])
    out, seen_mp = [], set()
    for p in candidates:
        if not p:
            continue
        rp = os.path.realpath(os.path.expanduser(str(p)))
        for _, mp, fstype in mounts:
            if mp == '/' or rp == mp or rp.startswith(mp + '/'):
                if fstype in NET_FS_TYPES and rp not in out and (not dedup_mount or mp not in seen_mp):
                    out.append(rp)
                    seen_mp.add(mp)
                break
    return out


def measure_dir_read_mb_s(directory, host='node', probe_bytes=4 * 1024 * 1024):
    """Measure sequential read throughput (MB/s) bypassing page cache (posix_fadvise DONTNEED), default 4 MB, to detect stalled NAS mounts."""
    d = os.path.expanduser(str(directory))
    if not os.path.isdir(d):
        raise FileNotFoundError(f'probe dir missing: {d}')
    safe_h = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(host or 'node'))
    probe_path = os.path.join(d, f'.xk_io_probe.{safe_h}.bin')
    target = max(1024 * 1024, int(probe_bytes))
    read_target = probe_path
    try:
        need_write = (not os.path.isfile(probe_path)) or os.path.getsize(probe_path) < target
        if need_write:
            tmp = f'{probe_path}.tmp.{os.getpid()}'
            chunk = b'XKIO' * 262144
            rem = target
            with open(tmp, 'wb') as f:
                while rem > 0:
                    n = min(rem, len(chunk))
                    f.write(chunk[:n])
                    rem -= n
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, probe_path)
    except OSError:
        read_target = ''
        try:
            for e in os.scandir(d):
                if e.is_file(follow_symlinks=True):
                    st = e.stat()
                    if st.st_size >= 1024 * 1024:
                        read_target = e.path
                        target = min(target, st.st_size)
                        break
        except OSError:
            pass
        if not read_target:
            raise
    fd = os.open(read_target, os.O_RDONLY)
    try:
        if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        t0 = time.monotonic()
        total = 0
        while total < target:
            buf = os.read(fd, min(1024 * 1024, target - total))
            if not buf:
                break
            total += len(buf)
        dt = max(time.monotonic() - t0, 1e-4)
        if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(fd)
    return round((total / float(1024 * 1024)) / dt, 2), read_target


def measure_dir_meta_ms(directory, host='node', n_files=16):
    """Measure small-file metadata + cold-read latency (ms) via stat+open+DONTNEED+read(4KB)*n_files to detect degraded shared storage."""
    d = os.path.expanduser(str(directory))
    if not os.path.isdir(d):
        raise FileNotFoundError(f'meta probe dir missing: {d}')
    cnt = max(4, int(n_files))
    safe_h = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(host or 'node'))
    mdir = os.path.join(d, f'.xk_io_meta.{safe_h}')
    targets = []
    try:
        os.makedirs(mdir, exist_ok=True)
        payload = b'XKM0' * 1024
        for i in range(cnt):
            fp = os.path.join(mdir, f'f{i:02d}.bin')
            if not os.path.isfile(fp) or os.path.getsize(fp) < 4096:
                with open(fp, 'wb') as f:
                    f.write(payload)
            targets.append(fp)
    except OSError:
        targets = []
        try:
            for e in os.scandir(d):
                if e.is_file(follow_symlinks=True):
                    targets.append(e.path)
                    if len(targets) >= cnt:
                        break
        except OSError:
            pass
    if not targets:
        return 0.0
    t0 = time.monotonic()
    for fp in targets:
        os.stat(fp)
        fd = os.open(fp, os.O_RDONLY)
        try:
            if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            os.read(fd, 4096)
            if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
        finally:
            os.close(fd)
    return round((time.monotonic() - t0) * 1000.0, 1)


class StorageMixin:
    def io_probe_paths(self):
        """Shared/network storage paths to probe: use explicit io_probe config if set, else auto-detect network mounts under work/data/XP_DATA."""
        cfg_io = self.cfg.get('io_probe')
        if cfg_io is False or (isinstance(cfg_io, dict) and cfg_io.get('enabled') is False):
            return []
        paths = []
        if isinstance(cfg_io, list):
            paths.extend(str(x) for x in cfg_io if x)
        elif isinstance(cfg_io, dict):
            for x in (cfg_io.get('paths') or ()):
                if x:
                    paths.append(str(x))
            if cfg_io.get('path'):
                paths.append(str(cfg_io['path']))
        if not paths:
            xp_data = (self.cfg.get('env') or {}).get('XP_DATA') or ''
            cands = [getattr(self, 'work', ''), getattr(self, 'data', ''), xp_data]
            paths = detect_net_fs_paths([c for c in cands if c], dedup_mount=True)
        out = []
        for p in paths:
            ep = os.path.expanduser(str(p))
            if ep not in out:
                out.append(ep)
        return out

    def run_io_probe(self, now=None, probe_fn=None, meta_fn=None):
        """Single-flight background probe for shared-storage read throughput and small-file metadata latency.
        Marks IO_DEGRADED immediately on timeout, read < stall_mb_s, or metadata >= meta_stall_ms, or after pause_rounds degraded probes;
        auto-resumes after resume_rounds healthy probes without blocking heartbeats."""
        paths = self.io_probe_paths()
        if not paths:
            return getattr(self, 'io_health', None)
        tnow = time.time() if now is None else float(now)
        cfg_io = self.cfg.get('io_probe') if isinstance(self.cfg.get('io_probe'), dict) else {}
        min_mb_s = float(cfg_io.get('min_mb_s', 12.0))
        stall_mb_s = float(cfg_io.get('stall_mb_s', min(2.0, min_mb_s)))
        resume_mb_s = float(cfg_io.get('resume_mb_s', max(min_mb_s * 1.5, 20.0)))
        pause_rounds = max(1, int(cfg_io.get('pause_rounds', 2)))
        resume_rounds = max(1, int(cfg_io.get('resume_rounds', 2)))
        probe_mb = float(cfg_io.get('probe_mb', 4.0))
        probe_bytes = int(probe_mb * 1024 * 1024)
        timeout_s = float(cfg_io.get('timeout_s', 6.0))
        meta_files = int(cfg_io.get('meta_files', 16))
        meta_max_ms = float(cfg_io.get('meta_max_ms', 800.0))
        meta_stall_ms = float(cfg_io.get('meta_stall_ms', max(2000.0, meta_max_ms * 2.0)))
        meta_resume_ms = float(cfg_io.get('meta_resume_ms', min(400.0, meta_max_ms * 0.6)))

        prev = dict(getattr(self, 'io_health', None) or {})
        was_paused = bool(prev.get('paused'))

        def _apply(ok, stalled, worst_mb, worst_path, err, worst_meta=None):
            meta_healthy = (worst_meta is None) or (worst_meta <= meta_resume_ms)
            mb_healthy = (worst_mb is None) or (worst_mb >= resume_mb_s)
            fully_healthy = bool(ok and mb_healthy and meta_healthy)
            prev_bad = int(prev.get('bad_streak') or 0)
            if not ok:
                bad_s = prev_bad + 1
            elif fully_healthy:
                bad_s = 0
            else:
                # Keep bad_streak in the hysteresis band (min_mb_s <= mb_s < resume_mb_s) so jitter does not bypass pausing.
                bad_s = prev_bad
            # Resume once throughput is back >= min_mb_s and metadata <= meta_resume_ms for resume_rounds; bad_streak resets only at >= resume_mb_s.
            recovered = bool(ok and ((worst_mb is None) or (worst_mb >= min_mb_s)) and meta_healthy)
            good_s = (int(prev.get('good_streak') or 0) + 1) if recovered else 0
            if stalled or (not ok and bad_s >= pause_rounds):
                paused = True
            elif was_paused:
                paused = not (good_s >= resume_rounds)
            else:
                paused = False
            read_s = round(probe_mb / worst_mb, 2) if (worst_mb is not None and worst_mb > 0) else None
            rec = dict(
                ok=ok, paused=paused, stalled=bool(stalled),
                status='IO_DEGRADED' if paused else ('degraded' if not ok else 'ok'),
                mb_s=worst_mb, read_s=read_s, meta_ms=worst_meta, path=worst_path,
                min_mb_s=min_mb_s, stall_mb_s=stall_mb_s, resume_mb_s=resume_mb_s,
                meta_max_ms=meta_max_ms, meta_stall_ms=meta_stall_ms, meta_resume_ms=meta_resume_ms,
                resume_rounds=resume_rounds,
                err=err[:160] if err else '',
                bad_streak=bad_s, good_streak=good_s, ts=round(tnow, 1),
            )
            self.io_health = rec
            if paused and not was_paused:
                print(json.dumps(dict(event='NAS_IO_STALL', host=getattr(self, 'host', ''), **rec)), flush=True)
            elif not paused and was_paused:
                print(json.dumps(dict(event='NAS_IO_RECOVERED', host=getattr(self, 'host', ''), **rec)), flush=True)
            return rec

        prev_th = getattr(self, '_io_probe_thread', None)
        if prev_th is not None and prev_th.is_alive():
            return _apply(False, True, 0.0, prev.get('path') or paths[0], f'probe thread still hung (> {timeout_s:g}s)')

        run_default_meta = (probe_fn is None and meta_fn is None and meta_files > 0)
        fn = probe_fn or (lambda p: measure_dir_read_mb_s(p, host=getattr(self, 'host', 'node'), probe_bytes=probe_bytes))
        mfn = meta_fn or ((lambda p: measure_dir_meta_ms(p, host=getattr(self, 'host', 'node'), n_files=meta_files)) if run_default_meta else None)
        res_box = {}
        done = threading.Event()

        def _worker():
            worst_mb, worst_meta, worst_path, err = None, None, paths[0], ''
            for p in paths:
                try:
                    raw_r = fn(p)
                    if isinstance(raw_r, (tuple, list)) and len(raw_r) >= 3:
                        mb_s, _, m_ms = raw_r[0], raw_r[1], raw_r[2]
                    else:
                        mb_s = raw_r[0]
                        m_ms = mfn(p) if mfn is not None else None
                    mb_s = round(float(mb_s), 2)
                    if m_ms is not None:
                        m_ms = round(float(m_ms), 1)
                    if worst_mb is None or mb_s < worst_mb:
                        worst_mb, worst_path = mb_s, p
                    if m_ms is not None and (worst_meta is None or m_ms > worst_meta):
                        worst_meta = m_ms
                        if worst_mb is None or worst_mb >= min_mb_s:
                            worst_path = p
                except Exception as exc:  # noqa: BLE001
                    worst_mb, worst_path, err = 0.0, p, f'{type(exc).__name__}: {exc}'
                    break
            res_box['out'] = (worst_mb, worst_meta, worst_path, err)
            done.set()

        th = threading.Thread(target=_worker, name='xk-io-probe', daemon=True)
        self._io_probe_thread = th
        th.start()
        if not done.wait(max(0.05, timeout_s)):
            return _apply(False, True, 0.0, paths[0], f'timeout after {timeout_s:g}s')
        worst_mb, worst_meta, worst_path, err = res_box.get('out') or (0.0, None, paths[0], 'no probe output')
        if err:
            return _apply(False, True, 0.0, worst_path, err, worst_meta)
        if worst_mb is None and worst_meta is None:
            return _apply(True, False, None, worst_path, '', None)
        mb_stall = (worst_mb is not None and worst_mb < stall_mb_s)
        meta_stall = (worst_meta is not None and worst_meta >= meta_stall_ms)
        stalled = bool(mb_stall or meta_stall)
        mb_ok = (worst_mb is None or worst_mb >= min_mb_s)
        meta_ok = (worst_meta is None or worst_meta <= meta_max_ms)
        ok = bool(mb_ok and meta_ok)
        why_parts = []
        if not mb_ok:
            why_parts.append(f'read {worst_mb} MB/s < {min_mb_s:g} MB/s')
        if not meta_ok:
            why_parts.append(f'meta {worst_meta} ms > {meta_max_ms:g} ms')
        return _apply(ok, stalled, worst_mb, worst_path, '; '.join(why_parts), worst_meta)
