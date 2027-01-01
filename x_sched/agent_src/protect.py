"""Host OOM protection, pause gates, shared-storage I/O probes, D-state zombie scan, bwrap netns guard, and capabilities."""
from __future__ import annotations

import json, os, re, shlex, shutil, signal, subprocess, threading, time
import urllib.request

from ._header import (
    NET_FS_TYPES,
    _read_json,
    _read_proc,
    group_alive,
)
from .telemetry import effective_available_gib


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


class ProtectMixin:
    """Memory/thermal/storage guards, credit gate, capability detection, bwrap guard, and zombie scanning."""

    def cu_gate(self, idx):
        """Credit-balance floor for on-demand cloud GPUs (e.g. Colab): report acquirable only when
        balance - active session reserves - 1h for the new session >= floor; never acquire if balance is unreadable.
        Drops floor to 0 when an expiring credit tranche is within 14 days of its exhaust_lead_days cutoff."""
        c = self.cfg.get('cu_gate')
        if not c:
            return True
        st = _read_json(c['balance_file'], {}) or {}
        bal = st.get('balance_cu')
        if not isinstance(bal, (int, float)):
            return False
        cp = ((_read_json(c.get('policy_file', ''), {}) or {}).get('colab') or {})
        floor = float(cp.get('cu_floor', c.get('floor', 100)))
        lead_days = float(cp.get('exhaust_lead_days', 10.0))
        rates, now, seen = c.get('rates') or {}, time.time(), float(st.get('observed_ts') or 0)
        for tr in st.get('tranches') or ():
            try:
                if float(tr.get('remaining_cu') or 0) <= 1e-6:
                    continue
                exp_s = str(tr.get('expires_at') or '')
                if not exp_s:
                    continue
                from datetime import datetime, timezone, timedelta
                dt = datetime.fromisoformat(exp_s.replace('Z', '+00:00'))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
                if (dt.timestamp() - lead_days * 86400.0 - now) / 86400.0 <= 14.0:
                    floor = 0.0
                    break
            except (ValueError, TypeError):
                continue
        held = sum(float(rates.get(str(k), 10)) * ((now - max(float(v.get('started') or now), seen)) / 3600 + 1)
                   for k, v in (_read_json(c['sessions_file'], {}) or {}).items())
        return bal - held - float(rates.get(str(idx), 10)) >= floor

    def pause_reason(self):
        if os.path.exists(self.path('PAUSE')) or any(os.path.exists(os.path.expanduser(p)) for p in self.cfg.get('pause_files', [])):
            return 'pause_file'
        first = {self.cfg['disk_path']: self.cfg.get('disk_min_gb', 0)} if self.cfg.get('disk_path') else {}
        for path, least in {**first, **(self.cfg.get('extra_disk_floors') or {})}.items():
            full = os.path.expanduser(path)
            if not os.path.exists(full) and os.path.normpath(full) == getattr(self, 'work', ''):
                continue                                 # the workspace is made again when a job needs it
            try:
                free, least = shutil.disk_usage(full).free / 2**30, float(least)
            except OSError as e:
                return f'disk_err:{path} cannot be read: {e.strerror}'
            except (TypeError, ValueError):
                return f'disk_err:the limit for {path} is not a number: {least!r}'
            if free < least:
                return f'disk_low:{path} has {free:.1f} GiB free, and {least:g} GiB have to stay free'
        if self.cfg.get('mem_min_avail_gb') and (getattr(self, 'memrow', None) or {}).get('avail_gib', 1e9) < self.cfg['mem_min_avail_gb']:
            return 'mem_low'
        if self.cfg.get('hot_c') and self.gs:
            if max(v['temp'] for v in self.gs.values()) >= self.cfg['hot_c']:
                return 'hot'
        ih = getattr(self, 'io_health', None) or {}
        if ih.get('paused'):
            meta_s = f", meta={ih['meta_ms']}ms" if ih.get('meta_ms') is not None else ''
            return f"IO_DEGRADED:nas_io_stall({ih.get('mb_s')} MB/s{meta_s} @{ih.get('path') or 'nas'})"
        return ''

    def paused(self):
        return bool(self.pause_reason())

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

    def memory_protect(self, now):
        """When available host RAM falls below max(floor, floor_pct * total), terminate agent-owned job groups by (non-cold, CPU-first, filler-first, lowest PreemptCost, highest PSS)."""
        for j in self.jobs.values():
            if j.get('term_at') and not j.get('kill_at') and now - j['term_at'] >= 20 and group_alive(j['pid']):
                self._signal_job(j, signal.SIGKILL)
                j['kill_at'] = now
        try:
            avail, total = effective_available_gib()
        except (OSError, ValueError, IndexError):
            return
        floor = max(float(self.cfg.get('mem_floor_gib', 16)), float(self.cfg.get('mem_floor_pct', 0.06)) * total)
        self.memrow = dict(avail_gib=round(avail, 1), total_gib=round(total, 1), floor_gib=round(floor, 1))
        if avail >= floor or now - self.oom_last < float(self.cfg.get('oom_gap_s', 30)):
            return
        cands = [j for j in self.jobs.values() if j.get('pid') and not j.get('term_at') and self.mem.get(j['pid'], 0) >= 0.5]
        if not cands:
            return
        # Protect cold-starting GPU jobs (e.g. model loading) while memory pressure is not yet critical (avail >= 0.7 * floor).
        cold_s = float(self.cfg.get('mem_cold_grace_s', 180.0))
        def _cold(j):
            is_gpu = j.get('gpu') is not None and j.get('gpu') != ''
            return is_gpu and avail >= 0.7 * floor and (now - float(j.get('t0') or 0.0)) < cold_s
        # Prefer terminating CPU-only jobs before GPU jobs during host memory pressure.
        cands.sort(key=lambda j: (_cold(j), j.get('gpu') is not None and j.get('gpu') != '', not j.get('filler'), self.preempt_cost(j, now), -self.mem.get(j['pid'], 0)))
        self.oom_last = now
        need, freed = floor - avail, 0.0                 # terminate enough jobs in one pass to cover the memory deficit
        for j in cands[:int(self.cfg.get('oom_batch_max', 1))]:
            if freed >= need:
                break
            freed += self.mem[j['pid']]
            j.update(term_at=now, oom=dict(pss_gib=round(self.mem[j['pid']], 2), avail_gib=round(avail, 2), floor_gib=round(floor, 2)))
            self._signal_job(j, signal.SIGTERM)
            self.save_job(j)
            self.emit('oom', attempt=j['attempt'], job=j['name'], **j['oom'])
            print(json.dumps(dict(ts=now, event='HOST_OOM_PREVENTED', job=j['name'], **j['oom'])), flush=True)

    def _probe_drive_access(self):
        """Short-timeout reachability probe for Google Drive API using current/configured proxy environment."""
        env = {**os.environ, **{k: str(v) for k, v in (self.cfg.get('env') or {}).items() if v is not None}}
        url = str(self.cfg.get('drive_probe_url') or 'https://www.googleapis.com/generate_204')
        timeout = float(self.cfg.get('drive_probe_timeout_s', 3.0))
        proxies = {}
        for sch in ('https', 'http'):
            pv = env.get(f'{sch}_proxy') or env.get(f'{sch.upper()}_PROXY')
            if pv:
                proxies[sch] = pv
        opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies)) if proxies else urllib.request.build_opener()
        req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'xkernel-probe'})
        try:
            with opener.open(req, timeout=timeout) as resp:
                return 200 <= int(getattr(resp, 'status', 200)) < 400
        except Exception:  # noqa: BLE001 — unreachable / bad proxy route / timeout
            return False

    @staticmethod
    def _is_wsl(proc_version='/proc/version'):
        """Detect WSL2 kernel (where concurrent CLONE_NEWNET under mirrored networking deadlocks rtnl_lock)."""
        v = _read_proc(proc_version).lower()
        return ('microsoft' in v) or ('wsl' in v)

    def _is_wsl_mirrored_loopback(self, proc_version='/proc/version', loopback_dev='/sys/class/net/loopback0'):
        """Detect local WSL2 mirrored networking (never for exec_wrapper remote proxies like Colab)."""
        if (getattr(self, 'cfg', None) or {}).get('exec_wrapper'):
            return False
        is_wsl = self._is_wsl() if proc_version == '/proc/version' else self._is_wsl(proc_version)
        return is_wsl and os.path.exists(loopback_dev)

    def _forbid_bwrap_netns(self, proc_version='/proc/version'):
        """True on WSL2 (or when cfg['forbid_bwrap_netns'] is explicitly set); disables netns caps & wraps bwrap."""
        if 'forbid_bwrap_netns' in (self.cfg or {}):
            return bool(self.cfg['forbid_bwrap_netns'])
        return self._is_wsl(proc_version)

    def detect_capabilities(self):
        caps = []
        def ok(cmd, timeout=10):
            try:
                return subprocess.run(cmd, capture_output=True, timeout=timeout, cwd='/').returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                return False
        # On WSL2 / forbid_bwrap_netns hosts: probe bwrap with --share-net (no CLONE_NEWNET / rtnl_lock)
        # so bwrap stays advertised for seccomp+--share-net sandboxes, while netns is only advertised on native Linux.
        forbid_netns = self._forbid_bwrap_netns()
        local_bwrap = os.path.expanduser('~/.local/bin/bwrap')
        bwrap_bin = shutil.which('bwrap') or (local_bwrap if os.path.isfile(local_bwrap) and os.access(local_bwrap, os.X_OK) else None)
        bwrap_probe = [bwrap_bin, '--ro-bind', '/', '/', '--dev', '/dev', '--unshare-all']
        if forbid_netns:
            bwrap_probe.append('--share-net')
        bwrap_probe.extend(['--die-with-parent', 'true'])
        has_bwrap = bool(bwrap_bin) and ok(bwrap_probe)
        has_unshare = bool(shutil.which('unshare')) and ok(['unshare', '-Ur', 'true'])
        has_netns = (not forbid_netns) and (has_bwrap or (bool(shutil.which('unshare')) and ok(['unshare', '-Ur', '-n', 'true'])))
        if has_bwrap:
            caps.append('bwrap')
        if has_netns:
            caps.append('netns')
        if has_unshare:
            caps.append('unshare')
        if has_bwrap or has_unshare:
            caps.append('sandbox_bwrap')
        py = (self.cfg.get('env') or {}).get('XP_PY')
        if py and os.access(py, os.X_OK) and ok([py, '-c', 'import importlib.util,sys;sys.exit(0 if importlib.util.find_spec("vllm") else 1)'], 30):
            caps.append('vllm')
        cfg_caps = list(self.cfg.get('caps') or [])
        if (self.cfg.get('drive_probe', True) is not False
                and os.environ.get('XK_SKIP_DRIVE_PROBE') != '1'
                and 'drive' not in cfg_caps and 'no_drive' not in cfg_caps):
            caps.append('drive' if self._probe_drive_access() else 'no_drive')
        if self._is_wsl_mirrored_loopback():
            caps.append('wsl_mirrored_loopback')
        self.caps = caps + [c for c in cfg_caps if c not in caps]     # append statically configured capabilities

    _ORPHAN_PY_WHITELIST = (
        'agent.py', 'mem_guard.py', 'gpu_idle_guard.py', 'hub.py', 'colab.py',
        'jupyter', 'ipykernel', 'vscode', 'tensorboard',
        '-m x_sched', 'bin/x-sched',       # scheduler daemons started as `python -m x_sched...` or via the console script
    )

    @staticmethod
    def _parse_proc_stat(st):
        lp, rp = st.find('('), st.rfind(')')
        if lp < 0 or rp <= lp:
            return None
        comm = st[lp + 1:rp][:48]
        fields = st[rp + 2:].split()
        if len(fields) < 20:
            return None
        try:
            return dict(
                comm=comm, state=fields[0], ppid=int(fields[1]), pgrp=int(fields[2]), sid=int(fields[3]),
                utime=int(fields[11]), stime=int(fields[12]), start_ticks=int(fields[19]),
            )
        except ValueError:
            return None

    _TRANSIENT_D_WCHANS = frozenset(('folio_wait_bit_common', 'wait_on_page_bit_common', 'wait_on_page_bit', 'io_schedule', 'blk_mq_get_tag'))
    _NON_JOB_DAEMON_COMMS = frozenset(('hermes', 'node', 'sshd', 'tailscaled', 'dockerd', 'containerd', 'rclone', 'code', 'cursor', 'syncthing'))

    def scan_d_zombies(self, job_by_pgid=None, proc='/proc', uid=None, agent_pid=None):
        """Non-blocking scan (run outside self.lock) for long-lived stale processes owned by this uid:
        1) D-state zombies (kind='d_state'): reads only /proc/uptime, stat, and wchan (never cmdline/environ/cwd on D-state processes);
           ignores mangled C++ wchan (_ZN...) and restricts uid=0 containers to agent/job descendants.
        2) High-CPU orphaned Python processes (kind='orphan_py'): owned by this uid, non-D, reparented to init/systemd,
           age >= d_zombie_min_age_s, sustained CPU >= orphan_py_min_cpu, not in active jobs or protected_processes."""
        if not os.path.isdir(proc):
            return []
        try:
            with open(os.path.join(proc, 'uptime')) as _uf:
                uptime_s = float(_uf.read().split()[0])
            hz = float(os.sysconf('SC_CLK_TCK') or 100)
        except (OSError, ValueError, AttributeError):
            return []
        cfg = getattr(self, 'cfg', None) or {}
        min_age_s = float(cfg.get('d_zombie_min_age_s', 86400.0))
        min_cpu = float(cfg.get('orphan_py_min_cpu', 0.30))
        raw_protected = cfg.get('protected_processes') or ()
        if isinstance(raw_protected, str):
            raw_protected = [x for x in raw_protected.split(',') if x.strip()]
        orphan_whitelist = self._ORPHAN_PY_WHITELIST + tuple(
            str(x).strip().lower() for x in raw_protected if str(x).strip()
        )
        my_uid = os.getuid() if uid is None else int(uid)
        me = os.getpid() if agent_pid is None else int(agent_pid)
        jmap = {int(k): v for k, v in (job_by_pgid or {}).items()}
        live_attempts = set(getattr(self, 'jobs', None) or {}) | set(getattr(self, 'waiting', None) or {})
        try:
            entries = os.listdir(proc)
        except OSError:
            return []

        own_procs = {}
        for pid_s in entries:
            if not pid_s.isdigit():
                continue
            pid = int(pid_s)
            pdir = os.path.join(proc, pid_s)
            try:
                if os.stat(pdir).st_uid != my_uid:
                    continue
                with open(os.path.join(pdir, 'stat')) as _sf:
                    inf = self._parse_proc_stat(_sf.read())
            except OSError:
                continue
            if inf is not None:
                own_procs[pid] = inf

        ext_procs = {}

        def anc_info(p):
            if p in own_procs:
                return own_procs[p]
            if p in ext_procs:
                return ext_procs[p]
            inf = None
            if p > 0:
                try:
                    with open(os.path.join(proc, str(p), 'stat')) as _af:
                        inf = self._parse_proc_stat(_af.read())
                except OSError:
                    inf = None
            ext_procs[p] = inf
            return inf

        def job_of(p):
            cur = p
            seen = set()
            for _ in range(32):
                if cur in seen or cur <= 0:
                    break
                seen.add(cur)
                inf = own_procs.get(cur)
                if inf is None:
                    hit = jmap.get(cur)
                    if hit:
                        return hit
                    break
                hit = jmap.get(cur) or jmap.get(inf['pgrp']) or jmap.get(inf['ppid'])
                if hit:
                    return hit
                cur = inf['ppid']
            return ('', '')

        cmd_cache = {}
        env_cache = {}
        d_thr_cache = {}

        def has_d_thread(p):
            if p in d_thr_cache:
                return d_thr_cache[p]
            inf = own_procs.get(p)
            if inf and inf['state'] == 'D':
                d_thr_cache[p] = True
                return True
            tdir = os.path.join(proc, str(p), 'task')
            res = False
            if os.path.isdir(tdir):
                try:
                    for tid in os.listdir(tdir):
                        if not tid.isdigit():
                            continue
                        with open(os.path.join(tdir, tid, 'stat')) as _tf:
                            tinf = self._parse_proc_stat(_tf.read())
                        if tinf and tinf['state'] == 'D':
                            res = True
                            break
                except OSError:
                    pass
            d_thr_cache[p] = res
            return res

        def read_non_d_cmdline(p):
            if p in cmd_cache:
                return cmd_cache[p]
            inf = own_procs.get(p)
            if not inf or has_d_thread(p):
                return ''
            txt = ''
            try:
                with open(os.path.join(proc, str(p), 'cmdline'), 'rb') as _cf:
                    raw = _cf.read(512)
                txt = raw.replace(b'\x00', b' ').decode('utf-8', errors='replace').strip()
            except OSError:
                txt = ''
            cmd_cache[p] = txt
            return txt

        def read_non_d_environ(p):
            if p in env_cache:
                return env_cache[p]
            inf = own_procs.get(p)
            if not inf or has_d_thread(p):
                return b''
            raw = b''
            try:
                with open(os.path.join(proc, str(p), 'environ'), 'rb') as _ef:
                    raw = _ef.read(16384)
            except OSError:
                raw = b''
            env_cache[p] = raw
            return raw

        our_roots = {me} | set(jmap.keys())

        def in_our_container_scope(p, allow_env=False):
            cur = p
            seen = set()
            for _ in range(32):
                if cur in seen or cur <= 0:
                    break
                seen.add(cur)
                if cur in our_roots:
                    return True
                inf = own_procs.get(cur)
                if inf is None:
                    break
                if inf['pgrp'] in our_roots or inf['ppid'] in our_roots:
                    return True
                cur = inf['ppid']
            if allow_env:
                env_b = b'\x00' + read_non_d_environ(p)
                if any(k in env_b for k in (b'\x00XK_ATTEMPT=', b'\x00XK_RTOK=', b'\x00XP_WORK=')):
                    return True
            return False

        def is_whitelisted_py(p):
            cur = p
            seen = set()
            for _ in range(16):
                if cur in seen or cur <= 0:
                    break
                seen.add(cur)
                if cur == me:
                    return True
                inf = own_procs.get(cur)
                if inf is None:
                    break
                cl = read_non_d_cmdline(cur).lower()
                if cl and any(w in cl for w in orphan_whitelist):
                    return True
                cur = inf['ppid']
            return False

        def has_live_attempt_env(p):
            if not live_attempts:
                return False
            env_b = read_non_d_environ(p)
            idx = env_b.find(b'XK_ATTEMPT=')
            if idx < 0 or (idx > 0 and env_b[idx - 1] != 0):
                return False
            end = env_b.find(b'\x00', idx)
            aid = env_b[idx + 11:end if end >= 0 else None].decode('utf-8', errors='replace')
            return aid in live_attempts

        def is_orphan_from_session(p):
            inf = own_procs.get(p)
            if not inf:
                return False
            parent = inf['ppid']
            if parent <= 1:
                return True
            anc = parent
            seen = {p}
            for _ in range(32):
                if anc in seen or anc <= 0:
                    break
                seen.add(anc)
                if anc == me:
                    return False
                ainf = anc_info(anc)
                if ainf is None:
                    return anc <= 1
                ac = ainf['comm'].lower()
                if ac.startswith(('sshd', 'tmux', 'screen', 'code', 'cursor')):
                    return False
                if ac in ('systemd', 'init', 'tini', 'dumb-init', 'docker-init'):
                    return True
                if ainf['ppid'] <= 1:
                    return True
                anc = ainf['ppid']
            return False

        def read_wchan(p):
            return _read_proc(os.path.join(proc, str(p), 'wchan')).strip()[:64]

        hist = getattr(self, '_proc_cpu_hist', None)
        if hist is None:
            hist = self._proc_cpu_hist = {}
        next_hist = {}
        d_min_samples = max(1, int(cfg.get('d_zombie_min_samples', 3)))
        d_min_span_s = float(cfg.get('d_zombie_min_span_s', 60.0))
        d_daemon_min_span_s = float(cfg.get('d_zombie_daemon_min_span_s', 1800.0))
        d_hist = getattr(self, '_d_state_hist', None)
        if d_hist is None:
            d_hist = self._d_state_hist = {}
        next_d_hist = {}
        found = []

        for pid in sorted(own_procs):
            if pid == me:
                continue
            inf = own_procs[pid]
            age_s = uptime_s - (inf['start_ticks'] / hz)
            state = inf['state']
            comm = inf['comm']
            is_py = comm == 'python' or comm.startswith(('python3', 'python2'))

            sustained_hot = False
            eff_cores = 0.0
            if is_py:
                cpu_s = (inf['utime'] + inf['stime']) / hz
                avg_cores = cpu_s / max(1.0, age_s)
                prev = hist.get(pid)
                if prev is not None and prev[2] == inf['start_ticks']:
                    dt = uptime_s - prev[0]
                    if dt >= 5.0:
                        recent_cores = max(0.0, (cpu_s - prev[1]) / dt)
                        hot = (prev[3] + 1) if recent_cores >= min_cpu else 0
                        next_hist[pid] = (uptime_s, cpu_s, inf['start_ticks'], hot)
                        sustained_hot = (hot >= 2) or (hot >= 1 and avg_cores >= min_cpu)
                        eff_cores = recent_cores
                    else:
                        next_hist[pid] = prev
                        sustained_hot = (prev[3] >= 2) or (prev[3] >= 1 and avg_cores >= min_cpu)
                        eff_cores = avg_cores
                else:
                    hot = 1 if avg_cores >= min_cpu else 0
                    next_hist[pid] = (uptime_s, cpu_s, inf['start_ticks'], hot)
                    sustained_hot = avg_cores >= min_cpu
                    eff_cores = avg_cores

            if age_s < min_age_s:
                continue

            if state == 'D':
                if my_uid == 0 and not in_our_container_scope(pid, allow_env=False):
                    continue
                wchan = read_wchan(pid)
                if wchan.startswith('_ZN'):
                    continue
                prev_d = d_hist.get(pid)
                if prev_d is not None and prev_d[0] == inf['start_ticks']:
                    first_d, streak = prev_d[1], prev_d[3] + 1
                else:
                    first_d, streak = uptime_s, 1
                d_span = max(0.0, uptime_s - first_d)
                next_d_hist[pid] = (inf['start_ticks'], first_d, uptime_s, streak)
                jname, jline = job_of(pid)
                is_slow_daemon = (not jname) and (
                    comm.lower() in self._NON_JOB_DAEMON_COMMS or wchan in self._TRANSIENT_D_WCHANS
                )
                req_span = max(d_min_span_s, d_daemon_min_span_s) if is_slow_daemon else d_min_span_s
                if streak < d_min_samples or d_span < req_span:
                    continue
                found.append(dict(pid=pid, comm=comm, kind='d_state', state='D',
                                  age_s=round(age_s), d_duration_s=round(d_span), d_samples=streak,
                                  wchan=wchan, job=jname, line=jline))
            elif is_py and sustained_hot:
                if my_uid == 0 and not in_our_container_scope(pid, allow_env=True):
                    continue
                jname, _ = job_of(pid)
                if jname or has_live_attempt_env(pid):
                    continue
                if not is_orphan_from_session(pid) or is_whitelisted_py(pid):
                    continue
                wchan = read_wchan(pid)
                cmd_snip = read_non_d_cmdline(pid)[:120]
                found.append(dict(pid=pid, comm=comm, kind='orphan_py', state=state,
                                  age_s=round(age_s), cpu_pct=round(eff_cores * 100.0, 1),
                                  wchan=wchan, cmd=cmd_snip, job='', line='scheduler'))

        self._proc_cpu_hist = next_hist
        self._d_state_hist = next_d_hist
        found.sort(key=lambda x: (-int(x.get('age_s') or 0), int(x.get('pid') or 0)))
        return found[:20]

    def run_d_zombie_scan(self, jmap, timeout_s=None, scan_fn=None):
        """Run scan_d_zombies in a single-flight daemon thread (default 10s timeout) so a stalled proc read
        never blocks the monitor loop; on timeout, reuse the last snapshot and emit one stall event."""
        cfg = getattr(self, 'cfg', None) or {}
        tmo = float(cfg.get('d_zombie_scan_timeout_s', 10.0) if timeout_s is None else timeout_s)
        prev_th = getattr(self, '_dz_thread', None)
        if prev_th is not None and prev_th.is_alive():
            if not getattr(self, '_dz_stall_warned', False):
                self._dz_stall_warned = True
                if hasattr(self, 'emit') and hasattr(self, 'outbox'):
                    self.emit('d_zombie_scan_stalled', timeout_s=tmo)
                print(json.dumps(dict(ts=time.time(), event='D_ZOMBIE_SCAN_STALLED', timeout_s=tmo)), flush=True)
            return getattr(self, 'd_zombies', None) or []

        if getattr(self, '_dz_stall_warned', False):
            self._dz_stall_warned = False
            print(json.dumps(dict(ts=time.time(), event='D_ZOMBIE_SCAN_RECOVERED')), flush=True)

        fn = scan_fn or self.scan_d_zombies
        done = threading.Event()

        def _worker():
            try:
                self.d_zombies = fn(jmap)
            except Exception as exc:  # noqa: BLE001
                print(json.dumps(dict(ts=time.time(), event='D_ZOMBIE_SCAN_ERR', error=repr(exc)[:200])), flush=True)
            finally:
                done.set()

        th = threading.Thread(target=_worker, name='xk-dz-scan', daemon=True)
        self._dz_thread = th
        th.start()
        if done.wait(max(0.05, tmo)):
            return getattr(self, 'd_zombies', None) or []

        self._dz_stall_warned = True
        if hasattr(self, 'emit') and hasattr(self, 'outbox'):
            self.emit('d_zombie_scan_stalled', timeout_s=tmo)
        print(json.dumps(dict(ts=time.time(), event='D_ZOMBIE_SCAN_STALLED', timeout_s=tmo)), flush=True)
        return getattr(self, 'd_zombies', None) or []

    @staticmethod
    def _is_elf_executable(path: str) -> bool:
        try:
            if not (os.path.isfile(path) and os.access(path, os.X_OK)):
                return False
            with open(path, 'rb') as fh:
                return fh.read(4) == b'\x7fELF'
        except OSError:
            return False

    @classmethod
    def _find_real_bwrap(cls, exclude_dir: str, search_path: str | None = None) -> str:
        """Resolve canonical real ELF bwrap binary in Python (never matches shell wrappers or exclude_dir)."""
        excl = os.path.realpath(exclude_dir) if exclude_dir else ''
        raw_path = os.environ.get('PATH', '') if search_path is None else search_path
        dirs = [d for d in raw_path.split(os.pathsep) if d]
        for fallback in ('/usr/bin', '/bin', '/usr/local/bin', os.path.expanduser('~/.local/bin')):
            if fallback not in dirs:
                dirs.append(fallback)
        seen = set()
        for d in dirs:
            rd = os.path.realpath(d)
            if not rd or rd == excl or rd in seen:
                continue
            seen.add(rd)
            cand = os.path.join(d, 'bwrap')
            if cls._is_elf_executable(cand):
                rcand = os.path.realpath(cand)
                if os.path.dirname(rcand) != excl:
                    return rcand
        return ''

    def _ensure_bwrap_netns_guard(self, real_bwrap: str | None = None):
        """Defense-in-depth bwrap PATH guard on WSL2 / forbid_bwrap_netns hosts.
        - Hardcodes real ELF bwrap path resolved in Python (no runtime PATH search -> zero mutual recursion).
        - Guards re-entrancy via _XK_BWRAP_GUARD_ACTIVE=1.
        - Parses bwrap options with full arity table and stops at -- or first positional COMMAND.
        - Refuses (exit 125) --unshare-net or --unshare-all without --share-net."""
        bdir = os.path.join(self.path('runtime'), 'bin')
        os.makedirs(bdir, exist_ok=True)
        wp = os.path.join(bdir, 'bwrap')
        resolved = real_bwrap if real_bwrap is not None else ((self.cfg or {}).get('bwrap_real_bin') or self._find_real_bwrap(bdir))
        script = (
            '#!/bin/sh\n'
            '# xkernel netns guard: refuses CLONE_NEWNET when network namespaces are disabled on this host\n'
            '# without silently weakening network-isolation experiment contracts.\n'
            f'REAL_BWRAP={shlex.quote(str(resolved or ""))}\n'
            'if [ -z "$REAL_BWRAP" ] || [ ! -x "$REAL_BWRAP" ]; then\n'
            '  echo "[xkernel] netns guard: real ELF bwrap not found ($REAL_BWRAP)" >&2\n'
            '  exit 127\n'
            'fi\n'
            'if [ "${_XK_BWRAP_GUARD_ACTIVE:-0}" = "1" ]; then\n'
            '  exec "$REAL_BWRAP" "$@"\n'
            'fi\n'
            'export _XK_BWRAP_GUARD_ACTIVE=1\n'
            'has_unshare_net=0\n'
            'has_unshare_all=0\n'
            'has_share_net=0\n'
            'check_bwrap_args() {\n'
            '  while [ $# -gt 0 ]; do\n'
            '    case "$1" in\n'
            '      --) break ;;\n'
            '      --unshare-net) has_unshare_net=1; shift ;;\n'
            '      --unshare-all) has_unshare_all=1; shift ;;\n'
            '      --share-net) has_share_net=1; shift ;;\n'
            '      --help|--version|--unshare-user|--unshare-user-try|--unshare-ipc|--unshare-pid|\\\n'
            '      --unshare-uts|--unshare-cgroup|--unshare-cgroup-try|--disable-userns|\\\n'
            '      --assert-userns-disabled|--clearenv|--new-session|--die-with-parent|--as-pid-1)\n'
            '        shift ;;\n'
            '      --args|--argv0|--userns|--userns2|--pidns|--uid|--gid|--hostname|--chdir|\\\n'
            '      --unsetenv|--lock-file|--sync-fd|--remount-ro|--exec-label|--file-label|\\\n'
            '      --proc|--dev|--tmpfs|--mqueue|--dir|--seccomp|--add-seccomp-fd|--block-fd|\\\n'
            '      --userns-block-fd|--info-fd|--json-status-fd|--cap-add|--cap-drop|--perms|--size)\n'
            '        shift; [ $# -gt 0 ] && shift ;;\n'
            '      --setenv|--bind|--bind-try|--dev-bind|--dev-bind-try|--ro-bind|--ro-bind-try|\\\n'
            '      --bind-fd|--ro-bind-fd|--file|--bind-data|--ro-bind-data|--symlink|--chmod)\n'
            '        shift; [ $# -gt 0 ] && shift; [ $# -gt 0 ] && shift ;;\n'
            '      -*) shift ;;\n'
            '      *) break ;;\n'
            '    esac\n'
            '  done\n'
            '}\n'
            'check_bwrap_args "$@"\n'
            'if [ "$has_unshare_net" = "1" ] || { [ "$has_unshare_all" = "1" ] && [ "$has_share_net" = "0" ]; }; then\n'
            '  echo "[xkernel] netns guard: network namespace creation is forbidden on this host; add # requires_cap=netns to run on native Linux, or enforce offline isolation via seccomp with explicit --share-net." >&2\n'
            '  exit 125\n'
            'fi\n'
            'exec "$REAL_BWRAP" "$@"\n'
        )
        try:
            cur = open(wp, encoding='utf-8').read() if os.path.exists(wp) else None
        except OSError:
            cur = None
        if cur != script:
            with open(wp + '.tmp', 'w', encoding='utf-8') as f:
                f.write(script)
            os.chmod(wp + '.tmp', 0o755)
            os.replace(wp + '.tmp', wp)
        return bdir
