"""GPU/CPU/process/PSS/D-state/rate sampling and host-side receipts."""
from __future__ import annotations

import json, os, re, shutil, subprocess, sys, threading, time

from ._header import (
    CPU_RCPT_V,
    MEM_FILE_FRAC,
    _job_gpu_list,
    _read_json,
    _read_proc,
    job_group,
)


def effective_available_gib():
    """Return (available, total) GiB: min of MemAvailable and cgroup headroom (limit - (current - inactive_file)); uses vm_stat on macOS."""
    if os.path.exists('/proc/meminfo'):
        mi = {l.split(':')[0]: int(l.split()[1]) for l in open('/proc/meminfo')}
        avail, total = mi.get('MemAvailable', 0) * 1024, mi.get('MemTotal', 0) * 1024
        try:
            mx = open('/sys/fs/cgroup/memory.max').read().strip()
            if mx.isdigit():
                cur = int(open('/sys/fs/cgroup/memory.current').read().strip() or 0)
                inactive = next((int(l.split()[1]) for l in open('/sys/fs/cgroup/memory.stat') if l.startswith('inactive_file ')), 0)
                avail, total = min(avail, max(0, int(mx) - (cur - inactive))), min(total, int(mx))
        except (OSError, ValueError):
            pass
        return avail / 2**30, total / 2**30
    total = int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout.strip())
    vm = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    page = int(vm.split('page size of')[1].split()[0]) if 'page size of' in vm else 4096
    pages = {l.split(':')[0].strip(): int(l.split(':')[1].strip().rstrip('.')) for l in vm.splitlines()[1:] if ':' in l}
    free = sum(pages.get(k, 0) for k in ('Pages free', 'Pages inactive', 'Pages speculative', 'Pages purgeable'))
    return free * page / 2**30, total / 2**30


GROUP_TICKS = {}     # pgid -> cumulative utime+stime (+ cutime+cstime) ticks from latest scan; updated by group_mem_gib
GROUP_D_STATE = {}   # pgid -> {'pids': [...], 'wchan': str} for child processes currently in kernel D state


def _pss_charge_kb(path):
    """Host memory charge (KiB) for one process: Pss_Anon + Pss_Shmem + MEM_FILE_FRAC * Pss_File (default 0.3).
    Discounting reclaimable file-backed page cache avoids overcharging mmap-heavy workloads; real memory pressure is guarded by MemAvailable (mem_floor_gib).
    Falls back to full Pss when the kernel does not report Pss_Anon."""
    v = {}
    with open(path) as f:
        for l in f:
            k = l.split(':', 1)[0]
            if k in ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem'):
                v[k] = int(l.split()[1])
    if 'Pss_Anon' not in v:
        return v.get('Pss', 0)
    return v['Pss_Anon'] + v.get('Pss_Shmem', 0) + MEM_FILE_FRAC * v.get('Pss_File', 0)


def group_mem_gib(pgids, proc='/proc'):
    """Return {pgid: GiB} for the given groups via /proc/<pid>/smaps_rollup on Linux (see _pss_charge_kb) or ps RSS elsewhere.
    On Linux, also accumulates utime+stime+cutime+cstime into GROUP_TICKS (including reaped short-lived children)
    and falls back to session ID and PPID ancestry so wrappers like `timeout` or setsid children stay attributed."""
    want, out = set(pgids), {g: 0.0 for g in pgids}
    if not want:
        return out
    if os.path.isdir(os.path.join(proc, 'self')):
        ticks = {g: 0 for g in want}
        d_state = {}
        # Build a full (pid -> state, ppid, pgid, sid, ticks, path) table, attribute whole trees via pgid/sid/PPID,
        # and record D-state processes and wchan (skipping smaps_rollup on D-state processes to avoid NFS mmap_lock stalls).
        ptbl = {}
        for e in os.scandir(proc):
            if not e.name.isdigit():
                continue
            try:
                f_ = open(e.path + '/stat').read().rsplit(')', 1)[1].split()
                ptbl[int(e.name)] = (f_[0], int(f_[1]), int(f_[2]), int(f_[3]),
                                     int(f_[11]) + int(f_[12]) + int(f_[13]) + int(f_[14]), e.path)
            except (OSError, ValueError, IndexError, StopIteration):
                continue
        for pid, (st, ppid, pgid, sid, tk, epath) in ptbl.items():
            g = pgid if pgid in want else (sid if sid in want else None)
            if g is None:
                seen, cur = {pid}, ppid
                while cur > 1 and cur not in seen:
                    if cur in want:
                        g = cur
                        break
                    seen.add(cur)
                    pinfo = ptbl.get(cur)
                    if not pinfo:
                        break
                    if pinfo[2] in want:
                        g = pinfo[2]
                        break
                    if pinfo[3] in want:
                        g = pinfo[3]
                        break
                    cur = pinfo[1]
            if g in want:
                ticks[g] += tk
                if st == 'D':
                    wchan = _read_proc(epath + '/wchan').strip()[:80]
                    ent = d_state.setdefault(g, dict(pids=[], wchan=''))
                    ent['pids'].append(pid)
                    if wchan and wchan != '0' and not ent['wchan']:
                        ent['wchan'] = wchan
                else:
                    try:
                        out[g] += _pss_charge_kb(epath + '/smaps_rollup') / 2**20
                    except OSError:
                        pass
        GROUP_TICKS.clear()
        GROUP_TICKS.update(ticks)
        GROUP_D_STATE.clear()
        GROUP_D_STATE.update(d_state)
        return out
    ps = subprocess.run(['ps', '-axo', 'pgid=,sess=,rss='], capture_output=True, text=True).stdout
    for line in ps.splitlines():
        f_ = line.split()
        try:
            g, rss = int(f_[0]), int(f_[-1])
        except (ValueError, IndexError):
            continue
        if g not in want and len(f_) == 3 and f_[1].isdigit():   # macOS sess is a kernel pointer, not a numeric SID
            g = int(f_[1])
        if g in want:
            out[g] += rss / 2**20
    return out


def tick_cores(prev_t, cur_t, debt, dt_s, hz, cap):
    """Compute per-group CPU cores for this interval plus updated tick debt.
    Because /proc scans are non-atomic, child reaping between reads can cause temporary negative deltas or spikes;
    negative deltas carry forward as one-interval debt and per-interval cores are capped at host core count."""
    per, new_debt = {}, {}
    for g, c in cur_t.items():
        if g not in prev_t:
            continue
        raw = c - prev_t[g]
        val = raw + debt.get(g, 0)
        new_debt[g] = min(0, raw)
        per[g] = min(float(cap), max(0.0, val / (dt_s * hz)))
    return per, new_debt


def _nvidia_smi_exe(src):
    """Resolve executable path for a `nvidia-smi:<path>` gpu_source; falls back to PATH lookup, and to where WSL has it."""
    if not isinstance(src, str) or not src.startswith('nvidia-smi:'):
        return None
    exe = src.split(':', 1)[1].strip()
    return exe or shutil.which('nvidia-smi') or next((p for p in ('/usr/bin/nvidia-smi', '/usr/lib/wsl/lib/nvidia-smi') if os.path.isfile(p)), None)


_LIBCUDA_VRAM_PROBE = (
    "import ctypes, json, sys\n"
    "ids = sys.argv[1:]\n"
    "cu = ctypes.CDLL('libcuda.so.1')\n"
    "if cu.cuInit(0) != 0: sys.exit(2)\n"
    "cnt = ctypes.c_int()\n"
    "if cu.cuDeviceGetCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0: sys.exit(3)\n"
    "out = {}\n"
    "for pos, gid in enumerate(ids):\n"
    "    if pos >= cnt.value: break\n"
    "    dev = ctypes.c_int()\n"
    "    if cu.cuDeviceGet(ctypes.byref(dev), pos) != 0: continue\n"
    "    nbuf = ctypes.create_string_buffer(128)\n"
    "    name = nbuf.value.decode('utf-8', 'replace').strip() if (hasattr(cu, 'cuDeviceGetName') and cu.cuDeviceGetName(nbuf, 128, dev) == 0) else 'GPU'\n"
    "    ctx = ctypes.c_void_p()\n"
    "    if cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) != 0: continue\n"
    "    try:\n"
    "        free, total = ctypes.c_size_t(), ctypes.c_size_t()\n"
    "        if cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) == 0 and total.value > 0:\n"
    "            tm = total.value / (1024.0 * 1024.0)\n"
    "            fm = free.value / (1024.0 * 1024.0)\n"
    "            out[gid] = {'total_mib': round(tm, 2), 'used_mib': round(max(0.0, tm - fm), 2), 'free_mib': round(fm, 2), 'name': name or 'GPU'}\n"
    "    finally:\n"
    "        cu.cuCtxDestroy_v2(ctx)\n"
    "print(json.dumps(out))\n"
)


def _is_nvml_mismatch_output(stdout, stderr):
    """True only when nvidia-smi specifically failed due to NVML driver/library version mismatch."""
    txt = f"{stderr or ''}\n{stdout or ''}".lower()
    return 'driver/library version mismatch' in txt or ('nvml' in txt and 'version mismatch' in txt)


def _probe_gpus_via_libcuda(gpu_ids, *, timeout_s=12):
    """Query GPU VRAM via libcuda.so.1 in a short-lived subprocess so the agent never retains a CUDA context."""
    ids = [str(g) for g in (gpu_ids or ()) if re.fullmatch(r'[0-9]+', str(g))]
    if not ids:
        return None
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = ','.join(ids)
    try:
        proc = subprocess.run(
            [sys.executable, '-I', '-B', '-c', _LIBCUDA_VRAM_PROBE, *ids],
            capture_output=True, text=True, timeout=timeout_s, env=env,
        )
        if proc.returncode != 0:
            return None
        data = json.loads((proc.stdout or '').strip() or '{}')
        if not isinstance(data, dict) or not data:
            return None
        return data
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _reading(text):
    """A number from nvidia-smi. 0 for what a GPU does not have, such as the utilization with MIG. None if the GPU does not answer."""
    try:
        return float(text)
    except ValueError:
        return 0.0 if text.strip('[]').lower() in ('n/a', 'not supported') else None


class TelemetryMixin:
    """Sampling, GPU/CPU telemetry, progress rates, and resource receipts."""

    def gpu_state(self):
        """Return {index: {used, util, temp, ext}}, or None if unreadable (blocks new GPU jobs). ext is external VRAM (None if unknown)."""
        src = self.cfg.get('gpu_source', '')
        try:
            if src.startswith('statusfile:'):
                st = json.load(open(src.split(':', 1)[1]))
                if not st.get('ok', True) or time.time() - st.get('ts', 0) > 180:
                    return None
                rows = st.get('gpus') or {next(iter(self.gpus), '0'): st}
                return {str(k): dict(used=v['mem_used_mib'] / 1024, util=float(v['util_pct']), temp=float(v.get('temp_c', 0)),
                                     ext=v.get('external_mib', 0) / 1024 if 'external_mib' in v else None) for k, v in rows.items()}
            if not src.startswith('nvidia-smi:'):
                return {}
            exe = _nvidia_smi_exe(src)
            if not exe:
                return {} if not self.gpus else None
            sample = subprocess.run([exe, '--query-gpu=index,memory.used,utilization.gpu,temperature.gpu,uuid', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=25)
            if sample.returncode != 0:
                if _is_nvml_mismatch_output(sample.stdout, sample.stderr):
                    first_line = ((sample.stderr or sample.stdout or '').strip().splitlines() or ['NVML version mismatch'])[0]
                    self.nvml_mismatch = first_line[:200]
                    if self.cfg.get('allow_nvml_mismatch_fallback'):
                        obs_ts, raw = self._libcuda_gpu_rows()
                        if raw:
                            return {
                                gid: dict(
                                    used=round(float(row['used_mib']) / 1024.0, 4),
                                    free=round(float(row['free_mib']) / 1024.0, 4),
                                    total=round(float(row['total_mib']) / 1024.0, 4),
                                    util=0.0, temp=0.0, ext=None, obs_ts=obs_ts,
                                    nvml_fallback='libcuda',
                                )
                                for gid, row in raw.items()
                            }
                else:
                    self.nvml_mismatch = None
                return None
            self.nvml_mismatch = None
            out = sample.stdout
            r, uuids = {}, {}
            for line in out.strip().splitlines():
                f = [x.strip() for x in line.split(',')]
                if len(f) < 5 or not f[0].isdigit() or None in (row := [_reading(x) for x in f[1:4]]):
                    continue                             # a warning, or a GPU that has failed: the others still work
                r[f[0]] = dict(used=row[0] / 1024, util=row[1], temp=row[2], ext=None)
                uuids[f[4]] = f[0]
            if not r and self.gpus:
                return None
            if self.cfg.get('device_pids_foreign'):
                # Inside containers with host PIDs, process ownership cannot be matched directly;
                # treat compute PIDs first seen before our earliest job on that GPU as external (ext_known) as a lower bound.
                for g in r.values():
                    g['pids_foreign'] = True
                apps = subprocess.run([exe, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                                      capture_output=True, text=True, timeout=10)
                if apps.returncode == 0:
                    now, seen, live = time.time(), self._pid_seen(), set()
                    first = {}
                    with self.lock:
                        for j in self.jobs.values():
                            for gi in _job_gpu_list(j):
                                first[gi] = min(first.get(gi, now), j.get('t0') or now)
                    for g in r.values():
                        g['ext_known'] = 0.0
                        g['card_own_procs'] = 0
                    for line in apps.stdout.splitlines():
                        f = [x.strip() for x in line.split(',')]
                        if len(f) < 3 or not f[1].isdigit():
                            continue
                        i = uuids.get(f[0])
                        if i is None:
                            continue
                        key = f[0] + ':' + f[1]
                        live.add(key)
                        t = seen.setdefault(key, now)
                        if t < first.get(i, now) - 5:
                            r[i]['ext_known'] += float(f[2]) / 1024 if f[2].replace('.', '').isdigit() else 0.0
                        elif i in first:
                            r[i]['card_own_procs'] += 1
                    self._pid_seen_save({k: v for k, v in seen.items() if k in live})
                return r
            apps = subprocess.run([exe, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                                  capture_output=True, text=True, timeout=60)
            if apps.returncode == 0:
                own = {j['pid'] for j in self.jobs.values()}
                for g in r.values():
                    g['ext'], g['own'], g['own_procs'], g['card_own_procs'] = 0.0, {}, {}, 0
                has_proc = os.path.isdir('/proc/1')
                parsed_apps, n_local = [], 0
                for line in apps.stdout.splitlines():
                    f = [x.strip() for x in line.split(',')]
                    if len(f) < 3:
                        continue
                    gu, pid, mib = f[:3]
                    g = r.get(uuids.get(gu))
                    if g is None or not pid.isdigit():
                        continue
                    try:
                        pg = self._resolve_job_pid(int(pid), own)
                    except OSError:
                        pg = None
                    if pg in own or (has_proc and os.path.exists(f'/proc/{pid}')):
                        n_local += 1
                    parsed_apps.append((gu, uuids.get(gu), pid, mib, pg))
                has_gpu_job = any(bool(_job_gpu_list(j)) for j in self.jobs.values())
                if has_proc and parsed_apps and n_local == 0 and has_gpu_job:
                    now, seen, live = time.time(), self._pid_seen(), set()
                    first = {}
                    with self.lock:
                        for j in self.jobs.values():
                            for gi in _job_gpu_list(j):
                                first[gi] = min(first.get(gi, now), j.get('t0') or now)
                    for g in r.values():
                        g['pids_foreign'] = True
                        g['ext'] = None
                        g.pop('own', None)
                        g.pop('own_procs', None)
                        g['ext_known'] = 0.0
                        g['card_own_procs'] = 0
                    for gu, i, pid, mib, _ in parsed_apps:
                        key = gu + ':' + pid
                        live.add(key)
                        t = seen.setdefault(key, now)
                        if t < first.get(i, now) - 5:
                            r[i]['ext_known'] += float(mib) / 1024 if mib.replace('.', '').isdigit() else 0.0
                        elif i in first:
                            r[i]['card_own_procs'] += 1
                    self._pid_seen_save({k: v for k, v in seen.items() if k in live})
                else:
                    for _, i, _, mib, pg in parsed_apps:
                        g = r[i]
                        if pg in own:
                            g['own_procs'][pg] = g['own_procs'].get(pg, 0) + 1
                            g['card_own_procs'] += 1
                        if g['ext'] is None or not mib.replace('.', '').isdigit():
                            g['ext'], g['own'] = None, {}            # WSL does not say how much each process uses
                        elif pg in own:
                            g['own'][pg] = g['own'].get(pg, 0.0) + float(mib) / 1024
                        else:
                            g['ext'] += float(mib) / 1024
                    for g in r.values():
                        if g['ext'] is None:
                            del g['own']                 # as if nvidia-smi had not listed any processes
            return r
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
            return None

    def _pid_seen(self):
        if getattr(self, '_seen', None) is None:       # persisted so restarts still know which PIDs predated our jobs
            self._seen = _read_json(self.path('memory', 'gpu_pids_seen.json'), {}) or {}
        return self._seen

    def _pid_seen_save(self, seen):
        changed = set(seen) != set(self._seen or {})
        self._seen = seen
        if changed:
            self._persist_json(self.path('memory', 'gpu_pids_seen.json'), seen, label='pid_seen')

    def _share_util_mean(self, idx, cur_util, now=None):
        """Evaluate shared-mode GPU utilization over a sliding window (default 60s) to ignore brief spikes and transient dips."""
        now = time.time() if now is None else float(now)
        win = float(self.cfg.get('share_util_window_s', 60.0))
        hist = getattr(self, '_util_hist', None)
        if hist is None:
            hist = self._util_hist = {}
        buf = hist.setdefault(str(idx), [])
        u = float(cur_util or 0.0)
        if buf and buf[-1][0] == now:
            buf[-1] = (now, u)
        else:
            buf.append((now, u))
        if win > 0:
            cut = now - win
            buf[:] = [(t, v) for t, v in buf if t >= cut]
        return sum(v for _, v in buf) / len(buf) if buf else u

    def _share_ext_peak(self, idx, cur_ext=None, now=None):
        """Track sliding-window peak external VRAM (default 10m) on shared GPUs to avoid OOM;
        clear immediately once external VRAM stays below clear_gib for clear_s seconds."""
        now = time.time() if now is None else float(now)
        win = float(self.cfg.get('share_mem_window_s', 600.0))
        clear_gib = float(self.cfg.get('share_mem_clear_gib', 0.5))
        clear_s = float(self.cfg.get('share_mem_clear_s', 30.0))
        hist = getattr(self, '_ext_hist', None)
        if hist is None:
            hist = self._ext_hist = {}
        zs = getattr(self, '_ext_zero_since', None)
        if zs is None:
            zs = self._ext_zero_since = {}
        k = str(idx)
        buf = hist.setdefault(k, [])
        if cur_ext is not None:
            e = max(0.0, float(cur_ext))
            if e < clear_gib:
                if zs.get(k) is None:
                    zs[k] = now
                if now - zs[k] >= clear_s:
                    buf.clear()
            else:
                zs[k] = None
            if buf and buf[-1][0] == now:
                buf[-1] = (now, max(buf[-1][1], e))
            else:
                buf.append((now, e))
        if win > 0:
            cut = now - win
            buf[:] = [(t, v) for t, v in buf if t >= cut]
        return max((v for _, v in buf), default=(max(0.0, float(cur_ext)) if cur_ext is not None else 0.0))

    def _pol(self, key, default=None):
        """Resolve policy setting: prefer hub policy_overrides from heartbeat response, falling back to local agent.json."""
        ov = getattr(self, 'policy_ov', None) or {}
        return ov[key] if ov.get(key) is not None else self.cfg.get(key, default)

    def cards(self, now=None):
        """Build heartbeat card states: cap limits by external usage, and apply gpus_file rules for reserve/shared GPUs."""
        now = time.time() if now is None else float(now)
        mode, gs, out = self.cfg.get('slot_mode', 'owned'), self.gs, {}
        listed = None
        if self.cfg.get('gpus_file'):
            listed = {str(k): float(v) for k, v in (_read_json(self.cfg['gpus_file'], {}) or {}).items()}
        margin = float(self._pol('gpu_margin_gib', 2.0))
        share_pct = float(self._pol('share_util_pct', 50))
        cap_ov = self._pol('gpu_cap_gib', None)
        pmode = (getattr(self, 'policy_ov', None) or {}).get('mode')
        for idx, g in self.gpus.items():
            glim = min(float(g['limit_gib']), float(cap_ov)) if cap_ov is not None else float(g['limit_gib'])
            row = dict(tier=g['tier'], total_gib=g['total_gib'], limit_gib=round(glim, 2), state='up',
                       cap_gib=round(max(0.0, min(glim, g['total_gib'] - margin)), 2))       # what it offers when nobody else uses it
            if pmode:
                row['policy_mode'] = pmode
            if 'acquire_cost' in g:
                row['acquire_cost'] = g['acquire_cost']
            mine = [j for j in self.jobs.values() if idx in _job_gpu_list(j)]
            s = (gs or {}).get(idx)
            if gs is None or (gs and s is None):
                row.update(state='down', why='nvidia-smi does not list this GPU' if gs else 'nvidia-smi does not work there'
                           + (f': {self.nvml_mismatch}. A restart of the machine usually helps' if getattr(self, 'nvml_mismatch', None) else ''))
            eff_ext = 0.0
            if s:
                own = sum(max(j.get('vram_gib') or 0, j.get('gpu_gib') or 0) for j in mine)
                ext = s['ext'] if s.get('ext') is not None else max(s.get('ext_known') or 0.0, s['used'] - own)
                eff_ext = ext
                ext_peak = None
                if mode == 'shared':
                    ext_obs = s['ext'] if s.get('ext') is not None else (s.get('ext_known') if mine else s.get('used'))
                    ext_peak = self._share_ext_peak(idx, ext_obs, now)
                    eff_ext = max(ext, ext_peak)
                row.update(used_gib=round(s['used'], 2), util=s['util'], external_gib=round(ext, 2),
                           limit_gib=round(max(0.0, min(glim, g['total_gib'] - eff_ext - margin)), 2))
                if s.get('ext') is not None and gs is not getattr(self, '_yielded_sample', None):
                    row['observed_external_gib'] = s['ext']
                if ext_peak is not None:
                    row['external_peak_gib'] = round(ext_peak, 2)
            if listed is not None and row['state'] == 'up':
                if idx in listed:
                    row['limit_gib'] = min(row['limit_gib'], listed[idx])
                elif mode == 'reserve':
                    row['state'] = 'acquirable' if self.cu_gate(idx) else 'down'
                else:
                    row.update(state='reclaim' if mine else 'absent', why='gpus_file does not list it')
            u_avg = None
            if mode == 'shared':
                if mine:
                    _uh = getattr(self, '_util_hist', None)
                    if _uh is not None:
                        _uh.pop(str(idx), None)
                elif s:
                    u_avg = self._share_util_mean(idx, s['util'], now)
                    row['util_avg'] = round(u_avg, 1)
            if mode == 'shared' and s and row['state'] == 'up' and not mine:
                # External usage only gates placement on idle cards; active cards rely on gpus_file for reclamation.
                idle = float(self._pol('idle_mem_gib', 2.0))
                if eff_ext > idle:           # sliding-window peak VRAM
                    row.update(state='absent', why=f"others use {eff_ext:.1f} of its {g['total_gib']:g} GiB, and a shared node gives jobs a GPU only below {idle:g} GiB")
                elif u_avg is not None and u_avg > share_pct:
                    row.update(state='absent', why=f'others keep it {u_avg:.0f}% busy, and a shared node gives jobs a GPU only below {share_pct:.0f}%')
            out[idx] = row
        return out

    def checkpoint_ts(self, j, now):
        """Read checkpoint timestamp from <root>/checkpoints/<name>.json or the latest stable mtime of declared checkpoint_files."""
        rec = _read_json(self.path('checkpoints', j['name'] + '.json'), {}) or {}
        try:
            ts = float(rec['checkpoint_ts'])
            if j['t0'] <= ts <= now + 5:
                return ts
        except (KeyError, TypeError, ValueError):
            pass
        best = None
        for p in j.get('checkpoint_files') or []:
            if os.path.isabs(p) or '..' in p.split('/'):
                continue
            try:
                st = os.stat(os.path.join(j.get('cwd') or self.work, p))
                if st.st_size > 0 and j['t0'] <= st.st_mtime <= now - 5:
                    best = max(best or 0, st.st_mtime)
            except OSError:
                continue
        return best

    def preempt_cost(self, j, now):
        if j.get('array'):
            return now - j.get('item_t0', now)
        base = j.get('ckpt_ts') if j.get('resumable') and j.get('ckpt_ts') else j['t0']
        return now - base

    def sample(self, now):
        cfg = self.cfg
        # Use short warmup and final windows so short GPU jobs still produce valid utilization and CPU receipts.
        warm, minw, mins = cfg.get('receipt_warmup_s', 30), cfg.get('receipt_min_window_s', 120), cfg.get('receipt_min_samples', 3)
        self.gs = self.gpu_state()
        if self.gs and self.cfg.get('slot_mode') == 'shared':
            _mine_gpus = {gi for j in self.jobs.values() for gi in _job_gpu_list(j)}
            _uh = getattr(self, '_util_hist', None)
            for _idx, _st in self.gs.items():
                if not isinstance(_st, dict):
                    continue
                _k = str(_idx)
                if _k in _mine_gpus:
                    if _uh is not None:
                        _uh.pop(_k, None)
                    _ext_obs = _st['ext'] if _st.get('ext') is not None else _st.get('ext_known')
                else:
                    if 'util' in _st:
                        self._share_util_mean(_k, _st['util'], now)
                    _ext_obs = _st['ext'] if _st.get('ext') is not None else _st.get('used')
                if _ext_obs is not None:
                    self._share_ext_peak(_k, _ext_obs, now)
        if self.gs and self.jobs:
            self._refresh_vram_caps()
        if not self.gs and self.cfg.get('telemetry_statusfile'):
            # Remote exec_wrapper hosts can report GPU readings via a read-only telemetry_statusfile without affecting slot availability.
            st = _read_json(self.cfg['telemetry_statusfile'], {}) or {}
            if st.get('ok', True) and time.time() - float(st.get('ts') or 0) <= 300:
                rows = st.get('gpus') or {}
                self.gs = {str(k): dict(used=float(v.get('mem_used_mib', 0)) / 1024, util=float(v.get('util_pct', 0)),
                                        temp=float(v.get('temp_c', 0)), ext=0.0) for k, v in rows.items() if isinstance(v, dict)}
        pre = getattr(self, '_mem_pre', None)       # pre-scanned outside self.lock by monitor() to avoid blocking heartbeats
        self._mem_pre = None
        self.mem = pre if pre is not None else group_mem_gib([j['pid'] for j in self.jobs.values() if j.get('pid')])
        prev_t, prev_ts = getattr(self, '_own_ticks', None), getattr(self, '_own_ts', None)
        cur_t = dict(GROUP_TICKS)
        cur_d = dict(GROUP_D_STATE)
        dt_d = max(0.0, now - prev_ts) if (prev_ts and now > prev_ts) else 0.0
        for j in self.jobs.values():
            ds = cur_d.get(j.get('pid'))
            if ds:
                j['d_state_s'] = round(float(j.get('d_state_s') or 0.0) + dt_d, 1)
                j['d_state_streak_s'] = round(float(j.get('d_state_streak_s') or 0.0) + dt_d, 1)
                if ds.get('wchan'):
                    j['d_state_wchan'] = ds['wchan']
                j['d_state_pids'] = list(ds.get('pids') or ())
            else:
                j['d_state_streak_s'] = 0.0
                j['d_state_pids'] = []
        if prev_t is not None and prev_ts and now > prev_ts:
            hz = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100
            cap = (getattr(self, 'cpu_view', (None, None)) or (None, None))[1] or os.cpu_count() or 64
            per, self._tick_debt = tick_cores(prev_t, cur_t, getattr(self, '_tick_debt', {}), now - prev_ts, hz, cap)
            self.own_cpu_cores = round(sum(per.values()), 2)
            for j in self.jobs.values():
                if j.get('pid') in per:
                    j['cpu_cores'] = round(per[j['pid']], 2)
        self._own_ticks, self._own_ts = cur_t, now
        self.own_mem_gib = round(sum(self.mem.values()), 2)
        on_card = {}
        for j in self.jobs.values():
            for gi in _job_gpu_list(j):
                on_card.setdefault(gi, []).append(j)
        for j in self.jobs.values():
            r = j.setdefault('rcpt', {})
            r.setdefault('cpu_v', CPU_RCPT_V)
            pss = self.mem.get(j.get('pid'), 0.0)
            j['pss_gib'] = round(pss, 3)
            r['pss_peak'] = round(max(r.get('pss_peak', 0), pss), 3)
            j['ckpt_ts'] = self.checkpoint_ts(j, now) if j.get('resumable') or j.get('checkpoint_files') else None
            try:
                j['progress_age_s'] = round(now - os.stat(self.path('progress', j['name'] + '.json')).st_mtime)
            except OSError:
                j['progress_age_s'] = None
            try:
                j['log_age_s'] = round(now - os.stat(self.path('logs', j['name'] + '.log')).st_mtime)
            except OSError:
                j['log_age_s'] = None
            self.sample_rate(j, now)
            if j.get('gpu') is not None and not r.get('first_gpu_busy_ts'):
                self._sample_startup_activity(j, now)
            # Sample CPU cores before the GPU check so CPU-only jobs also report cpu_cores_avg.
            if now - j['t0'] >= warm and j.get('cpu_cores') is not None:
                r['cpu_n'] = r.get('cpu_n', 0) + 1
                r['cpu_sum'] = r.get('cpu_sum', 0.0) + j['cpu_cores']
                r.setdefault('cpu_first', now)
                r['cpu_last'] = now
            j_gids = _job_gpu_list(j)
            g = (self.gs or {}).get(j_gids[0]) if j_gids else None
            j['busy'] = None
            if not g:
                continue
            peak = (_read_json(self.path('peaks', j['name'] + '.peak.json'), {}) or {}).get('gib')
            pids_foreign = bool(self.cfg.get('device_pids_foreign') or g.get('pids_foreign'))
            if pids_foreign:
                r['pids_foreign'] = True
            own = (g.get('own') or {}).get(j['pid'])
            known_ext = g['ext'] if g.get('ext') is not None else (g.get('ext_known') or 0.0)   # container mode: subtract only confirmed external VRAM
            ext_unknown_shared = (not pids_foreign) and g.get('ext') is None and self.cfg.get('slot_mode') == 'shared'
            alone = all(len(on_card.get(gi, [])) == 1 for gi in j_gids) and known_ext < 0.5 and not ext_unknown_shared
            t_cur, t_peak = (None, None)
            if own is None:
                # Prefer per-process PyTorch memory snapshots from XP_MEMORY_DIR so shared-card external tenants never pollute VRAM.
                t_cur, t_peak = self.torch_mem(j['name'], now)
                if t_peak is not None:
                    peak = max(peak or 0.0, t_peak)
                if pids_foreign and t_cur is not None and alone and (g['used'] - known_ext - t_cur) >= 2.0:
                    alone = False
            if own is not None:
                cur = own
            elif t_cur is not None:
                cur = t_cur
            elif (not pids_foreign) and ('own' in g):
                cur = None
            elif alone and not ext_unknown_shared:
                cur = max(0.0, g['used'] - known_ext)
            else:
                cur = None
            if cur is None and (known_ext >= 0.5 or ext_unknown_shared) and not r.get('vram_peak'):
                r['vram_unattributed'] = True
            elif cur is not None:
                r.pop('vram_unattributed', None)
            vals = [v for v in (peak, cur) if isinstance(v, (int, float))]
            if vals:
                j['vram_gib'] = round(max(vals), 3)
                r['vram_peak'] = round(max(r.get('vram_peak', 0), *vals), 3)
                if r.get('cuda_active_ts') is None and r['vram_peak'] >= 1.5:
                    r['cuda_active_ts'] = now
            # Always record card-level utilization (upper bound even when co-located) while preserving exclusive gpu_busy_ratio semantics.
            card_jobs = max((len(on_card.get(gi, [])) for gi in j_gids), default=0)
            if now - j['t0'] >= warm and isinstance(g.get('util'), (int, float)):
                cu = min(max(g['util'], 0.0), 100.0) / 100
                if r.get('cuda_active_ts') is None and cu >= 0.05:
                    r['cuda_active_ts'] = now
                r['card_n'] = r.get('card_n', 0) + 1
                r['card_util_sum'] = r.get('card_util_sum', 0.0) + cu
                r.setdefault('card_first', now)
                r['card_last'] = now
                r['card_jobs'] = card_jobs
                ct = r.setdefault('card_tail', [])
                ct.append(round(cu, 3))
                if len(ct) > 60:
                    del ct[:-60]
                if alone:
                    j['busy'] = cu
                    if cu >= 0.05:
                        r.setdefault('first_gpu_busy_ts', now)
                    if cu == 0 and r.get('first_gpu_busy_ts') and now - r.get('last', 0) <= max(30, 3 * (r.get('sample_gap_s') or 0)):
                        r.setdefault('gpu_zero_since', now)
                    else:
                        r.pop('gpu_zero_since', None)
                    if r.get('last'):
                        r['sample_gap_s'] = now - r['last']
                    r['n'] = r.get('n', 0) + 1
                    r['busy_sum'] = r.get('busy_sum', 0.0) + cu
                    r.setdefault('first', now)
                    r['last'] = now
                    bt = r.setdefault('busy_tail', [])
                    bt.append(round(cu, 3))
                    if len(bt) > 60:
                        del bt[:-60]
                    if r.get('cuda_active_ts') is not None:
                        r['ss_n'] = r.get('ss_n', 0) + 1
                        r['ss_busy_sum'] = r.get('ss_busy_sum', 0.0) + cu
                        r.setdefault('ss_first', now)
                        r['ss_last'] = now
                else:
                    r.pop('gpu_zero_since', None)
                    if cu >= 0.05 and (r.get('cuda_active_ts') is not None or (j.get('cuda_procs') or 0) > 0):
                        r.setdefault('first_gpu_busy_ts', now)
            own_p = (g.get('own_procs') or {}).get(j['pid'])
            if own_p is None:
                own_p = self._torch_cuda_procs(j['name'], now)
            j['cuda_procs'] = own_p
            j['card_own_procs'] = g.get('card_own_procs')
            if isinstance(own_p, int) and own_p > 0:
                r['cuda_procs_peak'] = max(r.get('cuda_procs_peak', 0), own_p)
            r['min'] = (mins, minw)

    def _sample_startup_activity(self, j, now):
        # Read only a short tail of this user's job log and send a boolean, never the text.
        log_age = j.get('log_age_s')
        if log_age is None or log_age > 90:
            j.pop('startup_activity', None)
            return
        log_ts = now - log_age
        if abs(log_ts - j.get('startup_log_ts', -1)) < 2:
            return
        j['startup_log_ts'] = log_ts
        try:
            with open(self.path('logs', j['name'] + '.log'), 'rb') as fh:
                fh.seek(max(0, os.fstat(fh.fileno()).st_size - 2048))
                lines = fh.read(2048).splitlines()[-3:]
        except OSError:
            return
        j['startup_activity'] = any(
            re.search(rb'loading (?:model|weight|checkpoint|safetensor)|(?:extract|unpack|decompress|decod)(?:ing|ed).*?(?:[0-9]|shard)', line, re.I)
            for line in lines
        )


    def sample_rate(self, j, now):
        """Compute recent 10-minute progress rate (units/s) from the job's progress file (done/ts)."""
        pr = _read_json(self.path('progress', j['name'] + '.json'))
        if isinstance(pr, dict):        # forward optional successive-halving report {"frac","metric","split"} in receipts
            hv = pr.get('halving') or (pr.get('metrics') or {}).get('halving')
            j['halving'] = hv if isinstance(hv, dict) else None
            stage = pr.get('stage')
            j['startup_progress'] = isinstance(stage, str) and bool(re.search(
                r'(^|[_ -])(?:load(?:ing)?|(?:decompress|unpack|decod|preprocess)(?:ing|e)?)(?=$|[_ -])',
                stage, re.I,
            ))
        if not isinstance(pr, dict) or not isinstance(pr.get('done'), (int, float)) or not pr.get('ts'):
            return
        h = j.setdefault('prog_hist', [])
        if not h or pr['ts'] > h[-1][0] + 1e-6:
            if h and pr['done'] < h[-1][1]:          # progress reset (restart or new phase)
                h.clear()
            h.append((float(pr['ts']), float(pr['done'])))
        while len(h) > 2 and h[-1][0] - h[1][0] >= 600:
            h.pop(0)
        if len(h) >= 2 and h[-1][0] - h[0][0] >= 60 and h[-1][0] > now - 900:
            j['rate'] = round((h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0]), 6)
        elif h and h[-1][0] <= now - 900:
            j['rate'] = 0.0                        # no progress for 15 minutes
        j['prog_total'] = pr.get('total')

    def receipt(self, j, final=False):
        """Host-side resource receipt: exclusive-GPU utilization average (gpu_busy_ratio) plus peak VRAM, host PSS, and CPU cores."""
        r = j.get('rcpt') or {}
        n = r.get('n', 0)
        mins, minw = r.get('min', (3, 120))
        window = r.get('last', 0) - r.get('first', 0) if n else 0
        out = dict(host_pss_peak_gib=r.get('pss_peak'), vram_peak_gib=r.get('vram_peak'),
                   cpu_cores_avg=round(r['cpu_sum'] / r['cpu_n'], 2) if r.get('cpu_n') else None, cpu_granted=j.get('cpu_granted'),
                   cpu_window_s=round(r['cpu_last'] - r['cpu_first']) if r.get('cpu_first') else None)
        if j.get('rate') is not None:
            out.update(rate_per_s=j['rate'], prog_total=j.get('prog_total'))
        if j.get('halving'):
            out['halving'] = j['halving']
        card_last = float(r.get('card_last') or 0)
        solo_last = float(r.get('last') or 0)
        gap_lim = max(120.0, 3.0 * float(r.get('sample_gap_s') or 10.0))
        solo_stale = bool(n and card_last and (card_last - solo_last) > gap_lim)
        cuda_ts = r.get('cuda_active_ts')
        solo_pre_cuda_only = bool(n and cuda_ts is not None and solo_last and solo_last < float(cuda_ts) and card_last > float(cuda_ts))
        cn = r.get('card_n', 0)
        card_avg = (r['card_util_sum'] / cn) if cn else None
        solo_avg = (r['busy_sum'] / n) if n else None
        solo_unrep = bool(
            solo_pre_cuda_only
            or (n and cn >= max(4 * n, n + 10)
                and card_avg is not None and card_avg >= 0.20
                and solo_avg is not None and solo_avg < 0.15)
        )
        if n >= mins and window >= (min(30, minw) if final else minw) and not solo_unrep:
            out.update(gpu_busy_ratio=round(r['busy_sum'] / n, 3), samples=n, window_s=round(window), source='node-host', final=final)
        if r.get('cuda_active_ts') is not None:
            out['cuda_active_ts'] = round(float(r['cuda_active_ts']), 1)
        sn = r.get('ss_n', 0)
        swin = r.get('ss_last', 0) - r.get('ss_first', 0) if sn else 0
        if sn >= mins and swin >= (min(30, minw) if final else minw):
            out.update(steady_gpu_busy_ratio=round(r['ss_busy_sum'] / sn, 3), steady_window_s=round(swin))
        bt = r.get('busy_tail') or ()
        if len(bt) >= mins and not solo_stale:
            half = sorted(bt[len(bt) // 2:])
            out['recent_gpu_busy_p50'] = round(float(half[len(half) // 2]), 3)
        ct = r.get('card_tail') or ()
        if len(ct) >= mins:
            chalf = sorted(ct[len(ct) // 2:])
            out['recent_card_util_p50'] = round(float(chalf[len(chalf) // 2]), 3)
        cwin = r.get('card_last', 0) - r.get('card_first', 0) if cn else 0
        if cn >= mins and cwin >= (min(30, minw) if final else minw):
            out.update(card_util_avg=round(r['card_util_sum'] / cn, 3), card_util_window_s=round(cwin), card_jobs=r.get('card_jobs'))
        if cn >= mins and ('gpu_busy_ratio' not in out or solo_stale):
            out['gpu_busy_status'] = 'unknown_foreign_pid' if r.get('pids_foreign') else 'unknown_colocated'
        if r.get('vram_unattributed'):
            out['vram_unattributed'] = True
        if j.get('cuda_procs') is not None:
            out['cuda_procs'] = j['cuda_procs']
        if j.get('log_age_s') is not None:
            out['log_age_s'] = j['log_age_s']
        if r.get('first_gpu_busy_ts') is not None:
            out['first_gpu_busy_ts'] = round(r['first_gpu_busy_ts'], 1)
            if r.get('last') and time.time() - r['last'] <= max(30, 3 * (r.get('sample_gap_s') or 0)):
                out['gpu_zero_tail_s'] = round(r['last'] - r.get('gpu_zero_since', r['last']))
        elif ((j.get('startup_activity') and j.get('log_age_s') is not None and j['log_age_s'] <= 90)
              or (j.get('startup_progress') and j.get('progress_age_s') is not None and j['progress_age_s'] <= 90)):
            out['startup_activity'] = True
        if j.get('d_state_s'):
            out['d_state_s'] = round(float(j['d_state_s']), 1)
            out['d_state_streak_s'] = round(float(j.get('d_state_streak_s') or 0.0), 1)
            if j.get('d_state_wchan'):
                out['d_state_wchan'] = j['d_state_wchan']
        if r.get('cuda_procs_peak'):
            out['cuda_procs_peak'] = r['cuda_procs_peak']
        if j.get('card_own_procs') is not None:
            out['card_own_procs'] = j['card_own_procs']
        return out

    def _torch_cuda_procs(self, name, now, fresh_s=60):
        """Count active PyTorch CUDA processes reported in memory/<job>/<pid>.json within fresh_s; None if unavailable."""
        d = self.path('memory', name)
        try:
            files = [f for f in os.listdir(d) if f.endswith('.json')]
        except OSError:
            return None
        n = 0
        for f in files:
            v = _read_json(os.path.join(d, f), {}) or {}
            if isinstance(v.get('current_gib'), (int, float)) and now - float(v.get('ts') or 0) <= fresh_s:
                n += 1
        return n if n else None

    def torch_mem(self, name, now, ctx_gib=0.5, fresh_s=60):
        """Return (current, peak) GiB summed from recent PyTorch reserved-memory snapshots (plus CUDA context overhead); (None, None) if absent."""
        d = self.path('memory', name)
        cur = pk = 0.0
        n = 0
        try:
            files = [f for f in os.listdir(d) if f.endswith('.json')]
        except OSError:
            return None, None
        for f in files:
            v = _read_json(os.path.join(d, f), {}) or {}
            if not isinstance(v.get('current_gib'), (int, float)) or now - float(v.get('ts') or 0) > fresh_s:
                continue
            cur += v['current_gib'] + ctx_gib
            pk += float(v.get('peak_gib') or v['current_gib']) + ctx_gib
            n += 1
        return (round(cur, 3), round(pk, 3)) if n else (None, None)

    # ------------------------------------------------------------ Telemetry
    def _cpu_sample(self):
        """Return (busy_s, total_s, cores); uses cgroup CPU quota when configured."""
        quota = None
        try:
            q, per = open('/sys/fs/cgroup/cpu.max').read().split()[:2]
            quota = None if q == 'max' else int(q) / int(per)
        except (OSError, ValueError):
            pass
        if quota:
            us = next(int(l.split()[1]) for l in open('/sys/fs/cgroup/cpu.stat') if l.startswith('usage_usec'))
            return us / 1e6, time.time() * quota, quota
        if not os.path.exists('/proc/stat'):      # macOS: no /proc; report 0 busy time rather than failing telemetry
            return 0.0, time.time() * (os.cpu_count() or 1), float(os.cpu_count() or 1)
        v = list(map(int, open('/proc/stat').readline().split()[1:]))
        hz = os.sysconf('SC_CLK_TCK')
        return (sum(v) - v[3] - v[4]) / hz, sum(v) / hz, float(os.cpu_count() or 1)

    @staticmethod
    def _parse_proc_stat_line(line):
        """Parse Linux /proc/stat first line into (non_nice_ticks, reclaimable_ticks, total_ticks).
        Fields: cpu user nice system idle iowait irq softirq steal [guest guest_nice].
        Sum v[:8] because guest/guest_nice are already accounted in user/nice."""
        parts = (line or '').split()
        if len(parts) < 5 or parts[0] != 'cpu':
            return None
        try:
            v = [int(x) for x in parts[1:9]]
        except ValueError:
            return None
        total = sum(v)
        if total <= 0:
            return None
        nice = v[1]
        idle = v[3]
        iowait = v[4] if len(v) > 4 else 0
        non_nice = max(0, total - nice - idle - iowait)
        reclaimable = max(0, nice + idle)
        return non_nice, reclaimable, total

    def _proc_stat_sample(self):
        """Read host-wide /proc/stat CPU priority breakdown, or None when unavailable."""
        try:
            if not os.path.exists('/proc/stat'):
                return None
            with open('/proc/stat') as f:
                return self._parse_proc_stat_line(f.readline())
        except OSError:
            return None

    def _libcuda_gpu_rows(self, *, ttl_s=10.0):
        """Cached short-lived libcuda.so.1 VRAM probe for NVML version mismatch fallback."""
        now = time.time()
        cache = getattr(self, '_libcuda_cache', None)
        if cache and now - cache[0] <= ttl_s and cache[1]:
            return cache[0], cache[1]
        ids = sorted((str(k) for k in (getattr(self, 'gpus', None) or {}).keys() if str(k).isdigit()), key=int)
        if not ids:
            return None, None
        raw = _probe_gpus_via_libcuda(ids)
        if not raw:
            return None, None
        self._libcuda_cache = (now, raw)
        return now, raw

    def _gpu_basic(self):
        src = self.cfg.get('gpu_source', '')
        if not src and self.cfg.get('telemetry_statusfile'):
            st = _read_json(self.cfg['telemetry_statusfile'], {}) or {}
            rows = st.get('gpus') or {}
            age = time.time() - float(st.get('ts') or 0)
            if rows and age <= 300:
                return [dict(i=str(k), used=float(v.get('mem_used_mib', 0)),
                             total=float(v.get('mem_total_mib') or self.gpus.get(str(k), {}).get('total_gib', 24) * 1024),
                             util=float(v.get('util_pct', 0)), temp=float(v.get('temp_c', 0)), name=v.get('name', 'GPU'),
                             stale=age > 180 or not st.get('ok', True))
                        for k, v in rows.items() if isinstance(v, dict)], {}
            return [], {}
        if src.startswith('statusfile:'):
            st = json.load(open(src.split(':', 1)[1]))
            rows = st.get('gpus') or {next(iter(self.gpus), '0'): st}
            age = time.time() - st.get('ts', 0)
            return [dict(i=str(k), used=float(v['mem_used_mib']), total=float(v.get('mem_total_mib') or self.gpus.get(str(k), {}).get('total_gib', 24) * 1024),
                         util=float(v['util_pct']), temp=float(v.get('temp_c', 0)), name=v.get('name', 'GPU'), stale=age > 180 or not st.get('ok', True))
                    for k, v in rows.items()], {}
        if not src.startswith('nvidia-smi:'):
            return [], {}
        exe = _nvidia_smi_exe(src)
        if not exe:
            return [], {}
        proc = subprocess.run([exe, '--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu,name,uuid',
                               '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)   # short timeout so driver stalls drop fewer samples
        if proc.returncode != 0:
            if self.cfg.get('allow_nvml_mismatch_fallback') and _is_nvml_mismatch_output(proc.stdout, proc.stderr):
                _, raw = self._libcuda_gpu_rows()
                if raw:
                    return [dict(i=gid, used=float(row['used_mib']), total=float(row['total_mib']),
                                 util=None, temp=None, name=str(row.get('name') or 'GPU'))
                            for gid, row in raw.items()], {}
            return [], {}
        out = proc.stdout
        rows, uu = [], {}
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(',')]
            if len(f) < 7 or not f[1].replace('.', '').isdigit():
                continue
            rows.append(dict(i=f[0], used=float(f[1]), total=float(f[2]), util=float(f[3]) if f[3].replace('.', '').isdigit() else None,
                             temp=float(f[4]) if f[4].replace('.', '').isdigit() else None, name=f[5]))
            uu[f[6]] = f[0]
        return rows, uu

    def _gproc(self, uu):
        """Per-GPU own vs external VRAM. In container mode (device_pids_foreign) host PIDs cannot be matched, so hub falls back to job accounting."""
        exe = _nvidia_smi_exe(self.cfg.get('gpu_source', ''))
        if not exe or self.cfg.get('device_pids_foreign'):
            return {}
        out = subprocess.run([exe, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30).stdout
        me, mine_pg = os.getuid(), {j.get('pid') for j in self.jobs.values() if j.get('pid')}
        res = {i: dict(own_mib=0.0, other_mib=0.0, own_n=0, other_n=0, exact=True, other_procs=[], jobs_mib={}) for i in uu.values()}
        import pwd
        for line in out.strip().splitlines():
            try:
                gu, pid, mib = [x.strip() for x in line.split(',')][:3]
                pid, mib = int(pid), float(mib)
            except ValueError:
                continue
            g = res.get(uu.get(gu))
            if g is None:
                continue
            try:
                uid = os.stat(f'/proc/{pid}').st_uid
            except OSError:
                uid = None
            try:
                pg = self._resolve_job_pid(pid, mine_pg)
            except OSError:
                pg = None
            if uid == me or pg in mine_pg:
                g['own_mib'] += mib
                g['own_n'] += 1
                if pg in mine_pg:
                    name = next((j['name'] for j in self.jobs.values() if j.get('pid') == pg), None)
                    if name:
                        g['jobs_mib'][name] = g['jobs_mib'].get(name, 0.0) + mib
            else:
                g['other_mib'] += mib
                g['other_n'] += 1
                if len(g['other_procs']) < 8:
                    try:
                        user = pwd.getpwuid(uid).pw_name if uid is not None else '?'
                    except KeyError:
                        user = f'uid{uid}'
                    try:
                        comm = open(f'/proc/{pid}/comm').read().strip()
                    except OSError:
                        comm = '?'
                    g['other_procs'].append(dict(user=user, pid=pid, mib=mib, comm=comm))
        return res

    def telemetry_loop(self):
        period, gp_every = float(self.cfg.get('tele_s', 1)), float(self.cfg.get('gproc_s', 10))
        gp_min_gap = float(self.cfg.get('gproc_min_gap_s', 1.5))
        prev, prev_ps, fails = None, None, 0
        gpx = dict(uu={}, gp={}, ts=0.0)
        gp_ev = threading.Event()
        last_used, last_jids, last_gp_trig = {}, None, 0.0

        def gproc_loop():       # per-process GPU attribution can take several seconds; run off the 1s sample loop
            while True:
                gp_ev.clear()
                t1 = time.time()
                try:
                    if gpx['uu']:
                        gpx['gp'], gpx['ts'] = self._gproc(dict(gpx['uu'])), t1
                except Exception:  # noqa: BLE001
                    pass
                elapsed = time.time() - t1
                if gp_ev.is_set():
                    time.sleep(max(0.0, gp_min_gap - elapsed))
                else:
                    gp_ev.wait(max(1.0, gp_every - elapsed))
        threading.Thread(target=gproc_loop, daemon=True).start()
        # Decouple sampling from HTTP posting so transient link stalls do not drop samples; include a 30s recent ring buffer for backfill.
        recent, box, ev = [], dict(body=None), threading.Event()

        def sender():
            sfails = 0
            while True:
                ev.wait(5)
                ev.clear()
                body = box['body']
                if body is None:
                    continue
                try:
                    self.client.call('POST', '/v1/telemetry', body, timeout=10)
                    sfails = 0
                except Exception as e:  # noqa: BLE001 — telemetry errors must not affect scheduling or jobs
                    sfails += 1
                    if sfails in (1, 10) or sfails % 300 == 0:
                        print(json.dumps(dict(event='telemetry_error', error=repr(e)[:200], fails=sfails)), flush=True)
                    time.sleep(min(30.0, period * sfails) if sfails >= 5 else 0)
        threading.Thread(target=sender, daemon=True).start()
        while True:
            t0 = time.time()
            try:
                gpus, uu = self._gpu_basic()
                if uu:
                    gpx['uu'] = uu
                cur_used = {str(g['i']): float(g.get('used') or 0) for g in gpus}
                with self.lock:
                    cur_jids = frozenset(self.jobs.keys())
                # Wake _gproc immediately when VRAM shifts >=256 MiB, active jobs change, or on startup.
                vram_jumped = any(abs(cur_used.get(k, 0.0) - last_used.get(k, 0.0)) >= 256.0
                                  for k in set(cur_used) | set(last_used))
                jobs_changed = (last_jids is not None and cur_jids != last_jids)
                if (gpx['ts'] == 0.0 or vram_jumped or jobs_changed) and (t0 - last_gp_trig >= gp_min_gap) and gpx['uu']:
                    last_gp_trig = t0
                    gp_ev.set()
                last_used, last_jids = cur_used, cur_jids
                gp, gp_ts = gpx['gp'], gpx['ts']
                cur = self._cpu_sample()
                busy = None
                if prev and cur[1] > prev[1]:
                    busy = round(100 * min(1.0, max(0.0, (cur[0] - prev[0]) / (cur[1] - prev[1]))), 1)
                    self.cpu_view = (busy, cur[2])
                cur_ps = self._proc_stat_sample()
                if prev_ps and cur_ps and cur_ps[2] > prev_ps[2]:
                    dt = float(cur_ps[2] - prev_ps[2])
                    nn_pct = round(100.0 * min(1.0, max(0.0, (cur_ps[0] - prev_ps[0]) / dt)), 1)
                    rec_pct = round(100.0 * min(1.0, max(0.0, (cur_ps[1] - prev_ps[1]) / dt)), 1)
                    self.cpu_nice_view = (nn_pct, rec_pct)
                try:
                    self.host_load1m = round(os.getloadavg()[0], 2)
                except OSError:
                    self.host_load1m = None
                prev, prev_ps = cur, cur_ps
                avail, total = effective_available_gib()
                ho = self.cfg.get('host_override') or {}    # virtual/emulated hosts: report configured size, keep real usage
                if ho.get('mem_total_gb'):
                    used = max(0.0, total - avail)
                    total = float(ho['mem_total_gb'])
                    avail = max(0.0, total - used)
                disks = []
                for d in [self.cfg.get('disk_path')] + list(self.cfg.get('disk_paths') or []):
                    if d:
                        try:
                            u = shutil.disk_usage(os.path.expanduser(d))
                            disks.append(dict(path=d, total_gb=u.total / 2**30, free_gb=u.free / 2**30))
                        except OSError:
                            pass
                with self.lock:
                    names = [j['name'] for j in self.jobs.values()]
                    cbj = {j['name']: j.get('cpu_cores') for j in self.jobs.values() if j.get('cpu_cores') is not None}
                    cgj = {j['name']: j.get('cpu_granted') or j.get('cpu') for j in self.jobs.values()}
                nproc_eff = int(ho.get('nproc') or cur[2])
                own_cpu = getattr(self, 'own_cpu_cores', None)
                own_mem = getattr(self, 'own_mem_gib', None)
                if ho.get('emulate_cpu'):
                    # Emulated nodes share one local machine; derive host CPU usage from active jobs' granted cores.
                    est_own = min(float(nproc_eff), sum(float(v or 0) for v in cgj.values()))
                    own_cpu = round(est_own, 1)
                    busy = round(min(96.0, 100.0 * (est_own + nproc_eff * 0.08) / max(1.0, float(nproc_eff))), 1)
                if ho.get('mem_total_gb') and ho.get('emulate_mem'):
                    total = float(ho['mem_total_gb'])
                    est_mem = min(total * 0.82, round(total * 0.14 + len(names) * 14.0, 1))
                    own_mem = round(min(est_mem, len(names) * 14.0), 1)
                    avail = round(max(0.0, total - est_mem), 1)
                prog = {}
                for n in names:
                    pr = _read_json(self.path('progress', n + '.json'))
                    if isinstance(pr, dict):
                        prog[n] = pr
                body = dict(host=self.host, ts=t0, gpus=gpus, gproc=gp, gproc_ts=gp_ts, cpu_busy_pct=busy, cpu_cores=nproc_eff,
                            nproc=int(ho.get('nproc') or os.cpu_count() or 1), load1=os.getloadavg()[0], mem_total_gb=total, mem_avail_gb=avail, disks=disks,
                            progress=prog, own_whole=bool(self.cfg.get('own_whole')),
                            cpu_own_cores=own_cpu, mem_own_gb=own_mem,
                            cpu_by_job=cbj, cpu_grant_by_job=cgj)
                recent.append(dict(ts=t0, cpu=busy, g=[[g['i'], g['used'], g['util']] for g in gpus]))
                del recent[:-30]
                body['recent'] = list(recent)
                box['body'] = body
                ev.set()
                fails = 0
            except Exception as e:  # noqa: BLE001 — telemetry errors must not affect scheduling or jobs
                fails += 1
                if fails in (1, 10) or fails % 300 == 0:
                    print(json.dumps(dict(event='telemetry_error', error=repr(e)[:200], fails=fails)), flush=True)
            time.sleep(max(0.2, period - (time.time() - t0)) if fails < 5 else min(60, period * fails))
