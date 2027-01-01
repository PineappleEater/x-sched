"""The GPUs of this node: what nvidia-smi says, which of it belongs to jobs, and what is left to offer."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time

from .files import _read_json


def _job_gpu_list(obj) -> list[str]:
    """Return ordered GPU index strings assigned to a run command or active job dict."""
    gs = obj.get('gpus')
    if isinstance(gs, (list, tuple)) and gs:
        out = [str(x).strip() for x in gs if x is not None and str(x).strip()]
        if out:
            return out
    g = obj.get('gpu')
    if g is not None and str(g).strip():
        return [x.strip() for x in str(g).split(',') if x.strip()]
    return []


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


class GpuMixin:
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
