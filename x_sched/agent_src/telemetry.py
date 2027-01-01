"""Regular samples of jobs and of the node: memory, CPU, GPU, progress and checkpoints, and what a job has used in the end."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time

from .files import _read_json
from .gpus import _job_gpu_list
from .processes import GROUP_D_STATE, group_mem_gib, GROUP_TICKS


CPU_RCPT_V = 2      # CPU receipt algorithm version; discard older cpu_* accumulators on adoption (see tick_cores)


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


class TelemetryMixin:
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
