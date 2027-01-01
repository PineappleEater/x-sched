"""What each job uses: measured every few seconds, and added up in its receipt."""
from __future__ import annotations

import os
import re
import time
from collections import Counter

from .files import _read_json
from .gpus import _job_gpu_list
from .processes import measure_jobs

CPU_RCPT_V = 2      # CPU receipt algorithm version; discard older cpu_* accumulators on adoption (see tick_cores)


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


def _seconds_since_write(path, now):
    """Age of a file in whole seconds, or None if there is none."""
    try:
        return round(now - os.stat(path).st_mtime)
    except OSError:
        return None


def _add_to_average(r, value, now, count, total, first, last):
    """Add a value to one of the averages of receipt r, which is kept under these four keys."""
    r[count] = r.get(count, 0) + 1
    r[total] = r.get(total, 0.0) + value
    r.setdefault(first, now)
    r[last] = now


def _keep_recent(r, key, value):
    """Append a value to the list r[key], which keeps the last 60."""
    tail = r.setdefault(key, [])
    tail.append(round(value, 3))
    if len(tail) > 60:
        del tail[:-60]


class JobUsageMixin:
    def sample(self, now):
        """Read the GPUs into self.gs and measure every job once: its memory, CPU, GPU and progress, added to its receipt in j['rcpt']."""
        cfg = self.cfg
        # Use short warmup and final windows so short GPU jobs still produce valid utilization and CPU receipts.
        warm, minw, mins = cfg.get('receipt_warmup_s', 30), cfg.get('receipt_min_window_s', 120), cfg.get('receipt_min_samples', 3)
        self.gs = self.gpu_state()
        if self.gs and cfg.get('slot_mode') == 'shared':
            self._record_shared_use(now)
        if self.gs and self.jobs:
            self._refresh_vram_caps()
        if not self.gs and cfg.get('telemetry_statusfile'):
            remote = self._remote_gpu_readings()
            if remote is not None:
                self.gs = remote
        use = getattr(self, '_measured', None)      # monitor() has measured it without holding the lock, because that can take seconds
        self._measured = None
        if use is None:
            use = measure_jobs([j['pid'] for j in self.jobs.values() if j.get('pid')], self.proc)
        self.mem = {pid: u.gib for pid, u in use.items()}
        self.own_mem_gib = round(sum(self.mem.values()), 2)
        self._record_d_state(use, now)
        self._measure_job_cores(use, now)
        jobs_on_gpu = Counter(gi for j in self.jobs.values() for gi in _job_gpu_list(j))
        for j in self.jobs.values():
            r = self._sample_job(j, now, warm)
            gids = _job_gpu_list(j)
            g = (self.gs or {}).get(gids[0]) if gids else None
            j['busy'] = None
            if not g:
                continue
            card_jobs = max(jobs_on_gpu[gi] for gi in gids)     # the job and those that share one of its GPUs
            alone = self._sample_job_vram(j, g, now, card_jobs)
            if now - j['t0'] >= warm and isinstance(g.get('util'), (int, float)):
                self._record_utilization(j, min(max(g['util'], 0.0), 100.0) / 100, now, card_jobs, alone)
            self._sample_job_processes(j, g, now)
            r['min'] = (mins, minw)

    def _record_d_state(self, use, now):
        """Add the time since the last sample to the jobs that have processes in uninterruptible sleep (state D), and end the streak of the others."""
        before = getattr(self, '_own_ts', None)
        dt_s = max(0.0, now - before) if before else 0.0
        for j in self.jobs.values():
            u = use.get(j.get('pid'))
            if u and u.hanging:
                j['d_state_s'] = round(float(j.get('d_state_s') or 0.0) + dt_s, 1)
                j['d_state_streak_s'] = round(float(j.get('d_state_streak_s') or 0.0) + dt_s, 1)
                if u.wchan:
                    j['d_state_wchan'] = u.wchan
                j['d_state_pids'] = u.hanging
            else:
                j['d_state_streak_s'] = 0.0
                j['d_state_pids'] = []

    def _measure_job_cores(self, use, now):
        """Set j['cpu_cores'] and self.own_cpu_cores from the CPU ticks since the last sample."""
        prev_t, prev_ts = getattr(self, '_own_ticks', None), getattr(self, '_own_ts', None)
        cur_t = {pid: u.ticks for pid, u in use.items() if u.ticks is not None}
        if prev_t is not None and prev_ts and now > prev_ts:
            hz = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100
            cap = (getattr(self, 'cpu_view', (None, None)) or (None, None))[1] or os.cpu_count() or 64
            per, self._tick_debt = tick_cores(prev_t, cur_t, getattr(self, '_tick_debt', {}), now - prev_ts, hz, cap)
            self.own_cpu_cores = round(sum(per.values()), 2)
            for j in self.jobs.values():
                if j.get('pid') in per:
                    j['cpu_cores'] = round(per[j['pid']], 2)
        self._own_ticks, self._own_ts = cur_t, now

    def _sample_job(self, j, now, warm):
        """Measure what every job has, with or without a GPU: host memory, CPU, checkpoint and progress. Returns its receipt."""
        r = j.setdefault('rcpt', {})
        r.setdefault('cpu_v', CPU_RCPT_V)
        pss = self.mem.get(j.get('pid'), 0.0)
        j['pss_gib'] = round(pss, 3)
        r['pss_peak'] = round(max(r.get('pss_peak', 0), pss), 3)
        j['ckpt_ts'] = self.checkpoint_ts(j, now) if j.get('resumable') or j.get('checkpoint_files') else None
        j['progress_age_s'] = _seconds_since_write(self.path('progress', j['name'] + '.json'), now)
        j['log_age_s'] = _seconds_since_write(self.path('logs', j['name'] + '.log'), now)
        self.sample_rate(j, now)
        if j.get('gpu') is not None and not r.get('first_gpu_busy_ts'):
            self._sample_startup_activity(j, now)
        # Sample CPU cores before the GPU check so CPU-only jobs also report cpu_cores_avg.
        if now - j['t0'] >= warm and j.get('cpu_cores') is not None:
            _add_to_average(r, j['cpu_cores'], now, 'cpu_n', 'cpu_sum', 'cpu_first', 'cpu_last')
        return r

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

    def _sample_job_vram(self, j, g, now, card_jobs):
        """Record the VRAM that job j holds on its GPU g. Returns whether the utilization of the GPU is that of this job alone."""
        r = j['rcpt']
        peak = (_read_json(self.path('peaks', j['name'] + '.peak.json'), {}) or {}).get('gib')
        pids_foreign = bool(self.cfg.get('device_pids_foreign') or g.get('pids_foreign'))
        if pids_foreign:
            r['pids_foreign'] = True
        cur = own = (g.get('own') or {}).get(j['pid'])
        known_ext = g['ext'] if g.get('ext') is not None else (g.get('ext_known') or 0.0)   # container mode: subtract only confirmed external VRAM
        ext_unknown_shared = (not pids_foreign) and g.get('ext') is None and self.cfg.get('slot_mode') == 'shared'
        alone = card_jobs == 1 and known_ext < 0.5 and not ext_unknown_shared
        if own is None:
            # Prefer per-process PyTorch memory snapshots from XP_MEMORY_DIR so shared-card external tenants never pollute VRAM.
            t_cur, t_peak = self.torch_mem(j['name'], now)
            if t_peak is not None:
                peak = max(peak or 0.0, t_peak)
            if pids_foreign and t_cur is not None and alone and (g['used'] - known_ext - t_cur) >= 2.0:
                alone = False
            if t_cur is not None:
                cur = t_cur
            elif alone and (pids_foreign or 'own' not in g):       # nothing says whose the memory is, and there is nobody else
                cur = max(0.0, g['used'] - known_ext)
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
        return alone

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

    def _record_utilization(self, j, busy, now, card_jobs, alone):
        """Add a utilization of 0 to 1 to the receipt: always as that of the GPU, and as that of the job if it is alone on it."""
        r = j['rcpt']
        # Always record card-level utilization (upper bound even when co-located) while preserving exclusive gpu_busy_ratio semantics.
        if r.get('cuda_active_ts') is None and busy >= 0.05:
            r['cuda_active_ts'] = now
        _add_to_average(r, busy, now, 'card_n', 'card_util_sum', 'card_first', 'card_last')
        r['card_jobs'] = card_jobs
        _keep_recent(r, 'card_tail', busy)
        if busy >= 0.05:
            r.setdefault('first_gpu_busy_ts', now)
        if not alone:
            r.pop('gpu_zero_since', None)
            return
        j['busy'] = busy
        if busy == 0 and r.get('first_gpu_busy_ts') and now - r.get('last', 0) <= max(30, 3 * (r.get('sample_gap_s') or 0)):
            r.setdefault('gpu_zero_since', now)
        else:
            r.pop('gpu_zero_since', None)
        if r.get('last'):
            r['sample_gap_s'] = now - r['last']
        _add_to_average(r, busy, now, 'n', 'busy_sum', 'first', 'last')
        _keep_recent(r, 'busy_tail', busy)
        if r.get('cuda_active_ts') is not None:
            _add_to_average(r, busy, now, 'ss_n', 'ss_busy_sum', 'ss_first', 'ss_last')

    def _sample_job_processes(self, j, g, now):
        """Record how many processes of job j use the GPU."""
        r = j['rcpt']
        own_p = (g.get('own_procs') or {}).get(j['pid'])
        if own_p is None:
            own_p = self._torch_cuda_procs(j['name'], now)
        j['cuda_procs'] = own_p
        j['card_own_procs'] = g.get('card_own_procs')
        if isinstance(own_p, int) and own_p > 0:
            r['cuda_procs_peak'] = max(r.get('cuda_procs_peak', 0), own_p)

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

    def preempt_cost(self, j, now):
        if j.get('array'):
            return now - j.get('item_t0', now)
        base = j.get('ckpt_ts') if j.get('resumable') and j.get('ckpt_ts') else j['t0']
        return now - base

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
