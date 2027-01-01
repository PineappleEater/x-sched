"""What the jobs of a family really used, and what is therefore booked for the next ones: memory, CPU cores, GPU load and time."""
from __future__ import annotations

import collections
import dataclasses
import math
import os
import re
import statistics
import time

from . import runstats, solver
from .schema import ALIVE, calib_key, fam_key, GPU_CPU_MIN, Req, TERMINAL

FAM_MIN_RUN_S = 600.0     # Min runtime for incomplete/failed attempts to enter family calibration (avoids 0-peak fast fails)
FAM_MIN_DONE_S = 45.0     # Min runtime for successful short tasks with valid peaks to enter family calibration
FAM_RAM_MARGIN = 1.2      # Family host RAM estimate = P95 PSS peak * 1.2
FAM_CPU_MARGIN = 1.5      # Family CPU calibration margin (P95 * 1.5, floored at GPU_CPU_MIN)

CARD_UTIL_S = 120.0       # Rolling window for slot GPU utilization average (smooths transient spikes)
CPU_LEND_WINDOW_S, CPU_LEND_FRAC, CPU_LEND_RESTORE = 900.0, 0.25, 0.8    # Idle CPU lending defaults (overridable via cfg.cpu_lend)


def robust_peak(v, margin):
    """Estimate family VRAM demand after dropping >2.5x median outliers (P90*1.2 for >=5 samples, else max*margin)."""
    v = sorted(v)
    med = v[len(v) // 2]
    v = [x for x in v if x <= 2.5 * med] or v
    return v[int(0.9 * (len(v) - 1))] * 1.2 if len(v) >= 5 else v[-1] * margin


class HubCalibrationMixin:
    def fam_has_success(self, fam):
        """Return True if the family (or coarse calibration group) has at least one prior successful sample."""
        ck = calib_key(fam)
        for (f, _tier), st in self.fam.items():
            if (f == fam or calib_key(f) == ck) and any(st.get(k) for k in ('vram', 'ram', 'cpu', 'sm')):
                return True
        for a in self.attempts.values():
            if a.state == 'done':
                t = self.tasks.get(a.task)
                if t and ((t.family or t.id) == fam or calib_key(t.family or t.id) == ck):
                    return True
        return False

    def fam_eta(self, now):
        """Estimate per-family completion interval [eta_lo, eta_hi] from measured P50 duration, active/free slots, and upstream dependencies."""
        fams = {}
        for t in self.tasks.values():
            if t.state in ('pending', 'running'):
                fams.setdefault(t.family or t.id, []).append(t)
        if not fams:
            return {}
        busy = {a.slot for a in self.attempts.values() if a.state in ALIVE}
        free = [s for s in self.slots.values() if s.index is not None and s.id not in busy and s.state in ('up', 'acquirable')]
        durs = {}
        for a in self.attempts.values():
            if a.state == 'done' and a.started_ts and a.finished_ts and a.finished_ts > a.started_ts:
                t = self.tasks.get(a.task)
                if t is not None and (t.family or t.id) in fams:
                    durs.setdefault(t.family or t.id, []).append(a.finished_ts - a.started_ts)
        fam_of = {t.id: (t.family or t.id) for t in self.tasks.values() if t.state in ('pending', 'running')}
        deps = {f: {fam_of[p] for t in ts if t.state == 'pending' for p in t.after if p in fam_of and fam_of[p] != f} for f, ts in fams.items()}
        out = {}
        # Compute upstream families first so dependent families start after upstream ETAs
        while len(out) < len(fams):
            todo = [f for f in fams if f not in out and all(d in out for d in deps[f] if d in fams)]
            if not todo:                   # Break any dependency cycle using already-computed ETAs
                todo = [f for f in fams if f not in out]
            for f in todo:
                out[f] = self._fam_eta_one(f, fams[f], durs, free, now, out, deps[f])
        return out

    def _fam_eta_one(self, f, ts, durs, free, now, done_eta, deps):
        if True:
            pend = [t for t in ts if t.state == 'pending']
            runs = [a for a in self.attempts.values() if a.state in ALIVE and self.tasks.get(a.task) in ts]
            d = sorted(durs.get(f, []))[-20:]
            stats = self._runstats(now)
            family_keys = {fam_key(t) for t in ts if not (t.hdr or {}).get('measured_estimates_exempt')}
            entry = self._runstats_entry(stats, ts[0]) if len(family_keys) == 1 and all(
                not (t.hdr or {}).get('measured_estimates_exempt') for t in ts) else {}
            p50 = (entry.get('dur_s') or {}).get('p50')
            measured = bool(p50 or d)
            run_s = p50 or (statistics.median(d) if d else statistics.median([t.est_s or 3600.0 for t in ts]))
            vram = max((self.calib.get(t.id, t.req).vram for t in pend), default=0.0)
            fit = sum(1 for s in free if vram <= 0 or s.vram >= vram) if pend else 0
            par = max(1, len(runs) + fit) if pend else max(1, len(runs))
            left = max([max(0.0, run_s - (now - (a.started_ts or now))) for a in runs] or [0.0])
            waves = math.ceil(len(pend) / par) if pend else 0
            up_lo = max([done_eta[d]['eta_lo'] - now for d in deps if d in done_eta] or [0.0])
            up_hi = max([done_eta[d]['eta_hi'] - now for d in deps if d in done_eta] or [0.0])
            lo = max(left, up_lo + waves * run_s)
            hi = max(left * (1.25 if measured else 1.6), up_hi + waves * run_s * (1.25 if measured else 1.6))
            return dict(line=ts[0].line, pending=len(pend), running=len(runs), run_h=round(run_s / 3600, 2), measured=measured, n_samples=entry.get('n_done', 0) if p50 else len(d),
                        par=par, waves=waves, after=sorted(deps)[:5], eta_lo=round(now + lo), eta_hi=round(now + max(hi, lo)))

    def _runstats(self, now):
        checked, stats = getattr(self, '_runstats_cache', (float('-inf'), {}))
        if now - checked >= 60:
            try:
                path = self.cfg.get('runstats_path', runstats.OUT_DEFAULT)
                stats = runstats.load_stats(os.path.join(self.base, os.path.expanduser(path)), remote='local')
            except (OSError, ValueError):
                stats = {}
            self._runstats_cache = now, stats
        return stats

    @staticmethod
    def _runstats_entry_with_level(stats, t):
        """Exact family stats if >=2 samples, else coarse calib_key fallback. Returns (entry, from_coarse)."""
        if not stats:
            return {}, False
        fk = fam_key(t)
        exact = (stats.get('families') or {}).get(fk) or {}
        if (exact.get('n_done') or 0) >= 2 or ((exact.get('vram_gib') or {}).get('n') or 0) >= 2:
            return exact, False
        coarse = (stats.get('coarse') or {}).get(calib_key(fk)) or {}
        if coarse and ((coarse.get('n_done') or 0) >= 2 or ((coarse.get('vram_gib') or {}).get('n') or 0) >= 2 or (coarse.get('cpu_n') or 0) >= 3):
            return coarse, True
        if exact:
            return exact, False
        return coarse, bool(coarse)

    @classmethod
    def _runstats_entry(cls, stats, t):
        """Exact family stats if >=2 samples, else coarse calib_key fallback."""
        return cls._runstats_entry_with_level(stats, t)[0]

    def _measured_estimates(self, t, rq, entry, *, adjust_vram=False, from_coarse=False):
        hdr = t.hdr or {}
        if hdr.get('measured_estimates_exempt'):
            return t.est_s, rq
        est_s = (entry.get('dur_s') or {}).get('p50') or t.est_s
        p95 = (entry.get('vram_gib') or {}).get('p95') or 0
        vram = round(p95 * 1.2, 3)
        strict = str(hdr.get('vram_strict') or '').strip().lower() in ('1', 'true', 'yes')
        vram_diff_big = max(vram, t.req.vram) > 2.0 * min(vram, t.req.vram) + 1.0
        coarse_up = bool(from_coarse and vram > t.req.vram)
        use_vram = (adjust_vram and hdr.get('_measured_vram') and vram > 0 and t.req.vram > 0 and not strict
                    and not t.exclusive and not hdr.get('gpu_oom_n') and not hdr.get('gpu_oom_sibling_from')
                    and vram_diff_big and not coarse_up)
        if use_vram:
            rq = dataclasses.replace(rq, vram=vram)
        # GPU job historical CPU soft-calibration (floor 2 cores, opt-out via # cpu_strict=1)
        cpu_strict = str(hdr.get('cpu_strict') or '').strip().lower() in ('1', 'true', 'yes')
        cpu_p95 = entry.get('cpu_avg_p95') or 0
        cpu_n = int(entry.get('cpu_n') or 0)
        if (adjust_vram and rq.vram > 0 and not t.exclusive and not cpu_strict
                and cpu_n >= 3 and cpu_p95 > 0 and rq.cpu >= 6.0):
            cpu_floor = float(self.cfg.get('gpu_cpu_measured_min', 2.0))
            cal_cpu = max(cpu_floor, float(math.ceil(float(cpu_p95) * FAM_CPU_MARGIN)))
            if cal_cpu < rq.cpu and rq.cpu >= 2.0 * float(cpu_p95):
                rq = dataclasses.replace(rq, cpu=round(cal_cpu, 2))
        for metric, declared, measured in (('est_s', t.est_s, est_s), ('vram_gib', t.req.vram, rq.vram)):
            if metric == 'vram_gib' and not use_vram:
                continue
            if declared > 0 and measured > 0 and max(declared, measured) > 2 * min(declared, measured):
                seen = self.__dict__.setdefault('_runstats_warned', {})
                key = (t.id, metric)
                if seen.get(key) != (declared, measured):
                    seen[key] = declared, measured
                    self.log('MEASURED_ESTIMATE_OVERRIDE', task=t.id, family=fam_key(t), metric=metric,
                             declared=declared, measured=measured,
                             hint='verify workload vs family history; set # measured_estimates_exempt=<reason> to keep declared values')
        return est_s, rq

    def _receipt_gpu_busy(self, rec_path):
        """Read measured gpu_busy (0..1) from a local perf_receipt file with in-memory TTL caching."""
        rp = str(rec_path or '').strip()
        if not rp:
            return None
        cache = self.__dict__.setdefault('_rec_busy_cache', {})
        now = time.time()
        root = str(self.cfg.get('workspace') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        full = rp if os.path.isabs(rp) else os.path.join(root, rp)
        hit = cache.get(full)
        if hit is not None and (now - hit[0]) < 300.0:
            return hit[1]
        val = None
        try:
            with open(full, encoding='utf-8', errors='replace') as f:
                for line in f:
                    s = line.strip()
                    if s.startswith('#') or (':' not in s and '\uff1a' not in s):
                        continue
                    k, _, v = s.replace('\uff1a', ':', 1).partition(':')
                    if k.strip().lower().replace('/', '_') == 'gpu_busy':
                        m = re.search(r'(\d+(?:\.\d+)?)\s*(%)?', v or '')
                        if m:
                            x = float(m.group(1)) / (100.0 if m.group(2) or float(m.group(1)) > 1 else 1.0)
                            if 0.0 < x <= 1.0:
                                val = round(x, 3)
                        break
        except OSError:
            val = None
        cache[full] = (now, val)
        return val

    def family_sm(self, running):
        """Estimate family average GPU busy ratio for stacking decisions.

        Requires >=2 runtime samples to prove lightweight (< heavy_sm), while a single high-SM sample
        or perf_receipt gpu_busy prior immediately marks a family heavy (>= heavy_sm).
        """
        hsm = float((self.cfg.get('solver') or {}).get('heavy_sm', solver.DEFAULTS['heavy_sm']))
        vals = collections.defaultdict(list)
        for (f, _tier), st in self.fam.items():
            if f:
                vals[f].extend(st.get('sm') or [])
        for a in running:
            t = self.tasks.get(a.task)
            v = (a.receipt or {}).get('gpu_busy_ratio')
            if t and t.family and isinstance(v, (int, float)):
                vals[fam_key(t)].append(v)
        out = {}
        for f, v in vals.items():
            if not v:
                continue
            avg = round(sum(v) / len(v), 3)
            if len(v) >= 2 or avg >= hsm:
                out[f] = avg
        # Seed high-SM priors (>= heavy_sm) from perf_receipt for active families without runtime samples yet.
        rec_sm = {}
        for t in self.tasks.values():
            if t.state in TERMINAL:
                continue
            fk = fam_key(t)
            if not fk or fk in out:
                continue
            rv = (t.hdr or {}).get('receipt_gpu_busy')
            if rv is None and (t.hdr or {}).get('perf_receipt'):
                rv = self._receipt_gpu_busy(t.hdr['perf_receipt'])
                if rv is not None:
                    t.hdr['receipt_gpu_busy'] = rv
            if isinstance(rv, (int, float)) and hsm <= float(rv) <= 1.0:
                rec_sm[fk] = max(rec_sm.get(fk, 0.0), round(float(rv), 3))
        out.update(rec_sm)
        return out

    def slot_util(self, now):
        """Return rolling average GPU utilization (0..1) over CARD_UTIL_S per slot; omits slots without fresh samples."""
        out = {}
        for sid, cu in self.card_util.items():
            xs = [u for ts, u in cu if now - ts <= CARD_UTIL_S]
            if xs:
                out[sid] = round(sum(xs) / len(xs), 3)
        return out

    def cpu_upward_adjust(self, a, t, D, age, cpu_cal=False):
        """Adjust CPU accounting upward to match actual usage (or initial cpu_granted if not calibrated downward)."""
        if (self.cfg.get('cpu_upward') or {}).get('enabled') is False:
            return D
        r = a.receipt or {}
        granted = float(r.get('cpu_granted') or 0)
        samples = (a.samples or {}).get('cpu_now') or []
        P = solver.DEFAULTS
        if age < P['measure_after_s']:
            if not cpu_cal and len(samples) < 3 and granted > D.cpu:
                return Req(D.vram, D.sm, round(granted, 2), D.ram, D.gpus)
            if len(samples) >= 3:
                xs = sorted(samples[-40:])
                actual = round(xs[min(len(xs) - 1, int(0.95 * len(xs)))] * P['margin'], 2)
                if actual > D.cpu:
                    return Req(D.vram, D.sm, actual, D.ram, D.gpus)
            return D
        if len(samples) >= 3:
            xs = sorted(samples[-40:])
            actual = round(xs[min(len(xs) - 1, int(0.95 * len(xs)))] * P['margin'], 2)
        elif isinstance(r.get('cpu_cores_avg'), (int, float)):
            actual = round(float(r['cpu_cores_avg']) * P['margin'], 2)
        else:
            return D
        if actual > D.cpu:
            return Req(D.vram, D.sm, actual, D.ram, D.gpus)
        return D

    def cpu_lend_adjust(self, a, t, D, now):
        """Lend unused CPU accounting from steady-state GPU tasks (avg < frac * granted) and restore when usage rebounds."""
        P = self.cfg.get('cpu_lend') or {}
        if P.get('enabled') is False or not float(t.req.vram or 0) > 0:
            return D
        win_min, frac, back = float(P.get('window_s', CPU_LEND_WINDOW_S)), float(P.get('frac', CPU_LEND_FRAC)), float(P.get('restore', CPU_LEND_RESTORE))
        r = a.receipt or {}
        avg = r.get('cpu_cores_avg')
        rec = sorted((a.samples or {}).get('cpu_now') or [])[-20:]
        recent = rec[min(len(rec) - 1, int(0.95 * len(rec)))] if rec else None
        st = self.cpu_lend.get(a.id)
        if st:
            use = recent if recent is not None else avg
            if use is not None and use >= back * st['lent']:
                self.cpu_lend.pop(a.id, None)
                self.cpu_lend_back[a.id] = now
                self.log('CPU_RESTORE', attempt=a.id, task=a.task, host=a.host, orig=st['orig'], lent=st['lent'], use=round(float(use), 2))
                return D
            return Req(D.vram, D.sm, min(D.cpu, st['lent']), D.ram, D.gpus)
        granted = float(r.get('cpu_granted') or D.cpu or 0)
        age = now - (a.started_ts or now)
        warmup_s = float(P.get('warmup_s', 300.0))
        if avg is None or granted <= 0 or max(float(r.get('window_s') or 0), age - warmup_s) < win_min:
            return D
        if now - self.cpu_lend_back.get(a.id, -1e18) < float(P.get('cooldown_s', 1800)):
            return D
        lent = max(2.0, float(math.ceil(2 * float(avg))))
        if avg < frac * granted and (recent is None or recent < back * lent):
            if lent >= D.cpu:
                return D
            self.cpu_lend[a.id] = dict(orig=round(D.cpu, 2), lent=lent, since=round(now), avg=avg)
            self.log('CPU_LEND', attempt=a.id, task=a.task, host=a.host, orig=round(D.cpu, 2), lent=lent, avg=avg, granted=granted)
            return Req(D.vram, D.sm, lent, D.ram, D.gpus)
        return D

    def family_vram(self, running, now):
        """Estimate family VRAM demand (GiB) from >=3 runtime/receipt peaks via robust_peak (opt out with # vram_strict=1)."""
        P = solver.DEFAULTS
        peaks = collections.defaultdict(list)
        for a in running:
            t = self.tasks.get(a.task)
            v = (a.samples or {}).get('vram')
            if t and v and now - (a.started_ts or now) >= FAM_MIN_RUN_S:
                peaks[calib_key(fam_key(t))].append(max(v))
        for (f, _tier), st in self.fam.items():
            peaks[calib_key(f)].extend(st.get('vram') or [])
        return {f: robust_peak(v, P['margin']) for f, v in peaks.items() if len(v) >= 3}

    def family_ram(self, running, now):
        """Estimate host RAM demand per coarse family (P95 PSS * 1.2; requires >=3 samples)."""
        peaks = collections.defaultdict(list)
        for a in running:
            t = self.tasks.get(a.task)
            if t and now - (a.started_ts or now) >= FAM_MIN_RUN_S:
                v = self.ram_peak(a)
                if v:
                    peaks[calib_key(fam_key(t))].append(v)
        for (f, _tier), st in self.fam.items():
            peaks[calib_key(f)].extend(st.get('ram') or [])
        out = {}
        for f, v in peaks.items():
            if len(v) >= 3:
                v = sorted(v)
                out[f] = v[min(len(v) - 1, int(0.95 * len(v)))] * FAM_RAM_MARGIN
        return out

    def family_cpu(self, running, now):
        """Estimate GPU-job CPU core demand per coarse family = max(GPU_CPU_MIN, ceil(P95 * 1.5))."""
        vals = collections.defaultdict(list)
        for a in running:
            t = self.tasks.get(a.task)
            c = (a.receipt or {}).get('cpu_cores_avg')
            if t and isinstance(c, (int, float)) and c > 0 and now - (a.started_ts or now) >= FAM_MIN_RUN_S:
                vals[calib_key(fam_key(t))].append(float(c))
        for (f, _tier), st in self.fam.items():
            vals[calib_key(f)].extend(st.get('cpu') or [])
        out = {}
        for f, v in vals.items():
            if len(v) >= 3:
                v = sorted(v)
                p95 = v[min(len(v) - 1, int(0.95 * len(v)))]
                out[f] = max(GPU_CPU_MIN, float(math.ceil(p95 * FAM_CPU_MARGIN)))
        return out

    @staticmethod
    def calibrated(t, fv, fr, fc=None):
        """Calibrate task resource request against measured family peaks (respecting strict flags)."""
        rq = t.req
        v, r, c = rq.vram, rq.ram, rq.cpu
        on = lambda k: str((t.hdr or {}).get(k) or '').strip().lower() in ('1', 'true', 'yes')
        if fv and 0 < fv < v and not t.exclusive and not on('vram_strict'):
            v = fv
        if fr and fr > r:
            r = fr
        elif fr and fr < r and not t.exclusive and not on('ram_strict'):
            r = fr
        if fc and rq.vram > 0 and GPU_CPU_MIN <= fc < c and not t.exclusive and not on('cpu_strict'):
            c = fc
        return rq if (v, r, c) == (rq.vram, rq.ram, rq.cpu) else Req(round(v, 3), rq.sm, round(c, 2), round(r, 3), rq.gpus)

    @staticmethod
    def ram_peak(a):
        """Peak host RAM (GiB) for an attempt from telemetry samples and receipt host_pss_peak_gib (<=0.05 treated as unmeasured)."""
        vs = list((a.samples or {}).get('ram') or []) + [(a.receipt or {}).get('host_pss_peak_gib')]
        vs = [v for v in vs if isinstance(v, (int, float))]
        return max(vs) if vs and max(vs) > 0.05 else None

    def fam_add(self, a, now):
        """Record a finished attempt into family calibration samples (done tasks need >=fam_min_done_s with valid peaks; others >=FAM_MIN_RUN_S)."""
        if not (a.receipt and a.slot in self.slots):
            return
        dur = (a.finished_ts or now) - (a.started_ts or now)
        min_s = float(self.cfg.get('fam_min_done_s', FAM_MIN_DONE_S)) if a.state == 'done' else FAM_MIN_RUN_S
        if dur < min_s:
            return
        vp = None if a.receipt.get('vram_unattributed') else a.receipt.get('vram_peak_gib')
        cpu_avg = a.receipt.get('cpu_cores_avg')
        ram_pk = self.ram_peak(a)
        if a.state == 'done' and dur < FAM_MIN_RUN_S:
            has_v = isinstance(vp, (int, float)) and vp > 0.1
            has_c = isinstance(cpu_avg, (int, float)) and cpu_avg > 0.05
            if not (has_v or has_c or ram_pk):
                return
        t = self.tasks.get(a.task)
        doc = dict(f=fam_key(t) if t else a.task, tier=self.slots[a.slot].tier, vram=vp,
                   sm=a.receipt.get('gpu_busy_ratio'), ram=ram_pk,
                   cpu=round(float(cpu_avg), 3) if isinstance(cpu_avg, (int, float)) and cpu_avg > 0 else None)
        self.fam_merge(doc)
        self.fam_new[a.id] = (a.finished_ts or now, doc)      # Flushed to SQLite samples table (14d retention)

    def fam_merge(self, doc):
        f = self.fam.setdefault((doc['f'], doc['tier']), {})
        for k in ('vram', 'sm', 'ram', 'cpu'):
            v = doc.get(k)
            if isinstance(v, (int, float)):
                f.setdefault(k, []).append(v)
                del f[k][:-500]

    def observe_rate(self, a, now):
        """Record per-task throughput sample when all tasks on the slot belong to the same family."""
        rate = (a.receipt or {}).get('rate_per_s')
        sl = self.slots.get(a.slot)
        t = self.tasks.get(a.task)
        if not isinstance(rate, (int, float)) or rate <= 0 or not sl or sl.index is None or not t:
            return
        mates = [self.tasks.get(b.task) for b in self.attempts.values() if b.slot == a.slot and b.state in ALIVE]
        fams = {(m.family if m else '') for m in mates}
        if fams != {t.family}:
            self.rate_obs.pop(a.id, None)
            return
        self.rate_obs[a.id] = (t.family, sl.tier, len(mates), float(rate), now)

    def thru_stats(self, now):
        """Return (family, tier) -> {n: median_rate} over the recent thru_keep_s window (>=2 samples per n)."""
        keep = self.cfg.get('thru_keep_s', 6 * 3600)
        for k in [k for k, v in self.rate_obs.items() if now - v[4] > keep]:
            del self.rate_obs[k]
        g = {}
        for fam, tier, n, rate, _ in self.rate_obs.values():
            g.setdefault((fam, tier), {}).setdefault(n, []).append(rate)
        out = {}
        for key, by_n in g.items():
            st = {n: sorted(v)[len(v) // 2] for n, v in by_n.items() if len(v) >= 2}
            if st:
                out[key] = st
        return out
