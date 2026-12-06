"""Sample persistence, resource calibration, goodput/MFU publishing, and live advice mixin extracted from `hub.py`."""
from __future__ import annotations

import collections
import json
import math
import os
import traceback

import runstats
from schema import GPU_CPU_MIN, Req, TERMINAL

try:
    from x_sched.gates import goodput as GP
except ImportError:
    GP = None
    import importlib.util as _ilu
    _here = os.path.dirname(os.path.abspath(__file__))
    for _cand in (os.path.join(_here, '..', 'gates', 'goodput.py'),
                  os.path.join(_here, '..', 'scripts', 'goodput.py')):
        if os.path.isfile(_cand):
            try:
                _gs = _ilu.spec_from_file_location('xk_goodput', _cand)
                _mod = _ilu.module_from_spec(_gs)
                _gs.loader.exec_module(_mod)
                GP = _mod
                break
            except Exception:  # noqa: BLE001
                GP = None

ALIVE = ('starting', 'running')
FAM_MIN_RUN_S = 600.0
FAM_RAM_MARGIN = 1.2
FAM_CPU_MARGIN = 1.5
CARD_UTIL_S = 120.0
SAMPLES_KEEP_S = 14 * 86400.0
SAMPLES_FLUSH_S = 60.0


def _fam_key(t):
    k = int((t.hdr or {}).get('packed') or 0)
    return f'{t.family}:pack{k}' if k > 1 else t.family


class HubMetricsMixin:
    def load_samples(self, now):
        """Reload recent 14-day throughput, card-util, and family calibration samples on restart."""
        for kind, key, ts, doc in self.db.load_samples(now - self.cfg.get('samples_keep_s', SAMPLES_KEEP_S)):
            if kind == 'thru' and key not in self.rate_obs:
                self.rate_obs[key] = (doc[0], doc[1], int(doc[2]), float(doc[3]), ts)
            elif kind == 'util':
                xs = [(float(x), float(u)) for x, u in doc if now - float(x) <= CARD_UTIL_S]
                if xs:
                    self.card_util[key] = xs
            elif kind == 'fam' and key not in self.attempts:
                self.fam_merge(doc)

    def flush_samples(self, now, force=False):
        """Bounded flush (<=1/min) of live throughput, card-util, and finished family samples to SQLite."""
        if not force and now - self.samples_ts < self.cfg.get('samples_flush_s', SAMPLES_FLUSH_S):
            return
        self.samples_ts = now
        rows = [('thru', aid, v[4], list(v[:4])) for aid, v in self.rate_obs.items()]
        rows += [('util', sid, cu[-1][0], [list(x) for x in cu]) for sid, cu in self.card_util.items() if cu]
        rows += [('fam', aid, ts, doc) for aid, (ts, doc) in self.fam_new.items()]
        self.fam_new = {}
        if rows:
            self.db.put_samples(rows)
        if force or now - self.samples_pruned > 3600:
            self.samples_pruned = now
            self.db.prune_samples(now - self.cfg.get('samples_keep_s', SAMPLES_KEEP_S))

    def family_ram(self, running, now):
        """Estimate host RAM demand per coarse family (P95 PSS * 1.2; requires >=3 samples)."""
        peaks = collections.defaultdict(list)
        for a in running:
            t = self.tasks.get(a.task)
            if t and now - (a.started_ts or now) >= FAM_MIN_RUN_S:
                v = self.ram_peak(a)
                if v:
                    peaks[runstats.calib_key(_fam_key(t))].append(v)
        for (f, _tier), st in self.fam.items():
            peaks[runstats.calib_key(f)].extend(st.get('ram') or [])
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
                vals[runstats.calib_key(_fam_key(t))].append(float(c))
        for (f, _tier), st in self.fam.items():
            vals[runstats.calib_key(f)].extend(st.get('cpu') or [])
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
        return rq if (v, r, c) == (rq.vram, rq.ram, rq.cpu) else Req(round(v, 3), rq.sm, round(c, 2), round(r, 3))

    def gp_rows(self):
        names = {(h, str(g.get('i'))): (g.get('name'), (g.get('total') or 0) / 1024) for h, T in self.tele.items() for g in (T or {}).get('gpus') or []}
        rows = []
        for a in self.attempts.values():
            sl, t = self.slots.get(a.slot), self.tasks.get(a.task)
            if not sl or sl.index is None or not a.started_ts:
                continue
            nm, tot = names.get((sl.host, str(sl.index)), (None, sl.vram))
            rows.append(dict(id=a.id, slot=a.slot, start=a.started_ts, end=a.finished_ts if a.state not in ALIVE else None, state=a.state,
                             reason=a.reason, task_reason=GP.task_reason(t), family=t.family if t else a.task,
                             line=t.line if t else '', tier=sl.tier, rate=(a.receipt or {}).get('rate_per_s'), gpu_name=nm, total_gib=tot,
                             flops=GP.flops_per_step(t.script if t else '', a.receipt)))
        return rows

    def gp_refresh(self, now):
        keep = 7 * 86400
        for (f, tr), st in self.thru_stats(now).items():
            if st.get(1):
                k = f'{f}|{tr}'
                if st[1] >= (self.n1.get(k) or [0])[0] or now - (self.n1.get(k) or [0, 0])[1] > 3600:
                    self.n1[k] = [st[1], now]
        rows = GP.share(self.gp_rows(), GP.midnight(now), now)
        ref = GP.refs(rows, {tuple(k.split('|', 1)): v[0] for k, v in self.n1.items() if now - v[1] < keep})
        for (f, tr), v in ref.items():
            k = f'{f}|{tr}'
            if v > (self.n1.get(k) or [0])[0] or now - (self.n1.get(k) or [0, 0])[1] > 86400:
                self.n1[k] = [v, now]
        self.n1 = {k: v for k, v in self.n1.items() if now - v[1] < keep}
        if now - self.n1_saved > 300:
            self.n1_saved = now
            tmp = self.n1_path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(self.n1, f)
            os.replace(tmp, self.n1_path)
        bst = GP.best(ref)
        self.gp = dict(ref=ref, best=bst, rows={r['id']: r for r in rows}, waste=GP.waste(rows, ref, GP.midnight(now), now))

    def gp_stamp(self, a):
        """Stamp goodput/MFU efficiency metrics into attempt receipt on completion."""
        try:
            r = (self.gp.get('rows') or {}).get(a.id)
            if GP is None or r is None or not self.gp.get('ref'):
                return
            m = GP.metrics(dict(r, rate=(a.receipt or {}).get('rate_per_s')), self.gp['ref'], self.gp['best'])
            a.receipt = dict(a.receipt or {}, goodput_eff=m['eff'], goodput_ref_tier=m['ref_tier'], stack_eff=m['stack_eff'], mfu=m['mfu'], n_avg=r.get('n_avg'))
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def goodput_publish(self, now, atts):
        if GP is None:
            return
        try:
            if now - self.gp_ts > 60 or not self.gp:
                self.gp_ts = now
                self.gp_refresh(now)
            GP.live_metrics(atts, self.gp['rows'], self.gp['ref'], self.gp['best'])
            self.view['waste'] = self.gp['waste']
            self.view['n1_ref'] = [dict(family=f, tier=tr, rate=round(r, 6)) for (f, tr), r in sorted(self.gp['ref'].items())]
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def advice(self):
        out = []
        for a in self.attempts.values():
            t = self.tasks.get(a.task)
            r = a.receipt or {}
            if not t or a.state not in ALIVE:
                continue
            if isinstance(r.get('gpu_busy_ratio'), (int, float)) and r['gpu_busy_ratio'] < 0.3:
                out.append(dict(attempt=a.id, kind='low_busy', gpu_busy_ratio=r['gpu_busy_ratio']))
            if isinstance(r.get('vram_peak_gib'), (int, float)) and t.req.vram > 4 and r['vram_peak_gib'] < 0.5 * t.req.vram:
                out.append(dict(attempt=a.id, kind='vram_overdeclared', requested=t.req.vram, peak=r['vram_peak_gib']))
            if (r.get('progress_age_s') or 0) > 1800:
                out.append(dict(attempt=a.id, kind='no_progress', seconds=r['progress_age_s']))
        for t in self.tasks.values():
            unknown = [x for x in t.artifacts_in if x not in self.artifacts]
            if unknown and t.state not in TERMINAL:
                out.append(dict(task=t.id, kind='unregistered_artifact', labels=unknown))
        return out + self.portable_advice()
