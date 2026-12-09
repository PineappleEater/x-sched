#!/usr/bin/env python3
"""Successive halving (ASHA-style rung elimination) engine for the scheduler hub.

Declaration (must match identically across all members in a group):
  Job header:  # halving=<group>:<metric>:<min|max>:<rungs>:<keep>[:<min_members>[:<timeout_x>]]
               e.g. # halving=lr-sweep:val_mae:min:0.2,0.5:0.5:4:2
  Plan root:   "halving": {"group": "lr-sweep", "metric": "val_mae", "mode": "min", "rungs": [0.2, 0.5],
                           "keep": 0.5, "min_members": 4, "timeout_x": 2}
               (individual jobs may opt out with "halving": false, e.g. summary jobs)
  CLI submit:  --halving lr-sweep:val_mae:min:0.2,0.5:0.5

Job-side reporting (piggybacked on $JOB_PROGRESS and delivered via agent heartbeats):
  update(step, total, stage="train", halving={"frac": step / total, "metric": val_mae, "split": "val"})
  Report at least once at each rung (frac >= 0.2, >= 0.5, ...); the first report crossing a rung records its score.

Decision rules (Engine.step):
  * A rung sets its threshold once >= min_members have reported and no in-flight peer is still within timeout,
    or once timeout_x * median_time_to_rung has elapsed since the first report (requires >= 2 reports).
  * Keeps the top ceil(keep * n) members (ties at the cutoff are kept) and cancels the rest; late reporters are
    judged against the locked threshold.
  * Validation-only guard: non-val/dev splits (or test/sealed/holdout names) block elimination for the group and alert;
    metrics containing test/sealed/holdout are rejected at admission.
  * Eliminated jobs are cancelled without triggering retries/cooldowns/breakers. Downstream jobs depending solely on
    eliminated parents cascade-cancel; fan-in summary jobs with surviving same-group lineage skip eliminated parents.
"""
from __future__ import annotations
import math, re

TERMINAL = ('done', 'failed', 'cancelled')
LIVE = ('pending', 'running')
MODES = ('min', 'max')
OK_SPLITS = ('val', 'dev')
_RED = re.compile(r'test|sealed|holdout|held-?out', re.I)
_GROUP = re.compile(r'[\w.+-]{1,80}')
_METRIC = re.compile(r'[\w.@/+-]{1,80}')
KEYS = ('group', 'metric', 'mode', 'rungs', 'keep', 'min_members', 'timeout_x')


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse(spec) -> dict:
    """Parse a halving declaration (string or dict) into a normalized dict, raising ValueError if invalid."""
    if isinstance(spec, str):
        p = spec.strip().split(':')
        if not 5 <= len(p) <= 7:
            raise ValueError(f'halving={spec!r}: expected group:metric:min|max:rungs:keep[:min_members[:timeout_x]]')
        d = dict(zip(KEYS, p[:5] + [x for x in p[5:] if x]))
        d['rungs'] = [x for x in d['rungs'].split(',') if x]
    elif isinstance(spec, dict):
        d = {k: v for k, v in spec.items() if v is not None}
        if set(d) - set(KEYS):
            raise ValueError(f'halving unknown fields {sorted(set(d) - set(KEYS))} (allowed: {list(KEYS)})')
    else:
        raise ValueError('halving declaration must be a string or dict')
    g, m, mode = str(d.get('group', '')), str(d.get('metric', '')), str(d.get('mode', '')).lower()
    if not _GROUP.fullmatch(g):
        raise ValueError(f'halving group={g!r} is invalid (alphanumeric plus . _ + -, <=80 chars)')
    if not _METRIC.fullmatch(m):
        raise ValueError(f'halving metric={m!r} is invalid')
    if _RED.search(m):
        raise ValueError(f'halving metric={m!r} looks like a test metric: successive halving only allows validation metrics')
    if mode not in MODES:
        raise ValueError(f'halving mode={mode!r} must be min or max')
    try:
        rungs = sorted({float(x) for x in (d.get('rungs') or [])})
        keep = float(d.get('keep'))
        mm = int(d.get('min_members', 4))
        tx = float(d.get('timeout_x', 2))
    except (TypeError, ValueError):
        raise ValueError(f'halving rungs/keep/min_members/timeout_x must be numeric: {spec!r}')
    if not 1 <= len(rungs) <= 6 or any(not 0 < r < 1 for r in rungs):
        raise ValueError(f'halving rungs={rungs} must contain 1-6 training-progress fractions in (0, 1)')
    if not 0 < keep < 1:
        raise ValueError(f'halving keep={keep} must be in (0, 1)')
    if mm < 2:
        raise ValueError(f'halving min_members={mm} must be at least 2')
    if not 1 <= tx <= 20:
        raise ValueError(f'halving timeout_x={tx} must be in [1, 20]')
    return dict(group=g, metric=m, mode=mode, rungs=rungs, keep=keep, min_members=mm, timeout_x=tx)


def canon(d: dict) -> str:
    return f"{d['group']}:{d['metric']}:{d['mode']}:{','.join(f'{r:g}' for r in d['rungs'])}:{d['keep']:g}:{d['min_members']}:{d['timeout_x']:g}"


def rkey(r: float) -> str:
    return f'{r:g}'


def check(rep):
    """Validate a job report -> (normalized dict | None, error | None, is_redline).

    Any split other than val/dev triggers a redline (halts elimination for the group and alerts).
    """
    if not isinstance(rep, dict):
        return None, f'report is not a dict: {str(rep)[:60]}', False
    split = str(rep.get('split') or '').strip()
    if _RED.search(split) or split.lower() not in OK_SPLITS:
        return None, f'split={split!r} (only val/dev allowed)', True
    frac, metric = rep.get('frac'), rep.get('metric')
    if not _num(frac) or not -1e-9 <= frac <= 1 + 1e-6:
        return None, f'frac={frac!r} must be a number in [0, 1]', False
    if not _num(metric):
        return None, f'metric={metric!r} must be a finite number', False
    return dict(frac=float(frac), metric=float(metric), split=split.lower()), None, False


class Engine:
    """Group state persisted by the hub:
    {"<line>/<group>": {spec, rungs: {"0.2": {threshold, n, keep_n, ts, by, ranked, late}}, blocked, wait}}.

    Per-member records live in task.hdr:
    hdr['halving_rep'] = {"0.2": [metric, ts, elapsed_s, frac]}
    hdr['halving_elim'] = {group, rung, metric, rank, n, reason, ...}
    """

    def __init__(self, state=None, save=None, alert=None, persist=None):
        """Optional callbacks: save(task), alert(group, msg), persist(state)."""
        self.state = state if isinstance(state, dict) else {}
        self.dirty, self.last = True, 0.0
        self.on_save, self.on_alert, self.on_persist = save, alert, persist

    @staticmethod
    def key(t):
        txt = (t.hdr or {}).get('halving')
        return f"{t.line}/{txt.split(':', 1)[0]}" if txt else None

    def group(self, gk, txt):
        g = self.state.setdefault(gk, dict(spec=txt, rungs={}))
        g.setdefault('rungs', {})
        return g

    def admit(self, t, known) -> list:
        """Validate and canonicalize halving spec on submission; reject conflicting specs in active groups."""
        txt = (t.hdr or {}).get('halving')
        if not txt:
            return []
        try:
            d = parse(txt)
        except ValueError as e:
            return [str(e)]
        if getattr(t, 'items', None):
            return ['TaskArray does not support halving (per-item arrays have no comparable intermediate metric)']
        c = t.hdr['halving'] = canon(d)
        gk = f'{t.line}/{d["group"]}'
        g = self.state.get(gk)
        if g and g.get('spec') == c and not g.get('blocked'):
            self.dirty = True
            return []  # Fast path: matching spec in an active unblocked group
        peers = [x for x in known if x is not t and x.id != t.id and self.key(x) == gk]
        alive = [x for x in peers if x.state not in TERMINAL]
        old = (g or {}).get('spec') or next((x.hdr['halving'] for x in peers), None)
        if old and old != c and any(x.hdr.get('halving') == old for x in alive):
            return [f'halving group {gk} already has a different spec {old} (all group members must match)']
        if g and (g.get('spec') != c or (g.get('blocked') and not alive)):
            self.state.pop(gk)  # Previous members finished (or group was fixed after redline block); start fresh
        self.group(gk, c)
        self.dirty = True
        return []

    def report(self, t, rep, started_ts, now):
        """Record a progress report -> (hdr_changed, redline_alert_msg | None) and invoke callbacks."""
        changed, red = self._report(t, rep, started_ts, now) if t is not None else (False, None)
        if changed and self.on_save:
            self.on_save(t)
        if red and self.on_alert:
            self.on_alert(self.key(t), red)
        if red and self.on_persist:
            self.on_persist(self.state)
        return changed, red

    def tick(self, tasks, started, now, cancel, every=30.0):
        """Run step() when dirty or every `every` seconds (for timeout checks), cancel eliminated tasks, and persist."""
        if not (self.dirty or now - self.last >= every):
            return []
        self.last = now
        acts = self.step(tasks, started, now)
        for e in acts:
            cancel(e)
        if self.on_persist:
            self.on_persist(self.state)
        return acts

    def _report(self, t, rep, started_ts, now):
        txt = (t.hdr or {}).get('halving')
        if not txt or rep is None or t.hdr.get('halving_elim'):
            return False, None
        d, gk = parse(txt), self.key(t)
        g = self.group(gk, txt)
        norm, err, red = check(rep)
        if err:
            if red and not g.get('blocked'):
                g['blocked'] = (f'halving group {gk} elimination blocked (validation-only guard): {t.id} reported {err}; '
                                f'halving halted for this group and remaining jobs will run to completion. '
                                f'Fix reporting to use val/dev split and resubmit.')
                self.dirty = True
                return False, g['blocked']
            if not red and t.hdr.get('halving_bad') != err:
                t.hdr['halving_bad'] = err
                return True, None
            return False, None
        reps, changed = t.hdr.setdefault('halving_rep', {}), False
        for r in d['rungs']:
            k = rkey(r)
            if norm['frac'] + 1e-9 >= r and k not in reps:
                reps[k] = [norm['metric'], round(now, 3), round(now - started_ts, 1) if started_ts else None, round(norm['frac'], 4)]
                changed = True
        if changed:
            t.hdr.pop('halving_bad', None)
            self.dirty = True
        return changed, None

    def step(self, tasks, started, now) -> list:
        """Evaluate rungs across all groups and return elimination actions to cancel.

        `started` maps task_id -> running attempt start timestamp. Writes hdr['halving_elim'] on eliminated tasks.
        """
        groups = {}
        for t in tasks:
            gk = self.key(t)
            if gk:
                groups.setdefault(gk, []).append(t)
        acts = []
        for gk in [k for k, g in self.state.items() if k not in groups and now - g.get('seen', now) > 7 * 86400]:
            self.state.pop(gk)  # Prune group state 7 days after all members are gone
        for gk, ms in groups.items():
            txt = next((t.hdr['halving'] for t in ms if t.state not in TERMINAL), ms[0].hdr['halving'])
            g = self.group(gk, txt)
            g['seen'] = round(now)
            if g.get('blocked') or all(t.state in TERMINAL for t in ms):
                continue
            members = {t.id: t for t in ms if t.hdr['halving'] == g['spec']}
            acts += self._decide(gk, g, parse(g['spec']), members, started, now)
        self.dirty = False
        return acts

    def _decide(self, gk, g, spec, members, started, now):
        mode, metric = spec['mode'], spec['metric']
        better = (lambda a, b: a < b) if mode == 'min' else (lambda a, b: a > b)
        live = lambda i: members[i].state in LIVE
        elim = {i for i, t in members.items() if t.hdr.get('halving_elim')}
        acts = []
        for idx, r in enumerate(spec['rungs']):
            k = rkey(r)
            R = g['rungs'].get(k)
            reps = {i: t.hdr['halving_rep'][k] for i, t in members.items() if i not in elim and k in (t.hdr.get('halving_rep') or {})}
            if R is None:
                elig = [i for i in members if i not in elim and (i in reps or live(i))]
                need = spec['min_members'] if idx == 0 else min(spec['min_members'], len(elig))
                reach = sorted(v[2] for v in reps.values() if _num(v[2]) and v[2] > 0)
                tmo = spec['timeout_x'] * reach[len(reach) // 2] if reach else None
                first = min((v[1] for v in reps.values()), default=None)
                late = lambda i: tmo is not None and now - started[i] > tmo
                inflight = [i for i in elig if i not in reps and started.get(i) and not late(i)]
                quorum = len(reps) >= need and not inflight
                timed_out = tmo is not None and first is not None and now - first >= tmo
                if len(reps) < 2 or not (quorum or timed_out):
                    g.setdefault('wait', {})[k] = dict(reported=len(reps), need=need, inflight=len(inflight),
                                                       deadline=round(first + tmo) if tmo is not None and first is not None else None)
                    break
                ranked = sorted(reps.items(), key=lambda kv: (kv[1][0] if mode == 'min' else -kv[1][0], kv[0]))
                n = len(ranked)
                kn = max(1, math.ceil(spec['keep'] * n - 1e-9))
                thr = ranked[kn - 1][1][0]
                R = g['rungs'][k] = dict(threshold=thr, n=n, keep_n=kn, ts=round(now), by='quorum' if quorum else 'timeout',
                                         ranked=[[i, v[0]] for i, v in ranked], late=[])
                (g.get('wait') or {}).pop(k, None)
                for pos, (i, v) in enumerate(ranked):
                    if pos >= kn and better(thr, v[0]) and live(i):
                        acts.append(self._mark(members[i], gk, r, metric, v[0], pos + 1, n, thr, kn, False, now))
            else:
                seen = {i for i, _ in R['ranked']} | set(R.get('late') or [])
                for i, v in sorted(reps.items()):
                    if i in seen:
                        continue
                    R.setdefault('late', []).append(i)
                    vals = [m for _, m in R['ranked']]
                    if better(R['threshold'], v[0]) and live(i):
                        rank = 1 + sum(better(m, v[0]) for m in vals)
                        acts.append(self._mark(members[i], gk, r, metric, v[0], rank, len(vals) + 1, R['threshold'], R['keep_n'], True, now))
            elim |= {a['task'] for a in acts}
        return acts

    @staticmethod
    def _mark(t, gk, r, metric, v, rank, n, thr, kn, late, now):
        reason = (f"halving{' (late)' if late else ''}: at rung {r:g}, {metric}={v:.6g} ranked {rank}/{n}, below cutoff "
                  f"(keep top {kn}, threshold {metric}={thr:.6g}, group {gk})")
        e = dict(group=gk, rung=r, metric=v, rank=rank, n=n, threshold=thr, keep_n=kn, late=late, reason=reason, ts=round(now, 3))
        t.hdr['halving_elim'] = e
        return dict(e, task=t.id)

    def lineage(self, t, by_id, memo=None, depth=0):
        """Return halving groups declared by task `t` or its ancestors (used to identify fan-in summary jobs)."""
        memo = {} if memo is None else memo
        if t.id in memo:
            return memo[t.id]
        memo[t.id] = out = {self.key(t)} - {None}
        for p in (t.after if depth < 50 else ()):
            if p in by_id:
                out |= self.lineage(by_id[p], by_id, memo, depth + 1)
        return out

    def parent_gate(self, t, parents, by_id):
        """Handle eliminated parents -> (cascade_cancel_reason | None, effective_parents_for_readiness).

        If any surviving parent shares a halving group lineage with the eliminated parents, treat `t` as a
        fan-in summary job and skip eliminated parents; otherwise cascade-cancel `t` and mark hdr['halving_elim'].
        """
        E = [p for p in parents if p is not None and (p.hdr or {}).get('halving_elim')]
        if not E:
            return None, parents
        groups = {p.hdr['halving_elim'].get('group') for p in E}
        alive = [p for p in parents if p is not None and not (p.hdr or {}).get('halving_elim')]
        memo = {}
        if any(self.lineage(p, by_id, memo) & groups for p in alive):
            return None, alive
        e = E[0].hdr['halving_elim']
        reason = f"halving cascade: upstream {E[0].id} eliminated ({e.get('reason', '')[:100]})"
        t.hdr['halving_elim'] = dict(group=e.get('group'), cascade_of=E[0].id, reason=reason)
        return reason, parents

    def why(self, t) -> dict | None:
        txt = (t.hdr or {}).get('halving')
        if not txt:
            return None
        g = self.state.get(self.key(t)) or {}
        out = dict(group=self.key(t), spec=txt, reports=t.hdr.get('halving_rep') or {},
                   rungs={k: {x: R[x] for x in ('threshold', 'n', 'keep_n', 'by')} for k, R in (g.get('rungs') or {}).items()})
        for k, src in (('eliminated', (t.hdr.get('halving_elim') or {}).get('reason')), ('blocked', g.get('blocked')),
                       ('waiting', g.get('wait')), ('bad_report', t.hdr.get('halving_bad'))):
            if src:
                out[k] = src
        return out


# ---------------------------------------------------------------- Hub integration glue
def for_xcluster(hub, state):
    """Create an Engine wired to hub persistence and critical redline alerts."""
    return Engine(state, save=lambda t: hub.save('task', t),
                  alert=lambda g, m: hub.alert(f'halving_refused:{g}', 'crit', m),
                  persist=lambda st: hub.db.put('kv', 'halving', st))


def xc_round(hub, now):
    """Per-tick hub hook: ingest halving reports from attempt receipts, evaluate rungs, and cancel eliminated tasks."""
    seen = hub.__dict__.setdefault('_hv_seen', {})
    for a in list(hub.attempts.values()):
        rep = (a.receipt or {}).get('halving')
        if rep and seen.get(a.id) != rep and (a.state in ('starting', 'running') or now - (a.finished_ts or 0) < 600):
            seen[a.id] = rep
            hub.hv.report(hub.tasks.get(a.task), rep, a.started_ts or None, now)
    for k in [k for k in seen if k not in hub.attempts]:
        del seen[k]
    started = {a.task: a.started_ts for a in hub.attempts.values() if a.state == 'running' and a.started_ts}

    def cancel(e):
        hub.op_cancel(e['task'], now, e['reason'])
        hub.log('halving_elim', **{k: e[k] for k in ('task', 'group', 'rung', 'metric', 'rank', 'n', 'threshold', 'late', 'reason')})
    return hub.hv.tick(hub.tasks.values(), started, now, cancel)
