"""Single data source for the panel, live stream, and history recorder.

All derived metrics (own vs. foreign VRAM, per-line attribution, idle/placeable
status, running counts, and queue state) are computed once from two hub endpoints:
* /v1/snapshot  -- scheduling state: tasks, attempts, and slot availability.
* /v1/telemetry -- per-second agent readings: VRAM, utilization, temperature,
  CPU, RAM, disk, per-GPU process attribution, and job progress.
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time

from . import cluster as _cluster_mod
from .machine_policy import gpu_state

HERE = os.path.dirname(os.path.abspath(__file__))


def _cluster():
    return _cluster_mod


PANEL_TO_XK, SKIP, _OWN_WHOLE = _cluster().ui_settings() if _cluster() else ({}, frozenset(), frozenset())
STALE_S = 15.0  # Telemetry older than this is considered stale
IDLE_UTIL, IDLE_FREE_GIB, PLACE_MIN_GIB = 15.0, 8.0, 4.0
_C = {'ts': 0.0, 'snap': None, 'tele': None, 'err': ''}
_H = {'ts': 0.0, 'since': 0.0, 'rows': {}}
_L = threading.Lock()


def _client():
    os.environ.setdefault('XK_KEY_FILE', os.path.expanduser('~/.xkernel/keys/admin.key'))
    from . import xctl
    return xctl


def fetch(max_age=0.8):
    """Return (snapshot, telemetry, err); reuse cached data for up to 60s when the hub is unreachable."""
    with _L:
        if _C['snap'] is not None and time.time() - _C['ts'] < max_age:
            return _C['snap'], _C['tele'], _C['err']
    try:
        x = _client()
        snap, tele = x.get('/v1/snapshot'), x.get('/v1/telemetry')
        with _L:
            _C.update(ts=time.time(), snap=snap, tele=tele, err='')
    except Exception as e:  # noqa: BLE001
        with _L:
            _C['err'] = 'hub unreachable: ' + str(e)[:160]
            if _C['snap'] is None or time.time() - _C['ts'] > 60:
                return None, None, _C['err']
    return _C['snap'], _C['tele'], _C['err']


def attempts_since(since):
    """Return attempts finished since `since` or still running (cached for 30s)."""
    now = time.time()
    with _L:
        fresh = now - _H['ts'] < 30 and _H['since'] <= since
        if fresh:
            return [r for r in _H['rows'].values() if r['state'] in ('starting', 'running') or (r.get('finished_ts') or 0) >= since]
    rows = _client().get(f'/v1/attempts?since={since}')['attempts']
    with _L:
        _H.update(ts=now, since=since, rows={r['id']: r for r in rows})
    return rows


def line_tag(line, name='', prefix_map=None):
    """Normalize project/line label via declarative `cluster.json` rules (`line_rules` / `line_prefixes`)."""
    cl = _cluster()
    return cl.normalize_line(line, name, prefix_map=prefix_map) if cl else str(line or '').strip()


def colab_attempt_lines(since):
    """Return Colab attempts [{slot, task, line, start, end}] since `since` to enrich session history with line names; raises if the hub is unreachable."""
    snap, _, _ = fetch()
    tasks = (snap or {}).get('tasks') or {}
    out = []
    for a in attempts_since(since):
        if not str(a.get('host') or '').startswith('colab'):
            continue
        task = a.get('task') or ''
        out.append(dict(slot=str(a.get('slot') or '').split('/')[-1], task=task, line=_line(tasks.get(task), task),
                        start=a.get('started_ts') or a.get('dispatched_ts'), end=a.get('finished_ts')))
    return out


def _gp(a):
    """Extract efficiency fields published by hub goodput: eff (vs. best n=1 in family), eff_card (card total), and mfu (when flops_per_step is declared)."""
    g = a.get('goodput') or {}
    return dict(eff=g.get('eff'), eff_card=g.get('card_eff'), eff_tier=g.get('ref_tier'), stack_eff=g.get('stack_eff'), mfu=g.get('mfu'),
                eff_n=g.get('n'))


def waste_today():
    """Return today's wasted GPU-hours from the hub snapshot (see x_sched/gates/goodput.py), or None if unavailable."""
    snap, _, _ = fetch()
    return (snap or {}).get('waste')


def _line(t, name=''):
    return line_tag((t or {}).get('line'), name) if name else ((t or {}).get('line') or 'other')


def _prov(t):
    return {k: t[k] for k in ('issuer_session', 'issuer_label', 'submitted_via') if (t or {}).get(k)}


def machines(config, access, now=None):
    """Map panel machine names to machine view dicts (GPU memory in MiB)."""
    now = now or time.time()
    snap, tele, err = fetch()
    cl = _cluster()
    p2x_cfg, skip_cfg, own_whole_cfg = cl.ui_settings() if cl else ({}, frozenset(), frozenset())
    p2x = {**p2x_cfg, **PANEL_TO_XK}
    skip_set = set(skip_cfg) | set(SKIP)
    out = {}
    for ph, mc in (config.get('machines') or {}).items():
        if ph in skip_set or mc.get('retired'):  # Exclude skipped or retired hosts from the panel
            continue
        h = p2x.get(ph, ph)
        m = dict(label=mc.get('label', ph), our_gpus=mc.get('allowed_gpus'), kind='xkernel', ok=False, gpus=[], jobs=[],
                 node_jobs=[], job_progress={}, job_history=[], gproc={}, gpu_availability={}, running_count=0,
                 own_whole=bool(mc.get('own_whole', ph in own_whole_cfg)))
        out[ph] = m
        if snap is None:
            m['err'] = err or 'no data from hub'
            continue
        T = (tele or {}).get('hosts', {}).get(h)
        S = snap['hosts'].get(h)
        tasks = snap['tasks']
        run = [a for a in snap['attempts'].values() if a['host'] == h and a['state'] in ('starting', 'running')]
        slots = {sid: s for sid, s in snap['slots'].items() if s['host'] == h}
        quotas = snap.get('quotas') or {}
        quota_used = {}
        for s_ in snap['slots'].values():
            if s_.get('quota_group') and s_.get('state') in ('up', 'booting'):
                quota_used[s_['quota_group']] = quota_used.get(s_['quota_group'], 0) + 1
        jobs = []
        for a in run:
            t = tasks.get(a['task']) or {}
            idx = (slots.get(a['slot']) or {}).get('index')
            bk = (a.get('booked') or {}).get('vram')          # Display scheduler-booked VRAM (measured/calibrated) rather than declared
            gib = round(bk, 1) if isinstance(bk, (int, float)) and bk > 0 else (t.get('gpu_gib') or 0)
            jobs.append(dict(name=a['task'], attempt=a.get('id'), gpu=idx, gib=gib, gpu_gib=gib, gpu_gib_declared=t.get('gpu_gib') or 0,
                             cpu=t.get('cpu'), line=_line(t, a['task']), card=t.get('card') or '', t0=a.get('started_ts') or a.get('dispatched_ts'),
                             est_h=round((t.get('est_s') or 0) / 3600, 2) or None, draining=a.get('draining'), source='xkernel',
                             ram_over=a.get('ram_over'),      # True when measured host RAM exceeds 1.5x declared
                             **_prov(t), **_gp(a)))
        m['node_jobs'] = jobs
        m['jobs'] = jobs
        m['running_count'] = len(jobs)
        # Per-job throughput (measured rate from progress files) and family stacking throughput for this host's GPU tiers
        tiers = {s_.get('tier') for s_ in slots.values()}
        m['thru_jobs'] = [dict(name=a['task'], gpu=(slots.get(a['slot']) or {}).get('index'), family=(tasks.get(a['task']) or {}).get('family') or a['task'],
                               rate_per_s=(a.get('receipt') or {}).get('rate_per_s'), total=(a.get('receipt') or {}).get('prog_total'))
                          for a in run]
        m['throughput'] = [r for r in (snap.get('throughput') or []) if r.get('tier') in tiers]
        m['xk_paused'] = bool(S and S.get('paused'))
        m['heartbeat_age_s'] = round(now - S['last'], 1) if S else None
        m['job_history'] = [dict(name=a['task'], gpu=(slots.get(a['slot']) or {}).get('index'), gpu_gib=(tasks.get(a['task']) or {}).get('gpu_gib'),
                                 cpu=(tasks.get(a['task']) or {}).get('cpu'), start=a.get('started_ts'), end=a.get('finished_ts'),
                                 state='done' if a['state'] == 'done' else 'failed', line=_line(tasks.get(a['task']), a['task']),
                                 **_prov(tasks.get(a['task'])))
                            for a in snap['attempts'].values() if a['host'] == h and a['state'] not in ('starting', 'running') and a.get('started_ts')]
        if not T:
            m['err'] = 'agent has not reported telemetry yet'
            continue
        age = now - (T.get('recv') or T.get('ts') or 0)
        m.update(ts=T.get('ts'), stale_s=round(age, 1), display_stale=age > STALE_S, ok=age <= STALE_S,
                 cpu_busy_pct=T.get('cpu_busy_pct'), cpu_cores=T.get('cpu_cores'), nproc=T.get('nproc'), cpu_quota=T.get('cpu_cores'),
                 load1=T.get('load1'), mem_total_gb=T.get('mem_total_gb'), mem_avail_gb=T.get('mem_avail_gb'),
                 disks=T.get('disks') or [], job_progress=T.get('progress') or {},
                 cpu_own_cores=T.get('cpu_own_cores'), mem_own_gb=T.get('mem_own_gb'), cpu_telemetry={'cpu_by_job': T.get('cpu_by_job') or {}, 'cpu_grant_by_job': T.get('cpu_grant_by_job') or {}})
        if age > STALE_S:
            m['err'] = f'telemetry stale for {age:.0f}s'
        gproc = T.get('gproc') or {}
        # rogue_mib = our account's GPU memory minus pool-managed jobs (only available when exact per-process attribution is enabled)
        m['gproc'] = {i: dict({k: v for k, v in g.items() if k != 'jobs_mib'},
                              **({'rogue_mib': round(max(0.0, float(g.get('own_mib') or 0) - sum((g.get('jobs_mib') or {}).values())), 1)}
                                 if g.get('exact') else {}))
                      for i, g in gproc.items()}
        allowed = {str(i) for i in (mc.get('allowed_gpus') or [])}
        for g in T.get('gpus') or []:
            i = str(g['i'])
            used, total = float(g.get('used') or 0) / 1024, float(g.get('total') or 0) / 1024
            on = [j for j in jobs if j['gpu'] is not None and str(j['gpu']) == i]
            book = {}
            for j in on:
                book[j['line']] = book.get(j['line'], 0.0) + float(j['gib'] or 0)
            gp = gproc.get(i) or {}
            tb = sum(book.values())
            if m['own_whole']:
                own, attr = used, 'whole'
            elif gp.get('exact'):
                gp_own = float(gp.get('own_mib') or 0) / 1024
                gp_other = float(gp.get('other_mib') or 0) / 1024
                # _gproc polls slower than 1s _gpu_basic; if used jumped above
                # gp_own + gp_other while our jobs are active on this card, attribute the
                # transient delta to us (solo -> full delta, shared -> capped at booked tb)
                # until _gproc catches up, preventing transient false "other" flashes.
                unexplained = used - (gp_own + gp_other)
                if unexplained > 0.25 and on:
                    cap = max(tb, used - gp_other) if gp_other < 0.05 else tb
                    own = min(used, max(gp_own, min(used - gp_other, cap)))
                else:
                    own = min(used, gp_own)
                attr = 'process'
            else:
                own, attr = min(used, tb), 'job_reservation'
            by_line = {}
            if own > 0:
                if gp.get('exact'):
                    jm = gp.get('jobs_mib') or {}
                    rogue_gib = max(0.0, float(gp.get('own_mib') or 0) - sum(float(v or 0) for v in jm.values())) / 1024
                    pool_own = max(0.0, own - min(own, rogue_gib))
                    j_line = {j['name']: j['line'] for j in on}
                    meas = {}
                    for nm, mib in jm.items():
                        if mib and mib > 0:
                            ln = j_line.get(nm) or _line(tasks.get(nm), nm)
                            meas[ln] = meas.get(ln, 0.0) + float(mib) / 1024
                    tm = sum(meas.values())
                    if tm > 0 and pool_own > 0:
                        by_line = {ln: v * (pool_own / tm) for ln, v in meas.items()}
                    elif tb > 0 and pool_own > 0:
                        by_line = {ln: v * (pool_own / tb) for ln, v in book.items()}
                elif tb > 0:
                    cap_pool = max(tb * 1.5, tb + 8.0) if m['own_whole'] else tb
                    pool_own = min(own, cap_pool)
                    by_line = {ln: v * (pool_own / tb) for ln, v in book.items()}
            rest = own - sum(by_line.values())
            if rest > 0.05:
                by_line['other'] = by_line.get('other', 0.0) + rest  # Own-account processes outside the scheduler pool
            setting = (access.get(ph, {}) or {}).get(i, {}) or {}
            state = gpu_state(setting or dict(state='use' if not allowed or i in allowed else 'lent'))
            sl = slots.get(f'{h}/{i}') or {}
            free_slot = float(sl.get('vram') or 0) - tb
            placeable = state == 'use' and sl.get('state') in ('up', 'acquirable') and free_slot >= PLACE_MIN_GIB
            util = g.get('util')
            qg = sl.get('quota_group') or ''
            quota_full = (sl.get('state') == 'acquirable' and qg and quota_used.get(qg, 0) >= quotas.get(qg, 10**9))
            idle = (state == 'use' and own < 0.5 and util is not None and util < IDLE_UTIL and total - used >= IDLE_FREE_GIB
                    and float(sl.get('vram') or 0) >= IDLE_FREE_GIB and not quota_full
                    and sl.get('state') in ('up', 'acquirable'))  # Exclude quota-full acquirable slots and cards with <8 GiB usable cap
            m['gpus'].append(dict(i=i, name=g.get('name') or 'GPU', used=g.get('used'), total=g.get('total'), util=util, temp=g.get('temp'),
                                  own_gib=round(own, 3), attribution=attr, own_by_line={k: round(v, 3) for k, v in by_line.items()},
                                  idle=idle, slot_state=sl.get('state'), access=state))
            m['gpu_availability'][i] = dict(placeable=placeable, free_gib=round(max(0.0, free_slot), 1), xk_state=sl.get('state'))
    return out


def frame_rows(config, access, now=None, machines_=None, with_recent=False):
    """Convert machines() output to GiB rows for the history recorder and 1s live stream without recomputing attribution."""
    now = now or time.time()
    ms = machines_ or machines(config, access, now)
    rows = {}
    for ph, m in ms.items():
        gs = []
        for g in m['gpus']:
            used, total = float(g['used'] or 0) / 1024, float(g['total'] or 0) / 1024
            oth = max(0.0, used - g['own_gib'])
            if oth < 0.005:
                oth = 0.0
            gs.append(dict(i=g['i'], used=used, total=total, own=g['own_gib'], own_by_line=g['own_by_line'],
                           other=round(oth, 3), util=g['util'], idle=g['idle'], attribution=g['attribution']))
        known = bool(gs) and m['ok']
        mt, ma = m.get('mem_total_gb'), m.get('mem_avail_gb')
        books, res = {}, {}
        for j in m['jobs']:
            if j['gpu'] is None:
                continue
            b = books.setdefault(str(j['gpu']), {})
            b[j['line']] = b.get(j['line'], 0.0) + float(j['gib'] or 0)
            res[str(j['gpu'])] = res.get(str(j['gpu']), 0.0) + float(j['gib'] or 0)
        utils = [g['util'] for g in gs if g['util'] is not None]
        tot = sum(g['total'] for g in gs)
        own = sum(g['own'] for g in gs) if known else None
        reasons = {} if known else {f: (m.get('err') or 'no telemetry') for f in ('gpu', 'mem', 'own', 'other', 'own_cards', 'idle', 'cpu', 'memory')}
        rows[ph] = dict(ts=now, source='xkernel', resolution_s=1, gpus=gs if known else [],
                        gpu=sum(utils) / len(utils) if known and utils else None,
                        mem=100 * sum(g['used'] for g in gs) / tot if known and tot else None,
                        own=own, other=(sum(g['used'] for g in gs) - own) if known else None,
                        own_cards=sum(g['own'] > 0.5 for g in gs) if known else None,
                        cpu=m.get('cpu_busy_pct'), memory=100 * (mt - ma) / mt if mt and ma is not None else None,
                        running=m['running_count'], idle=sum(bool(g['idle']) for g in gs) if known else None,
                        n=len(gs), gib=tot, reasons=reasons, stream_ts=m.get('ts') if known else None, source_ts=m.get('ts'),
                        cores=m.get('cpu_cores'), memory_used_gib=(mt - ma) if mt and ma is not None else None, memory_total_gib=mt,
                        job_source_known=True, job_line_reservations=books, job_reservations=res,
                        allowed_gpus=[str(i) for i in (m.get('our_gpus') or [])])
        if with_recent:  # Recent 30s compact samples for recorder gap-filling only
            rows[ph]['_recent'] = (((fetch()[1] or {}).get('hosts') or {}).get(PANEL_TO_XK.get(ph, ph)) or {}).get('recent') or []
    return rows


def queue(now=None):
    """Return pending tasks with dependency wait state and queue ages; placement reasons are fetched by why_reasons()."""
    now = now or time.time()
    snap, _, _ = fetch()
    if not snap:
        return []
    T = snap['tasks']
    out = []
    for n, t in T.items():
        if t['state'] != 'pending':
            continue
        waiting = [p for p in (t.get('after') or []) if (T.get(p) or {}).get('state') != 'done' and not (T.get(p) or {}).get('halving_elim')]
        out.append(dict(name=n, line=_line(t, n), ready=not waiting, waiting_for=waiting, gpu_gib=t.get('gpu_gib'), cpu=t.get('cpu'),
                        priority=t.get('priority'), card=t.get('card') or '', age_min=(now - (t.get('submit_ts') or now)) / 60,
                        family=t.get('family') or n, pins=t.get('pins'), pin_no_reason=bool(t.get('pin_no_reason')),
                        # Time spent waiting since becoming ready (latest parent finish, or submit time if no parents)
                        ready_age_min=(now - max([t.get('submit_ts') or now] + [(T.get(p) or {}).get('finished_ts') or 0
                                                                               for p in (t.get('after') or [])])) / 60,
                        sync_wait=bool(t.get('sync_wait')), **_prov(t)))
    return out


def eliminated(now=None, keep_s=6 * 3600):
    """Return tasks eliminated by halving (including cascaded cancellations) within the last keep_s seconds."""
    now = now or time.time()
    snap, _, _ = fetch()
    out = []
    for n, t in ((snap or {}).get('tasks') or {}).items():
        if t.get('halving_elim') and now - (t.get('finished_ts') or now) <= keep_s:
            out.append(dict(name=n, line=_line(t, n), card=t.get('card') or '', gpu_gib=t.get('gpu_gib'), cpu=t.get('cpu'),
                            priority=t.get('priority'), reason=t['halving_elim'], age_min=(now - (t.get('submit_ts') or now)) / 60, **_prov(t)))
    return out


_WHY = {'ts': 0.0, 'rows': {}, 'busy': False}


def why_reasons(names, max_age=90, sync=False):
    """Fetch /v1/why placement reasons for ready tasks (background-refreshed unless sync=True)."""
    def work(ns):
        try:
            x, rows = _client(), {}
            for n in ns:
                try:
                    w = x.get('/v1/why/' + n)
                except Exception:  # noqa: BLE001
                    continue
                back = {v: k for k, v in PANEL_TO_XK.items()}
                bad = [dict(machine=back.get(r['host'], r['host']), reason=r['reason'])
                       for r in w.get('hosts', []) if r.get('reason') and 'not in allowed' not in r['reason']]
                ok = [back.get(r['host'], r['host']) for r in w.get('hosts', []) if not r.get('reason')]
                slots = [s for r in w.get('hosts', []) for s in (r.get('slots') or [])][:4]
                if ok:
                    bad.append(dict(machine=','.join(ok), reason='eligible, waiting for a free GPU' + ((': ' + '; '.join(slots)) if slots else '')))
                # Keep raw per-host reasons (including pool exclusions) for idle-GPU diagnostics
                by_host = {back.get(r['host'], r['host']): r.get('reason') or '; '.join((r.get('slots') or [])[:2]) for r in w.get('hosts', [])}
                rows[n] = dict(candidates=ok or [b['machine'] for b in bad], reasons=bad, by_host=by_host)
            _WHY.update(ts=time.time(), rows=rows)
        finally:
            _WHY['busy'] = False
    if sync:  # Blocking refresh for one-shot callers (e.g. alert cron)
        _WHY['busy'] = True
        work(list(names))
        return _WHY['rows']
    if names and not _WHY['busy'] and time.time() - _WHY['ts'] > max_age:
        _WHY['busy'] = True
        threading.Thread(target=work, args=(list(names)[:400],), daemon=True).start()
    return _WHY['rows']
