"""The latest answers of the Hub, and what the dashboard derives from them."""
import copy
import json
import threading
import time
import urllib.error

from ..kernel import machine_policy
from ..kernel.agent import Client
from . import line_palette as _line_palette
from .adapter import alert_rows, queue_rows, r1, SHAPES


class Hub(Client):
    """Hub client for the panel. Only replies signed with the panel's key are shown."""

    def __init__(self, url, who, key):
        super().__init__(url, who, key or b'')
        self.url = self.hub

    def get(self, path, timeout=20.0):
        return self.call('GET', path, timeout=timeout)

    def post(self, path, obj):
        try:
            return 200, self.call('POST', path, obj, timeout=20.0)
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b'{}')
            except ValueError:
                return e.code, {'error': f'HTTP {e.code}'}


class State:
    def __init__(self, hub, hist, adapter, template, palette=None):
        self.hub, self.hist, self.ad, self.template = hub, hist, adapter, template
        self.palette = palette or _line_palette.LinePaletteRegistry(seeds=(getattr(adapter, 'cfg', None) or {}).get('lines'))
        self.snap = self.tele = self.policy = None
        self.ok, self.err, self.last_ok, self.version, self.snap_ver = False, 'Hub not yet connected', 0.0, 0, 0
        self.cv = threading.Condition()
        self._view = None
        self.no_tele = False
        self.mute = {'muted': False, 'until': 0.0, 'remaining_s': 0.0, 'minutes': 0, 'reason': '', 'by': '', 'ts': 0.0}

    def export_lines(self):
        return self.palette.export_lines()

    def register_lines(self, live=None, queue=None):
        for m in (live or {}).values():
            if not isinstance(m, dict):
                continue
            for j in m.get('jobs') or ():
                if isinstance(j, dict):
                    self.palette.resolve_and_register(j.get('line'), name=j.get('name') or '')
            for g in m.get('gpus') or ():
                if isinstance(g, dict):
                    for k, val in (g.get('own_by_line') or {}).items():
                        if k and k != 'other' and (val or 0) > 0.05:
                            self.palette.resolve_and_register(k)
        for j in queue or ():
            if isinstance(j, dict):
                self.palette.resolve_and_register(j.get('line'), name=j.get('name') or '')

    def set(self, snap=None, tele=None, err=None):
        now = time.time()
        with self.cv:
            if err:
                self.ok, self.err = False, err
            else:
                self.ok, self.err, self.last_ok = True, '', now
                self.snap, self.snap_ver = (snap, self.snap_ver + 1) if snap is not None else (self.snap, self.snap_ver)
                if tele is not None:                     # Track per-host arrival time for UI freshness indicators
                    self.tele = dict(self.tele or {}, **{h: dict(d or {}, _rx=now) for h, d in tele.items()})
            self._view = None
            self.version += 1
            self.cv.notify_all()
        if not err:
            v = self.view()
            self.hist.observe(v['frames'], v['kpi'], v['live'], now)

    def view(self):
        """Derived view (computed once per version): live machines, GPU frames, queue, alerts, KPI."""
        with self.cv:
            if self._view is not None:
                return self._view
            now, snap = time.time(), self.snap or {}
            live, frames = self.ad.machines(snap, self.tele, self.policy, now)
            q = queue_rows(snap, live, self.ad, now)
            al = alert_rows(snap, self.ad)
            if not self.ok:
                al = [dict(SHAPES['alert'], key='hub_down', cat='HUB', machine='all', line=None, level='crit', since=self.last_ok, event_type='hub_down',
                           text=f'Hub unreachable ({self.hub.url}): {self.err}; showing data from {int(now - self.last_ok)}s ago')] + al
            # Exclude retired offline hosts (stale with no usable GPUs) so phantom idle cards do not skew cluster KPIs
            active_m = {m for m, r in live.items() if not (r.get('display_stale') and not (r.get('our_gpus') or []))}
            cards = [(m, g) for m, f in frames.items() if m in active_m for g in f['gpus']]
            avail = [(m, i, a) for m, r in live.items() if m in active_m for i, a in (r.get('gpu_availability') or {}).items()]
            kpi = {'alerts': len(al), 'available_cards': sum(a['xk_state'] == 'up' for _, _, a in avail),
                   'available_gib': r1(sum(g['total'] or 0 for _, g in cards), 2), 'backfill': 0,
                   'colab_total_gib': r1(sum(g['total'] or 0 for m, g in cards if 'endpoint' in g), 2),
                   'colab_used_gib': r1(sum(g['used'] or 0 for m, g in cards if 'endpoint' in g), 2), 'coverage': len(frames),
                   'idle_cards': sum(bool(g['idle']) for _, g in cards), 'notified': 0, 'own_cards': sum((g['own'] or 0) > 0.05 for _, g in cards),
                   'own_gib': r1(sum(g['own'] or 0 for _, g in cards), 2), 'placeable_gib': r1(sum(a['free_gib'] for _, _, a in avail if a['placeable']), 2),
                   'pool_mem_pct': r1(100 * sum(g['used'] or 0 for _, g in cards) / max(1e-9, sum(g['total'] or 0 for _, g in cards)), 2),
                   'pool_util': r1(sum(g['util'] or 0 for _, g in cards) / max(1, len(cards)), 2),
                   'queued': sum(j['status'] != 'running' for j in q), 'running': sum(j['status'] == 'running' for j in q), 'total_cards': len(cards),
                   'waiting_dep': sum(j['status'] == 'waiting_dep' for j in q)}
            self._view = {'now': now, 'live': live, 'frames': frames, 'queue': q, 'alerts': al, 'kpi': kpi, 'version': f'xc{self.version}'}
            return self._view

    def gpu_access(self):
        out = {}
        for sid, s in ((self.snap or {}).get('slots') or {}).items():
            if s.get('index') is not None:
                out.setdefault(self.ad.name(s['host']), {})[str(s['index'])] = self.ad.access(self.policy or {}, s['host'], str(s['index']))
        return out

    def policy_payload(self):
        v = copy.deepcopy(self.template)
        p, xp = v.setdefault('policy', {}), self.policy or {}
        ga = self.gpu_access()
        p.update(revision=xp.get('revision', 0), updated=xp.get('updated', ''), gpu_access=ga)
        lw_src = xp.get('line_weights') or {k: (v.get('weight', 1.0) if isinstance(v, dict) else float(v)) for k, v in (xp.get('lines') or {}).items()}
        p['line_weights'] = {l: lw_src.get(l, (p.get('line_weights') or {}).get(l, 1.0)) for l in set(p.get('line_weights') or {}) | set(lw_src)}
        self._fill_policy_model(v, p, xp, ga)
        v.update(gpu_access_view=ga, gpu_access_supported=True, rollback=False, combined_rollback=False, gpu_access_rollback=False,
                 read_only_preview=False, effective={m: {'revision': p['revision'], 'state': 'active'} for m in ga}, hub_url=self.hub.url)
        return v

    def _fill_policy_model(self, v, p, xp, ga):
        dash = self.ad.cfg or {}
        dm = dash.get('machines') or {}
        slots = (self.snap or {}).get('slots') or {}
        cap = {}
        for s in slots.values():
            if s.get('index') is not None and s.get('host'):
                cap[s['host']] = max(cap.get(s['host'], 0.0), float(s.get('vram') or 0.0))
        hosts = [self.ad.name(h) for h in (dash.get('order') or [])] or sorted(set(dm) | set(ga) | set(xp.get('machines') or {}))
        pm, params, presets, effective = {}, {}, {}, {}
        p['mode_parameters'], p['machine_limits'] = {}, {}
        for m in hosts:
            h = self.ad.back.get(m, m)
            mc = dm.get(m) or dm.get(h) or {}
            xm = (xp.get('machines') or {}).get(h) or (xp.get('machines') or {}).get(m) or {}
            n = int(mc.get('gpu_count') or len(ga.get(m) or {}))
            prio = {str(i): (xm.get('gpu_priority') or {}).get(str(i), 5) for i in range(n)}
            mode = machine_policy.normalize_mode(xm.get('mode')) or 'balanced'
            cpu = int(mc.get('cpu_total') or 32)
            note = xm.get('note', mc.get('subtitle') or '')
            pm[m] = dict(mode=mode, gpu_priority=prio, max_cards=xm.get('max_cards'), note=note,
                         base_cards=xm.get('base_cards', n), yield_mem_frac=xm.get('yield_mem_frac'),
                         label=xm.get('label') or mc.get('label') or m)
            limits = xp.get('machine_limits') or {}
            hard = (limits.get(h) or limits.get(m) or {}).get('gpu_gib')
            if hard is not None:
                p['machine_limits'][m] = {'gpu_gib': hard}
            presets[m], effective[m], p['mode_parameters'][m] = {}, {}, {}
            for key, preset in machine_policy.MODE_TABLE.items():
                settings = machine_policy.mode_settings(xp, h, key, m)
                default_cap = round(cap.get(h, 0.0), 2) or None
                presets[m][key] = dict(preset, gpu_cap_gib=default_cap, cpu_hard_max=cpu, cpu_margin=2)
                effective[m][key] = {**presets[m][key], **settings}
                p['mode_parameters'][m][key] = {'share_util_pct': settings['share_util_pct']}
                tune = machine_policy.lookup_mode_map(xm.get('tune'), key)
                visible = {k: tune[k] for k in ('gpu_cap_gib', 'gpu_margin_gib') if k in tune}
                if visible:
                    pm[m].setdefault('tune', {})[key] = visible
            params[m] = dict((v.get('parameters') or {}).get(m) or {})
            params[m].update(role=params[m].get('role', 'local' if mc.get('own_whole') else 'shared_queue'),
                             near_empty=True, idle_mem_gib=2, idle_util_pct=10, idle_seconds=600,
                             cpu_cap=cpu, cpu_base=min(16, cpu), cpu_absolute_cap=cpu, start_gap_s=3,
                             stack_max=0, excess_resumable_only=True, stack_ours=True, gpu_access=ga.get(m) or {},
                             exclusive_allowed=True, **pm[m])
            params[m].update(effective[m][mode])
        p['machines'] = pm
        v.update(parameters=params, presets=presets, mode_effective=effective, enabled=True,
                 booking=v.get('booking') or {'account_cards': 0, 'max_hours': 8},
                 locked=v.get('locked') or [{'label': 'Host OOM guard', 'value': 'sacrifices CPU-only jobs before GPU runs'}],
                 sources=v.get('sources') or [{'label': 'Live policy', 'path': 'hub:/v1/policy'}])

    def poll_loop(self, every=5.0):
        last = 0.0
        while True:
            try:
                snap = None
                if time.time() - last >= every or self.snap is None:
                    snap, last = self.hub.get('/v1/snapshot'), time.time()
                    self.refresh_policy(False)
                tele = None if self.no_tele else self.tele_once()
                if snap is not None or tele is not None:
                    self.set(snap, tele)
            except Exception as e:  # noqa: BLE001
                self.set(err=f'{type(e).__name__}: {e}'[:300])
            time.sleep(2.0)

    def refresh_policy(self, bump=True):
        try:
            policy = self.hub.get('/v1/policy', timeout=10)
        except Exception:  # noqa: BLE001 - older hubs without /v1/policy default GPU access to 'use'
            return False
        with self.cv:
            if policy.get('revision', 0) >= (self.policy or {}).get('revision', 0):
                self.policy = policy
        if bump:
            self.set()
        return True

    def tele_once(self):
        try:
            return self.hub.get('/v1/telemetry').get('hosts')
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
            self.no_tele = True
