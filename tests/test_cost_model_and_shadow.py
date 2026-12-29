"""Unit and integration tests for the unified seconds-based cost model (`scoring='cost'`) and Hub shadow mode."""
from __future__ import annotations

import dataclasses
import http.client
import json
import os
import secrets
import tempfile
import threading
import time
import unittest
from unittest import mock

from x_sched.kernel import hub as H
from x_sched.kernel import solver
from x_sched.kernel.agent import sign
from x_sched.kernel.hub_http import _ReusableHTTPServer, make_handler
from x_sched.kernel.schema import Attempt, HostV, Req, RunV, Slot, SlotV, Snapshot, TaskV
from tests.test_solver import bench_snapshot

NOW = 10000.0


def _host(name: str, pool: str, cpu: float = 128.0, ram: float = 1024.0, caps=()) -> HostV:
    return HostV(name, pool, cpu, ram, caps=frozenset(caps), pools=frozenset({pool}), cpu_phys=cpu)


def _gpu(host: str, idx: int, vram: float = 80.0, tier: str = '80g', **kw) -> SlotV:
    return SlotV(f'{host}/{idx}', host, str(idx), tier, vram, **kw)


def _task(tid: str, vram: float = 16.0, *, line: str = 'line-a', prio: int = 5, sm: float = 0.0,
          cpu: float = 4.0, ram: float = 16.0, gpus: int = 1, kind: str = '', family: str = '',
          est_s: float = 3600.0, submit: float = NOW, pools=None, prefer=(), requires_cap=(),
          avoid_slots=(), filler: bool = False, resumable: bool = True) -> TaskV:
    return TaskV(
        tid, line, prio, Req(vram, sm, cpu, ram, gpus), submit,
        filler=filler, resumable=resumable,
        pools=None if pools is None else frozenset(pools),
        prefer=frozenset(prefer),
        requires_cap=frozenset(requires_cap),
        est_s=est_s,
        family=family or tid,
        kind=kind,
        avoid_slots=frozenset(avoid_slots),
    )


def _run(rid: str, tid: str, slot: str, vram: float = 16.0, *, line: str = 'line-a', prio: int = 5,
         sm: float = 0.0, cpu: float = 4.0, ram: float = 16.0, started: float = NOW - 900.0,
         est_s: float = 3600.0, kind: str = 'train-small', family: str = '', filler: bool = False) -> RunV:
    return RunV(
        rid, tid, slot, slot.split('/')[0], line, prio, Req(vram, sm, cpu, ram),
        started, est_s=est_s, filler=filler, family=family or tid, kind=kind,
    )


def _snap(slots, hosts, tasks, running=(), *, params=None, slot_util=None, fam_sm=None, tier_speed=None) -> Snapshot:
    p = {'scoring': 'cost', **(params or {})}
    return Snapshot(
        tuple(slots),
        {h.name: h for h in hosts},
        tuple(tasks),
        tuple(running),
        params=p,
        slot_util=slot_util or {},
        fam_sm=fam_sm or {},
        tier_speed=tier_speed or {},
    )


def _run_map(decisions) -> dict[str, str]:
    return {d.task: d.slot for d in decisions if d.kind == 'run'}


class CostModelUnitTests(unittest.TestCase):
    def test_defaults_and_scoring_resolution(self):
        self.assertEqual(solver.DEFAULTS['scoring'], 'legacy')
        self.assertEqual(solver.DEFAULTS['over_baseline_s'], 1800.0)
        self.assertEqual(solver.DEFAULTS['open_card_s'], 300.0)
        self.assertEqual(solver.DEFAULTS['empty_opp_weight'], 1.0)
        self.assertEqual(solver.DEFAULTS['big_card_opp_s'], 1200.0)
        self.assertEqual(solver.DEFAULTS['avoid_slot_s'], 86400.0)
        self.assertEqual(solver.DEFAULTS['prefer_mismatch_frac'], 0.25)
        self.assertEqual(solver.DEFAULTS['shared_host_frac'], 0.30)

        self.assertIs(solver.resolve_scoring(None), solver.legacy_score)
        self.assertIs(solver.resolve_scoring('legacy'), solver.legacy_score)
        self.assertIs(solver.resolve_scoring('cost'), solver.cost_score)
        with self.assertRaises(ValueError):
            solver.resolve_scoring('nonexistent-scorer')

    def test_heavy_spreads_to_empty_card_past_baseline(self):
        hs = [_host('gpu-node-a', 'pool:a')]
        sl = [_gpu('gpu-node-a', i, vram=78.0) for i in range(4)]
        runs = [
            _run('r0', 'tr0', 'gpu-node-a/0', vram=20.0, sm=0.80, kind='train-small'),
            _run('r1', 'tr1', 'gpu-node-a/1', vram=20.0, sm=0.80, kind='train-small'),
        ]
        t_new = _task('tr2', vram=20.0, kind='train-small')
        s = _snap(sl, hs, [t_new], runs,
                  slot_util={'gpu-node-a/0': 0.50, 'gpu-node-a/1': 0.50},
                  params={'host_baseline': {'gpu-node-a': 2}})
        placed = _run_map(solver.solve(s, NOW))
        self.assertIn(placed['tr2'], ('gpu-node-a/2', 'gpu-node-a/3'))

    def test_high_sm_and_unmeasured_eval_spread_past_baseline(self):
        hs = [_host('gpu-node-a', 'pool:a')]
        sl = [_gpu('gpu-node-a', i, vram=78.0) for i in range(4)]
        runs = [
            _run('r0', 'tr0', 'gpu-node-a/0', vram=22.0, sm=0.85, kind='train-small'),
            _run('r1', 'tr1', 'gpu-node-a/1', vram=22.0, sm=0.85, kind='train-small'),
        ]
        sutil = {'gpu-node-a/0': 0.50, 'gpu-node-a/1': 0.50}
        params = {'host_baseline': {'gpu-node-a': 2}}

        # High-SM eval via fam_sm spreads to an empty card rather than stacking on active train-small.
        ev_hi = _task('ev-hi', vram=12.0, kind='eval', family='ev-heavy')
        d_hi = _run_map(solver.solve(_snap(sl, hs, [ev_hi], runs, slot_util=sutil, fam_sm={'ev-heavy': 0.92}, params=params), NOW))
        self.assertIn(d_hi['ev-hi'], ('gpu-node-a/2', 'gpu-node-a/3'))

        # Unmeasured eval + pending train in the same round spread to distinct empty cards.
        ev_un = _task('ev-un', vram=12.0, kind='eval', family='ev-unmeas', submit=NOW - 10)
        tr_p = _task('tr-fill', vram=24.0, kind='train-small', filler=True, submit=NOW - 5)
        d_both = _run_map(solver.solve(_snap(sl, hs, [ev_un, tr_p], runs, slot_util=sutil, params=params), NOW))
        self.assertEqual(set(d_both.values()), {'gpu-node-a/2', 'gpu-node-a/3'})

    def test_proven_light_small_eval_packs_past_baseline_and_spreads_at_two_peers(self):
        hs = [_host('gpu-node-a', 'pool:a')]
        sl = [_gpu('gpu-node-a', i, vram=78.0) for i in range(4)]
        runs = [
            _run('r0', 'tr0', 'gpu-node-a/0', vram=22.0, sm=0.85, kind='train-small'),
            _run('r1', 'tr1', 'gpu-node-a/1', vram=22.0, sm=0.85, kind='train-small'),
        ]
        sutil = {'gpu-node-a/0': 0.50, 'gpu-node-a/1': 0.50}
        params = {'host_baseline': {'gpu-node-a': 2}}

        # Proven-light small eval (< eval_spread_gib) packs onto occupied card with headroom past baseline.
        ev_light = _task('ev-light', vram=8.0, kind='eval', family='light-fam')
        d_pack = _run_map(solver.solve(_snap(sl, hs, [ev_light], runs, slot_util=sutil, fam_sm={'light-fam': 0.10}, params=params), NOW))
        self.assertIn(d_pack['ev-light'], ('gpu-node-a/0', 'gpu-node-a/1'))

        # Once occupied cards already hold 2 jobs, a 3rd proven-light eval spreads to an empty card instead of piling 3-way.
        runs2 = [
            _run('a0', 'ja0', 'gpu-node-a/0', vram=8.0, kind='eval', family='l0'),
            _run('a1', 'ja1', 'gpu-node-a/0', vram=8.0, kind='eval', family='l1'),
            _run('b0', 'jb0', 'gpu-node-a/1', vram=8.0, kind='eval', family='l2'),
            _run('b1', 'jb1', 'gpu-node-a/1', vram=8.0, kind='eval', family='l3'),
        ]
        fsm = {'light-fam': 0.10, 'l0': 0.10, 'l1': 0.10, 'l2': 0.10, 'l3': 0.10}
        d_spread = _run_map(solver.solve(
            _snap(sl[:3], hs, [ev_light], runs2, slot_util={'gpu-node-a/0': 0.30, 'gpu-node-a/1': 0.30}, fam_sm=fsm, params=params),
            NOW,
        ))
        self.assertEqual(d_spread['ev-light'], 'gpu-node-a/2')

    def test_scarce_empty_card_preserved_for_pending_heavy_via_max_fit(self):
        hs = [_host('gpu-node-a', 'pool:a')]
        sl = [_gpu('gpu-node-a', 0, vram=24.0, tier='24g'), _gpu('gpu-node-a', 1, vram=24.0, tier='24g')]
        runs = [_run('r0', 'old', 'gpu-node-a/0', vram=8.0, kind='train-small')]
        ts = [
            _task('ev4', vram=4.0, prio=1, kind='eval'),
            _task('tr8', vram=8.0, prio=9, kind='train-small'),
        ]
        d = _run_map(solver.solve(_snap(sl, hs, ts, runs, slot_util={'gpu-node-a/0': 0.50}), NOW))
        self.assertEqual(d, {'ev4': 'gpu-node-a/0', 'tr8': 'gpu-node-a/1'})

    def test_big_card_protection_and_zero_penalty_overflow(self):
        hs = [_host('small', 'pool:s'), _host('big', 'pool:b')]
        sl = [_gpu('small', 0, vram=80.0, tier='80g'), _gpu('big', 0, vram=141.0, tier='141g')]

        # 1. Empty small card exists -> small job stays off big card.
        d1 = _run_map(solver.solve(_snap(sl, hs, [_task('t1', vram=20.0, kind='eval')]), NOW))
        self.assertEqual(d1['t1'], 'small/0')

        # 2. Small card busy and NO oversized pending -> zero-penalty overflow onto idle big card.
        r0 = _run('r0', 't0', 'small/0', vram=20.0, kind='eval')
        d2 = _run_map(solver.solve(_snap(sl, hs, [_task('t1', vram=20.0, kind='eval')], [r0]), NOW))
        self.assertEqual(d2['t1'], 'big/0')

        # 3. Small card busy AND oversized task pending on big host -> protect big card for oversized job.
        t_sm = _task('t-small', vram=20.0, prio=1, kind='eval')
        t_ov = _task('t-huge', vram=100.0, prio=5, kind='train-large', pools=('pool:b',))
        d3 = _run_map(solver.solve(_snap(sl, hs, [t_sm, t_ov], [r0]), NOW))
        self.assertEqual(d3, {'t-small': 'small/0', 't-huge': 'big/0'})

    def test_colab_burn_and_avoid_slots(self):
        cc = ('colab',)
        hs = [_host('gpu-node-a', 'pool:a', caps=cc), _host('cloud-node', 'pool:drive', caps=cc)]
        cl = _gpu('cloud-node', 0, vram=22.0, tier='l4', state='acquirable', acquire_cost=1.0, boot_s=90.0)
        loc = _gpu('gpu-node-a', 0, vram=24.0, tier='24g')
        t_c = _task('t-colab', vram=16.0, est_s=600.0, requires_cap=cc)
        t_auto = _task('t-auto', vram=16.0, est_s=600.0, requires_cap=('colab', 'colab_auto'))

        # Normal mode: stays local when local card is idle.
        d_norm = solver.solve(_snap([loc, cl], hs, [t_c]), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_norm], [('run', 'gpu-node-a/0')])

        # Burn mode:
        # 1) When local card is idle (state=='up') and Colab is only acquirable/booting,
        #    idle local card preempts immediately instead of deferring on Colab boot.
        d_burn_local = solver.solve(_snap([loc, cl], hs, [t_c], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_burn_local], [('run', 'gpu-node-a/0')])
        cl_boot = _gpu('cloud-node', 0, vram=22.0, tier='l4', state='booting', acquire_cost=1.0, boot_s=90.0)
        d_boot_local = solver.solve(_snap([loc, cl_boot], hs, [t_auto], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_boot_local], [('run', 'gpu-node-a/0')])
        # 2) When Colab slot is already `up`, burn mode still prioritizes Colab for non-filler tasks.
        cl_up = _gpu('cloud-node', 0, vram=22.0, tier='l4', state='up', acquire_cost=1.0, boot_s=0.0)
        d_burn_up = solver.solve(_snap([loc, cl_up], hs, [t_c], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_burn_up], [('run', 'cloud-node/0')])
        d_auto_up = solver.solve(_snap([loc, cl_up], hs, [t_auto], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_auto_up], [('run', 'cloud-node/0')])
        # 3) When local cards are busy/unavailable, burn mode immediately acquires Colab (skipping ETA gain gate).
        r_busy = _run('r-busy~1', 'r-busy', 'gpu-node-a/0', vram=20.0, sm=0.9, est_s=3600.0)
        d_overflow = solver.solve(_snap([loc, cl], hs, [t_auto], [r_busy], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_overflow], [('acquire', 'cloud-node/0')])
        # 4) Filler stays local even against an up Colab slot.
        t_filler = _task('t-auto-filler', vram=16.0, est_s=600.0, requires_cap=('colab', 'colab_auto'), filler=True)
        d_filler = solver.solve(_snap([loc, cl_up], hs, [t_filler], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_filler], [('run', 'gpu-node-a/0')])

        # Soft avoid_slots steers away from the avoided slot even if it is faster, while falling back if sole option.
        sl_av = [_gpu('gpu-node-a', 0, vram=80.0, tier='80g'), _gpu('gpu-node-a', 1, vram=80.0, tier='24g')]
        t_av = _task('t-av', vram=16.0, avoid_slots=('gpu-node-a/0',))
        d_av = _run_map(solver.solve(_snap(sl_av, [hs[0]], [t_av], tier_speed={'80g': 0.5, '24g': 1.0}), NOW))
        self.assertEqual(d_av['t-av'], 'gpu-node-a/1')
        d_av_sole = _run_map(solver.solve(_snap([sl_av[0]], [hs[0]], [t_av]), NOW))
        self.assertEqual(d_av_sole['t-av'], 'gpu-node-a/0')

    def test_multi_gpu_gang_under_cost_scoring(self):
        hs = [_host('gpu-node-a', 'pool:a'), _host('gpu-node-b', 'pool:b')]
        sl = [
            _gpu('gpu-node-a', 0, vram=80.0), _gpu('gpu-node-a', 1, vram=80.0),
            _gpu('gpu-node-b', 0, vram=80.0), _gpu('gpu-node-b', 1, vram=80.0),
        ]
        # Prefer prime host over shared host for a 2-GPU gang.
        t_gang = _task('ddp-2g', vram=32.0, gpus=2, kind='train-large', est_s=3600.0)
        d = solver.solve(_snap(sl, hs, [t_gang], params={'prime_hosts': ('gpu-node-b',)}), NOW)
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0].kind, 'run')
        self.assertEqual(d[0].slots, ('gpu-node-b/0', 'gpu-node-b/1'))

    def test_bench_50_cards_1000_tasks_under_10ms_both_scorers(self):
        base = bench_snapshot()
        limit_ms = 25.0 if os.environ.get('CI') else 10.0
        for mode in ('legacy', 'cost'):
            s = dataclasses.replace(base, params={**base.params, 'scoring': mode})
            solver.solve(s, 1000.0)
            meds = []
            for _ in range(3):
                ts = []
                for _ in range(15):
                    t0 = time.perf_counter()
                    decs = solver.solve(s, 1000.0)
                    ts.append(time.perf_counter() - t0)
                meds.append(sorted(ts)[len(ts) // 2])
            med_ms = min(meds) * 1e3
            print(f'\n[bench:{mode}] 50 cards / 1000 tasks / 40 running: median {med_ms:.2f} ms, {len(decs)} decisions')
            self.assertLess(med_ms, limit_ms, f'scoring={mode} exceeded {limit_ms} ms budget ({med_ms:.2f} ms)')


def _make_shadow_hub(td: str, *, active_scoring: str = 'legacy', solver_shadow: str = 'cost',
                     extra_solver: dict | None = None):
    kp = os.path.join(td, 'admin.key')
    raw_key = secrets.token_hex(32).encode('ascii')
    with open(kp, 'wb') as f:
        f.write(raw_key)
    solver_cfg = dict(scoring=active_scoring, **(extra_solver or {}))
    cfg = dict(
        db=os.path.join(td, 'hub.db'),
        events=os.path.join(td, 'events.jsonl'),
        keys={'admin': kp},
        workspace=td,
        relay=dict(enabled=False),
        pools_of_host={'gpu-node-a': 'pool:a', 'gpu-node-b': 'pool:b'},
        tier_speed={'fast': 0.6, 'slow': 1.0},
        solver=solver_cfg,
        solver_shadow=solver_shadow,
    )
    hub = H.Hub(cfg, td)
    now = time.time()
    for hname, pool in (('gpu-node-a', 'pool:a'), ('gpu-node-b', 'pool:b')):
        hub.hosts[hname] = dict(
            pool=pool, last=now, hb={}, cpu=64.0, ram=256.0,
            paused=False, caps=frozenset(), shared=[], cpu_phys=64.0,
        )
    hub.slots['gpu-node-a/0'] = Slot('gpu-node-a/0', 'gpu-node-a', '0', 'slow', 80.0, 'pool:a')
    hub.slots['gpu-node-b/0'] = Slot('gpu-node-b/0', 'gpu-node-b', '0', 'fast', 80.0, 'pool:b')
    return hub, raw_key, now


class HubShadowModeTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name

    def tearDown(self):
        self._td.cleanup()

    def test_shadow_disabled_by_default(self):
        hub, _, now = _make_shadow_hub(self.td, solver_shadow='')
        try:
            hub.op_submit([dict(name='t-plain', script='#!/bin/bash\n# gpu_gib=16\n# est_h=1.0\necho ok\n')], now)
            hub.round(now)
            st = hub.shadow_stats()
            self.assertFalse(st['enabled'])
            self.assertEqual(st['rounds'], 0)
            self.assertEqual(st['diff_rounds'], 0)
            self.assertEqual(st['recent_diffs'], [])
        finally:
            hub.db.con.close()

    def test_shadow_logs_diff_does_not_mutate_live_dispatch_and_exposes_metrics_http(self):
        # Craft a divergence between legacy (multiplicative tier_over=3.0) and cost (additive over_baseline_s=1800s):
        # Host A is prime (tier_speed=1.0), Host B is shared fast (tier_speed=0.6) already at baseline=1.
        # For a long 10h job (36000s):
        #   legacy: A = 36000, B = 36000 * 0.6 * 1.3 * 3.0 = 84240 -> picks A.
        #   cost:   A = 36000, B = 36000 * 0.6 + 0.30*36000 + 1800 = 34200 -> picks B!
        hub, raw_key, now = _make_shadow_hub(
            self.td,
            active_scoring='legacy',
            solver_shadow='cost',
            extra_solver=dict(prime_hosts=['gpu-node-a'], host_baseline={'gpu-node-b': 1}, tier_over=3.0, over_baseline_s=1800.0),
        )
        # Add a second GPU on gpu-node-b and occupy gpu-node-b/0 so gpu-node-b is at baseline=1.
        hub.slots['gpu-node-b/1'] = Slot('gpu-node-b/1', 'gpu-node-b', '1', 'fast', 80.0, 'pool:b')
        hub.op_submit([dict(name='occ-b', script='#!/bin/bash\n# gpu_gib=70\n# kind=train-large\necho ok\n')], now - 100)
        occ = hub.tasks['occ-b']
        occ.state = 'running'
        hub.attempts['occ-b~1'] = Attempt('occ-b~1', 'occ-b', 'gpu-node-b', 'gpu-node-b/0', '0', occ.req, 'running', now - 100, now - 100)

        # Submit the 10h task that legacy places on gpu-node-a/0 while cost places on gpu-node-b/1.
        res = hub.op_submit([dict(name='long-job', script='#!/bin/bash\n# gpu_gib=16\n# kind=train-small\n# est_h=10.0\necho ok\n')], now)
        self.assertEqual(res['accepted'], ['long-job'])

        try:
            hub.round(now)

            # Live dispatch MUST follow active ('legacy') -> gpu-node-a/0, NOT shadow ('cost') -> gpu-node-b/1.
            live_att = next(a for a in hub.attempts.values() if a.task == 'long-job')
            self.assertEqual(live_att.slot, 'gpu-node-a/0')

            # Shadow diff event logged and counters updated.
            diff_events = [r for r in hub.log_rows if r.get('event') == 'SOLVER_SHADOW_DIFF']
            self.assertEqual(len(diff_events), 1)
            self.assertEqual(diff_events[0]['active_only'], [['long-job', 'gpu-node-a/0', ['gpu-node-a/0']]])
            self.assertEqual(diff_events[0]['shadow_only'], [['long-job', 'gpu-node-b/1', ['gpu-node-b/1']]])

            st = hub.shadow_stats()
            self.assertTrue(st['enabled'])
            self.assertEqual(st['active_scoring'], 'legacy')
            self.assertEqual(st['shadow_scoring'], 'cost')
            self.assertEqual(st['rounds'], 1)
            self.assertEqual(st['diff_rounds'], 1)
            self.assertEqual(st['error_rounds'], 0)
            self.assertGreaterEqual(st['active_ms_sum'], 0.0)
            self.assertGreaterEqual(st['shadow_ms_sum'], 0.0)
            self.assertEqual(len(st['recent_diffs']), 1)

            # Serve HTTP `/v1/metrics` and verify it returns shadow stats cleanly.
            srv = _ReusableHTTPServer(('127.0.0.1', 0), make_handler(hub))
            port = srv.server_address[1]
            http_th = threading.Thread(target=srv.serve_forever, daemon=True)
            http_th.start()
            loop_stop = threading.Event()

            def _pump():
                while not loop_stop.is_set():
                    try:
                        fn, args, box, ev = hub.q.get(timeout=0.05)
                    except Exception:
                        continue
                    try:
                        box['ok'] = fn(*args)
                    except Exception as e:
                        box['err'] = e
                    finally:
                        ev.set()

            pump_th = threading.Thread(target=_pump, daemon=True)
            pump_th.start()
            try:
                ts_s = str(int(time.time()))
                sig = sign(raw_key, 'GET', '/v1/metrics', b'', ts_s)
                conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
                conn.request('GET', '/v1/metrics', headers={'X-XK-Id': 'admin', 'X-XK-Ts': ts_s, 'X-XK-Sig': sig})
                resp = conn.getresponse()
                body = json.loads(resp.read().decode('utf-8'))
                conn.close()
                self.assertEqual(resp.status, 200)
                self.assertEqual(body['solver_shadow']['rounds'], 1)
                self.assertEqual(body['solver_shadow']['diff_rounds'], 1)
                self.assertEqual(body['solver_shadow']['shadow_scoring'], 'cost')
            finally:
                loop_stop.set()
                srv.shutdown()
                srv.server_close()
        finally:
            hub.db.con.close()

    def test_shadow_recent_diffs_capped_at_50_and_last_starve_preserved(self):
        hub, _, now = _make_shadow_hub(self.td, active_scoring='legacy', solver_shadow='cost')
        try:
            snap = hub.build_snapshot(now)
            dec_a = [solver.Decision('run', 't1', 'gpu-node-a/0', slots=('gpu-node-a/0',))]
            dec_b = [solver.Decision('run', 't1', 'gpu-node-b/0', slots=('gpu-node-b/0',))]

            def fake_solve(s, t_now):
                solver.LAST_STARVE['shadow-only/0'] = 'ghost'
                return dec_b

            solver.LAST_STARVE.clear()
            solver.LAST_STARVE['live/0'] = 'real-task'
            with mock.patch.object(solver, 'solve', side_effect=fake_solve):
                for i in range(60):
                    hub.run_solver_shadow(snap, now + i, dec_a, 0.5)

            self.assertEqual(solver.LAST_STARVE, {'live/0': 'real-task'})
            st = hub.shadow_stats()
            self.assertEqual(st['rounds'], 60)
            self.assertEqual(st['diff_rounds'], 60)
            self.assertEqual(len(st['recent_diffs']), 50)
        finally:
            hub.db.con.close()

    def test_broken_shadow_never_disrupts_live_scheduling(self):
        hub, _, now = _make_shadow_hub(self.td, active_scoring='legacy', solver_shadow='invalid-shadow-mode')
        try:
            hub.op_submit([dict(name='t-live', script='#!/bin/bash\n# gpu_gib=16\n# est_h=1.0\necho ok\n')], now)
            hub.round(now)
            # Live job still dispatched despite invalid shadow scoring mode!
            self.assertTrue(any(a.task == 't-live' for a in hub.attempts.values()))
            st = hub.shadow_stats()
            self.assertEqual(st['error_rounds'], 1)
            self.assertTrue(any(r.get('event') == 'SOLVER_SHADOW_ERROR' for r in hub.log_rows))
        finally:
            hub.db.con.close()


if __name__ == '__main__':
    unittest.main()
