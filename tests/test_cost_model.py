"""Scores that estimate how long a job takes, and a second way to score that only looks on."""
import functools
import time
import unittest
from unittest import mock

from support.home import new_folder
from support.hubs import add_host, new_hub, run_att, submit
from support.snapshots import NOW, gpu, host, placed, run, snap, task

from x_sched.kernel import solver

job = functools.partial(task, line='line-a', cpu=4.0, ram=16.0, submit=NOW, resumable=True)
busy = functools.partial(run, line='line-a', cpu=4.0, ram=16.0, started=NOW - 900, kind='train-small')


def priced(*args, params=(), **more):
    """A snapshot for the solver that estimates how long jobs take."""
    return snap(*args, params={'scoring': 'cost', **dict(params)}, **more)


class CostTests(unittest.TestCase):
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
        hs = [host('gpu-node-a', 'pool:a')]
        sl = [gpu('gpu-node-a', i, vram=78.0) for i in range(4)]
        runs = [
            busy('r0', 'tr0', 'gpu-node-a/0', vram=20.0, sm=0.80, kind='train-small'),
            busy('r1', 'tr1', 'gpu-node-a/1', vram=20.0, sm=0.80, kind='train-small'),
        ]
        t_new = job('tr2', vram=20.0, kind='train-small')
        s = priced(sl, hs, [t_new], runs,
                  slot_util={'gpu-node-a/0': 0.50, 'gpu-node-a/1': 0.50},
                  params={'host_baseline': {'gpu-node-a': 2}})
        self.assertIn(placed(solver.solve(s, NOW))['tr2'], ('gpu-node-a/2', 'gpu-node-a/3'))

    def test_high_sm_and_unmeasured_eval_spread_past_baseline(self):
        hs = [host('gpu-node-a', 'pool:a')]
        sl = [gpu('gpu-node-a', i, vram=78.0) for i in range(4)]
        runs = [
            busy('r0', 'tr0', 'gpu-node-a/0', vram=22.0, sm=0.85, kind='train-small'),
            busy('r1', 'tr1', 'gpu-node-a/1', vram=22.0, sm=0.85, kind='train-small'),
        ]
        sutil = {'gpu-node-a/0': 0.50, 'gpu-node-a/1': 0.50}
        params = {'host_baseline': {'gpu-node-a': 2}}

        # High-SM eval via fam_sm spreads to an empty card rather than stacking on active train-small.
        ev_hi = job('ev-hi', vram=12.0, kind='eval', family='ev-heavy')
        d_hi = placed(solver.solve(priced(sl, hs, [ev_hi], runs, slot_util=sutil, fam_sm={'ev-heavy': 0.92}, params=params), NOW))
        self.assertIn(d_hi['ev-hi'], ('gpu-node-a/2', 'gpu-node-a/3'))

        # Unmeasured eval + pending train in the same round spread to distinct empty cards.
        ev_un = job('ev-un', vram=12.0, kind='eval', family='ev-unmeas', submit=NOW - 10)
        tr_p = job('tr-fill', vram=24.0, kind='train-small', filler=True, submit=NOW - 5)
        d_both = placed(solver.solve(priced(sl, hs, [ev_un, tr_p], runs, slot_util=sutil, params=params), NOW))
        self.assertEqual(set(d_both.values()), {'gpu-node-a/2', 'gpu-node-a/3'})

    def test_proven_light_small_eval_packs_past_baseline_and_spreads_at_two_peers(self):
        hs = [host('gpu-node-a', 'pool:a')]
        sl = [gpu('gpu-node-a', i, vram=78.0) for i in range(4)]
        runs = [
            busy('r0', 'tr0', 'gpu-node-a/0', vram=22.0, sm=0.85, kind='train-small'),
            busy('r1', 'tr1', 'gpu-node-a/1', vram=22.0, sm=0.85, kind='train-small'),
        ]
        sutil = {'gpu-node-a/0': 0.50, 'gpu-node-a/1': 0.50}
        params = {'host_baseline': {'gpu-node-a': 2}}

        # Proven-light small eval (< eval_spread_gib) packs onto occupied card with headroom past baseline.
        ev_light = job('ev-light', vram=8.0, kind='eval', family='light-fam')
        d_pack = placed(solver.solve(priced(sl, hs, [ev_light], runs, slot_util=sutil, fam_sm={'light-fam': 0.10}, params=params), NOW))
        self.assertIn(d_pack['ev-light'], ('gpu-node-a/0', 'gpu-node-a/1'))

        # Once occupied cards already hold 2 jobs, a 3rd proven-light eval spreads to an empty card instead of piling 3-way.
        runs2 = [
            busy('a0', 'ja0', 'gpu-node-a/0', vram=8.0, kind='eval', family='l0'),
            busy('a1', 'ja1', 'gpu-node-a/0', vram=8.0, kind='eval', family='l1'),
            busy('b0', 'jb0', 'gpu-node-a/1', vram=8.0, kind='eval', family='l2'),
            busy('b1', 'jb1', 'gpu-node-a/1', vram=8.0, kind='eval', family='l3'),
        ]
        fsm = {'light-fam': 0.10, 'l0': 0.10, 'l1': 0.10, 'l2': 0.10, 'l3': 0.10}
        d_spread = placed(solver.solve(
            priced(sl[:3], hs, [ev_light], runs2, slot_util={'gpu-node-a/0': 0.30, 'gpu-node-a/1': 0.30}, fam_sm=fsm, params=params),
            NOW,
        ))
        self.assertEqual(d_spread['ev-light'], 'gpu-node-a/2')

    def test_scarce_empty_card_preserved_for_pending_heavy_via_max_fit(self):
        hs = [host('gpu-node-a', 'pool:a')]
        sl = [gpu('gpu-node-a', 0, vram=24.0, tier='24g'), gpu('gpu-node-a', 1, vram=24.0, tier='24g')]
        runs = [busy('r0', 'old', 'gpu-node-a/0', vram=8.0, kind='train-small')]
        ts = [
            job('ev4', vram=4.0, prio=1, kind='eval'),
            job('tr8', vram=8.0, prio=9, kind='train-small'),
        ]
        d = placed(solver.solve(priced(sl, hs, ts, runs, slot_util={'gpu-node-a/0': 0.50}), NOW))
        self.assertEqual(d, {'ev4': 'gpu-node-a/0', 'tr8': 'gpu-node-a/1'})

    def test_big_card_protection_and_zero_penalty_overflow(self):
        hs = [host('small', 'pool:s'), host('big', 'pool:b')]
        sl = [gpu('small', 0, vram=80.0, tier='80g'), gpu('big', 0, vram=141.0, tier='141g')]

        # 1. Empty small card exists -> small job stays off big card.
        d1 = placed(solver.solve(priced(sl, hs, [job('t1', vram=20.0, kind='eval')]), NOW))
        self.assertEqual(d1['t1'], 'small/0')

        # 2. Small card busy and NO oversized pending -> zero-penalty overflow onto idle big card.
        r0 = busy('r0', 't0', 'small/0', vram=20.0, kind='eval')
        d2 = placed(solver.solve(priced(sl, hs, [job('t1', vram=20.0, kind='eval')], [r0]), NOW))
        self.assertEqual(d2['t1'], 'big/0')

        # 3. Small card busy AND oversized task pending on big host -> protect big card for oversized job.
        t_sm = job('t-small', vram=20.0, prio=1, kind='eval')
        t_ov = job('t-huge', vram=100.0, prio=5, kind='train-large', pools=('pool:b',))
        d3 = placed(solver.solve(priced(sl, hs, [t_sm, t_ov], [r0]), NOW))
        self.assertEqual(d3, {'t-small': 'small/0', 't-huge': 'big/0'})

    def test_colab_burn_and_avoid_slots(self):
        cc = ('colab',)
        hs = [host('gpu-node-a', 'pool:a', caps=cc), host('cloud-node', 'pool:drive', caps=cc)]
        cl = gpu('cloud-node', 0, vram=22.0, tier='l4', state='acquirable', acquire_cost=1.0, boot_s=90.0)
        loc = gpu('gpu-node-a', 0, vram=24.0, tier='24g')
        t_c = job('t-colab', vram=16.0, est_s=600.0, requires_cap=cc)
        t_auto = job('t-auto', vram=16.0, est_s=600.0, requires_cap=('colab', 'colab_auto'))

        # Normal mode: stays local when local card is idle.
        d_norm = solver.solve(priced([loc, cl], hs, [t_c]), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_norm], [('run', 'gpu-node-a/0')])

        # Burn mode:
        # 1) When local card is idle (state=='up') and Colab is only acquirable/booting,
        #    idle local card preempts immediately instead of deferring on Colab boot.
        d_burn_local = solver.solve(priced([loc, cl], hs, [t_c], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_burn_local], [('run', 'gpu-node-a/0')])
        cl_boot = gpu('cloud-node', 0, vram=22.0, tier='l4', state='booting', acquire_cost=1.0, boot_s=90.0)
        d_boot_local = solver.solve(priced([loc, cl_boot], hs, [t_auto], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_boot_local], [('run', 'gpu-node-a/0')])
        # 2) When Colab slot is already `up`, burn mode still prioritizes Colab for non-filler tasks.
        cl_up = gpu('cloud-node', 0, vram=22.0, tier='l4', state='up', acquire_cost=1.0, boot_s=0.0)
        d_burn_up = solver.solve(priced([loc, cl_up], hs, [t_c], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_burn_up], [('run', 'cloud-node/0')])
        d_auto_up = solver.solve(priced([loc, cl_up], hs, [t_auto], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_auto_up], [('run', 'cloud-node/0')])
        # 3) When local cards are busy/unavailable, burn mode immediately acquires Colab (skipping ETA gain gate).
        r_busy = busy('r-busy~1', 'r-busy', 'gpu-node-a/0', vram=20.0, sm=0.9, est_s=3600.0)
        d_overflow = solver.solve(priced([loc, cl], hs, [t_auto], [r_busy], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_overflow], [('acquire', 'cloud-node/0')])
        # 4) Filler stays local even against an up Colab slot.
        t_filler = job('t-auto-filler', vram=16.0, est_s=600.0, requires_cap=('colab', 'colab_auto'), filler=True)
        d_filler = solver.solve(priced([loc, cl_up], hs, [t_filler], params={'colab_burn': True}), NOW)
        self.assertEqual([(d.kind, d.slot) for d in d_filler], [('run', 'gpu-node-a/0')])

        # Soft avoid_slots steers away from the avoided slot even if it is faster, while falling back if sole option.
        sl_av = [gpu('gpu-node-a', 0, vram=80.0, tier='80g'), gpu('gpu-node-a', 1, vram=80.0, tier='24g')]
        t_av = job('t-av', vram=16.0, avoid_slots=('gpu-node-a/0',))
        d_av = placed(solver.solve(priced(sl_av, [hs[0]], [t_av], tier_speed={'80g': 0.5, '24g': 1.0}), NOW))
        self.assertEqual(d_av['t-av'], 'gpu-node-a/1')
        d_av_sole = placed(solver.solve(priced([sl_av[0]], [hs[0]], [t_av]), NOW))
        self.assertEqual(d_av_sole['t-av'], 'gpu-node-a/0')

    def test_multi_gpu_gang_under_cost_scoring(self):
        hs = [host('gpu-node-a', 'pool:a'), host('gpu-node-b', 'pool:b')]
        sl = [
            gpu('gpu-node-a', 0, vram=80.0), gpu('gpu-node-a', 1, vram=80.0),
            gpu('gpu-node-b', 0, vram=80.0), gpu('gpu-node-b', 1, vram=80.0),
        ]
        # Prefer prime host over shared host for a 2-GPU gang.
        t_gang = job('ddp-2g', vram=32.0, gpus=2, kind='train-large', est_s=3600.0)
        d = solver.solve(priced(sl, hs, [t_gang], params={'prime_hosts': ('gpu-node-b',)}), NOW)
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0].kind, 'run')
        self.assertEqual(d[0].slots, ('gpu-node-b/0', 'gpu-node-b/1'))


class ShadowTests(unittest.TestCase):
    def start(self, shadow='cost', **settings):
        """A Hub with two nodes that have a GPU each. gpu-node-b is the faster one."""
        folder = new_folder(self)
        now = time.time()
        hub = new_hub(folder, workspace=folder, relay=dict(enabled=False), pools_of_host={'gpu-node-a': 'pool:a', 'gpu-node-b': 'pool:b'},
                      tier_speed={'fast': 0.6, 'slow': 1.0}, solver=dict(scoring='legacy', **settings), solver_shadow=shadow)
        self.addCleanup(hub.db.con.close)
        for node, pool, tier in (('gpu-node-a', 'pool:a', 'slow'), ('gpu-node-b', 'pool:b', 'fast')):
            add_host(hub, node, pool, now, {'0': 80.0}, tier=tier, cpu=64.0, ram=256.0)
        return hub, now

    def test_shadow_disabled_by_default(self):
        hub, now = self.start(shadow='')
        hub.op_submit([dict(name='t-plain', script='#!/bin/bash\n# gpu_gib=16\n# est_h=1.0\necho ok\n')], now)
        hub.round(now)
        st = hub.shadow_stats()
        self.assertFalse(st['enabled'])
        self.assertEqual(st['rounds'], 0)
        self.assertEqual(st['diff_rounds'], 0)
        self.assertEqual(st['recent_diffs'], [])

    def test_shadow_logs_diff_does_not_mutate_live_dispatch(self):
        # legacy multiplies (tier_over=3.0), and cost adds (over_baseline_s=1800s):
        # gpu-node-a is prime (tier_speed=1.0), gpu-node-b is shared and fast (tier_speed=0.6) and already at its baseline of 1.
        # For a long 10h job (36000s):
        #   legacy: A = 36000, B = 36000 * 0.6 * 1.3 * 3.0 = 84240 -> picks A.
        #   cost:   A = 36000, B = 36000 * 0.6 + 0.30*36000 + 1800 = 34200 -> picks B!
        hub, now = self.start(prime_hosts=['gpu-node-a'], host_baseline={'gpu-node-b': 1}, tier_over=3.0, over_baseline_s=1800.0)
        add_host(hub, 'gpu-node-b', 'pool:b', now, {'0': 80.0, '1': 80.0}, tier='fast', cpu=64.0, ram=256.0)
        run_att(hub, submit(hub, 'occ-b', now - 100, gpu_gib=70, kind='train-large'), 'gpu-node-b/0', now - 100)
        submit(hub, 'long-job', now, gpu_gib=16, kind='train-small', est_h=10.0)
        hub.round(now)

        # Live dispatch MUST follow active ('legacy') -> gpu-node-a/0, NOT shadow ('cost') -> gpu-node-b/1.
        self.assertEqual([a.slot for a in hub.attempts.values() if a.task == 'long-job'], ['gpu-node-a/0'])
        diff, = [r for r in hub.log_rows if r.get('event') == 'SOLVER_SHADOW_DIFF']
        self.assertEqual(diff['active_only'], [['long-job', 'gpu-node-a/0', ['gpu-node-a/0']]])
        self.assertEqual(diff['shadow_only'], [['long-job', 'gpu-node-b/1', ['gpu-node-b/1']]])

        st = hub.metrics_snapshot(now)['solver_shadow']
        self.assertEqual([st[k] for k in ('enabled', 'active_scoring', 'shadow_scoring', 'rounds', 'diff_rounds', 'error_rounds')], [True, 'legacy', 'cost', 1, 1, 0])
        self.assertGreaterEqual(min(st['active_ms_sum'], st['shadow_ms_sum']), 0.0)
        self.assertEqual(len(st['recent_diffs']), 1)

    def test_shadow_recent_diffs_capped_at_50_and_last_starve_preserved(self):
        hub, now = self.start()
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

    def test_broken_shadow_never_disrupts_live_scheduling(self):
        hub, now = self.start(shadow='invalid-shadow-mode')
        hub.op_submit([dict(name='t-live', script='#!/bin/bash\n# gpu_gib=16\n# est_h=1.0\necho ok\n')], now)
        hub.round(now)
        # Live job still dispatched despite invalid shadow scoring mode!
        self.assertTrue(any(a.task == 't-live' for a in hub.attempts.values()))
        st = hub.shadow_stats()
        self.assertEqual(st['error_rounds'], 1)
        self.assertTrue(any(r.get('event') == 'SOLVER_SHADOW_ERROR' for r in hub.log_rows))
