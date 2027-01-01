"""Which jobs share a GPU, and how many."""
import functools
import json
import os
import threading
import unittest
from collections import Counter

from support.agents import bare_agent
from support.home import new_folder
from support.hubs import HubCase
from support.snapshots import NOW, gpu, host, placed, run, snap, task

from x_sched.kernel import hub as H, solver
from x_sched.kernel.schema import HostV, Req, RunV, SlotV, Snapshot, TaskV

job = functools.partial(task, line='line-a', cpu=4.0, ram=16.0, submit=NOW - 99, kind='train')

BASE_PARAMS = {'host_baseline': {'gpu-shared': 2}, 'tier_over': 3.0}


class SpreadTests(unittest.TestCase):
    def test_medium_large_eval_spreads_to_empty_card_even_above_baseline(self):
        hs = [host('node-s', 'pool:s', cpu=128)]
        sl = [gpu('node-s', i, vram=78.0, tier='80g') for i in range(4)]
        runs = [
            run('r0', 'j0', 'node-s/0', vram=12.0, kind='eval'),
            run('r1', 'j1', 'node-s/1', vram=18.0, kind='eval'),
            run('r2', 'j2', 'node-s/2', vram=12.0, kind='eval'),
        ]
        t_big = task('eval-big', vram=18.0, kind='eval')
        d = solver.solve(
            snap(sl, hs, [t_big], runs, slot_util={'node-s/2': 0.99}, params={'host_baseline': {'node-s': 2}}),
            NOW,
        )
        self.assertEqual([x.slot for x in d], ['node-s/3'])
        runs_full = runs + [run('r3', 'j3', 'node-s/3', vram=12.0, kind='eval')]
        d_full = solver.solve(
            snap(sl, hs, [t_big], runs_full, params={'host_baseline': {'node-s': 2}}),
            NOW,
        )
        self.assertEqual(len(d_full), 1)

    def test_shared_agent_util_60s_mean_and_ext_vram_10m_peak(self):
        ag = bare_agent(
            cfg=dict(
                slot_mode='shared', idle_mem_gib=64.0, share_util_pct=50.0,
                share_util_window_s=60.0, share_mem_window_s=600.0,
                share_mem_clear_gib=0.5, share_mem_clear_s=30.0, gpu_margin_gib=2.0,
            ),
            gpus={'0': dict(tier='80g', total_gib=80.0, limit_gib=79.5)}, jobs={},
        )

        # Sustained busy card with brief dip: mean (90+85+20)/3 = 65% > 50% -> absent.
        ag.gs = {'0': dict(used=44.0, util=90.0, temp=60.0, ext=44.0)}
        self.assertEqual(ag.cards(now=1000.0)['0']['state'], 'absent')
        ag.gs = {'0': dict(used=44.0, util=85.0, temp=60.0, ext=44.0)}
        self.assertEqual(ag.cards(now=1010.0)['0']['state'], 'absent')
        ag.gs = {'0': dict(used=44.0, util=20.0, temp=55.0, ext=44.0)}
        self.assertEqual(ag.cards(now=1020.0)['0']['state'], 'absent')

        # Mostly idle card with brief 80% spike: mean 30% <= 50% -> up, but limit respects 10m 44G VRAM peak.
        ag.gs = {'0': dict(used=30.0, util=10.0, temp=45.0, ext=30.0)}
        ag.cards(now=1090.0)
        ag.gs = {'0': dict(used=30.0, util=15.0, temp=45.0, ext=30.0)}
        ag.cards(now=1100.0)
        ag.gs = {'0': dict(used=30.0, util=80.0, temp=50.0, ext=30.0)}
        ag.cards(now=1110.0)
        ag.gs = {'0': dict(used=30.0, util=15.0, temp=45.0, ext=30.0)}
        c = ag.cards(now=1120.0)['0']
        self.assertEqual(c['state'], 'up')
        self.assertAlmostEqual(c['util_avg'], 30.0, places=1)
        self.assertAlmostEqual(c['external_peak_gib'], 44.0, places=1)
        self.assertAlmostEqual(c['limit_gib'], 34.0, places=1)

        # Neighbor spikes to 68G (>idle_mem_gib) then dips to 40G -> 10m peak still blocks as absent.
        ag.gs = {'0': dict(used=68.0, util=20.0, temp=55.0, ext=68.0)}
        self.assertEqual(ag.cards(now=1200.0)['0']['state'], 'absent')
        ag.gs = {'0': dict(used=40.0, util=15.0, temp=48.0, ext=40.0)}
        c2 = ag.cards(now=1320.0)['0']
        self.assertEqual(c2['state'], 'absent')
        self.assertAlmostEqual(c2['limit_gib'], 10.0, places=1)

        # After 10m window expires, peak decays to 40G -> up with limit 38G.
        ag.gs = {'0': dict(used=40.0, util=15.0, temp=45.0, ext=40.0)}
        c3 = ag.cards(now=1810.0)['0']
        self.assertEqual(c3['state'], 'up')
        self.assertAlmostEqual(c3['external_peak_gib'], 40.0, places=1)
        self.assertAlmostEqual(c3['limit_gib'], 38.0, places=1)

        # Neighbor exit (<0.5G) holds for <30s then clears immediately at 30s.
        ag.gs = {'0': dict(used=0.0, util=0.0, temp=40.0, ext=0.0)}
        self.assertAlmostEqual(ag.cards(now=1820.0)['0']['limit_gib'], 38.0, places=1)
        self.assertAlmostEqual(ag.cards(now=1835.0)['0']['limit_gib'], 38.0, places=1)
        c6 = ag.cards(now=1850.0)['0']
        self.assertEqual(c6['state'], 'up')
        self.assertAlmostEqual(c6['external_peak_gib'], 0.0, places=1)
        self.assertAlmostEqual(c6['limit_gib'], 78.0, places=1)

        # Own job running at high util & VRAM must not taint external windows upon completion.
        ag.jobs = {'a1': dict(gpu='0', vram_gib=20.0)}
        ag.gs = {'0': dict(used=24.0, util=98.0, temp=70.0, ext=None, ext_known=0.0)}
        self.assertEqual(ag.cards(now=1860.0)['0']['state'], 'up')
        ag.jobs = {}
        ag.gs = {'0': dict(used=0.0, util=0.0, temp=40.0, ext=None, ext_known=0.0)}
        c7 = ag.cards(now=1865.0)['0']
        self.assertEqual(c7['state'], 'up')
        self.assertAlmostEqual(c7['limit_gib'], 78.0, places=1)


class MemoryTests(unittest.TestCase):
    def test_all_card_elastic_vram_grant_and_cap_stepdown(self):
        tmp = new_folder(self)
        ag = bare_agent(
            root=tmp, work=tmp, host='gpu-node-mixed', cfg=dict(pool='pool:a', cpu=16, cpu_burst=False, gpu_margin_gib=2.0, local_tmp=tmp), hub=None,
            lock=threading.Lock(),
            gpus={
                '0': dict(tier='24g', total_gib=24.0, limit_gib=23.5),
                '1': dict(tier='80g', total_gib=80.0, limit_gib=79.5),
            },
            gs={
                '0': dict(used=0.0, util=0.0, temp=40.0, ext=0.0),
                '1': dict(used=0.0, util=0.0, temp=40.0, ext=0.0),
            },
            jobs={},
        )

        env24 = ag.job_environment(dict(attempt='j24~1', task='j24', name='j24', slot='gpu-node-mixed/0', gpu='0', gpu_gib=12.0, cpu=4))
        self.assertEqual(env24['XP_ALLOC_GIB'], '12.0')
        self.assertEqual(env24['XP_GPU_BURST_GIB'], '18.0')
        self.assertAlmostEqual(float(env24['XP_GPU_FRACTION']), 18.0 / 24.0, places=3)

        c80 = dict(attempt='j80~1', task='j80', name='j80', slot='gpu-node-mixed/1', gpu='1', gpu_gib=12.0, cpu=4)
        env80 = ag.job_environment(c80)
        self.assertEqual(env80['XP_ALLOC_GIB'], '12.0')
        self.assertEqual(env80['XP_GPU_BURST_GIB'], '20.0')
        self.assertAlmostEqual(float(env80['XP_GPU_FRACTION']), 20.0 / 80.0, places=3)

        ag.jobs = {
            'j24~1': dict(attempt='j24~1', name='j24', gpu='0', gpu_gib=12.0, vram_gib=11.0, vram_cap_gib=18.0),
            'j24b~1': dict(attempt='j24b~1', name='j24b', gpu='0', gpu_gib=8.0, vram_gib=7.5, vram_cap_gib=8.0),
        }
        ag._refresh_vram_caps()
        with open(os.path.join(tmp, 'memory', 'j24', '_cap.json')) as f:
            cap_doc = json.load(f)
        self.assertLess(cap_doc['cap_gib'], 18.0)
        self.assertGreaterEqual(cap_doc['cap_gib'], 12.0)

    def test_three_tier_mode_overrides_and_line_exclude_hosts(self):
        hs = [host('gpu-node-a', 'pool:a', cpu=128), host('gpu-node-b', 'pool:b', cpu=96)]
        sl = [gpu('gpu-node-a', 0, vram=78.0, tier='80g'), gpu('gpu-node-b', 0, vram=22.0, tier='24g')]
        r0 = run('r0', 'j0', 'gpu-node-a/0', vram=16.0, kind='train-small')
        t1 = task('t1', vram=16.0, kind='train-small', pools=('pool:a',))

        s_conv = snap(sl[:1], hs[:1], [t1], [r0], slot_util={'gpu-node-a/0': 0.30},
                      params=dict(host_mode_params={'gpu-node-a': dict(pack=0.88, stack_heavy=False, stack_probe_s=900.0, tier_over=6.0)}))
        self.assertEqual(solver.solve(s_conv, NOW), [])

        s_norm = snap(sl[:1], hs[:1], [t1], [r0], slot_util={'gpu-node-a/0': 0.30},
                      params=dict(host_mode_params={'gpu-node-a': dict(pack=0.92, stack_heavy=True, stack_probe_s=600.0, tier_over=3.0)}))
        self.assertEqual([d.slot for d in solver.solve(s_norm, NOW)], ['gpu-node-a/0'])

        t_sm = task('t-sm', line='sm', vram=12.0, kind='train-small')
        s_ex = snap(sl, hs, [t_sm], [], params=dict(line_exclude_hosts={'sm': ['gpu-node-a']}))
        self.assertEqual([d.slot for d in solver.solve(s_ex, NOW)], ['gpu-node-b/0'])

    def test_unmeasured_sm0_eval_least_sm_spread_no_triple_pileup(self):
        hs = [host('gpu-node-a', 'pool:a', cpu=128)]
        sl = [
            gpu('gpu-node-a', 2, vram=73.4, tier='80g'),
            gpu('gpu-node-a', 3, vram=78.0, tier='80g'),
            gpu('gpu-node-a', 4, vram=78.0, tier='80g'),
            gpu('gpu-node-a', 5, vram=78.0, tier='80g'),
        ]
        runs_a = [
            run('r2', 'j2', 'gpu-node-a/2', vram=18.0, sm=0.0, kind='eval'),
            run('r3', 'j3', 'gpu-node-a/3', vram=18.0, sm=0.0, kind='eval'),
        ]
        t_small_evals = [task(f'ev6-{i}', vram=6.0, sm=0.0, kind='eval') for i in range(2)]
        d_a = solver.solve(snap(sl, hs, t_small_evals, runs_a, params=dict(host_baseline={'gpu-node-a': 2})), NOW)
        self.assertEqual({x.slot for x in d_a}, {'gpu-node-a/4', 'gpu-node-a/5'})

        d_mamba = solver.demand(Req(18.0, 0.0, 8.0, 24.0), 2100.0, {'sm': [0.99]})
        self.assertEqual(d_mamba.sm, 1.0)
        runs_b = [
            run('mamba', 'mamba-t', 'gpu-node-a/3', vram=18.0, sm=d_mamba.sm, kind='eval'),
            run('rfep', 'rfep-t', 'gpu-node-a/5', vram=18.0, sm=d_mamba.sm, kind='eval'),
        ]
        shards = [task(f'pf-s{i}', vram=20.0, sm=0.0, kind='eval') for i in range(6)]
        d_b = solver.solve(snap(sl, hs, shards, runs_b, params=dict(host_baseline={'gpu-node-a': 2})), NOW)
        per_card = Counter({'gpu-node-a/3': 1, 'gpu-node-a/5': 1})
        for x in d_b:
            per_card[x.slot] += 1
        self.assertEqual(len(d_b), 6)
        self.assertEqual(max(per_card.values()), 2)

    def test_eval_sm_cap_and_saturated_card_no_pileup(self):
        hs = [host('gpu-node-a', 'pool:a', cpu=128)]
        sl = [
            gpu('gpu-node-a', 0, vram=70.7, tier='80g'),
            gpu('gpu-node-a', 2, vram=70.4, tier='80g'),
            gpu('gpu-node-a', 3, vram=30.0, tier='80g'),
            gpu('gpu-node-a', 5, vram=24.5, tier='80g'),
        ]
        params = dict(host_baseline={'gpu-node-a': 2})
        jobs = [task(f's2-{i}', vram=20.0, sm=0.0, family=f'm{i}', kind='eval', submit=i) for i in range(10)]
        jobs.append(task('s2-small', vram=4.0, sm=0.0, family='msmall', kind='eval', submit=10))
        d1 = solver.solve(snap(sl, hs, jobs, params=params), NOW)
        counts = Counter(x.slot for x in d1)
        self.assertEqual(set(counts), {'gpu-node-a/0', 'gpu-node-a/2', 'gpu-node-a/3', 'gpu-node-a/5'})
        self.assertLessEqual(max(counts.values()), 2)
        self.assertLess(len(d1), len(jobs))

        runs_full = [
            run('r0a', 'j0a', 'gpu-node-a/0', vram=10.0, sm=0.0, family='m0', kind='eval', started=NOW - 300),
            run('r0b', 'j0b', 'gpu-node-a/0', vram=10.0, sm=0.0, family='m1', kind='eval', started=NOW - 300),
            run('r2a', 'j2a', 'gpu-node-a/2', vram=10.0, sm=0.0, family='m2', kind='eval', started=NOW - 300),
            run('r2b', 'j2b', 'gpu-node-a/2', vram=10.0, sm=0.0, family='m3', kind='eval', started=NOW - 300),
            run('r3a', 'j3a', 'gpu-node-a/3', vram=20.0, sm=0.0, family='m4', kind='eval', started=NOW - 300),
            run('r5a', 'j5a', 'gpu-node-a/5', vram=20.0, sm=0.0, family='m5', kind='eval', started=NOW - 300),
        ]
        queued = [task(f'q-{i}', vram=20.0, sm=0.0, family=f'qm{i}', kind='eval', submit=i) for i in range(4)]
        s2 = snap(sl, hs, queued, runs_full, slot_util={'gpu-node-a/0': 0.95, 'gpu-node-a/2': 0.95}, params=params)
        self.assertEqual(solver.solve(s2, NOW), [])
        ex = solver.explain(s2, 'q-0', NOW)['hosts'][0]['slots']
        g0_note = next(n for n in ex if n.startswith('gpu-node-a/0:'))
        self.assertNotIn('fits now', g0_note)
        self.assertIn('effective SM load', g0_note)

        s_sat = snap([sl[0]], hs, [queued[0]], [runs_full[0]], slot_util={'gpu-node-a/0': 0.95}, params=params)
        self.assertEqual(solver.solve(s_sat, NOW), [])
        ex_sat = solver.explain(s_sat, 'q-0', NOW)['hosts'][0]['slots'][0]
        self.assertNotIn('fits now', ex_sat)
        self.assertIn('saturated', ex_sat)

        s3 = snap(sl, hs, queued, runs_full[:4], slot_util={'gpu-node-a/0': 0.95, 'gpu-node-a/2': 0.95}, params=params)
        d3 = solver.solve(s3, NOW)
        self.assertEqual({x.slot for x in d3}, {'gpu-node-a/3', 'gpu-node-a/5'})

    def test_fill_empty_vram_feasibility_and_infeasible_cache_soundness(self):
        hs = [host('gpu-node-a', 'pool:a', cpu=128)]
        sl = [
            gpu('gpu-node-a', 0, vram=70.0, tier='80g'),
            gpu('gpu-node-a', 1, vram=70.0, tier='80g'),
            gpu('gpu-node-a', 2, vram=70.0, tier='80g'),
            gpu('gpu-node-a', 3, vram=35.0, tier='80g'),
            gpu('gpu-node-a', 5, vram=25.0, tier='80g'),
        ]
        params = dict(host_baseline={'gpu-node-a': 2})
        rs = [
            run('r0', 'j0', 'gpu-node-a/0', vram=12.0, sm=0.0, family='tr0', kind='train-small', started=NOW - 300),
            run('r2', 'j2', 'gpu-node-a/2', vram=12.0, sm=0.0, family='tr2', kind='train-small', started=NOW - 300),
        ]
        ts = [
            task('ev20', vram=20.0, sm=0.0, family='ev20', kind='eval', prio=1, submit=0),
            task('big-tr', vram=60.0, sm=0.0, family='big', kind='train-large', prio=9, submit=1),
        ]
        d1 = {x.task: x.slot for x in solver.solve(snap(sl, hs, ts, rs, slot_util={'gpu-node-a/0': 0.5, 'gpu-node-a/2': 0.5}, params=params), NOW)}
        self.assertIn(d1['ev20'], ('gpu-node-a/3', 'gpu-node-a/5'))
        self.assertEqual(d1['big-tr'], 'gpu-node-a/1')

        rs2 = [
            run('a0', 'ja0', 'gpu-node-a/0', vram=8.0, sm=0.0, family='l0', kind='eval', started=NOW - 300),
            run('a1', 'ja1', 'gpu-node-a/0', vram=8.0, sm=0.0, family='l1', kind='eval', started=NOW - 300),
            run('b0', 'jb0', 'gpu-node-a/2', vram=8.0, sm=0.0, family='l2', kind='eval', started=NOW - 300),
            run('b1', 'jb1', 'gpu-node-a/2', vram=8.0, sm=0.0, family='l3', kind='eval', started=NOW - 300),
        ]
        d2 = solver.solve(snap([sl[0], sl[2], sl[3]], hs, [task('ev8', vram=8.0, family='ev8', kind='eval')], rs2,
                               fam_sm={'ev8': 0.1, 'l0': 0.1, 'l1': 0.1, 'l2': 0.1, 'l3': 0.1},
                               slot_util={'gpu-node-a/0': 0.3, 'gpu-node-a/2': 0.3}, params=params), NOW)
        self.assertEqual([x.slot for x in d2], ['gpu-node-a/3'])

        rs_one = rs2[:2]
        t_pair = [
            task('unmeas', vram=20.0, sm=0.0, family='u_new', kind='eval', submit=NOW),
            task('plight', vram=20.0, sm=0.0, family='u_light', kind='eval', submit=NOW + 1),
        ]
        d3 = solver.solve(snap([sl[0]], hs, t_pair, rs_one, fam_sm={'u_light': 0.1}, params=params), NOW)
        self.assertEqual([(x.task, x.slot) for x in d3], [('plight', 'gpu-node-a/0')])

    def test_foreign_vram_occupied_card_deprioritized_below_clean_empty_card(self):
        hs = [host('gpu-node-a', 'pool:a', cpu=96, ram=512)]
        sl = [
            gpu('gpu-node-a', 0, vram=44.3, tier='80g'),
            gpu('gpu-node-a', 2, vram=78.0, tier='80g'),
            gpu('gpu-node-a', 3, vram=78.0, tier='80g'),
        ]
        t_rgb = task('vision-rgb', vram=19.0, cpu=8.0, kind='train-small', family='vision-rgb')
        d = solver.solve(snap(sl, hs, [t_rgb], [], slot_util={'gpu-node-a/0': 0.0, 'gpu-node-a/2': 0.02, 'gpu-node-a/3': 0.02}), NOW)
        self.assertIn(d[0].slot, ('gpu-node-a/2', 'gpu-node-a/3'))
        d_only = solver.solve(snap([sl[0]], hs, [t_rgb], [], slot_util={'gpu-node-a/0': 0.0}), NOW)
        self.assertEqual([x.slot for x in d_only], ['gpu-node-a/0'])


def _shared_cluster(card3_run=True, card1_run=False, card1_util=0.88, card3_util=0.85):
    hs = {
        'gpu-shared': HostV('gpu-shared', 'pool:shared', 218.0, 1880.0, cpu_phys=128.0),
    }
    sl = (
        SlotV('gpu-shared/0', 'gpu-shared', '0', '80g', 78.0),
        SlotV('gpu-shared/1', 'gpu-shared', '1', '80g', 78.0),
        SlotV('gpu-shared/2', 'gpu-shared', '2', '80g', 46.0),
        SlotV('gpu-shared/3', 'gpu-shared', '3', '80g', 78.0),
    )
    runs = []
    sutil = {}
    if card3_run:
        runs.append(RunV(
            'r3~1', 'existing-tr3', 'gpu-shared/3', 'gpu-shared', 'line-a', 5,
            Req(22.0, 0.85, 8.0, 16.0), NOW - 900, est_s=7200.0,
            family='existing-tr', kind='train-small',
        ))
        sutil['gpu-shared/3'] = card3_util
    if card1_run:
        runs.append(RunV(
            'r1~1', 'fill-train-s1', 'gpu-shared/1', 'gpu-shared', 'line-b', 9,
            Req(26.0, 0.88, 8.0, 16.0), NOW - 900, est_s=7200.0, filler=True,
            family='fill-train', kind='train-small',
        ))
        sutil['gpu-shared/1'] = card1_util
    return sl, hs, tuple(runs), sutil


class BusyJobsTests(unittest.TestCase):
    def test_same_round_unmeasured_eval_and_train_spread_past_baseline(self):
        sl, hs, runs, sutil = _shared_cluster(card3_run=True, card1_run=False)
        ev = TaskV(
            'eval-p2', 'line-b', 5, Req(12.0, 0.0, 8.0, 16.0), NOW - 10,
            pools=frozenset({'pool:shared'}), family='eval-fam', kind='eval',
        )
        tr = TaskV(
            'fill-train-s1', 'line-b', 9, Req(26.0, 0.0, 8.0, 16.0), NOW - 5,
            filler=True, pools=frozenset({'pool:shared'}), family='fill-train', kind='train-small',
        )
        ds = solver.solve(Snapshot(sl, hs, (ev, tr), runs, params=BASE_PARAMS, slot_util=sutil), NOW)
        on = placed(ds)
        self.assertEqual(set(on), {ev.id, tr.id})
        self.assertNotEqual(on[ev.id], on[tr.id], f'high-SM eval and train stacked on same card: {on}')
        self.assertNotEqual(on[ev.id], 'gpu-shared/3')
        self.assertNotEqual(on[tr.id], 'gpu-shared/3')

    def test_high_sm_eval_spreads_to_empty_card_over_running_train(self):
        sl, hs, runs, sutil = _shared_cluster(card3_run=True, card1_run=True, card1_util=0.50, card3_util=0.50)
        ev_rec = TaskV(
            'eval-p2', 'line-b', 5, Req(12.0, 0.0, 8.0, 16.0), NOW,
            pools=frozenset({'pool:shared'}), family='eval-fam', kind='eval',
        )
        d1 = placed(solver.solve(
            Snapshot(sl, hs, (ev_rec,), runs, params=BASE_PARAMS, slot_util=sutil, fam_sm={'eval-fam': 0.92}),
            NOW,
        ))
        self.assertIn(d1[ev_rec.id], ('gpu-shared/0', 'gpu-shared/2'))

        ev_sm = TaskV(
            'eval-p3', 'line-b', 5, Req(12.0, 0.83, 8.0, 16.0), NOW,
            pools=frozenset({'pool:shared'}), family='eval-sm', kind='eval',
        )
        d2 = placed(solver.solve(Snapshot(sl, hs, (ev_sm,), runs, params=BASE_PARAMS, slot_util=sutil), NOW))
        self.assertIn(d2[ev_sm.id], ('gpu-shared/0', 'gpu-shared/2'))

        tr_pend = TaskV(
            'fill-next-s2', 'line-b', 9, Req(26.0, 0.0, 8.0, 16.0), NOW + 1,
            filler=True, pools=frozenset({'pool:shared'}), family='fill-next', kind='train-small',
        )
        d3 = placed(solver.solve(Snapshot(sl, hs, (ev_rec, tr_pend), runs, params=BASE_PARAMS, slot_util=sutil), NOW))
        self.assertEqual(set(d3.values()), {'gpu-shared/0', 'gpu-shared/2'})

    def test_running_high_sm_eval_counts_as_heavy_via_live_d_sm(self):
        hs = {'a': HostV('a', 'pool:a', 32.0, 128.0, cpu_phys=32.0)}
        sl = (SlotV('a/0', 'a', '0', '80g', 78.0),)
        tr = TaskV('tr1', 'line-b', 5, Req(20.0, 0.0, 4.0, 8.0), NOW, family='tr', kind='train-small')

        fresh_ev = RunV(
            'ev~1', 'ev1', 'a/0', 'a', 'line-b', 5, Req(12.0, 0.83, 4.0, 8.0),
            NOW - 60, est_s=3600.0, family='ev-heavy', kind='eval',
        )
        self.assertEqual(solver.solve(Snapshot(sl, hs, (tr,), (fresh_ev,)), NOW), [])

        settled_ev = RunV(
            'ev~1', 'ev1', 'a/0', 'a', 'line-b', 5, Req(12.0, 0.83, 4.0, 8.0),
            NOW - 900, est_s=3600.0, family='ev-heavy', kind='eval',
        )
        packed = placed(solver.solve(Snapshot(sl, hs, (tr,), (settled_ev,), slot_util={'a/0': 0.55}), NOW))
        self.assertEqual(packed, {'tr1': 'a/0'})

    def test_no_regression_light_eval_scarce_reserve_and_full_pool_pack(self):
        sl, hs, runs, sutil = _shared_cluster(card3_run=True, card1_run=True, card1_util=0.50, card3_util=0.50)
        ev_light = TaskV(
            'light-ev-1', 'line-a', 5, Req(8.0, 0.0, 4.0, 4.0), NOW,
            pools=frozenset({'pool:shared'}), family='light-ev', kind='eval',
        )
        d1 = placed(solver.solve(
            Snapshot(sl, hs, (ev_light,), runs, params=BASE_PARAMS, slot_util=sutil, fam_sm={'light-ev': 0.10}),
            NOW,
        ))
        self.assertIn(d1['light-ev-1'], ('gpu-shared/1', 'gpu-shared/3'))

        hs2 = {'a': HostV('a', 'pool:a', 32.0, 128.0)}
        sl2 = (SlotV('a/0', 'a', '0', '24g', 24.0), SlotV('a/1', 'a', '1', '24g', 24.0))
        r2 = (RunV('r0', 'old', 'a/0', 'a', 'line-a', 5, Req(8.0, 0.0, 4.0, 8.0), NOW - 3600, family='x', kind='train-small'),)
        ts2 = (
            TaskV('ev4', 'line-a', 1, Req(4.0, 0.0, 2.0, 4.0), NOW, family='ev4', kind='eval'),
            TaskV('tr8', 'line-a', 9, Req(8.0, 0.0, 4.0, 8.0), NOW, family='tr8', kind='train-small'),
        )
        d2 = placed(solver.solve(Snapshot(sl2, hs2, ts2, r2, slot_util={'a/0': 0.50}), NOW))
        self.assertEqual(d2, {'ev4': 'a/0', 'tr8': 'a/1'})

        full_runs = runs + (
            RunV('r0~1', 'tr0', 'gpu-shared/0', 'gpu-shared', 'line-a', 5, Req(20.0, 0.6, 4.0, 8.0), NOW - 900, family='tr0', kind='train-small'),
            RunV('r2~1', 'tr2', 'gpu-shared/2', 'gpu-shared', 'line-a', 5, Req(16.0, 0.6, 4.0, 8.0), NOW - 900, family='tr2', kind='train-small'),
        )
        full_util = {'gpu-shared/0': 0.55, 'gpu-shared/1': 0.90, 'gpu-shared/2': 0.92, 'gpu-shared/3': 0.95}
        ev_hi = TaskV(
            'eval-p4', 'line-b', 5, Req(12.0, 0.0, 4.0, 8.0), NOW,
            pools=frozenset({'pool:shared'}), family='eval-fam', kind='eval',
        )
        d3 = placed(solver.solve(
            Snapshot(sl, hs, (ev_hi,), full_runs, params=BASE_PARAMS, slot_util=full_util, fam_sm={'eval-fam': 0.92}),
            NOW,
        ))
        self.assertEqual(d3, {'eval-p4': 'gpu-shared/0'})


class LargeGpuTests(unittest.TestCase):
    def test_protects_big_card_when_empty_small_exists(self):
        slots = [gpu('small', 0, 80.0, 'a80'), gpu('big', 0, 141.0, 'h200')]
        hosts = [host('small', 'pool:s', ram=128.0), host('big', 'pool:b', ram=128.0)]
        s = snap(slots, hosts, [job('t1', vram=20.0)])
        decs = [d for d in solver.solve(s, NOW) if d.kind == 'run']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'small/0')

    def test_opens_big_card_immediately_when_small_busy_and_no_oversized_pending(self):
        slots = [gpu('small', 0, 80.0, 'a80'), gpu('big', 0, 141.0, 'h200')]
        hosts = [host('small', 'pool:s', ram=128.0), host('big', 'pool:b', ram=128.0)]
        running = [run('r0', 't0', 'small/0', vram=20.0, cpu=4.0, ram=16.0, kind='eval', started=NOW - 90)]
        s = snap(slots, hosts, [job('t1', vram=20.0, kind='eval')], running)
        decs = [d for d in solver.solve(s, NOW) if d.kind == 'run']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'big/0', 'small card busy and no >78G pending -> must spill to idle 141G card')

    def test_protects_big_card_when_oversized_task_pending(self):
        slots = [gpu('small', 0, 80.0, 'a80'), gpu('big', 0, 141.0, 'h200')]
        hosts = [host('small', 'pool:s', ram=128.0), host('big', 'pool:b', ram=128.0)]
        running = [run('r0', 't0', 'small/0', vram=20.0, cpu=4.0, ram=16.0, kind='eval', started=NOW - 90)]
        # High-priority small task + pending oversized 100G task targeting big host
        tasks = [
            job('t_small', vram=20.0, kind='eval', prio=1),
            job('t_huge', vram=100.0, kind='train', prio=5, pools=['pool:b']),
        ]
        s = snap(slots, hosts, tasks, running)
        rd = solver._Round(s, NOW)
        self.assertIn('big', rd.oversized_hosts())
        # With oversized task pending on big host, big_card_penalty protects big/0 so small eval prefers small/0
        pick_small = rd.best_slot(tasks[0], None)
        self.assertIsNotNone(pick_small)
        self.assertEqual(pick_small[1], 'small/0')

    def test_opens_big_card_when_empty_small_host_has_no_cpu(self):
        slots = [
            gpu('small', 0, 80.0, 'a80'),
            gpu('small', 1, 80.0, 'a80'),
            gpu('big', 0, 141.0, 'h200'),
        ]
        # small host has only 4 CPUs total, already consumed by running job on small/0 -> small/1 is unusable
        hosts = [host('small', 'pool:s', cpu=4.0, ram=128.0), host('big', 'pool:b', cpu=32.0, ram=128.0)]
        running = [run('r0', 't0', 'small/0', vram=20.0, cpu=4.0, ram=16.0, kind='eval', started=NOW - 90)]
        s = snap(slots, hosts, [job('t1', vram=20.0, cpu=4.0, kind='eval')], running)
        decs = [d for d in solver.solve(s, NOW) if d.kind == 'run']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'big/0')


class BaselineTests(HubCase):
    def test_heavy_prefers_empty_card_over_stacking_past_baseline(self):
        hs = {
            'gpu-node-a': HostV('gpu-node-a', 'pool:a800', 218.0, 1880.0, cpu_phys=128.0),
            'gpu-node-b': HostV('gpu-node-b', 'pool:rtx', 64.0, 500.0, cpu_phys=64.0),
        }
        sl = tuple(
            [SlotV(f'gpu-node-a/{i}', 'gpu-node-a', str(i), '80g', 78.0) for i in range(4)]
            + [SlotV(f'gpu-node-b/{i}', 'gpu-node-b', str(i), '24g', 22.0) for i in range(3)]
        )
        # gpu-node-a has 2 cards busy (at baseline=2) with util=0.50 allowing stacking; cards 2/3 are idle
        runs = tuple(
            RunV(f'r{i}', f'tr{i}', f'gpu-node-a/{i}', 'gpu-node-a', 'sm', 5, Req(12.0, 0.0, 4.0, 8.0),
                 self.now - 900, est_s=3600, family='tr', kind='train-small')
            for i in range(2)
        )
        sutil = {'gpu-node-a/0': 0.5, 'gpu-node-a/1': 0.5}
        ts = {'80g': 0.65, '24g': 0.85}
        # 1. Unpinned heavy training: prefers idle baseline card on gpu-node-b
        t_any = TaskV('t-any', 'sm', 5, Req(12.0, 0.0, 4.0, 8.0), self.now, family='tr', kind='train-small')
        d1 = H.solver.solve(Snapshot(sl, hs, (t_any,), runs, tier_speed=ts, slot_util=sutil, params={'host_baseline': {'gpu-node-a': 2, 'gpu-node-b': 3}}), self.now)
        self.assertEqual(d1[0].slot, 'gpu-node-b/0')
        # 2. Heavy training restricted to gpu-node-a: opens idle card gpu-node-a/2 instead of stacking onto busy gpu-node-a/0
        t_vol = TaskV('t-vol', 'sm', 5, Req(12.0, 0.0, 4.0, 8.0), self.now, pools=frozenset({'pool:a800'}), family='tr', kind='train-small')
        d2 = H.solver.solve(Snapshot(sl, hs, (t_vol,), runs, tier_speed=ts, slot_util=sutil, params={'host_baseline': {'gpu-node-a': 2, 'gpu-node-b': 3}}), self.now)
        self.assertEqual(d2[0].slot, 'gpu-node-a/2')
        # 3. Light eval on gpu-node-a still packs into free VRAM on an active card
        t_ev = TaskV('t-ev', 'sm', 5, Req(8.0, 0.0, 4.0, 4.0), self.now, pools=frozenset({'pool:a800'}), family='ev', kind='eval')
        d3 = H.solver.solve(Snapshot(sl, hs, (t_ev,), runs, tier_speed=ts, slot_util=sutil, fam_sm={'ev': 0.1}, params={'host_baseline': {'gpu-node-a': 2, 'gpu-node-b': 3}}), self.now)
        self.assertIn(d3[0].slot, ('gpu-node-a/0', 'gpu-node-a/1'))
