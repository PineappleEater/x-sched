"""Solver unit tests + single-round solve benchmark (50 cards / 1,000 tasks < 10 ms)."""
import dataclasses, os, random, statistics, sys, time, unittest

from x_sched.kernel.schema import Req, SlotV, HostV, TaskV, RunV, Snapshot, Task  # noqa: E402
from x_sched.kernel import solver, solver_plugins  # noqa: E402

NOW = 10000.0


def host(name, pool, cpu=32, **kw):
    return HostV(name, pool, cpu, **kw)


def gpu(h, i, vram=20.0, tier='24g', **kw):
    return SlotV(f'{h}/{i}', h, str(i), tier, vram, **kw)


def cpu(h):
    return SlotV(f'{h}/cpu', h, None, 'cpu')


def task(i, vram=4.0, prio=5, line='sm', **kw):
    return TaskV(i, line, prio, Req(vram, kw.pop('sm', 0.0), kw.pop('cpu', 1.0), 0.0), kw.pop('submit', 0.0), **kw)


def run(i, t, slot, vram=4.0, prio=5, line='sm', started=NOW - 600, **kw):
    return RunV(i, t, slot, slot.split('/')[0], line, prio, Req(vram, kw.pop('sm', 0.0), kw.pop('cpu', 1.0), 0.0), started, **kw)


def snap(slots, hosts, tasks=(), running=(), **kw):
    return Snapshot(tuple(slots), {h.name: h for h in hosts}, tuple(tasks), tuple(running), **kw)


def kinds(ds):
    return [(d.kind, d.attempt if d.kind in ('drain', 'kill') else d.task or d.slot, d.slot) for d in ds]


class SolverTests(unittest.TestCase):
    def test_places_ready_task_and_is_deterministic(self):
        light = {'t1': 0.1, 't2': 0.1}       # Stack gate only governs heavy training; mark both tasks light for packing test
        s = snap([gpu('a', 0), gpu('a', 1)], [host('a', 'pool:a')], [task('t1'), task('t2', vram=12)], fam_sm=light)
        d = solver.solve(s, NOW)
        self.assertEqual(sorted(x.kind for x in d), ['run', 'run'])
        self.assertEqual({x.slot for x in d}, {'a/0'}, 'pack onto active card first (4+12 GiB fits on 20 GiB card) to keep empty card free')
        self.assertEqual(d, solver.solve(s, NOW))
        s = snap([gpu('a', 0), gpu('a', 1)], [host('a', 'pool:a')], [task('t1'), task('t2', vram=12)])
        self.assertEqual({x.slot for x in solver.solve(s, NOW)}, {'a/0', 'a/1'}, 'unmeasured = heavy training: at most 1 added per card per round')

    def test_packing_rule_085_and_exclusive(self):
        r = run('r1', 'x', 'a/0', vram=10)
        s = snap([gpu('a', 0)], [host('a', 'pool:a')], [task('fits', vram=8.4), task('nofit', vram=8.5, submit=1)], [r])
        self.assertEqual(kinds(solver.solve(s, NOW)), [('run', 'fits', 'a/0')])
        s = snap([gpu('a', 0)], [host('a', 'pool:a')], [task('alone', vram=20)])
        self.assertEqual(len(solver.solve(s, NOW)), 1, 'an empty card takes up to its full capacity')
        s = snap([gpu('a', 0)], [host('a', 'pool:a')], [task('ex', vram=2, exclusive=True)], [r])
        self.assertEqual(solver.solve(s, NOW), [])
        s = snap([gpu('a', 0)], [host('a', 'pool:a')], [task('t', vram=2)], [run('r1', 'x', 'a/0', vram=2, exclusive=True)])
        self.assertEqual(solver.solve(s, NOW), [])
        s = snap([gpu('a', 0)], [host('a', 'pool:a')], [task('t', vram=1, sm=1.0)], [run('r1', 'x', 'a/0', vram=1, sm=1.0)])
        self.assertEqual(kinds(solver.solve(s, NOW)), [('run', 't', 'a/0')], '11-19: two saturated jobs may share a card (pack_sm 2.0)')
        s = snap([gpu('a', 0)], [host('a', 'pool:a')], [task('t', vram=1, sm=1.0)], [run('r1', 'x', 'a/0', vram=1, sm=1.0), run('r2', 'y', 'a/0', vram=1, sm=1.0)])
        self.assertEqual(solver.solve(s, NOW), [], 'sum of SM busy must stay within pack_sm')

    def test_pools_whitelist_prefer_and_restricted_never_drive(self):
        hs = [host('a', 'pool:a'), host('colab', 'pool:drive', caps=frozenset({'colab'}))]
        sl = [gpu('a', 0), gpu('colab', 0, vram=40)]
        cc = frozenset({'colab'})
        d = solver.solve(snap(sl, hs, [task('t', pools=frozenset({'pool:drive'}), requires_cap=cc)]), NOW)
        self.assertEqual(d[0].slot, 'colab/0')
        d = solver.solve(snap(sl, hs, [task('t', pools=frozenset({'pool:drive'}))]), NOW)
        self.assertEqual(d, [], 'Colab only takes opt-in tasks (requires_cap=colab)')
        hs2 = [host('a', 'pool:a', caps=cc), hs[1]]
        d = solver.solve(snap(sl, hs2, [task('t', prefer=frozenset({'pool:drive'}), requires_cap=cc)]), NOW)
        self.assertEqual(d[0].slot, 'a/0', 'local card is free: Colab cannot achieve 10m gain even when preferred')
        d = solver.solve(snap([gpu('a', 0), gpu('colab', 0, vram=40, state='acquirable')], hs, [task('t', requires_cap=cc)]), NOW)
        self.assertEqual(d[0].slot, 'a/0', 'requires_cap=colab means Colab-compatible; local host without colab cap still eligible')
        s = snap(sl, hs, [task('t', artifacts_in=('priv',))], artifacts={'priv': (0, 'restricted', None)},
                 replicas={'priv': frozenset({'pool:a', 'pool:drive'})})
        self.assertEqual([x.slot for x in solver.solve(s, NOW)], ['a/0'])
        s = snap([gpu('colab', 0)], [hs[1]], [task('t', privacy_tier='restricted')])
        self.assertEqual(solver.solve(s, NOW), [])

    def test_stage_and_run_emitted_together(self):
        hs = [host('a', 'pool:a'), host('b', 'pool:b')]
        s = snap([gpu('b', 0)], hs, [task('t', artifacts_in=('ds',))], artifacts={'ds': (10**9, 'normal', None)},
                 replicas={'ds': frozenset({'pool:a'})}, params={'allow_stage': True})
        d = solver.solve(s, NOW)
        self.assertEqual([(x.kind, x.artifact, x.src, x.dst) for x in d][:1], [('stage', 'ds', 'pool:a', 'pool:b')])
        self.assertEqual((d[1].kind, d[1].deps), ('run', ('ds',)))
        s2 = snap([gpu('b', 0)], hs, [task('t', artifacts_in=('ds',))], artifacts={'ds': (10**9, 'normal', None)},
                  replicas={'ds': frozenset({'pool:a'})}, staging=frozenset({('ds', 'pool:b')}), params={'allow_stage': True})
        self.assertEqual([x.kind for x in solver.solve(s2, NOW)], ['run'], 'no duplicate stage while one is in flight')
        s3 = snap([gpu('a', 0), gpu('b', 0)], hs, [task('t', artifacts_in=('ds',))], artifacts={'ds': (10**12, 'normal', None)},
                  replicas={'ds': frozenset({'pool:a'})})
        self.assertEqual([x.slot for x in solver.solve(s3, NOW)], ['a/0'], 'T_finish prefers the pool that has the data')

    def test_preempt_cost_waits_for_nearly_done_nonresumable(self):
        hs = [host('a', 'pool:a')]
        victim = run('v', 'old', 'a/0', vram=15, prio=5, started=NOW - 3000, est_s=3300)       # Ran 50 min with 5 min left
        s = snap([gpu('a', 0)], hs, [task('hot', vram=15, prio=4)], [victim])
        self.assertEqual(solver.solve(s, NOW), [])
        s = snap([gpu('a', 0)], hs, [task('hot', vram=15, prio=0)], [victim])
        self.assertEqual(solver.solve(s, NOW), [], 'even a large priority gap does not kill 50 min of unsaved work for 5 min')
        fresh = run('v', 'old', 'a/0', vram=15, prio=5, started=NOW - 3000, est_s=7200, resumable=True, ckpt_ts=NOW - 30)
        s = snap([gpu('a', 0)], hs, [task('hot', vram=15, prio=4)], [fresh], params={'kill_nonresumable': True, 'preempt_only_filler': False})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('kill', 'v', 'a/0')])
        self.assertEqual(solver.preempt_cost(fresh, NOW), 30)

    def test_cpu_task_never_preempts_gpu_run(self):
        hs = [host('a', 'pool:a', cpu=1)]
        gv = run('g', 'gtrain', 'a/0', vram=12, prio=5, filler=True, resumable=True, ckpt_ts=NOW - 10)
        s = snap([gpu('a', 0), cpu('a')], hs, [task('c', vram=0, prio=0)], [gv], params={'kill_nonresumable': True, 'preempt_only_filler': False})
        self.assertEqual(solver.solve(s, NOW), [], 'freeing CPU must not stop a GPU job')
        cv = run('cv', 'cjob', 'a/cpu', vram=0, prio=5, filler=True, resumable=True, ckpt_ts=NOW - 10)
        s = snap([gpu('a', 0), cpu('a')], hs, [task('c', vram=0, prio=0)], [cv], params={'kill_nonresumable': True, 'preempt_only_filler': False})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('kill', 'cv', 'a/cpu')], 'a CPU job may still be preempted')

    def test_cpu_jobs_leave_reserved_cores_for_gpus(self):
        hs = [host('a', 'pool:a', cpu=20)]
        sl = [gpu('a', 0), gpu('a', 1), cpu('a')]
        # Active GPUs dynamically reserve 4 cores each: floor(20*0.9)=18 - 2*4 = 10 cores for CPU-only jobs.
        gpu_runs = [run('g0', 'gj0', 'a/0', vram=4), run('g1', 'gj1', 'a/1', vram=4)]
        cpu_runs = [run(f'c{i}', f'cj{i}', 'a/cpu', vram=0) for i in range(10)]
        s = snap(sl, hs, [task('cnew', vram=0, prio=0)], gpu_runs + cpu_runs, params={'gpu_cpu_reserve': 4.0})
        self.assertEqual(solver.solve(s, NOW), [], '18 (90% of 20) - 2 active GPUs * 4 = 10 cores for CPU-only jobs, full')
        # When GPUs are idle, CPU-only jobs can use up to 90% (18/20), leaving 2 cores for new GPU launches.
        idle_cpu = [run(f'c{i}', f'cj{i}', 'a/cpu', vram=0) for i in range(18)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('cnew', vram=0, prio=0)], idle_cpu), NOW), [])
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [task('g', vram=4, prio=5)], idle_cpu), NOW))[0][0], 'run')

    def test_host_priority_and_baseline(self):
        """Host priority: dedicated hosts first; shared host baseline next; overflow cards only when elsewhere is full."""
        hs = [host('cloud-4gpu', 'pool:4v'), host('gpu-node-b', 'pool:qian')]
        sl = [gpu('cloud-4gpu', 0), gpu('gpu-node-b', 0), gpu('gpu-node-b', 1), gpu('gpu-node-b', 2), gpu('gpu-node-b', 3)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('t', vram=8)]), NOW)[0].slot, 'cloud-4gpu/0', 'dedicated host preferred')
        busy4v = [run('r4', 'x4', 'cloud-4gpu/0', vram=19)]
        q3 = [run(f'q{i}', f'xq{i}', f'gpu-node-b/{i}', vram=19) for i in range(3)]
        d = solver.solve(snap(sl, hs, [task('t', vram=8)], busy4v + q3[:2]), NOW)
        self.assertEqual(d[0].slot, 'gpu-node-b/2', 'can open 3rd card within baseline=3')
        d = solver.solve(snap(sl, hs, [task('t', vram=8)], busy4v + q3), NOW)
        self.assertEqual(d[0].slot, 'gpu-node-b/3', 'only use above-baseline card when elsewhere is full')

    def test_resumable_only_slot_rejects_non_resumable(self):
        hs = [host('a', 'pool:a')]
        sl = [gpu('a', 0, 8.0, resumable_only=True)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('n', vram=4)]), NOW), [], 'non-resumable task rejected on resumable-only slot')
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [task('r', vram=4, resumable=True)]), NOW))[0][0], 'run')
        self.assertEqual(solver.solve(snap(sl, hs, [task('big', vram=10, resumable=True)]), NOW), [], 'exceeds 8 GiB limit')

    def test_cpu_jobs_leave_host_ram_for_gpus(self):
        """CPU-only host RAM booking reserves 12 GiB per online GPU so GPU jobs are never starved of host RAM."""
        hs = [host('a', 'pool:a', cpu=512, ram=100.0)]
        sl = [gpu('a', 0), gpu('a', 1), cpu('a')]
        cpu_runs = [RunV(f'c{i}', f'cj{i}', 'a/cpu', 'a', 'sm', 5, Req(0, 0, 1.0, 2.0), NOW - 600) for i in range(38)]   # 76 GiB
        newc = TaskV('cnew', 'sm', 0, Req(0, 0, 1.0, 2.0), 0.0)
        self.assertEqual(solver.solve(snap(sl, hs, [newc], cpu_runs), NOW), [], '100 - 2 GPUs * 12 = 76 GiB for CPU-only jobs, full')
        g = TaskV('g', 'sm', 5, Req(4, 0, 1.0, 8.0), 0.0)
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [g], cpu_runs), NOW))[0][0], 'run', 'GPU jobs can still use reserved host RAM')

    def test_colab_a100_opens_only_for_big_or_enough_small_work(self):
        """Colab cards stack like local cards; A100 only acquires for >22 GiB task, >=20 GiB queued small work, or explicit a100."""
        cc = frozenset({'colab'})
        hs = [host('colab', 'pool:drive', cpu=36, caps=cc)]
        full = [run(f'r{i}', f'x{i}', f'colab/{i % 2}', vram=10) for i in range(4)]          # Two L4 cards each holding 2 jobs, full
        sl = [gpu('colab', 0, 22, 'l4', state='up'), gpu('colab', 1, 22, 'l4', state='up'), gpu('colab', 2, 38, 'a100', state='acquirable')]
        P = dict(colab_burn=True)
        self.assertEqual(solver.solve(snap(sl, hs, [task('small', vram=5, requires_cap=cc)], full, params=P), NOW), [], 'single small tail: do not acquire A100')
        many = [task(f's{i}', vram=6, requires_cap=cc) for i in range(4)]                   # Total 24 GiB >= 20
        self.assertIn('colab/2', [x.slot for x in solver.solve(snap(sl, hs, many, full, params=P), NOW)])
        self.assertIn('colab/2', [x.slot for x in solver.solve(snap(sl, hs, [task('big', vram=24, requires_cap=cc)], full, params=P), NOW)])
        one = [run('r0', 'x0', 'colab/0', vram=5)]
        d = solver.solve(snap(sl[:2], hs, [task('s', vram=5, requires_cap=cc)], one, params=P), NOW)
        self.assertTrue(d and d[0].slot in ('colab/0', 'colab/1'), 'Colab L4 may stack or use the other card')

    def test_big_job_reserves_card_against_small_backfill(self):
        """A 28 GiB job waiting >=20 min reserves a card so smaller 16 GiB backfill jobs cannot keep starving it."""
        hs = [host('v', 'pool:v', cpu=200)]
        sl = [gpu('v', 0, 80, '80g'), gpu('v', 1, 80, '80g')]
        busy = [run(f'a{i}', f'x{i}', 'v/0', vram=16, line='vision') for i in range(4)] + [run(f'b{i}', f'y{i}', 'v/1', vram=16, line='vision') for i in range(3)]
        big = task('big', vram=28, line='sm', submit=NOW - 1500)
        small = task('small', vram=16, line='vision', submit=NOW - 100)
        d = solver.solve(snap(sl, hs, [big, small], busy), NOW)
        self.assertNotIn('v/1', [x.slot for x in d if x.task == 'small'], 'card reserved for big must not take small backfill')
        fresh = task('big', vram=28, line='sm', submit=NOW - 60)
        d = solver.solve(snap(sl, hs, [fresh, small], busy), NOW)
        self.assertIn('v/1', [x.slot for x in d if x.task == 'small'], 'no reservation before waiting 20 min')

    def test_cpu_jobs_capped_by_physical_cores(self):
        """Even when dynamic CPU cap reaches 218 (109 physical cores), CPU-only jobs cannot exceed 90% phys_cores minus 8 per active GPU."""
        hs = [host('a', 'pool:a', cpu=218, cpu_phys=109)]
        sl = [gpu('a', i) for i in range(6)] + [cpu('a')]
        # Idle GPUs -> cap at floor(109 * 0.90) = 98 cores (never inflated to 218).
        cpu_runs = [run(f'c{i}', f'cj{i}', 'a/cpu', vram=0) for i in range(98)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('cnew', vram=0, prio=0)], cpu_runs), NOW), [])
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [task('cnew', vram=0, prio=0)], cpu_runs[:97]), NOW))[0][0], 'run')
        # 6 active GPUs -> 98 - 6*8 = 50 cores cap.
        gpu_runs = [run(f'g{i}', f'gj{i}', f'a/{i}', vram=4) for i in range(6)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('cnew', vram=0, prio=0)], gpu_runs + cpu_runs[:50]), NOW), [])
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [task('cnew', vram=0, prio=0)], gpu_runs + cpu_runs[:49]), NOW))[0][0], 'run')

    def test_prefers_empty_slower_card_over_crowded_fast_card(self):
        """Prefer an idle slower card over a heavily stacked fast card; when both are idle, pick the faster card."""
        hs = [host('vol', 'pool:a', cpu=200), host('4v', 'pool:a', cpu=64)]
        sl = [gpu('vol', 0, 80, '80g'), gpu('4v', 0, 24, '24g')]
        busy = [run(f'r{i}', f'x{i}', 'vol/0', vram=12) for i in range(4)]
        s = snap(sl, hs, [task('new', vram=12, est_s=3600)], busy, tier_speed={'80g': 0.7, '24g': 1.0})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('run', 'new', '4v/0')])
        s = snap(sl, hs, [task('new', vram=12, est_s=3600)], [], tier_speed={'80g': 0.7, '24g': 1.0})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('run', 'new', 'vol/0')], 'pick faster card when both idle')

    def test_pair_slowdown_changes_finish_estimate_with_single_matching_peer(self):
        hs = [host('a', 'pool:a', cpu=64)]
        slot = gpu('a', 0, 80, '80g')
        peer = run('r', 'peer', slot.id, family='peer-family')
        new = task('new', family='new-family', est_s=3600)
        old = snap([slot], hs, [new], [peer])
        observed = dataclasses.replace(old, paired_slowdown={'80g': {'new-family': {'peer-family': 3}}})
        without = solver._Round(old, NOW)
        with_measurement = solver._Round(observed, NOW)
        self.assertEqual(without._sharing_factor(new, slot, 0.5), 1.5)
        self.assertEqual(with_measurement._sharing_factor(new, slot, 0.5), 3)

    def test_stops_stacking_when_throughput_saturates(self):
        """Stop stacking when 2->3 whole-card throughput gain is +5% (<15%); continue when gain is large or k+1 sample is missing;
        also gate mixed families using the candidate task's throughput table."""
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g')]
        two = [run(f'r{i}', f'exp-f{i}', 'a/0', vram=4, family='exp') for i in range(2)]
        new = task('exp-f9', vram=4, family='exp')
        sat = {('exp', '80g'): {1: 1.0, 2: 0.70, 3: 0.49}}          # Whole card 1.0 -> 1.40 -> 1.47
        self.assertEqual(solver.solve(snap(sl, hs, [new], two, thru=sat), NOW), [], 'only +5% gain: do not stack')
        good = {('exp', '80g'): {1: 1.0, 2: 0.70, 3: 0.60}}         # 1.40 -> 1.80 (+29%)
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [new], two, thru=good), NOW)), [('run', 'exp-f9', 'a/0')])
        unk = {('exp', '80g'): {1: 1.0, 2: 0.70}}                   # Missing k=3 sample: continue probing
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [new], two, thru=unk), NOW)), [('run', 'exp-f9', 'a/0')])
        mixed = [run('r0', 'exp-f0', 'a/0', vram=4, family='exp'), run('r1', 'oth', 'a/0', vram=4, family='oth')]
        self.assertEqual(solver.solve(snap(sl, hs, [new], mixed, thru=sat), NOW), [], 'mixed family also gated by candidate throughput table')
        sl2 = sl + [gpu('a', 1, 80, '80g')]
        self.assertEqual(kinds(solver.solve(snap(sl2, hs, [new], two, thru=sat), NOW)), [('run', 'exp-f9', 'a/1')], 'use idle card when available')

    # ---------------------------------------------------------------- Heavy training stack gate + critical path
    def test_stackgate_a800_no_baseline_one_per_round_then_wait_10min(self):
        """Without throughput samples: add at most 1 heavy job per round; wait 10m before probing +1."""
        hs = [host('vol', 'pool:vol', cpu=96)]
        sl = [gpu('vol', 0, 79.5, '80g')]
        jobs = [task(f'ng-f{i}', vram=8, family='ng', submit=i) for i in range(4)]
        d = solver.solve(snap(sl, hs, jobs), NOW)
        self.assertEqual(kinds(d), [('run', 'ng-f0', 'vol/0')], 'empty card takes at most 1 heavy job per round')
        one = [run('r0', 'ng-f0', 'vol/0', vram=8, family='ng', started=NOW - 300)]
        s = snap(sl, hs, jobs[1:], one)
        self.assertEqual(solver.solve(s, NOW), [], 'latest ran only 5 min: do not stack')
        why = solver.explain(s, 'ng-f1', NOW)['hosts'][0]['slots'][0]
        self.assertIn('waiting 10m to measure throughput', why)
        one = [run('r0', 'ng-f0', 'vol/0', vram=8, family='ng', started=NOW - 601)]
        self.assertEqual(kinds(solver.solve(snap(sl, hs, jobs[1:], one), NOW)), [('run', 'ng-f1', 'vol/0')], 'after 10 min: probe +1')
        # Measured: 1->2 total throughput 2.49->2.46 (-1%), stop at 1
        thru = {('ng', '80g'): {1: 2.49, 2: 1.23}}
        s = snap(sl, hs, jobs[1:], one, thru=thru)
        self.assertEqual(solver.solve(s, NOW), [])
        self.assertIn('measured stacking gain', solver.explain(s, 'ng-f1', NOW)['hosts'][0]['slots'][0])

    def test_stackgate_h200_stops_at_4(self):
        """Require >=15% gain to stack: 1->2->3->4 qualify, 4->5 only +3%, so stop at 4."""
        hs = [host('h', 'pool:h', cpu=200)]
        sl = [gpu('h', 0, 136, '141g')]
        thru = {('ng', '141g'): {1: 2.2, 2: 1.5, 3: 1.25, 4: 1.15, 5: 0.95}}   # Total 2.2->3.0->3.75->4.6->4.75
        new = task('ng-f9', vram=8, family='ng')
        for k, ok in ((1, True), (2, True), (3, True), (4, False), (5, False)):
            rs = [run(f'r{i}', f'ng-f{i}', 'h/0', vram=8, family='ng', started=NOW - 60) for i in range(k)]
            d = solver.solve(snap(sl, hs, [new], rs, thru=thru), NOW)
            self.assertEqual(bool(d), ok, f'k={k}')

    def test_stackgate_light_jobs_keep_filling(self):
        """Light jobs (measured busy < 0.35) bypass stack gate and fill remaining card VRAM in one round."""
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g')]
        rs = [run(f'r{i}', f'ng-f{i}', 'a/0', vram=8, family='ng', started=NOW - 30) for i in range(3)]   # 3 newly started heavy jobs
        evals = [task(f'ev-{i}', vram=4, family='ev', submit=i) for i in range(6)]
        d = solver.solve(snap(sl, hs, evals, rs, fam_sm={'ev': 0.2, 'ng': 0.9}), NOW)
        self.assertEqual(len(d), 6)
        self.assertEqual({x.slot for x in d}, {'a/0'})
        d = solver.solve(snap(sl, hs, evals, rs, fam_sm={'ev': 0.5, 'ng': 0.9}), NOW)
        self.assertEqual(d, [], 'same jobs with measured 0.5 SM are heavy and gated')

    def test_stackgate_mixed_families_still_gated(self):
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g')]
        rs = [run('r0', 'x-f0', 'a/0', vram=8, family='x', started=NOW - 60),
              run('r1', 'y-f0', 'a/0', vram=8, family='y', started=NOW - 60)]
        new = task('z-f0', vram=8, family='z')
        self.assertEqual(solver.solve(snap(sl, hs, [new], rs), NOW), [], 'mixed family without samples and 1m age: blocked')
        thru = {('z', '80g'): {2: 1.0, 3: 0.70}}            # Candidate family: 2->3 total 2.0->2.1 (+5%)
        rs = [dataclasses.replace(r, started_ts=NOW - 3600) for r in rs]
        self.assertEqual(solver.solve(snap(sl, hs, [new], rs, thru=thru), NOW), [], 'mixed family gated by candidate family throughput')
        thru = {('z', '80g'): {2: 1.0, 3: 0.80}}            # +20%
        self.assertEqual(len(solver.solve(snap(sl, hs, [new], rs, thru=thru), NOW)), 1)
        rs2 = rs + [run('r2', 'w-f0', 'a/0', vram=8, family='w', started=NOW - 3600)]
        self.assertEqual(solver.solve(snap(sl, hs, [new], rs2, fam_sm={'w': 0.1}, thru={('z', '80g'): {2: 1.0, 3: 0.70}}), NOW), [],
                         'light job excluded from k (k=2 gated by 2->3 sample)')

    def test_stackgate_card_util_below_80_allows(self):
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g')]
        rs = [run('r0', 'ng-f0', 'a/0', vram=8, family='ng', started=NOW - 240)]
        new = task('ng-f1', vram=8, family='ng')
        sat = {('ng', '80g'): {1: 2.0, 2: 1.0}}
        self.assertEqual(len(solver.solve(snap(sl, hs, [new], rs, thru=sat, slot_util={'a/0': 0.55}), NOW)), 1, 'util 55% < 80%: headroom allows stacking')
        self.assertEqual(solver.solve(snap(sl, hs, [new], rs, thru=sat, slot_util={'a/0': 0.95}), NOW), [], 'util 95%: gated by throughput table')
        young = [run('r0', 'ng-f0', 'a/0', vram=8, family='ng', started=NOW - 60)]
        self.assertEqual(solver.solve(snap(sl, hs, [new], young, slot_util={'a/0': 0.2}), NOW), [], 'latest job < settle window (loading phase) ignored')
        two = [task('ng-f1', vram=8, family='ng'), task('ng-f2', vram=8, family='ng', submit=1)]
        d = solver.solve(snap(sl, hs, two, rs, slot_util={'a/0': 0.3}), NOW)
        self.assertEqual(len(d), 1, 'even with low util, add at most 1 heavy job per card per round')

    def test_foreign_occupancy_penalised_on_idle_looking_card(self):
        """When a card has no own jobs but high external util, prefer the truly idle card."""
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g'), gpu('a', 1, 80, '80g')]
        new = task('x-f0', vram=4)
        d = solver.solve(snap(sl, hs, [new], (), slot_util={'a/0': 0.9}) if False else
                         snap(sl, hs, [new], (), slot_util={'a/0': 0.9}), NOW)
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0].slot, 'a/1', 'avoid externally busy a/0')
        d2 = solver.solve(snap(sl, hs, [task('y-f0', vram=4)], (), slot_util={'a/0': 0.0, 'a/1': 0.0}), NOW)
        self.assertEqual(d2[0].slot, 'a/0', 'pick a/0 when both are idle')

    def test_critical_path_ordering_and_solo(self):
        """Tasks with more descendants dequeue first; heavy training with >=5 descendants avoids sharing with other heavy training."""
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 20)]
        early, crit = task('leaf', vram=12, submit=0), task('trunk', vram=12, submit=5)
        d = solver.solve(snap(sl, hs, [early, crit], desc={'trunk': 24}), NOW)
        self.assertEqual(kinds(d), [('run', 'trunk', 'a/0')])
        d = solver.solve(snap(sl, hs, [early, crit], desc={'trunk': 24}, params={'crit_w': 0.0}), NOW)
        self.assertEqual(kinds(d), [('run', 'leaf', 'a/0')], 'disabled when crit_w=0')
        sl = [gpu('a', 0, 80, '80g')]
        old = [run('r0', 'trunk0', 'a/0', vram=8, started=NOW - 3600)]
        new = task('other', vram=8)
        self.assertEqual(len(solver.solve(snap(sl, hs, [new], old), NOW)), 1, 'control: stackable after probe window')
        big_old = [run('r0', 'trunk0', 'a/0', vram=20, started=NOW - 3600)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('other', vram=20)], big_old, desc={'trunk0': 5}), NOW), [], 'critical-path heavy job on card blocks heavy stacking')
        self.assertEqual(solver.solve(snap(sl, hs, [task('other', vram=20)], big_old, desc={'other': 6}), NOW), [], 'critical-path heavy candidate avoids card with heavy job')
        # Small-job exception on 80G card: all <=16 GiB allows up to 3 per card even on critical path
        self.assertEqual(len(solver.solve(snap(sl, hs, [new], old, desc={'trunk0': 5}), NOW)), 1, 'small-job exception allows stacking with critical-path job')
        self.assertEqual(len(solver.solve(snap(sl, hs, [task('other', vram=14)], old, desc={'other': 6}), NOW)), 1, 'small critical-path job can share with small job')
        three = [run(f'r{i}', f'trunk{i}', 'a/0', vram=14, started=NOW - 3600) for i in range(3)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('other', vram=14)], three, desc={'trunk0': 5}), NOW), [], 'small-job exception caps at 3')
        self.assertEqual(solver.solve(snap(sl, hs, [task('other', vram=14)], big_old, desc={'trunk0': 5}), NOW), [], 'large job on card disables small-job exception')
        sl24 = [gpu('a', 0, 40, '40g')]
        self.assertEqual(solver.solve(snap(sl24, hs, [task('other', vram=8)], old, desc={'trunk0': 5}), NOW), [], 'small card does not qualify for small-job exception')
        sl = [gpu('a', 0, 80, '80g')]
        self.assertEqual(len(solver.solve(snap(sl, hs, [task('ev', vram=4, family='ev')], old, desc={'trunk0': 5}, fam_sm={'ev': 0.1}), NOW)), 1,
                         'light jobs still allowed')

    def test_array_expands_and_drains_at_item_boundary(self):
        hs = [host('a', 'pool:a')]
        arr = task('arr', vram=10, array=True, todo=18, leased=1, workers=1)
        s = snap([gpu('a', 0), gpu('a', 1)], hs, [arr], [run('w1', 'arr', 'a/0', vram=10, array=True)])
        self.assertEqual(kinds(solver.solve(s, NOW)), [('run', 'arr', 'a/1')], 'one more worker on the new slot')
        s = snap([gpu('a', 0)], hs, [task('arr', vram=10, array=True, todo=3, leased=1, workers=1), task('hot', vram=15, prio=0)],
                 [run('w1', 'arr', 'a/0', vram=10, array=True)])
        self.assertEqual(kinds(solver.solve(s, NOW)), [('drain', 'w1', 'a/0')])
        s = snap([gpu('a', 0)], hs, [task('hot', vram=15, prio=0), task('arr', vram=10, array=True, todo=3, leased=1)],
                 [run('w1', 'arr', 'a/0', vram=10, array=True, draining=True)])
        self.assertEqual(solver.solve(s, NOW), [], 'wait for the in-flight drain, do not stack new workers')
        self.assertEqual(solver._instances(task('x', array=True, todo=5, leased=2, workers=3)), 4)
        self.assertEqual(solver._instances(task('x', array=True, todo=5, leased=0, workers=0, max_workers=2)), 2)

    def test_acquire_quota_and_release(self):
        hs = [host('gpu-cluster', 'pool:gpu-node-c'), host('h200', 'pool:gpu-node-c')]
        sl = [gpu('gpu-cluster', i, 32, '32g', state='acquirable', acquire_cost=0.1, boot_s=30, quota_group='gpu-cluster') for i in range(3)]
        s = snap(sl, hs, [task(f't{i}', vram=20, submit=i) for i in range(3)], quotas={'gpu-cluster': 2})
        d = solver.solve(s, NOW)
        self.assertEqual(sum(x.kind == 'acquire' for x in d), 2)
        self.assertEqual(sum(x.kind == 'run' for x in d), 0, 'never run on a card before its booking is confirmed (11-18 red line)')
        booting = [gpu('gpu-cluster', 0, 32, '32g', state='booting', acquire_cost=0.1, boot_s=30, quota_group='gpu-cluster')]
        self.assertEqual([x.kind for x in solver.solve(snap(booting, hs, [task('t0', vram=20)], quotas={'gpu-cluster': 2}), NOW)], [])
        idle = [gpu('colab', 0, 22, 'l4', state='up', acquire_cost=1.6, boot_s=90, idle_since=NOW - 61, release_idle_s=60)]
        d = solver.solve(snap(idle, [host('colab', 'pool:drive')]), NOW)
        self.assertEqual(kinds(d), [('release', 'colab/0', 'colab/0')])
        own = [gpu('a', 0), gpu('colab', 0, 22, 'l4', state='acquirable', acquire_cost=1.6, boot_s=90)]
        d = solver.solve(snap(own, [host('a', 'pool:a'), host('colab', 'pool:drive')], [task('t')]), NOW)
        self.assertEqual(kinds(d), [('run', 't', 'a/0')], 'own free card beats paying for Colab')

    def test_colab_guardrails(self):
        cc = frozenset({'colab'})
        ch = host('colab', 'pool:drive', caps=cc)
        acq = [gpu('colab', i, 22, 'l4', state='acquirable', acquire_cost=1.6, boot_s=90, release_idle_s=60) for i in range(2)]
        # Acquire at most 1 Colab VM at a time; do not fan out before first family member settles
        ts = [task(f'fam-f{i}', vram=10, submit=i, requires_cap=cc, family='fam', est_s=600) for i in range(2)]
        d = solver.solve(snap(acq, [ch], ts), NOW)
        self.assertEqual([x.kind for x in d], ['acquire'])
        # Another VM is booting: do not acquire a second
        boot = [gpu('colab', 0, 22, 'l4', state='booting', acquire_cost=1.6, boot_s=90), acq[1]]
        self.assertEqual(solver.solve(snap(boot, [ch], [task('other', vram=10, requires_cap=cc, family='o')]), NOW), [])
        # First family task ran 30s: wait before fanning out; allowed after 60s
        up = [gpu('colab', 0, 22, 'l4', acquire_cost=1.6, boot_s=90), gpu('colab', 1, 22, 'l4', acquire_cost=1.6, boot_s=90)]
        r = run('r', 'fam-f0', 'colab/0', vram=10, started=NOW - 30, family='fam')
        t1 = task('fam-f1', vram=10, requires_cap=cc, family='fam', est_s=600)
        self.assertEqual(solver.solve(snap(up, [ch], [t1], [r]), NOW), [])
        r = run('r', 'fam-f0', 'colab/0', vram=10, started=NOW - 61, family='fam')
        self.assertEqual(kinds(solver.solve(snap(up, [ch], [t1], [r]), NOW)), [('run', 'fam-f1', 'colab/1')])
        # > 6h and non-resumable: blocked from Colab; resumable allowed
        long = task('long', vram=10, requires_cap=cc, est_s=7 * 3600)
        self.assertEqual(solver.solve(snap(up, [ch], [long]), NOW), [])
        self.assertIn('6 h', solver.explain(snap(up, [ch], [long]), 'long', NOW)['hosts'][0]['reason'])
        longr = task('long', vram=10, requires_cap=cc, est_s=7 * 3600, resumable=True)
        self.assertEqual(len(solver.solve(snap(up, [ch], [longr]), NOW)), 1)
        # Per-card acquire cost: prefer cheaper L4 when task fits rather than larger A100
        mix = [gpu('colab', 0, 22, 'l4', state='acquirable', acquire_cost=1.0, boot_s=90),
               gpu('colab', 2, 38, 'a100', state='acquirable', acquire_cost=3.5, boot_s=90)]
        self.assertEqual(kinds(solver.solve(snap(mix, [ch], [task('s', vram=4, requires_cap=cc)]), NOW)), [('acquire', 'colab/0', 'colab/0')])
        self.assertEqual(kinds(solver.solve(snap(mix, [ch], [task('b', vram=30, requires_cap=cc)]), NOW)), [('acquire', 'colab/2', 'colab/2')])
        # CPU-only tasks never run on Colab
        self.assertEqual(solver.solve(snap(up + [cpu('colab')], [ch], [task('c', vram=0, requires_cap=cc)]), NOW), [])
        # Release after 60s idle
        idle = [gpu('colab', 0, 22, 'l4', state='up', acquire_cost=1.6, boot_s=90, idle_since=NOW - 60, release_idle_s=60)]
        cslot = SlotV('colab/cpu', 'colab', None, 'cpu', acquire_cost=1.6, idle_since=NOW - 600, release_idle_s=60)
        self.assertEqual(kinds(solver.solve(snap(idle + [cslot], [ch]), NOW)), [('release', 'colab/0', 'colab/0')], 'CPU slots never acquire/release')
        idle = [gpu('colab', 0, 22, 'l4', state='up', acquire_cost=1.6, boot_s=90, idle_since=NOW - 30, release_idle_s=60)]
        self.assertEqual(solver.solve(snap(idle, [ch]), NOW), [])

    def test_colab_spill_needs_ten_minute_gain(self):
        cc = frozenset({'colab'})
        hs = [host('a', 'pool:a', caps=cc), host('colab', 'pool:drive', caps=cc)]
        cl = gpu('colab', 0, 22, 'l4', state='acquirable', acquire_cost=1.0, boot_s=90)
        t = task('t', vram=20, requires_cap=cc, est_s=600)           # Colab L4: 90 + 60 + 600/0.5 = 1350 s
        busy = lambda left, known=True: run('r', 'x', 'a/0', vram=20, started=NOW - (3600 - left), est_s=3600, est_known=known)
        # Local free in 30m (2400s total): Colab saves 1050s >= 600s -> acquire Colab
        d = solver.solve(snap([gpu('a', 0), cl], hs, [t], [busy(1800)]), NOW)
        self.assertEqual(kinds(d), [('acquire', 'colab/0', 'colab/0')])
        # Local free in 10m (1200s total): do not acquire Colab; explain reason
        s = snap([gpu('a', 0), cl], hs, [t], [busy(600)])
        self.assertEqual(solver.solve(s, NOW), [])
        why = {r['host']: r['reason'] for r in solver.explain(s, 't', NOW)['hosts']}
        self.assertIn('below 10m min gain', why['colab'])
        self.assertIn('local ETA 20m', why['colab'])
        # Local job has no declared est: cannot estimate remaining time, do not spill
        self.assertEqual(solver.solve(snap([gpu('a', 0), cl], hs, [t], [busy(1800, known=False)]), NOW), [])
        # Overdue local job also cannot estimate remaining time
        self.assertEqual(solver.solve(snap([gpu('a', 0), cl], hs, [t], [busy(-100)]), NOW), [])
        # Min gain and speed factor configurable via colab.min_gain_s / speed
        s = snap([gpu('a', 0), cl], hs, [t], [busy(600)], params={'colab_min_gain_s': 0, 'colab_speed': {'l4': 1.0}})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('acquire', 'colab/0', 'colab/0')])
        # Colab-only (pools=pool:drive): no local alternative, acquire directly
        only = task('o', vram=20, requires_cap=cc, est_s=600, pools=frozenset({'pool:drive'}))
        self.assertEqual(kinds(solver.solve(snap([gpu('a', 0), cl], hs, [only], [busy(60)]), NOW)), [('acquire', 'colab/0', 'colab/0')])

    def test_colab_burn_mode_prefers_colab_for_colab_ready_jobs(self):
        cc = frozenset({'colab'})
        hs = [host('a', 'pool:a', caps=cc), host('colab', 'pool:drive', caps=cc)]
        cl = gpu('colab', 0, 22, 'l4', state='acquirable', acquire_cost=1.0, boot_s=90)
        t = task('t', vram=20, requires_cap=cc, est_s=600)
        # Local card idle: normally stay local
        self.assertEqual(kinds(solver.solve(snap([gpu('a', 0), cl], hs, [t], []), NOW))[0][0], 'run')
        # Burn mode:
        # 1) When local card is idle (state=='up') and Colab is only acquirable/booting, idle local preempts immediately.
        s = snap([gpu('a', 0), cl], hs, [t], [], params={'colab_burn': True})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('run', 't', 'a/0')])
        # 2) When Colab is already up, burn mode routes Colab-ready jobs to Colab first.
        cl_up = gpu('colab', 0, 22, 'l4', state='up', acquire_cost=1.0, boot_s=0)
        s_up = snap([gpu('a', 0), cl_up], hs, [t], [], params={'colab_burn': True})
        self.assertEqual(kinds(solver.solve(s_up, NOW)), [('run', 't', 'colab/0')])
        # 3) When local cards are busy, burn mode immediately acquires Colab (skipping ETA gain gate).
        s_busy = snap([gpu('a', 0), cl], hs, [t], [run('b', 'busy', 'a/0', vram=22, sm=1.0, est_s=600)], params={'colab_burn': True})
        self.assertEqual(kinds(solver.solve(s_busy, NOW)), [('acquire', 'colab/0', 'colab/0')])
        # Jobs without colab cap unaffected
        u = task('u', vram=20, est_s=600)
        self.assertEqual(kinds(solver.solve(snap([gpu('a', 0), cl_up], hs, [u], [], params={'colab_burn': True}), NOW))[0][0], 'run')

    def test_reclaim_and_paused_host(self):
        hs = [host('q', 'pool:qian')]
        s = snap([gpu('q', 0, state='reclaim')], hs, [task('t')], [run('r', 'x', 'q/0'), run('w', 'arr', 'q/0', array=True)])
        self.assertEqual(sorted(kinds(solver.solve(s, NOW))), [('drain', 'w', 'q/0'), ('kill', 'r', 'q/0')])
        s = snap([gpu('q', 0)], [host('q', 'pool:qian', paused=True)], [task('t')])
        self.assertEqual(solver.solve(s, NOW), [])

    def test_fairness_group_same_tier_and_line_share(self):
        hs = [host('a', 'pool:a'), host('v', 'pool:vol')]
        sl = [gpu('a', 0), gpu('v', 0, 79.5, '80g'), gpu('v', 1, 79.5, '80g')]
        s = snap(sl, hs, [task('g2', fairness_group='cmp')], [run('g1', 'g1t', 'v/0', fairness_group='cmp')])
        self.assertIn(solver.solve(s, NOW)[0].slot, ('v/0', 'v/1'), 'group stays on 80g tier (packing onto active v/0 is valid)')
        s = snap([gpu('a', 0, 4)], [host('a', 'pool:a')], [task('heavy', vram=4, line='sm', submit=0), task('light', vram=4, line='vision', submit=1)],
                 [run('r', 'x', 'a/9', vram=40, line='sm')], line_weights={'sm': 1, 'vision': 1})
        self.assertEqual(solver.solve(s, NOW)[0].task, 'light', 'line under its share goes first')

    def test_cpu_tasks_use_host_cpu_budget(self):
        s = snap([cpu('a')], [host('a', 'pool:a', cpu=4)], [task('c1', vram=0, cpu=3), task('c2', vram=0, cpu=3, submit=1)])
        self.assertEqual(kinds(solver.solve(s, NOW)), [('run', 'c1', 'a/cpu')])

    def test_demand_switches_to_measured_after_three_minutes(self):
        req = Req(20, 0, 2, 0)
        self.assertEqual(solver.demand(req, 100, {'vram': [5.0]}), req)
        d = solver.demand(req, 200, {'vram': [4.0, 5.0, 6.0], 'sm': [0.5]})
        self.assertAlmostEqual(d.vram, 6.9)
        self.assertAlmostEqual(d.sm, 0.575)
        self.assertEqual(d.cpu, 2)

    def test_explain_lists_reasons_and_tfinish(self):
        hs = [host('a', 'pool:a'), host('b', 'pool:b', paused=True)]
        s = snap([gpu('a', 0), gpu('b', 0)], hs, [task('t', vram=15, est_s=100)], [run('r', 'x', 'a/0', vram=10, est_s=1000, started=NOW - 400)])
        e = solver.explain(s, 't', NOW)
        rows = {r['host']: r for r in e['hosts']}
        self.assertIn('paused', rows['b']['reason'])
        self.assertEqual((rows['a']['queue_s'], rows['a']['run_s'], rows['a']['t_finish_s']), (600.0, 100.0, 700.0))

    def test_admission_red_lines(self):
        ok = Task('t', script='python run.py --data $XP_DATA/x\n', req=Req(10, 0, 1, 0))
        self.assertEqual(solver.admit(ok, known_tasks={}, script_path_guard=True), [])
        bad = Task('t', script='python tools/test/leak.py\n')
        self.assertIn("'test'", solver.admit(bad, known_tasks={}, script_path_guard=True)[0])
        # test-* only blocks when used like a data path (code paths and card dir names are allowed)
        for ok_script in ('python $T/test_equiv_v1.py --out $XP_DATA/o\n',
                          'cd projects/demo/paper/test-parity-audit && python run.py\n',
                          'python scripts/test_fbz.py\n'):
            self.assertEqual(solver.admit(Task('t', script=ok_script, req=Req(4, 0, 1, 0)), known_tasks={}, script_path_guard=True), [], ok_script)
        for bad_script in ('python run.py --split $XP_DATA/x/test-split/ids.json\n',
                           'cat tests/gold.json\n',
                           'python run.py --pids /data/splits/my-test/ids.txt\n'):
            self.assertTrue(solver.admit(Task('t', script=bad_script, req=Req(4, 0, 1, 0)), known_tasks={}, script_path_guard=True), bad_script)
        self.assertIn('empty', solver.admit(Task('t', script='  \n'), known_tasks={})[0])
        self.assertIn('UTF-8', solver.admit(Task('t', script='x'), known_tasks={}, script_bytes=b'\xff\xfe')[0])
        big = Task('t', script='x', req=Req(90, 0, 1, 0), pools=['pool:a'])
        self.assertIn('gpu_gib=90', solver.admit(big, known_tasks={}, slot_caps={'pool:a': 22, 'pool:vol': 79.5})[0])
        self.assertIn('does not exist', solver.admit(Task('t', script='x', after=['nope']), known_tasks={})[0])
        a, b = Task('a', script='x', after=['b']), Task('b', script='x', after=['a'])
        self.assertTrue(any('cycle' in w for w in solver.admit(a, known_tasks={}, batch=[a, b])))

    def test_best_fit_h200_soft_penalty_and_overflow(self):
        """Best-fit soft penalty: small jobs (<=60G) prefer idle 40G over H200, but overflow to H200 when 40G is full."""
        hs = [host('gpu-cluster', 'pool:gpu-cluster'), host('gpu-node-c', 'pool:gpu-cluster')]
        sl = [gpu('gpu-cluster', 0, vram=40, tier='40g'), gpu('gpu-node-c', 0, vram=136, tier='141g')]
        ts = {'40g': 1.0, '141g': 0.55}
        # 1. Both idle: 30G picks 40G instead of taking faster H200
        d1 = solver.solve(snap(sl, hs, [task('small30', vram=30)], tier_speed=ts), NOW)
        self.assertEqual(kinds(d1), [('run', 'small30', 'gpu-cluster/0')])
        # 2. Large 120G job goes to H200 as usual
        d2 = solver.solve(snap(sl, hs, [task('big120', vram=120)], tier_speed=ts), NOW)
        self.assertEqual(kinds(d2), [('run', 'big120', 'gpu-node-c/0')])
        # 3. 40G full, H200 idle: 30G overflows to H200 rather than leaving it idle
        busy_booked = [run('r0', 'occ', 'gpu-cluster/0', vram=36, exclusive=True)]
        d3 = solver.solve(snap(sl, hs, [task('small30', vram=30)], busy_booked, tier_speed=ts), NOW)
        self.assertEqual(kinds(d3), [('run', 'small30', 'gpu-node-c/0')])

    def test_h200_only_big_job_fast_reserves_after_60s(self):
        """>78G jobs that require XL cards reserve an H200 after waiting 60s to prevent small jobs from jumping ahead."""
        hs = [host('gpu-node-c', 'pool:gpu-cluster')]
        sl = [gpu('gpu-node-c', 0, vram=136, tier='141g')]
        # H200/0 has a 30G light job; remaining 106G cannot fit 120G but could fit a 20G job
        r0 = run('r0', 'occ', 'gpu-node-c/0', vram=30, started=NOW - 300, est_s=1800)
        big = task('big120', vram=120, prio=4, submit=NOW - 90)     # Waited 90s (>=60s, <1200s)
        small = task('small20', vram=20, prio=5, submit=NOW - 10)
        d = solver.solve(snap(sl, hs, [big, small], [r0], fam_sm={'occ': 0.1, 'small20': 0.1}), NOW)
        self.assertEqual(d, [], 'H200 reserved for 120G job after 60s wait; small job must not stack')
        self.assertEqual(solver.LAST_STARVE.get('gpu-node-c/0'), 'big120')

    def test_card_cpu_stack_cap_spreads_heavy_cpu_jobs_and_allows_light(self):
        """8-GPU host (128 phys cores -> 24-core per-card stack cap) spreads 16-core jobs across idle cards;
        light jobs (D.cpu=2 after cpu_lend) still stack normally."""
        hs = [HostV('gpu-node-a', 'pool:vol', 218.0, 1880.0, False, frozenset(), frozenset({'pool:vol'}), 128.0)]
        sl = [gpu('gpu-node-a', i, vram=79.5, tier='80g') for i in range(8)]
        # Card 0 runs a 16-core eval; second 16-core eval (16+16=32 > 24) must spread to an idle card
        r0 = run('r0', 'rawpng-f0', 'gpu-node-a/0', vram=17, cpu=16, kind='eval')
        t1 = task('rawpng-f1', vram=12, cpu=16, kind='eval')
        d1 = solver.solve(snap(sl, hs, [t1], [r0], fam_sm={'rawpng-f0': 0.1, 'rawpng-f1': 0.1}), NOW)
        self.assertEqual(len(d1), 1)
        self.assertNotEqual(d1[0].slot, 'gpu-node-a/0', 'high-CPU job must not exceed per-card CPU stack cap')
        # With only card 0 available: 16+16 blocked and explain reports per-card CPU cap; 2-core lent job allows stacking
        sl1 = [gpu('gpu-node-a', 0, vram=79.5, tier='80g')]
        hs1 = [HostV('gpu-node-a', 'pool:vol', 218.0, 1880.0, False, frozenset(), frozenset({'pool:vol'}), 16.0)]
        d_blk = solver.solve(snap(sl1, hs1, [t1], [r0], fam_sm={'rawpng-f0': 0.1, 'rawpng-f1': 0.1}), NOW)
        self.assertEqual(d_blk, [])
        ex = solver.explain(snap(sl1, hs1, [t1], [r0], fam_sm={'rawpng-f0': 0.1, 'rawpng-f1': 0.1}), 'rawpng-f1', NOW)
        self.assertTrue(any('co-located CPU booking' in s for s in ex['hosts'][0]['slots']), ex)
        r_light = run('r_l', 'exp', 'gpu-node-a/0', vram=25, cpu=2, kind='eval')
        d_ok = solver.solve(snap(sl1, hs1, [t1], [r_light], fam_sm={'exp': 0.1, 'rawpng-f1': 0.1}), NOW)
        self.assertEqual(kinds(d_ok), [('run', 'rawpng-f1', 'gpu-node-a/0')])


# Shared CI runners differ: one round took 10 to 25 ms there, and 6 on a laptop. The limit is for a solver that has become slow.
ROUND_LIMIT_MS = 60.0 if os.environ.get('CI') else 10.0


def bench_snapshot(seed=7):
    """50 cards / 10 hosts, 40 occupied cards, 1,000 ready tasks (~2/9 CPU-only)."""
    rng = random.Random(seed)
    spec = [('hub-host', 'pool:hub-host', 1, 21, '24g', 16), ('cloud-4gpu', 'pool:4v', 4, 22, '24g', 60), ('vol', 'pool:vol', 8, 79.5, '80g', 96),
            ('gpu-node-b', 'pool:qian', 6, 22, '24g', 99), ('gpu-cluster', 'pool:gpu-node-c', 8, 32, '32g', 226), ('gpu-node-c', 'pool:gpu-node-c', 2, 136, '141g', 231),
            ('colab', 'pool:drive', 3, 22, 'l4', 8), ('vol-b', 'pool:vol', 8, 79.5, '80g', 96), ('cloud-4gpu-b', 'pool:4v', 4, 22, '24g', 60),
            ('gpu-cluster-b', 'pool:gpu-node-c', 6, 32, '32g', 226)]
    hosts, slots = {}, []
    for h, p, k, v, t, c in spec:
        hosts[h] = HostV(h, p, c)
        slots += [SlotV(f'{h}/{i}', h, str(i), t, v) for i in range(k)]
        slots.append(SlotV(f'{h}/cpu', h, None, 'cpu'))
    assert sum(1 for x in slots if x.index is not None) == 50
    lines, pools = ['vision', 'sm', 'bench', 'bio'], sorted({h.pool for h in hosts.values()})
    running = [RunV(f'r{j}', f'rt{j}', s.id, s.host, rng.choice(lines), rng.randint(0, 9), Req(rng.choice([4, 8, 12, 20]), 0, 2, 0),
                    NOW - rng.randint(0, 900), est_s=3600, resumable=rng.random() < .3, array=rng.random() < .2)
               for j, s in enumerate([x for x in slots if x.index is not None][:40])]
    tasks = [TaskV(f't{i}', rng.choice(lines), rng.randint(0, 9), Req(rng.choice([0, 0, 2, 4, 6, 8, 12, 20, 40]), 0, rng.choice([1, 2, 4]), 0),
                   float(i), pools=None if rng.random() < .5 else frozenset(rng.sample(pools, 2)), est_s=rng.choice([60, 600, 3600]))
             for i in range(1000)]
    return Snapshot(tuple(slots), hosts, tuple(tasks), tuple(running), line_weights={l: 1 for l in lines})


class SolverBench(unittest.TestCase):
    def test_single_round_50_cards_1000_tasks_under_10ms(self):
        s = bench_snapshot()
        solver.solve(s, NOW)
        # Take min of 5 x 60-run batch medians to filter host load jitter while still catching algorithmic regressions.
        ts, meds = [], []
        for _ in range(5):
            b = []
            for _ in range(60):
                t0 = time.perf_counter()
                d = solver.solve(s, NOW)
                b.append(time.perf_counter() - t0)
            meds.append(statistics.median(b))
            ts += b
        med = min(meds) * 1e3
        print(f'\n[bench] solve 50 cards / 1000 tasks / 40 running: median {med:.2f} ms, p95 {sorted(ts)[int(len(ts) * 0.95)] * 1e3:.2f} ms, '
              f'{len(d)} decisions ({sum(x.kind == "run" for x in d)} runs)')
        self.assertLess(med, ROUND_LIMIT_MS)


class SharedWindowAndEvalSpreadTests(unittest.TestCase):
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
        from x_sched.kernel import agent as A
        ag = A.Agent.__new__(A.Agent)
        ag.cfg = dict(
            slot_mode='shared', idle_mem_gib=64.0, share_util_pct=50.0,
            share_util_window_s=60.0, share_mem_window_s=600.0,
            share_mem_clear_gib=0.5, share_mem_clear_s=30.0, gpu_margin_gib=2.0,
        )
        ag.gpus = {'0': dict(tier='80g', total_gib=80.0, limit_gib=79.5)}
        ag.jobs = {}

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


class ElasticVramAndThreeTierPolicyTests(unittest.TestCase):
    def test_all_card_elastic_vram_grant_and_cap_stepdown(self):
        import json, os, tempfile, threading
        from x_sched.kernel import agent as A

        tmp = tempfile.mkdtemp()
        ag = A.Agent.__new__(A.Agent)
        ag.root = tmp
        ag.work = tmp
        ag.host = 'gpu-node-mixed'
        ag.cfg = dict(pool='pool:a', cpu=16, cpu_burst=False, gpu_margin_gib=2.0, local_tmp=tmp)
        ag.hub = None
        ag.lock = threading.Lock()
        ag.gpus = {
            '0': dict(tier='24g', total_gib=24.0, limit_gib=23.5),
            '1': dict(tier='80g', total_gib=80.0, limit_gib=79.5),
        }
        ag.gs = {
            '0': dict(used=0.0, util=0.0, temp=40.0, ext=0.0),
            '1': dict(used=0.0, util=0.0, temp=40.0, ext=0.0),
        }
        ag.jobs = {}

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
        from collections import Counter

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
        from collections import Counter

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


class FilterScorePipelineTests(unittest.TestCase):
    def test_pipeline_filters_have_unique_names_and_protocol(self):
        all_filters = list(solver.HOST_FILTERS) + list(solver.SLOT_FILTERS)
        names = [f.name for f in all_filters]
        self.assertEqual(len(names), len(set(names)), 'filter names must be unique')
        for f in all_filters:
            self.assertIsInstance(f, solver_plugins.Filter)
            self.assertTrue(f.name)
            self.assertTrue(callable(f.check))

    def test_explain_and_solver_agree_on_previously_divergent_filters(self):
        # 1. fairness_group tier lock: explain must NOT say 'fits now' on wrong-tier slot.
        hs = [host('gpu-node-a', 'pool:a'), host('gpu-node-b', 'pool:b')]
        sl = [gpu('gpu-node-a', 0, vram=24.0, tier='24g'), gpu('gpu-node-b', 0, vram=80.0, tier='80g')]
        r_lock = run('r0', 'g1', 'gpu-node-b/0', vram=70.0, fairness_group='cmp')
        t_lock = task('g2', vram=10.0, fairness_group='cmp')
        s_lock = snap(sl, hs, [t_lock], [r_lock])
        self.assertEqual(solver.solve(s_lock, NOW), [])
        ex_lock = {r['host']: r for r in solver.explain(s_lock, 'g2', NOW)['hosts']}
        self.assertIn('locked to tier 80g', ex_lock['gpu-node-a']['slots'][0])
        self.assertNotIn('fits now', ex_lock['gpu-node-a']['slots'][0])

        # 2. Colab A100 boot gate: explain must NOT say 'fits now' on acquirable A100 for small job.
        cc = frozenset({'colab'})
        ch = host('cloud-node', 'pool:drive', cpu=36, caps=cc)
        a100_acq = gpu('cloud-node', 0, vram=38.0, tier='a100', state='acquirable', boot_s=90)
        s_a100 = snap([a100_acq], [ch], [task('small', vram=6.0, requires_cap=cc)], params={'colab_burn': True})
        self.assertEqual(solver.solve(s_a100, NOW), [])
        ex_a100 = solver.explain(s_a100, 'small', NOW)['hosts'][0]['slots'][0]
        self.assertIn('A100 boot held', ex_a100)
        self.assertNotIn('fits now', ex_a100)

        # 3. Colab concurrent boot guard: explain must NOT say 'fits now' on second acquirable Colab VM while one is booting.
        boot_sl = [
            gpu('cloud-node', 0, vram=22.0, tier='l4', state='booting', boot_s=90),
            gpu('cloud-node', 1, vram=22.0, tier='l4', state='acquirable', boot_s=90),
        ]
        s_boot = snap(boot_sl, [ch], [task('j1', vram=10.0, requires_cap=cc)], params={'colab_burn': True})
        ex_boot = solver.explain(s_boot, 'j1', NOW)['hosts'][0]['slots']
        n1 = next(x for x in ex_boot if x.startswith('cloud-node/1:'))
        self.assertIn('already booting', n1)
        self.assertNotIn('fits now', n1)

        # 4. colab_urgency >= 0.35 bypasses colab_gain in both solve and explain.
        loc = host('gpu-node-a', 'pool:a', caps=cc)
        cl = gpu('cloud-node', 0, vram=22.0, tier='l4', state='acquirable', boot_s=90)
        t_urg = task('tu', vram=10.0, requires_cap=cc, est_s=600)
        s_urg = snap([gpu('gpu-node-a', 0, vram=24.0), cl], [loc, ch], [t_urg],
                     [run('r1', 'occ', 'gpu-node-a/0', vram=20.0, started=NOW - 3000, est_s=3600)],
                     params={'colab_urgency': 0.4})
        self.assertEqual(kinds(solver.solve(s_urg, NOW)), [('acquire', 'cloud-node/0', 'cloud-node/0')])
        ex_urg = {r['host']: r for r in solver.explain(s_urg, 'tu', NOW)['hosts']}
        self.assertEqual(ex_urg['cloud-node']['reason'], '')
        self.assertIn('cloud-node/0: fits now', ex_urg['cloud-node']['slots'])

        # 5. Custom pack_sm parameter is respected identically by solve and explain.
        s_psm = snap([gpu('gpu-node-a', 0, vram=24.0)], [host('gpu-node-a', 'pool:a')],
                     [task('t-sm', vram=4.0, sm=0.6)],
                     [run('r-sm', 'occ', 'gpu-node-a/0', vram=4.0, sm=0.6)],
                     params={'pack_sm': 1.0})
        self.assertEqual(solver.solve(s_psm, NOW), [])
        ex_psm = solver.explain(s_psm, 't-sm', NOW)['hosts'][0]['slots'][0]
        self.assertNotIn('fits now', ex_psm)
        self.assertIn('1.0', ex_psm)

        # 6. resumable_only CPU slot rejects non-resumable CPU task even via fast path.
        c_ro = SlotV('gpu-node-a/cpu', 'gpu-node-a', None, 'cpu', state='up', resumable_only=True)
        s_cro = snap([c_ro], [host('gpu-node-a', 'pool:a')], [task('c-nr', vram=0.0, resumable=False)])
        self.assertEqual(solver.solve(s_cro, NOW), [])
        ex_cro = solver.explain(s_cro, 'c-nr', NOW)['hosts'][0]['slots'][0]
        self.assertIn('resumable jobs only', ex_cro)

    def test_custom_filter_and_swappable_scoring_function(self):
        hs = [host('gpu-node-a', 'pool:a', cpu=64)]
        sl = [gpu('gpu-node-a', 0, vram=24.0), gpu('gpu-node-a', 1, vram=24.0)]
        t = task('job-a', vram=8.0)
        s = snap(sl, hs, [t])

        # Default legacy_score picks slot 0 deterministically.
        d_def = solver.solve(s, NOW)
        d_leg = solver.solve(s, NOW, scoring=solver.legacy_score)
        self.assertEqual(d_def, d_leg)
        self.assertEqual(d_def[0].slot, 'gpu-node-a/0')

        # Custom scoring function returning a plain float picks slot 1 instead.
        prefer_higher = lambda rnd, task_v, ctx: -int(ctx.slot.index)
        d_custom = solver.solve(s, NOW, scoring=prefer_higher)
        self.assertEqual(d_custom[0].slot, 'gpu-node-a/1')

        # Custom slot filter blocks slot 1 in BOTH solve() and explain() with the exact same reason.
        no_slot_1 = solver_plugins.Filter('no_slot_1', lambda rnd, task_v, ctx: 'blocked by custom policy' if ctx.sid == 'gpu-node-a/1' else None)
        custom_slot_filters = solver.SLOT_FILTERS + (no_slot_1,)
        d_filt = solver.solve(s, NOW, scoring=prefer_higher, slot_filters=custom_slot_filters)
        self.assertEqual(d_filt[0].slot, 'gpu-node-a/0')
        ex_filt = solver.explain(s, 'job-a', NOW, slot_filters=custom_slot_filters)['hosts'][0]['slots']
        self.assertIn('gpu-node-a/0: fits now', ex_filt)
        self.assertIn('gpu-node-a/1: blocked by custom policy', ex_filt)


if __name__ == '__main__':
    unittest.main()
