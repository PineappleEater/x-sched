"""solver 单元测试 + 单轮求解基准（50 卡 / 1,000 任务 < 10 ms；11-19 用户放宽）。"""
import dataclasses, os, random, statistics, sys, time, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'x_sched', 'kernel'))
from schema import Req, SlotV, HostV, TaskV, RunV, Snapshot, Task  # noqa: E402
import solver  # noqa: E402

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
        light = {'t1': 0.1, 't2': 0.1}       # 11-19 叠放闸门只管重训练；这里测的是装箱，两个作业标成实测轻作业
        s = snap([gpu('a', 0), gpu('a', 1)], [host('a', 'pool:a')], [task('t1'), task('t2', vram=12)], fam_sm=light)
        d = solver.solve(s, NOW)
        self.assertEqual(sorted(x.kind for x in d), ['run', 'run'])
        self.assertEqual({x.slot for x in d}, {'a/0'}, '11-19 用户：同机先叠已在用的卡（4+12 GiB 放得进一张 20 GiB 卡），空卡留着让出')
        self.assertEqual(d, solver.solve(s, NOW))
        s = snap([gpu('a', 0), gpu('a', 1)], [host('a', 'pool:a')], [task('t1'), task('t2', vram=12)])
        self.assertEqual({x.slot for x in solver.solve(s, NOW)}, {'a/0', 'a/1'}, '未实测 = 重训练：同一轮每卡最多加一个')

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
        self.assertEqual(d[0].slot, 'a/0', '本地有空卡：Colab 达不到 10 分钟收益，偏好也不上 Colab')
        d = solver.solve(snap([gpu('a', 0), gpu('colab', 0, vram=40, state='acquirable')], hs, [task('t', requires_cap=cc)]), NOW)
        self.assertEqual(d[0].slot, 'a/0', '11-18：requires_cap=colab 是“Colab 兼容”，本地机器没有 colab 能力也能放')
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
        victim = run('v', 'old', 'a/0', vram=15, prio=5, started=NOW - 3000, est_s=3300)       # 跑了 50 分钟还剩 5 分钟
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
        hs = [host('a', 'pool:a', cpu=10)]
        sl = [gpu('a', 0), gpu('a', 1), cpu('a')]
        cpu_runs = [run(f'c{i}', f'cj{i}', 'a/cpu', vram=0) for i in range(2)]          # 2 核已被 CPU 作业占
        s = snap(sl, hs, [task('cnew', vram=0, prio=0)], cpu_runs)
        self.assertEqual(solver.solve(s, NOW), [], '10 核 - 2 卡×4 预留 = 2 核给纯 CPU 作业，已满')
        s = snap(sl, hs, [task('g', vram=4, prio=5)], cpu_runs)
        self.assertEqual(kinds(solver.solve(s, NOW))[0][0], 'run', 'GPU 作业仍可用预留核')

    def test_host_priority_and_baseline(self):
        """11-19 用户用卡优先：4v/win 先；共享机保底（gpu-node-b 3 张）内次之；超出保底只在别处放不下时开新卡。"""
        hs = [host('cloud-4gpu', 'pool:4v'), host('gpu-node-b', 'pool:qian')]
        sl = [gpu('cloud-4gpu', 0), gpu('gpu-node-b', 0), gpu('gpu-node-b', 1), gpu('gpu-node-b', 2), gpu('gpu-node-b', 3)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('t', vram=8)]), NOW)[0].slot, 'cloud-4gpu/0', '包月机优先')
        busy4v = [run('r4', 'x4', 'cloud-4gpu/0', vram=19)]
        q3 = [run(f'q{i}', f'xq{i}', f'gpu-node-b/{i}', vram=19) for i in range(3)]
        d = solver.solve(snap(sl, hs, [task('t', vram=8)], busy4v + q3[:2]), NOW)
        self.assertEqual(d[0].slot, 'gpu-node-b/2', '保底 3 张内可以开第 3 张')
        d = solver.solve(snap(sl, hs, [task('t', vram=8)], busy4v + q3), NOW)
        self.assertEqual(d[0].slot, 'gpu-node-b/3', '别处都满时才用超出保底的卡')

    def test_resumable_only_slot_rejects_non_resumable(self):
        hs = [host('a', 'pool:a')]
        sl = [gpu('a', 0, 8.0, resumable_only=True)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('n', vram=4)]), NOW), [], '不可续跑作业不能上只接可续跑的卡')
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [task('r', vram=4, resumable=True)]), NOW))[0][0], 'run')
        self.assertEqual(solver.solve(snap(sl, hs, [task('big', vram=10, resumable=True)]), NOW), [], '超过 8 GiB 上限')

    def test_cpu_jobs_leave_host_ram_for_gpus(self):
        """纯 CPU 作业的主机内存记账给每张在线 GPU 留 12 GiB 余量，避免挤爆主机内存导致 GPU 作业放不进。"""
        hs = [host('a', 'pool:a', cpu=512, ram=100.0)]
        sl = [gpu('a', 0), gpu('a', 1), cpu('a')]
        cpu_runs = [RunV(f'c{i}', f'cj{i}', 'a/cpu', 'a', 'sm', 5, Req(0, 0, 1.0, 2.0), NOW - 600) for i in range(38)]   # 76 GiB
        newc = TaskV('cnew', 'sm', 0, Req(0, 0, 1.0, 2.0), 0.0)
        self.assertEqual(solver.solve(snap(sl, hs, [newc], cpu_runs), NOW), [], '100 − 2 卡×12 = 76 GiB 给纯 CPU 作业，已满')
        g = TaskV('g', 'sm', 5, Req(4, 0, 1.0, 8.0), 0.0)
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [g], cpu_runs), NOW))[0][0], 'run', 'GPU 作业仍可用预留内存')

    def test_colab_a100_opens_only_for_big_or_enough_small_work(self):
        """11-18 用户定案：Colab 卡和本地卡一样可叠；A100 只在单作业 >22 GiB、或排队小作业合计 ≥20 GiB、或声明 a100 时开机。"""
        cc = frozenset({'colab'})
        hs = [host('colab', 'pool:drive', cpu=36, caps=cc)]
        full = [run(f'r{i}', f'x{i}', f'colab/{i % 2}', vram=10) for i in range(4)]          # 两张 L4 各叠 2 个，已满
        sl = [gpu('colab', 0, 22, 'l4', state='up'), gpu('colab', 1, 22, 'l4', state='up'), gpu('colab', 2, 38, 'a100', state='acquirable')]
        P = dict(colab_burn=True)
        self.assertEqual(solver.solve(snap(sl, hs, [task('small', vram=5, requires_cap=cc)], full, params=P), NOW), [], '只剩一个小尾巴：不开 A100')
        many = [task(f's{i}', vram=6, requires_cap=cc) for i in range(4)]                   # 合计 24 GiB ≥ 20
        self.assertIn('colab/2', [x.slot for x in solver.solve(snap(sl, hs, many, full, params=P), NOW)])
        self.assertIn('colab/2', [x.slot for x in solver.solve(snap(sl, hs, [task('big', vram=24, requires_cap=cc)], full, params=P), NOW)])
        one = [run('r0', 'x0', 'colab/0', vram=5)]
        d = solver.solve(snap(sl[:2], hs, [task('s', vram=5, requires_cap=cc)], one, params=P), NOW)
        self.assertTrue(d and d[0].slot in ('colab/0', 'colab/1'), 'Colab L4 可以叠或用另一张')

    def test_big_job_reserves_card_against_small_backfill(self):
        """11-19：28 GiB 关键作业等满 20 分钟仍放不下时预留一张卡，别的线的 16 GiB 小作业不再往上叠，腾出后由它接手。"""
        hs = [host('v', 'pool:v', cpu=200)]
        sl = [gpu('v', 0, 80, '80g'), gpu('v', 1, 80, '80g')]
        busy = [run(f'a{i}', f'x{i}', 'v/0', vram=16, line='vision') for i in range(4)] + [run(f'b{i}', f'y{i}', 'v/1', vram=16, line='vision') for i in range(3)]
        big = task('big', vram=28, line='sm', submit=NOW - 1500)
        small = task('small', vram=16, line='vision', submit=NOW - 100)
        d = solver.solve(snap(sl, hs, [big, small], busy), NOW)
        self.assertNotIn('v/1', [x.slot for x in d if x.task == 'small'], '预留给 big 的卡不再叠小作业')
        fresh = task('big', vram=28, line='sm', submit=NOW - 60)
        d = solver.solve(snap(sl, hs, [fresh, small], busy), NOW)
        self.assertIn('v/1', [x.slot for x in d if x.task == 'small'], '没等满 20 分钟不预留')

    def test_cpu_jobs_capped_by_physical_cores(self):
        """11-18 22:2x：vol 动态上限涨到 218（物理 109），纯 CPU 作业不许超过 物理核 − 每卡 8 核。"""
        hs = [host('a', 'pool:a', cpu=218, cpu_phys=109)]
        sl = [gpu('a', i) for i in range(6)] + [cpu('a')]
        cpu_runs = [run(f'c{i}', f'cj{i}', 'a/cpu', vram=0) for i in range(61)]       # 109 − 6×8 = 61 已用满
        self.assertEqual(solver.solve(snap(sl, hs, [task('cnew', vram=0, prio=0)], cpu_runs), NOW), [])
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [task('cnew', vram=0, prio=0)], cpu_runs[:60]), NOW))[0][0], 'run')

    def test_prefers_empty_slower_card_over_crowded_fast_card(self):
        """11-18：vol A800 每卡叠 5–6 个、单作业慢 5 倍，同时 4v 有空卡。有空卡先用空卡。"""
        hs = [host('vol', 'pool:a', cpu=200), host('4v', 'pool:a', cpu=64)]
        sl = [gpu('vol', 0, 80, '80g'), gpu('4v', 0, 24, '24g')]
        busy = [run(f'r{i}', f'x{i}', 'vol/0', vram=12) for i in range(4)]
        s = snap(sl, hs, [task('new', vram=12, est_s=3600)], busy, tier_speed={'80g': 0.7, '24g': 1.0})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('run', 'new', '4v/0')])
        s = snap(sl, hs, [task('new', vram=12, est_s=3600)], [], tier_speed={'80g': 0.7, '24g': 1.0})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('run', 'new', 'vol/0')], '都空时仍选快卡')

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
        """11-18 用户“每张卡的吞吐要压榨到最高”：同族实测叠 3 个时整卡吞吐比叠 2 个只高 5%（<15%），不再往这张卡叠；
        增幅够大或没有 k+1 样本（且最近一个已跑满 10 分钟）时照常叠；11-19 起卡上混了别的族也照样拦。"""
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g')]
        two = [run(f'r{i}', f'exp-f{i}', 'a/0', vram=4, family='exp') for i in range(2)]
        new = task('exp-f9', vram=4, family='exp')
        sat = {('exp', '80g'): {1: 1.0, 2: 0.70, 3: 0.49}}          # 整卡 1.0 → 1.40 → 1.47
        self.assertEqual(solver.solve(snap(sl, hs, [new], two, thru=sat), NOW), [], '再叠一个只多 5%：不叠')
        good = {('exp', '80g'): {1: 1.0, 2: 0.70, 3: 0.60}}         # 1.40 → 1.80（+29%）
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [new], two, thru=good), NOW)), [('run', 'exp-f9', 'a/0')])
        unk = {('exp', '80g'): {1: 1.0, 2: 0.70}}                   # 没有“叠 3 个”的样本：继续探索
        self.assertEqual(kinds(solver.solve(snap(sl, hs, [new], two, thru=unk), NOW)), [('run', 'exp-f9', 'a/0')])
        mixed = [run('r0', 'exp-f0', 'a/0', vram=4, family='exp'), run('r1', 'oth', 'a/0', vram=4, family='oth')]
        self.assertEqual(solver.solve(snap(sl, hs, [new], mixed, thru=sat), NOW), [], '11-19：混族也拦（按待放作业的族查吞吐表）')
        sl2 = sl + [gpu('a', 1, 80, '80g')]
        self.assertEqual(kinds(solver.solve(snap(sl2, hs, [new], two, thru=sat), NOW)), [('run', 'exp-f9', 'a/1')], '有空卡去空卡')

    # ---------------------------------------------------------------- 11-19 重训练叠放闸门 + 关键路径
    def test_stackgate_a800_no_baseline_one_per_round_then_wait_10min(self):
        """11-19 A800 实测：单个 2.49 step/s，叠 4 个合计 2.40。没有吞吐样本：空卡一轮只加一个；10 分钟内不加第二个；满 10 分钟再探 +1。"""
        hs = [host('vol', 'pool:vol', cpu=96)]
        sl = [gpu('vol', 0, 79.5, '80g')]
        jobs = [task(f'ng-f{i}', vram=8, family='ng', submit=i) for i in range(4)]
        d = solver.solve(snap(sl, hs, jobs), NOW)
        self.assertEqual(kinds(d), [('run', 'ng-f0', 'vol/0')], '空卡一轮只加一个重训练')
        one = [run('r0', 'ng-f0', 'vol/0', vram=8, family='ng', started=NOW - 300)]
        s = snap(sl, hs, jobs[1:], one)
        self.assertEqual(solver.solve(s, NOW), [], '最近一个才跑 5 分钟：不叠')
        why = solver.explain(s, 'ng-f1', NOW)['hosts'][0]['slots'][0]
        self.assertIn('等满 10 分钟测速后再叠', why)
        one = [run('r0', 'ng-f0', 'vol/0', vram=8, family='ng', started=NOW - 601)]
        self.assertEqual(kinds(solver.solve(snap(sl, hs, jobs[1:], one), NOW)), [('run', 'ng-f1', 'vol/0')], '满 10 分钟：只探 +1')
        # 测到了：叠 1→2 合计 2.49→2.46（−1%），停在 1 个
        thru = {('ng', '80g'): {1: 2.49, 2: 1.23}}
        s = snap(sl, hs, jobs[1:], one, thru=thru)
        self.assertEqual(solver.solve(s, NOW), [])
        self.assertIn('实测叠加增益', solver.explain(s, 'ng-f1', NOW)['hosts'][0]['slots'][0])

    def test_stackgate_h200_stops_at_4(self):
        """11-19 H200 实测：4 个合计 4.60，7 个 4.71。增幅 ≥15% 才叠：1→2→3→4 都够，4→5 只 +3%，停在 4。"""
        hs = [host('h', 'pool:h', cpu=200)]
        sl = [gpu('h', 0, 136, '141g')]
        thru = {('ng', '141g'): {1: 2.2, 2: 1.5, 3: 1.25, 4: 1.15, 5: 0.95}}   # 合计 2.2→3.0→3.75→4.6→4.75
        new = task('ng-f9', vram=8, family='ng')
        for k, ok in ((1, True), (2, True), (3, True), (4, False), (5, False)):
            rs = [run(f'r{i}', f'ng-f{i}', 'h/0', vram=8, family='ng', started=NOW - 60) for i in range(k)]
            d = solver.solve(snap(sl, hs, [new], rs, thru=thru), NOW)
            self.assertEqual(bool(d), ok, f'k={k}')

    def test_stackgate_light_jobs_keep_filling(self):
        """实测忙碌率 < 0.35 的轻作业不受闸门限制：一轮里照样按显存塞满一张卡。"""
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g')]
        rs = [run(f'r{i}', f'ng-f{i}', 'a/0', vram=8, family='ng', started=NOW - 30) for i in range(3)]   # 3 个重训练刚起
        evals = [task(f'ev-{i}', vram=4, family='ev', submit=i) for i in range(6)]
        d = solver.solve(snap(sl, hs, evals, rs, fam_sm={'ev': 0.2, 'ng': 0.9}), NOW)
        self.assertEqual(len(d), 6)
        self.assertEqual({x.slot for x in d}, {'a/0'})
        d = solver.solve(snap(sl, hs, evals, rs, fam_sm={'ev': 0.5, 'ng': 0.9}), NOW)
        self.assertEqual(d, [], '同样的作业实测 0.5 = 重训练：被拦')

    def test_stackgate_mixed_families_still_gated(self):
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g')]
        rs = [run('r0', 'x-f0', 'a/0', vram=8, family='x', started=NOW - 60),
              run('r1', 'y-f0', 'a/0', vram=8, family='y', started=NOW - 60)]
        new = task('z-f0', vram=8, family='z')
        self.assertEqual(solver.solve(snap(sl, hs, [new], rs), NOW), [], '混族、无样本、最近一个才 1 分钟：不叠')
        thru = {('z', '80g'): {2: 1.0, 3: 0.70}}            # 待放作业的族：2→3 合计 2.0→2.1（+5%）
        rs = [dataclasses.replace(r, started_ts=NOW - 3600) for r in rs]
        self.assertEqual(solver.solve(snap(sl, hs, [new], rs, thru=thru), NOW), [], '混族也按待放作业族的吞吐表拦')
        thru = {('z', '80g'): {2: 1.0, 3: 0.80}}            # +20%
        self.assertEqual(len(solver.solve(snap(sl, hs, [new], rs, thru=thru), NOW)), 1)
        rs2 = rs + [run('r2', 'w-f0', 'a/0', vram=8, family='w', started=NOW - 3600)]
        self.assertEqual(solver.solve(snap(sl, hs, [new], rs2, fam_sm={'w': 0.1}, thru={('z', '80g'): {2: 1.0, 3: 0.70}}), NOW), [],
                         '轻作业不计入 k（k=2，按 2→3 的样本拦）')

    def test_stackgate_card_util_below_80_allows(self):
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g')]
        rs = [run('r0', 'ng-f0', 'a/0', vram=8, family='ng', started=NOW - 240)]
        new = task('ng-f1', vram=8, family='ng')
        sat = {('ng', '80g'): {1: 2.0, 2: 1.0}}
        self.assertEqual(len(solver.solve(snap(sl, hs, [new], rs, thru=sat, slot_util={'a/0': 0.55}), NOW)), 1, 'util 55% < 80%：真有余量就叠')
        self.assertEqual(solver.solve(snap(sl, hs, [new], rs, thru=sat, slot_util={'a/0': 0.95}), NOW), [], 'util 95%：按吞吐表拦')
        young = [run('r0', 'ng-f0', 'a/0', vram=8, family='ng', started=NOW - 60)]
        self.assertEqual(solver.solve(snap(sl, hs, [new], young, slot_util={'a/0': 0.2}), NOW), [], '最新作业才 1 分钟（加载期 util 偏低）不算数')
        two = [task('ng-f1', vram=8, family='ng'), task('ng-f2', vram=8, family='ng', submit=1)]
        d = solver.solve(snap(sl, hs, two, rs, slot_util={'a/0': 0.3}), NOW)
        self.assertEqual(len(d), 1, 'util 低也每轮每卡只加一个')

    def test_foreign_occupancy_penalised_on_idle_looking_card(self):
        """11-22（vision：gpu-cluster GPU5 外部作业致实测慢 8 倍）：本池在这张卡上没有作业、但卡 util 高（全是外部进程）→
        先放实测空闲的那张卡；两张都看着“空”时不再一视同仁。"""
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 80, '80g'), gpu('a', 1, 80, '80g')]
        new = task('x-f0', vram=4)
        d = solver.solve(snap(sl, hs, [new], (), slot_util={'a/0': 0.9}) if False else
                         snap(sl, hs, [new], (), slot_util={'a/0': 0.9}), NOW)
        self.assertEqual(len(d), 1)
        self.assertEqual(d[0].slot, 'a/1', '避开外部占用高的 a/0')
        d2 = solver.solve(snap(sl, hs, [task('y-f0', vram=4)], (), slot_util={'a/0': 0.0, 'a/1': 0.0}), NOW)
        self.assertEqual(d2[0].slot, 'a/0', '都空闲时按原规则选 a/0')

    def test_critical_path_ordering_and_solo(self):
        """后代多的先出队：同优先级、提交更晚但有 24 个后代的训练先拿到唯一的卡；后代 ≥5 的重训练不与其他重训练同卡。"""
        hs = [host('a', 'pool:a', cpu=64)]
        sl = [gpu('a', 0, 20)]
        early, crit = task('leaf', vram=12, submit=0), task('trunk', vram=12, submit=5)
        d = solver.solve(snap(sl, hs, [early, crit], desc={'trunk': 24}), NOW)
        self.assertEqual(kinds(d), [('run', 'trunk', 'a/0')])
        d = solver.solve(snap(sl, hs, [early, crit], desc={'trunk': 24}, params={'crit_w': 0.0}), NOW)
        self.assertEqual(kinds(d), [('run', 'leaf', 'a/0')], 'crit_w=0 关掉')
        sl = [gpu('a', 0, 80, '80g')]
        old = [run('r0', 'trunk0', 'a/0', vram=8, started=NOW - 3600)]
        new = task('other', vram=8)
        self.assertEqual(len(solver.solve(snap(sl, hs, [new], old), NOW)), 1, '对照：探索期满可叠')
        big_old = [run('r0', 'trunk0', 'a/0', vram=20, started=NOW - 3600)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('other', vram=20)], big_old, desc={'trunk0': 5}), NOW), [], '卡上有关键路径重训练：不叠重训练')
        self.assertEqual(solver.solve(snap(sl, hs, [task('other', vram=20)], big_old, desc={'other': 6}), NOW), [], '待放的是关键路径重训练：不去有重训练的卡')
        # 11-20 小作业例外：80G 卡、都 ≤16 GiB → 关键路径也可叠到每卡 3 个
        self.assertEqual(len(solver.solve(snap(sl, hs, [new], old, desc={'trunk0': 5}), NOW)), 1, '小作业：卡上关键路径训练也可叠')
        self.assertEqual(len(solver.solve(snap(sl, hs, [task('other', vram=14)], old, desc={'other': 6}), NOW)), 1, '小作业：关键路径训练可去有小训练的卡')
        three = [run(f'r{i}', f'trunk{i}', 'a/0', vram=14, started=NOW - 3600) for i in range(3)]
        self.assertEqual(solver.solve(snap(sl, hs, [task('other', vram=14)], three, desc={'trunk0': 5}), NOW), [], '小作业例外最多 3 个')
        self.assertEqual(solver.solve(snap(sl, hs, [task('other', vram=14)], big_old, desc={'trunk0': 5}), NOW), [], '卡上已有大作业：不适用小作业例外')
        sl24 = [gpu('a', 0, 40, '40g')]
        self.assertEqual(solver.solve(snap(sl24, hs, [task('other', vram=8)], old, desc={'trunk0': 5}), NOW), [], '小卡不适用小作业例外')
        sl = [gpu('a', 0, 80, '80g')]
        self.assertEqual(len(solver.solve(snap(sl, hs, [task('ev', vram=4, family='ev')], old, desc={'trunk0': 5}, fam_sm={'ev': 0.1}), NOW)), 1,
                         '轻作业照样可以上')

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
        # 只开一台：同一时刻最多一台 Colab 在开机，且同族首个没稳定前不扇出
        ts = [task(f'fam-f{i}', vram=10, submit=i, requires_cap=cc, family='fam', est_s=600) for i in range(2)]
        d = solver.solve(snap(acq, [ch], ts), NOW)
        self.assertEqual([x.kind for x in d], ['acquire'])
        # 另一台正在开机：不再开第二台
        boot = [gpu('colab', 0, 22, 'l4', state='booting', acquire_cost=1.6, boot_s=90), acq[1]]
        self.assertEqual(solver.solve(snap(boot, [ch], [task('other', vram=10, requires_cap=cc, family='o')]), NOW), [])
        # 同族首个刚跑 30 s：已开机的空卡也不派第二个；跑满 60 s 后可以
        up = [gpu('colab', 0, 22, 'l4', acquire_cost=1.6, boot_s=90), gpu('colab', 1, 22, 'l4', acquire_cost=1.6, boot_s=90)]
        r = run('r', 'fam-f0', 'colab/0', vram=10, started=NOW - 30, family='fam')
        t1 = task('fam-f1', vram=10, requires_cap=cc, family='fam', est_s=600)
        self.assertEqual(solver.solve(snap(up, [ch], [t1], [r]), NOW), [])
        r = run('r', 'fam-f0', 'colab/0', vram=10, started=NOW - 61, family='fam')
        self.assertEqual(kinds(solver.solve(snap(up, [ch], [t1], [r]), NOW)), [('run', 'fam-f1', 'colab/1')])
        # > 6 h 且不可续跑：不上 Colab；可续跑则可以
        long = task('long', vram=10, requires_cap=cc, est_s=7 * 3600)
        self.assertEqual(solver.solve(snap(up, [ch], [long]), NOW), [])
        self.assertIn('6 h', solver.explain(snap(up, [ch], [long]), 'long', NOW)['hosts'][0]['reason'])
        longr = task('long', vram=10, requires_cap=cc, est_s=7 * 3600, resumable=True)
        self.assertEqual(len(solver.solve(snap(up, [ch], [longr]), NOW)), 1)
        # 开机代价逐卡：放得下时先开便宜的 L4，而不是显存更大的 A100
        mix = [gpu('colab', 0, 22, 'l4', state='acquirable', acquire_cost=1.0, boot_s=90),
               gpu('colab', 2, 38, 'a100', state='acquirable', acquire_cost=3.5, boot_s=90)]
        self.assertEqual(kinds(solver.solve(snap(mix, [ch], [task('s', vram=4, requires_cap=cc)]), NOW)), [('acquire', 'colab/0', 'colab/0')])
        self.assertEqual(kinds(solver.solve(snap(mix, [ch], [task('b', vram=30, requires_cap=cc)]), NOW)), [('acquire', 'colab/2', 'colab/2')])
        # 纯 CPU 作业不上 Colab
        self.assertEqual(solver.solve(snap(up + [cpu('colab')], [ch], [task('c', vram=0, requires_cap=cc)]), NOW), [])
        # 空闲 60 s 释放
        idle = [gpu('colab', 0, 22, 'l4', state='up', acquire_cost=1.6, boot_s=90, idle_since=NOW - 60, release_idle_s=60)]
        cslot = SlotV('colab/cpu', 'colab', None, 'cpu', acquire_cost=1.6, idle_since=NOW - 600, release_idle_s=60)
        self.assertEqual(kinds(solver.solve(snap(idle + [cslot], [ch]), NOW)), [('release', 'colab/0', 'colab/0')], 'CPU 槽不开关机')
        idle = [gpu('colab', 0, 22, 'l4', state='up', acquire_cost=1.6, boot_s=90, idle_since=NOW - 30, release_idle_s=60)]
        self.assertEqual(solver.solve(snap(idle, [ch]), NOW), [])

    def test_colab_spill_needs_ten_minute_gain(self):
        cc = frozenset({'colab'})
        hs = [host('a', 'pool:a', caps=cc), host('colab', 'pool:drive', caps=cc)]
        cl = gpu('colab', 0, 22, 'l4', state='acquirable', acquire_cost=1.0, boot_s=90)
        t = task('t', vram=20, requires_cap=cc, est_s=600)           # Colab L4：90 + 60 + 600/0.5 = 1350 s
        busy = lambda left, known=True: run('r', 'x', 'a/0', vram=20, started=NOW - (3600 - left), est_s=3600, est_known=known)
        # 本地还要 30 分钟才空（2400 s 完成）：早 1050 s ≥ 600 → 开 Colab
        d = solver.solve(snap([gpu('a', 0), cl], hs, [t], [busy(1800)]), NOW)
        self.assertEqual(kinds(d), [('acquire', 'colab/0', 'colab/0')])
        # 本地 10 分钟后空（1200 s 完成）：不开 Colab，why 写清楚
        s = snap([gpu('a', 0), cl], hs, [t], [busy(600)])
        self.assertEqual(solver.solve(s, NOW), [])
        why = {r['host']: r['reason'] for r in solver.explain(s, 't', NOW)['hosts']}
        self.assertIn('未达 10 分钟收益', why['colab'])
        self.assertIn('本地预计 20 分钟', why['colab'])
        # 本地作业没自报 est：估不出剩余，保守不溢出
        self.assertEqual(solver.solve(snap([gpu('a', 0), cl], hs, [t], [busy(1800, known=False)]), NOW), [])
        # 已超时的本地作业同样估不出
        self.assertEqual(solver.solve(snap([gpu('a', 0), cl], hs, [t], [busy(-100)]), NOW), [])
        # 收益门槛与速度系数可配置（compute_policy.json colab.min_gain_s / speed）
        s = snap([gpu('a', 0), cl], hs, [t], [busy(600)], params={'colab_min_gain_s': 0, 'colab_speed': {'l4': 1.0}})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('acquire', 'colab/0', 'colab/0')])
        # 只能去 Colab（pools=pool:drive）：没有本地可比，直接开
        only = task('o', vram=20, requires_cap=cc, est_s=600, pools=frozenset({'pool:drive'}))
        self.assertEqual(kinds(solver.solve(snap([gpu('a', 0), cl], hs, [only], [busy(60)]), NOW)), [('acquire', 'colab/0', 'colab/0')])

    def test_colab_burn_mode_prefers_colab_for_colab_ready_jobs(self):
        cc = frozenset({'colab'})
        hs = [host('a', 'pool:a', caps=cc), host('colab', 'pool:drive', caps=cc)]
        cl = gpu('colab', 0, 22, 'l4', state='acquirable', acquire_cost=1.0, boot_s=90)
        t = task('t', vram=20, requires_cap=cc, est_s=600)
        # 本地卡空着：平时留在本地
        self.assertEqual(kinds(solver.solve(snap([gpu('a', 0), cl], hs, [t], []), NOW))[0][0], 'run')
        # 消耗模式：Colab-ready 作业优先去 Colab
        s = snap([gpu('a', 0), cl], hs, [t], [], params={'colab_burn': True})
        self.assertEqual(kinds(solver.solve(s, NOW)), [('acquire', 'colab/0', 'colab/0')])
        # 没声明 colab 的作业不受影响
        u = task('u', vram=20, est_s=600)
        self.assertEqual(kinds(solver.solve(snap([gpu('a', 0), cl], hs, [u], [], params={'colab_burn': True}), NOW))[0][0], 'run')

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
        self.assertIn(solver.solve(s, NOW)[0].slot, ('v/0', 'v/1'), 'group stays on the 80g tier（11-19 起同机先叠在用卡，v/0 也对）')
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
        self.assertEqual(solver.admit(ok, known_tasks={}), [])
        bad = Task('t', script='python tools/test/leak.py\n')
        self.assertIn("'test'", solver.admit(bad, known_tasks={})[0])
        # 11-21 18:4x：test-* 只在像数据位置时挡（代码路径与卡目录名不算）
        for ok_script in ('python $T/test_equiv_v1.py --out $XP_DATA/o\n',
                          'cd topics/info-budget/signal-memory/paper/test-parity-audit && python run.py\n',
                          'python scripts/test_fbz.py\n'):
            self.assertEqual(solver.admit(Task('t', script=ok_script, req=Req(4, 0, 1, 0)), known_tasks={}), [], ok_script)
        for bad_script in ('python run.py --split $XP_DATA/x/test-split/ids.json\n',
                           'cat tests/gold.json\n',
                           'python run.py --pids /data/splits/my-test/ids.txt\n'):
            self.assertTrue(solver.admit(Task('t', script=bad_script, req=Req(4, 0, 1, 0)), known_tasks={}), bad_script)
        self.assertIn('empty', solver.admit(Task('t', script='  \n'), known_tasks={})[0])
        self.assertIn('UTF-8', solver.admit(Task('t', script='x'), known_tasks={}, script_bytes=b'\xff\xfe')[0])
        big = Task('t', script='x', req=Req(90, 0, 1, 0), pools=['pool:a'])
        self.assertIn('gpu_gib=90', solver.admit(big, known_tasks={}, slot_caps={'pool:a': 22, 'pool:vol': 79.5})[0])
        self.assertIn('does not exist', solver.admit(Task('t', script='x', after=['nope']), known_tasks={})[0])
        a, b = Task('a', script='x', after=['b']), Task('b', script='x', after=['a'])
        self.assertTrue(any('cycle' in w for w in solver.admit(a, known_tasks={}, batch=[a, b])))

    def test_best_fit_h200_soft_penalty_and_overflow(self):
        """11-21 Best-Fit 软惩罚：小作业（≤60G）在 40G 卡有空时优先 40G、不抢 H200；别处满时仍可溢出到 H200 不造空卡。"""
        hs = [host('gpu-cluster', 'pool:gpu-cluster'), host('gpu-node-c', 'pool:gpu-cluster')]
        sl = [gpu('gpu-cluster', 0, vram=40, tier='40g'), gpu('gpu-node-c', 0, vram=136, tier='141g')]
        ts = {'40g': 1.0, '141g': 0.55}
        # 1. 两卡都空：30G 作业选 40G 卡而不抢更快的 H200
        d1 = solver.solve(snap(sl, hs, [task('small30', vram=30)], tier_speed=ts), NOW)
        self.assertEqual(kinds(d1), [('run', 'small30', 'gpu-cluster/0')])
        # 2. 120G 大作业照常上 H200
        d2 = solver.solve(snap(sl, hs, [task('big120', vram=120)], tier_speed=ts), NOW)
        self.assertEqual(kinds(d2), [('run', 'big120', 'gpu-node-c/0')])
        # 3. 40G 卡已满、只有 H200 空：30G 作业仍可溢出到 H200，绝不造空卡
        busy_booked = [run('r0', 'occ', 'gpu-cluster/0', vram=36, exclusive=True)]
        d3 = solver.solve(snap(sl, hs, [task('small30', vram=30)], busy_booked, tier_speed=ts), NOW)
        self.assertEqual(kinds(d3), [('run', 'small30', 'gpu-node-c/0')])

    def test_h200_only_big_job_fast_reserves_after_60s(self):
        """11-21：>78G 只能去超大卡的排队作业等满 60s 即预留一张 H200，挡住新来的小作业反复抢跑。"""
        hs = [host('gpu-node-c', 'pool:gpu-cluster')]
        sl = [gpu('gpu-node-c', 0, vram=136, tier='141g')]
        # H200/0 上已有 1 个 30G 轻作业，剩余 106G 放不下 120G 但放得下新来的 20G
        r0 = run('r0', 'occ', 'gpu-node-c/0', vram=30, started=NOW - 300, est_s=1800)
        big = task('big120', vram=120, prio=4, submit=NOW - 90)     # 等了 90s（≥60s，<1200s）
        small = task('small20', vram=20, prio=5, submit=NOW - 10)
        d = solver.solve(snap(sl, hs, [big, small], [r0], fam_sm={'occ': 0.1, 'small20': 0.1}), NOW)
        self.assertEqual(d, [], 'H200 已被等满 60s 的 120G 作业预留，小作业不得再往上叠')
        self.assertEqual(solver.LAST_STARVE.get('gpu-node-c/0'), 'big120')

    def test_card_cpu_stack_cap_spreads_heavy_cpu_jobs_and_allows_light(self):
        """11-21：vol 形态（128 物理核 / 8 卡 → 单卡叠放 CPU 上限 24 核）拦住多个 16 核高核作业叠在同一张卡上，
        强制散开到空卡；轻作业（cpu_lent 后 D.cpu=2）仍可照常同卡叠放。"""
        hs = [HostV('gpu-node-a', 'pool:vol', 218.0, 1880.0, False, frozenset(), frozenset({'pool:vol'}), 128.0)]
        sl = [gpu('gpu-node-a', i, vram=79.5, tier='80g') for i in range(8)]
        # 卡 0 已有 1 个 16 核 eval（rawpng-f0），再放 1 个 16 核 eval（rawpng-f1）：16+16=32 > 24，不得叠在卡 0，须放到空卡
        r0 = run('r0', 'rawpng-f0', 'gpu-node-a/0', vram=17, cpu=16, kind='eval')
        t1 = task('rawpng-f1', vram=12, cpu=16, kind='eval')
        d1 = solver.solve(snap(sl, hs, [t1], [r0], fam_sm={'rawpng-f0': 0.1, 'rawpng-f1': 0.1}), NOW)
        self.assertEqual(len(d1), 1)
        self.assertNotEqual(d1[0].slot, 'gpu-node-a/0', '高核作业不得叠满单卡 CPU 上限')
        # 只有卡 0 可用时：卡 0 有 16 核作业 → 新 16 核作业放不下且 explain 报单卡 CPU 上限；卡 0 若是借出后 2 核轻作业 → 可叠
        sl1 = [gpu('gpu-node-a', 0, vram=79.5, tier='80g')]
        hs1 = [HostV('gpu-node-a', 'pool:vol', 218.0, 1880.0, False, frozenset(), frozenset({'pool:vol'}), 16.0)]
        d_blk = solver.solve(snap(sl1, hs1, [t1], [r0], fam_sm={'rawpng-f0': 0.1, 'rawpng-f1': 0.1}), NOW)
        self.assertEqual(d_blk, [])
        ex = solver.explain(snap(sl1, hs1, [t1], [r0], fam_sm={'rawpng-f0': 0.1, 'rawpng-f1': 0.1}), 'rawpng-f1', NOW)
        self.assertTrue(any('同卡叠放 CPU 记账' in s for s in ex['hosts'][0]['slots']), ex)
        r_light = run('r_l', 'exp', 'gpu-node-a/0', vram=25, cpu=2, kind='eval')
        d_ok = solver.solve(snap(sl1, hs1, [t1], [r_light], fam_sm={'exp': 0.1, 'rawpng-f1': 0.1}), NOW)
        self.assertEqual(kinds(d_ok), [('run', 'rawpng-f1', 'gpu-node-a/0')])


def bench_snapshot(seed=7):
    """50 卡 / 10 台主机（现有 7 台机型按比例扩到 50 卡）、40 卡上已有作业、1,000 个就绪任务（约 2/9 纯 CPU）。"""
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
        # 11-19：笔记本负载高（load 10）时单批中位数抖动 ±0.1 ms，部署门被噪声卡住。改为 5 批×60 次、取各批中位数的最小值：
        # 算法回退会让每一批都变慢，照样拦得住；只有外部负载造成的偶发慢批被排除。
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
        # 11-19 用户：本机调度延迟 10 ms 以内；共享 CI 虚拟机允许 25 ms 抖动余量
        limit_ms = 25.0 if os.environ.get('CI') else 10.0
        self.assertLess(med, limit_ms)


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
        import agent as A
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
        import agent as A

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
        self.assertIn('有效 SM', g0_note)

        s_sat = snap([sl[0]], hs, [queued[0]], [runs_full[0]], slot_util={'gpu-node-a/0': 0.95}, params=params)
        self.assertEqual(solver.solve(s_sat, NOW), [])
        ex_sat = solver.explain(s_sat, 'q-0', NOW)['hosts'][0]['slots'][0]
        self.assertNotIn('fits now', ex_sat)
        self.assertIn('满载', ex_sat)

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


if __name__ == '__main__':
    unittest.main()
