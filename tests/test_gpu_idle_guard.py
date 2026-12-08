"""Runtime GPU idle guard (gpu_idle_guard.py): idle detection, per-family-root marking and line-scoped alerts, 60-min cooldown, auto-clear."""
import json
import os
import sys
import tempfile
import time
import unittest

from x_sched.gates import gpu_idle_guard as g  # noqa: E402


def att(task, busy, cores, granted=16.0, window=900, age=1200, slot='gpu-node-a/0', now=None):
    now = now or time.time()
    return dict(task=task, slot=slot, state='running', started_ts=now - age,
                receipt=dict(gpu_busy_ratio=busy, cpu_cores_avg=cores, cpu_granted=granted, window_s=window))


class Guard(unittest.TestCase):
    def setUp(self):
        self.ws = tempfile.mkdtemp()
        self.posts, self.dumps = [], []
        self.now = time.time()

    def tick(self, atts, tasks=None, now=None):
        tasks = tasks or {a['task']: dict(gpu_gib=8, line='vision', card='c1') for a in atts.values()}
        return g.tick(dict(tasks=tasks, attempts=atts), ws=self.ws, now=now or self.now,
                      post=lambda line, text, **k: self.posts.append((line, text, k)),
                      dump=lambda slot, task: self.dumps.append((slot, task)) or 'Thread 1 (active)\n    restore_chunk (x.py:491)')

    def test_idle_job_marked_and_alerted_to_line_only(self):
        r = self.tick({'a~1': att('vision-stdoff-f1-mcd-0-400-v14', 0.039, 1.16)})
        root = g.fam_root('vision-stdoff-f1-mcd-0-400-v14')
        self.assertEqual(r['marked'], [root])
        self.assertEqual(len(self.posts), 1)
        line, text, k = self.posts[0]
        self.assertEqual((line, k['kind'], k['cooldown_min']), ('vision', 'job', 60))
        self.assertIn('restore_chunk', text)
        self.assertIn('3.9%', text)
        st = g.load(self.ws)
        self.assertEqual(st[root]['evidence'][0]['cores'], 1.16)

    def test_not_idle_cases(self):
        atts = {'a': att('exp-a1d', 0.46, 1.02),                 # Busy 46%: must not trigger
                'b': att('x-b', 0.05, 3.0),                        # Uses 3 cores: not single-core bottleneck
                'c': att('x-c', 0.05, 1.0, granted=4),             # Only granted 4 cores
                'd': att('x-d', 0.05, 1.0, window=100),            # Window too short (< 180s)
                'e': att('x-e', 0.05, 1.0, age=120)}               # Elapsed < 4 min (< 240s)
        self.tick(atts)
        self.assertEqual(self.posts, [])
        self.assertEqual(g.load(self.ws), {})

    def test_cpu_job_ignored(self):
        self.tick({'a': att('x-cpu', 0.0, 1.0)}, tasks={'x-cpu': dict(gpu_gib=0, line='vision')})
        self.assertEqual(self.posts, [])

    def test_alert_cooldown_60min(self):
        a = {'a': att('x-f0-v1', 0.02, 1.0)}
        self.tick(a)
        self.tick(a, now=self.now + 1800)
        self.assertEqual(len(self.posts), 1)
        self.tick(a, now=self.now + 3700)
        self.assertEqual(len(self.posts), 2)

    def test_same_root_across_versions(self):
        self.tick({'a': att('x-f0-v1', 0.02, 1.0), 'b': att('x-f0-c4-v2', 0.03, 1.0)})
        self.assertEqual(len(g.load(self.ws)), 1)
        self.assertEqual(len(self.posts), 1)

    def test_auto_clear_when_family_runs_well(self):
        self.tick({'a': att('x-f0-v1', 0.02, 1.0)})
        root = g.fam_root('x-f0-v1')
        self.assertIn(root, g.load(self.ws))
        r = self.tick({'b': att('x-f0-v2', 0.71, 9.0)}, now=self.now + 600)
        self.assertEqual(r['cleared'], [root])
        self.assertNotIn(root, g.load(self.ws))

    def test_good_but_short_window_does_not_clear(self):
        self.tick({'a': att('x-f0-v1', 0.02, 1.0)})
        r = self.tick({'b': att('x-f0-v2', 0.9, 9.0, window=100)}, now=self.now + 600)
        self.assertEqual(r['cleared'], [])

    def test_dry_run_writes_nothing(self):
        r = g.tick(dict(tasks={'x-f0': dict(gpu_gib=8, line='vision')}, attempts={'a': att('x-f0', 0.02, 1.0)}), ws=self.ws, now=self.now,
                   post=lambda *a, **k: self.posts.append(a), dump=lambda *a: 'x', dry=True)
        self.assertEqual(r['marked'], [g.fam_root('x-f0')])
        self.assertEqual(self.posts, [])
        self.assertFalse(os.path.exists(g.state_path(self.ws)))

    def test_fam_root_matches_perf_gate(self):
        from x_sched.gates import perf_gate
        for n in ('vision-stdoff-ret-physformer-f1-mcd-0-400-v14', 'exp-rsa-local-c24-rp-q314b-s0-n10-c4-v4', 'a-b-r2'):
            self.assertEqual(g.fam_root(n), perf_gate.fam_root(n))


class OverCores(Guard):
    """Avg CPU > 1.2x granted and >= 2 cores over -> alert line once per 60 min; covers GPU and CPU jobs; does not mark family."""
    def test_cpu_job_over_alerts_once(self):
        a = {'a': att('exp-cmp-d1f-c1eeg1x', None, 21.0, granted=16.0)}
        tasks = {'exp-cmp-d1f-c1eeg1x': dict(gpu_gib=0, line='sm')}
        r = self.tick(a, tasks=tasks)
        self.assertEqual(len(r['over']), 1)
        line, text, k = self.posts[0]
        self.assertEqual((line, k['kind']), ('sm', 'job'))
        self.assertIn('21.0 cores', text)
        self.assertEqual(r['marked'], [])
        self.tick(a, tasks=tasks, now=self.now + 1800)
        self.assertEqual(len(self.posts), 1)
        self.tick(a, tasks=tasks, now=self.now + 3700)
        self.assertEqual(len(self.posts), 2)
        self.assertNotIn('_over', json.dumps(g.load(self.ws)))   # Never written into idle-family file (perf_gate reads keys as family names)

    def test_within_margin_or_short_window_no_alert(self):
        tasks = {'x': dict(gpu_gib=0, line='sm')}
        self.tick({'a': att('x', None, 19.0, granted=16.0)}, tasks=tasks)          # 1.19x
        self.tick({'a': att('x', None, 3.0, granted=1.0)}, tasks=tasks)            # 3x and +2 cores -> alerts
        self.assertEqual(len(self.posts), 1)
        self.tick({'b': att('y', None, 40.0, granted=16.0, window=100)}, tasks={'y': dict(gpu_gib=0, line='sm')})
        self.assertEqual(len(self.posts), 1)


class CpuBoundAndCudaBloat(Guard):
    """Detect high-CPU / low-GPU workloads (including stacked-card upper bound) and per-card CUDA context bloat."""
    def test_stacked_card_cpu_bound_alerts_without_alone_busy(self):
        a = {'a1': dict(task='vision-rawpng-f0', slot='gpu-node-a/0', state='running', started_ts=self.now - 1800,
                        receipt=dict(gpu_busy_ratio=None, card_util_avg=0.14, card_util_window_s=1200, card_jobs=3,
                                     cpu_cores_avg=12.7, cpu_granted=16.0, cpu_window_s=1200))}
        r = self.tick(a, tasks={'vision-rawpng-f0': dict(gpu_gib=12, line='vision')})
        self.assertEqual(len(r['cpu_bound']), 1)
        self.assertEqual(r['marked'], [], 'alert only; do not write idle_families')
        self.assertEqual(g.load(self.ws), {})
        line, text, k = self.posts[0]
        self.assertEqual((line, k['kind']), ('vision', 'job'))
        self.assertIn('card busy avg 14.0%', text)
        self.assertIn('12.7/16 cores', text)
        # 60-min cooldown prevents duplicate alert
        self.tick(a, tasks={'vision-rawpng-f0': dict(gpu_gib=12, line='vision')}, now=self.now + 1800)
        self.assertEqual(len(self.posts), 1)

    def test_solo_cpu_bound_and_busy_gpu_not_triggered(self):
        # Single-card low-GPU / high-CPU (12.5% GPU, 15/16 cores) triggers cpu_bound
        a = {'a1': att('exp-rvl-c24', 0.125, 15.0, granted=16.0, window=1200, age=1800)}
        r = self.tick(a, tasks={'exp-rvl-c24': dict(gpu_gib=45, line='sm')})
        self.assertEqual(len(r['cpu_bound']), 1)
        # Healthy high-GPU job (65% GPU, 14/16 cores) does not false-trigger
        self.posts.clear()
        b = {'b1': dict(task='ok-train', slot='gpu-node-a/5', state='running', started_ts=self.now - 1800,
                        receipt=dict(card_util_avg=0.65, card_util_window_s=1200, card_jobs=2,
                                     cpu_cores_avg=14.0, cpu_granted=16.0, cpu_window_s=1200))}
        r2 = self.tick(b, tasks={'ok-train': dict(gpu_gib=20, line='sm')})
        self.assertEqual(r2['cpu_bound'], [])
        self.assertEqual(self.posts, [])

    def test_cuda_ctx_bloat_job_and_container_card_fallback(self):
        # 1. Exact per-job CUDA process count > 4 -> alert
        a = {'a1': dict(task='vision-rawpng-f0', slot='gpu-cluster/0', state='running', started_ts=self.now - 600,
                        receipt=dict(cuda_procs=16, card_jobs=1))}
        r = self.tick(a, tasks={'vision-rawpng-f0': dict(gpu_gib=12, line='vision')})
        self.assertEqual(len(r['cuda_bloat']), 1)
        self.assertIn('16 CUDA processes', self.posts[0][1])
        # 2. Container host fallback: 3 co-located jobs totaling 48 CUDA processes > 4*3=12 -> alert; 3 total does not alert
        self.posts.clear()
        b = {'b1': dict(task='vision-rawpng-f2', slot='gpu-node-a/0', state='running', started_ts=self.now - 600,
                        receipt=dict(card_own_procs=48, card_jobs=3))}
        r2 = self.tick(b, tasks={'vision-rawpng-f2': dict(gpu_gib=12, line='vision')})
        self.assertEqual(len(r2['cuda_bloat']), 1)
        self.assertIn('48 CUDA processes', self.posts[0][1])
        self.posts.clear()
        c = {'c1': dict(task='vision-clean-f0', slot='gpu-node-a/1', state='running', started_ts=self.now - 600,
                        receipt=dict(card_own_procs=3, card_jobs=3))}
        r3 = self.tick(c, tasks={'vision-clean-f0': dict(gpu_gib=12, line='vision')})
        self.assertEqual(r3['cuda_bloat'], [])
        self.assertEqual(self.posts, [])


class Round3FastGuardAndAutoHold(Guard):
    """4-min fast check + short-batch low-util detection + auto-holding pending siblings (never killing running) and resume."""
    def test_four_minute_fast_detection(self):
        a = att('vision-fast-f0', 0.04, 1.0, granted=8.0, window=190, age=250)
        a['receipt']['first_gpu_busy_ts'] = self.now - 240
        r = self.tick({'a1': a})
        self.assertEqual(r['marked'], [g.fam_root('vision-fast-f0')])
        self.assertEqual(len(self.posts), 1)

    def test_short_done_batch_idle_and_auto_hold_resume(self):
        holds = []
        hold_fn = lambda fam, act, **kw: holds.append((fam, act, kw)) or True
        tasks = {
            'vision-short-f0': dict(gpu_gib=8, line='vision', family='vision-short', state='done'),
            'vision-short-f1': dict(gpu_gib=8, line='vision', family='vision-short', state='done'),
            'vision-short-f2': dict(gpu_gib=8, line='vision', family='vision-short', state='done'),
            'vision-short-f3': dict(gpu_gib=8, line='vision', family='vision-short', state='pending'),
        }
        atts = {
            f'a{i}': dict(task=f'vision-short-f{i}', slot='gpu-node-a/0', state='done',
                          started_ts=self.now - 300, finished_ts=self.now - 120 + i,
                          receipt=dict(gpu_busy_ratio=0.11, cpu_cores_avg=1.2, cpu_granted=8.0, window_s=95))
            for i in range(3)
        }
        r = g.tick(dict(tasks=tasks, attempts=atts), ws=self.ws, now=self.now,
                   post=lambda line, text, **k: self.posts.append((line, text, k)),
                   dump=lambda *a: '', hold_fn=hold_fn)
        root = g.fam_root('vision-short-f0')
        self.assertEqual(r['short_idle'], [root])
        self.assertEqual(r['held'], ['vision-short'])
        self.assertEqual(holds[0][0], 'vision-short')
        self.assertEqual(holds[0][1], 'hold')
        self.assertEqual(holds[0][2].get('kind'), 'perf')
        # Re-running tick does not double-hold
        r2 = g.tick(dict(tasks=tasks, attempts=atts), ws=self.ws, now=self.now + 300,
                    post=lambda line, text, **k: self.posts.append((line, text, k)),
                    dump=lambda *a: '', hold_fn=hold_fn)
        self.assertEqual(r2['held'], [])
        # After family fix achieves >=50% busy -> auto-clear mark and resume queued siblings
        atts_good = {'g1': att('vision-short-f9', 0.72, 6.0, granted=8.0, window=200, age=300, now=self.now + 600)}
        tasks_good = {'vision-short-f9': dict(gpu_gib=8, line='vision', family='vision-short', state='running')}
        r3 = g.tick(dict(tasks=tasks_good, attempts=atts_good), ws=self.ws, now=self.now + 600,
                    post=lambda line, text, **k: self.posts.append((line, text, k)),
                    dump=lambda *a: '', hold_fn=hold_fn)
        self.assertEqual(r3['cleared'], [root])
        self.assertEqual(r3['resumed'], ['vision-short'])
        self.assertEqual(holds[-1][:2], ('vision-short', 'resume'))

    def test_single_bad_task_does_not_auto_hold(self):
        holds = []
        tasks = {
            'sm-solo-f0': dict(gpu_gib=12, line='sm', family='sm-solo', state='running'),
            'sm-solo-f1': dict(gpu_gib=12, line='sm', family='sm-solo', state='pending'),
        }
        atts = {'a0': att('sm-solo-f0', 0.05, 1.0, granted=8.0, window=200, age=300)}
        r = g.tick(dict(tasks=tasks, attempts=atts), ws=self.ws, now=self.now,
                   post=lambda *a, **k: self.posts.append(a), dump=lambda *a: '',
                   hold_fn=lambda *a, **k: holds.append(a) or True)
        self.assertEqual(r['held'], [])
        self.assertEqual(holds, [])


if __name__ == '__main__':
    unittest.main()
