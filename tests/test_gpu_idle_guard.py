"""Jobs that hold a GPU and do not use it: how they are found, marked and reported."""
import io
import json
import os
import subprocess
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

from support.home import new_folder

from x_sched import cli
from x_sched.client import hub_api
from x_sched.gates import gpu_idle_guard


def att(task, busy, cores, granted=16.0, window=900, age=1200, slot='gpu-node-a/0', now=None):
    now = now or time.time()
    return dict(task=task, slot=slot, state='running', started_ts=now - age,
                receipt=dict(gpu_busy_ratio=busy, cpu_cores_avg=cores, cpu_granted=granted, window_s=window))


class GuardCase(unittest.TestCase):
    def setUp(self):
        self.ws = new_folder(self)
        self.posts, self.dumps, self.log = [], [], []
        self.now = time.time()
        patch = mock.patch.object(gpu_idle_guard, '_log_op', self.log.append)
        patch.start()
        self.addCleanup(patch.stop)

    def tick(self, atts, tasks=None, now=None, hosts=None, **more):
        tasks = tasks or {a['task']: dict(gpu_gib=8, line='vision', card='c1') for a in atts.values()}
        return gpu_idle_guard.tick(dict(tasks=tasks, attempts=atts, hosts=hosts), ws=self.ws, now=now or self.now,
                      post=lambda line, text, **k: self.posts.append((line, text, k)),
                      dump=lambda slot, task: self.dumps.append((slot, task)) or 'Thread 1 (active)\n    restore_chunk (x.py:491)', **{'startup_stats': {}, **more})

    def recall(self, name):
        return gpu_idle_guard._read(gpu_idle_guard.state_path(self.ws, name))


class WhichJobsTests(GuardCase):
    def marks(self, change=None, hosts=None, others=None, **more):
        atts = {'a1': att('train-f0', 0.05, 1.0) | (change or {}), **(others or {})}
        return self.tick(atts, hosts=hosts, tasks={'train-f0': dict(gpu_gib=8, line='vision', family='train')}, **more)['marked']

    def test_only_jobs_that_run_on_a_node_that_reports(self):
        here, other = {'gpu-node-a': {}}, {'gpu-node-b': {}}
        for expected, *cases in ((['train'], {}, dict(hosts=here), dict(change=dict(host='gpu-node-b'), hosts=other)),
                                 ([], dict(change=dict(state='lost')), dict(change=dict(receipt=None)), dict(change=dict(draining=True)), dict(change=dict(stopping=True)),
                                  dict(hosts=other), dict(hosts={}), dict(hosts={'gpu-node-a': dict(stale=True)}), dict(change=dict(host='gpu-node-b'), hosts=here))):
            for case in cases:
                with self.subTest(case=case):
                    self.assertEqual(self.marks(**case), expected)
                    gpu_idle_guard.save({}, self.ws)

    def test_a_job_that_has_failed_for_lack_of_code(self):
        """Something is wrong with what was sent, and not with how the job uses the GPU."""
        failed = lambda reason, **more: {'a0': dict(task='train-f0', state='failed', reason=reason) | more}
        for expected, others in (([], failed('IMPORT_ERR: no module named x')), ([], failed('CODE_MISSING_FILE: a.py')), (['train'], failed('rc=1')), (['train'], failed(None)),
                                 (['train'], failed('IMPORT_ERR: x', task='other')), (['train'], failed('IMPORT_ERR: x', state='done'))):
            with self.subTest(others=others):
                self.assertEqual(self.marks(others=others), expected)
                gpu_idle_guard.save({}, self.ws)

    def test_how_long_the_family_usually_takes_to_start(self):
        stats = lambda seconds: {'families': {'train': dict(gpu_startup_s=dict(p90=seconds))}}
        self.assertEqual(self.marks(startup_stats=stats(1500)), [])
        self.assertEqual(self.marks(startup_stats=stats(1100)), ['train'])


class MemoryTests(GuardCase):
    """What the guard keeps in files from one round to the next."""

    def test_a_mark_has_the_last_five_jobs(self):
        for i in (0, 1, 2, 3, 4, 5, 5):
            self.tick({'a': att(f'train-f{i}', 0.05, 1.0)}, now=self.now + i)
        mark = gpu_idle_guard.load(self.ws)['train']
        self.assertEqual([seen['task'] for seen in mark['evidence']], [f'train-f{i}' for i in range(1, 6)])
        self.assertEqual((mark['line'], mark['card'], mark['first_ts'], mark['last_seen_ts']), ('vision', 'c1', round(self.now), round(self.now + 5)))
        self.assertEqual(len(self.log), 1)
        self.assertIn('Marked GPU family idle train: train-f0 @gpu-node-a/0 gpu_busy=0.05', self.log[0])

    def test_the_files_of_version_3_4(self):
        old = os.path.join(self.ws, '_xpool', 'perf')
        os.makedirs(old)
        gpu_idle_guard._write(os.path.join(old, 'perf_auto_holds.json'), {'train': dict(families=['train'])})
        for _ in range(2):
            self.tick({})
            self.assertEqual(self.recall('perf_auto_holds'), {'train': dict(families=['train'])}, 'it still knows which holds are its own')
            self.assertEqual(os.listdir(self.ws), ['guard'])

    def test_old_alerts_are_forgotten(self):
        jobs, tasks = {'a': att('train-f0', None, 21.0)}, {'train-f0': dict(gpu_gib=0, line='vision')}
        self.tick(jobs, tasks=tasks)
        self.tick({}, now=self.now + 7 * 86400 - 1)
        self.assertEqual(self.recall('cpu_over_alerts'), {'train': round(self.now)})
        self.tick({}, now=self.now + 7 * 86400 + 1)
        self.assertEqual(self.recall('cpu_over_alerts'), {})

    def test_a_dry_run_says_the_same_and_does_nothing(self):
        jobs = {f'a{i}': att(f'train-f{i}', 0.05, 1.0) for i in (0, 1)}
        tasks = {f'train-f{i}': dict(gpu_gib=8, line='vision', family='train', state='running' if i < 2 else 'pending') for i in range(3)}
        hold = mock.Mock()
        would = self.tick(jobs, tasks=tasks, dry=True, hold_fn=hold)
        self.assertEqual((self.posts, self.dumps, self.log, os.listdir(self.ws), hold.call_count), ([], [], [], [], 0))
        self.assertEqual(self.tick(jobs, tasks=tasks, hold_fn=hold), would)
        self.assertEqual((would['marked'], would['held']), (['train'], ['train']))
        good = {'a0': att('train-f0', 0.8, 6.0)}
        would = self.tick(good, tasks=tasks, dry=True, hold_fn=hold)
        self.assertEqual((would['cleared'], would['resumed'], hold.call_count, len(self.recall('perf_auto_holds'))), (['train'], ['train'], 1, 1))


class StorageTests(GuardCase):
    """A job that waits for storage is not idle by its own fault."""

    def stalls(self, *rounds, **receipt):
        """The alerts about `train-f0` after so many rounds."""
        self.posts.clear()
        job = att('train-f0', 0.0, 0.0)
        job['receipt'].update(receipt)
        for hosts in rounds:
            found = self.tick({'a': job}, hosts=hosts)
            self.assertEqual((found['marked'], found['held'], gpu_idle_guard.load(self.ws)), ([], [], {}))
        return [text for _, text, _ in self.posts]

    def test_twice_in_a_row(self):
        fine, slow = {'gpu-node-a': {}}, {'gpu-node-a': dict(io_health=dict(paused=True, stalled=True, mb_s=0.3, path='/nas', err='no answer within 6 s'))}
        self.assertEqual(self.stalls(slow), [])
        text, = self.stalls(slow, slow)
        self.assertIn('[IO_STALL] train-f0 (gpu-node-a/0, running 20m): host gpu-node-a shared-storage probe unhealthy (/nas: 0.3 MB/s, no answer within 6 s). GPU 0%', text)
        self.assertIn('IO stall excluded from idle mark for train: train-f0 @gpu-node-a/0', self.log[-1])
        self.assertEqual(self.stalls(slow), [], 'once an hour')
        os.remove(gpu_idle_guard.state_path(self.ws, 'io_stall_alerts'))
        hangs = dict(d_state_s=1100.0, d_state_streak_s=180.0, d_state_wchan='rpc_wait')
        self.assertEqual(self.stalls(fine, **hangs, log_age_s=10), [], 'it still writes to its log')
        text, = self.stalls(fine, fine, **hangs)
        self.assertIn(': process stuck in kernel D-state for 3.0m (wchan=rpc_wait). GPU 0%', text)
        os.remove(gpu_idle_guard.state_path(self.ws, 'io_stall_alerts'))
        text, = self.stalls(fine, fine, d_state_s=1100.0)
        self.assertIn(': kernel IO wait. GPU 0%', text)

    def test_nobody_to_tell(self):
        job = att('train-f0', 0.0, 0.0)
        job['receipt'].update(d_state_streak_s=500.0)
        for _ in range(2):
            found = self.tick({'a': job}, tasks={'train-f0': dict(gpu_gib=8)})
        self.assertEqual((found['io_stall'], self.posts), (['train'], []))


class GuardTests(GuardCase):
    def test_idle_job_marked_and_alerted_to_line_only(self):
        r = self.tick({'a~1': att('vision-stdoff-f1-mcd-0-400-v14', 0.039, 1.16)})
        root = gpu_idle_guard.fam_root('vision-stdoff-f1-mcd-0-400-v14')
        self.assertEqual(r['marked'], [root])
        self.assertEqual(len(self.posts), 1)
        line, text, k = self.posts[0]
        self.assertEqual((line, k['kind'], k['cooldown_min']), ('vision', 'job', 60))
        self.assertIn('restore_chunk', text)
        self.assertIn('3.9%', text)
        st = gpu_idle_guard.load(self.ws)
        self.assertEqual(st[root]['evidence'][0]['cores'], 1.16)

    def test_not_idle_cases(self):
        atts = {'a': att('exp-a1d', 0.46, 1.02),                 # Busy 46%: must not trigger
                'b': att('x-b', 0.05, 3.0),                        # Uses 3 cores: not single-core bottleneck
                'c': att('x-c', 0.05, 1.0, granted=4),             # Only granted 4 cores
                'd': att('x-d', 0.05, 1.0, window=100),            # Window too short (< 180s)
                'e': att('x-e', 0.05, 1.0, age=120)}               # Elapsed < 4 min (< 240s)
        self.tick(atts)
        self.assertEqual(self.posts, [])
        self.assertEqual(gpu_idle_guard.load(self.ws), {})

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
        self.assertEqual(len(gpu_idle_guard.load(self.ws)), 1)
        self.assertEqual(len(self.posts), 1)

    def test_auto_clear_when_family_runs_well(self):
        self.tick({'a': att('x-f0-v1', 0.02, 1.0)})
        root = gpu_idle_guard.fam_root('x-f0-v1')
        self.assertIn(root, gpu_idle_guard.load(self.ws))
        r = self.tick({'b': att('x-f0-v2', 0.71, 9.0)}, now=self.now + 600)
        self.assertEqual(r['cleared'], [root])
        self.assertNotIn(root, gpu_idle_guard.load(self.ws))

    def test_good_but_short_window_does_not_clear(self):
        self.tick({'a': att('x-f0-v1', 0.02, 1.0)})
        r = self.tick({'b': att('x-f0-v2', 0.9, 9.0, window=100)}, now=self.now + 600)
        self.assertEqual(r['cleared'], [])

    def test_dry_run_writes_nothing(self):
        r = gpu_idle_guard.tick(dict(tasks={'x-f0': dict(gpu_gib=8, line='vision')}, attempts={'a': att('x-f0', 0.02, 1.0)}), ws=self.ws, now=self.now,
                   post=lambda *a, **k: self.posts.append(a), dump=lambda *a: 'x', dry=True)
        self.assertEqual(r['marked'], [gpu_idle_guard.fam_root('x-f0')])
        self.assertEqual(self.posts, [])
        self.assertFalse(os.path.exists(gpu_idle_guard.state_path(self.ws)))


class CoresTests(GuardCase):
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
        self.assertNotIn('_over', json.dumps(gpu_idle_guard.load(self.ws)))   # Never written into idle-family file (perf_gate reads keys as family names)

    def test_within_margin_or_short_window_no_alert(self):
        tasks = {'x': dict(gpu_gib=0, line='sm')}
        self.tick({'a': att('x', None, 19.0, granted=16.0)}, tasks=tasks)          # 1.19x
        self.tick({'a': att('x', None, 3.0, granted=1.0)}, tasks=tasks)            # 3x and +2 cores -> alerts
        self.assertEqual(len(self.posts), 1)
        self.tick({'b': att('y', None, 40.0, granted=16.0, window=100)}, tasks={'y': dict(gpu_gib=0, line='sm')})
        self.assertEqual(len(self.posts), 1)


class CpuBoundTests(GuardCase):
    """Detect high-CPU / low-GPU workloads (including stacked-card upper bound) and per-card CUDA context bloat."""
    def test_stacked_card_cpu_bound_alerts_without_alone_busy(self):
        a = {'a1': dict(task='vision-rawpng-f0', slot='gpu-node-a/0', state='running', started_ts=self.now - 1800,
                        receipt=dict(gpu_busy_ratio=None, card_util_avg=0.14, card_util_window_s=1200, card_jobs=3,
                                     cpu_cores_avg=12.7, cpu_granted=16.0, cpu_window_s=1200))}
        r = self.tick(a, tasks={'vision-rawpng-f0': dict(gpu_gib=12, line='vision')})
        self.assertEqual(len(r['cpu_bound']), 1)
        self.assertEqual(r['marked'], [], 'alert only; do not write idle_families')
        self.assertEqual(gpu_idle_guard.load(self.ws), {})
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


class HoldTests(GuardCase):
    """4-min fast check + short-batch low-util detection + auto-holding pending siblings (never killing running) and resume."""
    def test_four_minute_fast_detection(self):
        a = att('vision-fast-f0', 0.04, 1.0, granted=8.0, window=190, age=250)
        a['receipt']['first_gpu_busy_ts'] = self.now - 240
        r = self.tick({'a1': a})
        self.assertEqual(r['marked'], [gpu_idle_guard.fam_root('vision-fast-f0')])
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
        r = gpu_idle_guard.tick(dict(tasks=tasks, attempts=atts), ws=self.ws, now=self.now,
                   post=lambda line, text, **k: self.posts.append((line, text, k)),
                   dump=lambda *a: '', hold_fn=hold_fn)
        root = gpu_idle_guard.fam_root('vision-short-f0')
        self.assertEqual(r['short_idle'], [root])
        self.assertEqual(r['held'], ['vision-short'])
        self.assertEqual(holds[0][0], 'vision-short')
        self.assertEqual(holds[0][1], 'hold')
        self.assertEqual(holds[0][2].get('kind'), 'perf')
        # Re-running tick does not double-hold
        r2 = gpu_idle_guard.tick(dict(tasks=tasks, attempts=atts), ws=self.ws, now=self.now + 300,
                    post=lambda line, text, **k: self.posts.append((line, text, k)),
                    dump=lambda *a: '', hold_fn=hold_fn)
        self.assertEqual(r2['held'], [])
        # After family fix achieves >=50% busy -> auto-clear mark and resume queued siblings
        atts_good = {'g1': att('vision-short-f9', 0.72, 6.0, granted=8.0, window=200, age=300, now=self.now + 600)}
        tasks_good = {'vision-short-f9': dict(gpu_gib=8, line='vision', family='vision-short', state='running')}
        r3 = gpu_idle_guard.tick(dict(tasks=tasks_good, attempts=atts_good), ws=self.ws, now=self.now + 600,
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
        r = gpu_idle_guard.tick(dict(tasks=tasks, attempts=atts), ws=self.ws, now=self.now,
                   post=lambda *a, **k: self.posts.append(a), dump=lambda *a: '',
                   hold_fn=lambda *a, **k: holds.append(a) or True)
        self.assertEqual(r['held'], [])
        self.assertEqual(holds, [])

    def queue(self, *running, pending=({},), **more):
        """One round with these jobs of the family `train`, and with jobs that wait. Returns what it held and what it told."""
        self.posts.clear()
        tasks = {f'train-f{i}': dict(gpu_gib=8, line='vision', family='train', state='running') for i in range(len(running))}
        tasks.update({f'train-s{i}': dict(gpu_gib=8, line='vision', family='train', state='pending') | change for i, change in enumerate(pending)})
        atts = {f'a{i}': att(f'train-f{i}', 0.05, 1.0) for i in range(len(running))}
        for job, receipt in zip(atts.values(), running):
            job['receipt'].update(receipt)
        found = self.tick(atts, tasks=tasks, **more)
        return found, [text for _, text, _ in self.posts if text.startswith('[AUTO_HOLD]')]

    def test_why_it_holds(self):
        many, waits = dict(cuda_procs=8, cpu_cores_avg=3.0), dict(cpu_cores_avg=12.0)
        found, (text,) = self.queue({}, many, waits, hold_fn=mock.Mock(return_value=True))
        self.assertEqual((found['held'], found['cuda_bloat'], found['cpu_bound']), (['train'], ['train'], ['train']))
        self.assertIn('family train has 3 distinct severely inefficient GPU jobs (cpu_bound(5%), cuda_bloat(8), idle(5%)). Held pending siblings in train.', text)
        held = self.recall('perf_auto_holds')['train']
        self.assertEqual((held['families'], held['lines'], held['since']), (['train'], {'train': 'vision'}, round(self.now)))
        self.assertEqual(held['reasons'], ['cpu_bound(5%)', 'cuda_bloat(8)', 'idle(5%)'])
        self.assertIn('Auto-held pending siblings for train', self.log[-1])

    def test_when_it_does_not_hold(self):
        hold = mock.Mock(return_value=False)
        self.assertEqual(self.queue({}, {}, hold_fn=hold)[0]['held'], [], 'somebody else holds it already')
        self.assertEqual(hold.call_count, 1)
        for running, pending in ((({},), ({},)), (({}, {}), ()), (({}, dict(gpu_busy_ratio=0.9)), ({},)), (({}, {}), ({}, dict(line='audio')))):
            with self.subTest(running=running, pending=pending):
                self.assertEqual(self.queue(*running, pending=pending, hold_fn=hold)[0]['held'], [])
        self.assertEqual(hold.call_count, 1)

    def test_what_it_resumes(self):
        """Only its own holds: None says that the hold is not the guard's any more."""
        for answer, still in ((True, {}), (None, {}), (False, {'train'})):
            with self.subTest(answer=answer):
                self.queue({}, {}, hold_fn=mock.Mock(return_value=True))
                found, _ = self.queue(dict(gpu_busy_ratio=0.9), hold_fn=mock.Mock(return_value=answer))
                self.assertEqual((found['resumed'], set(self.recall('perf_auto_holds'))), (['train'] if answer else [], set(still)))
        gpu_idle_guard._write(gpu_idle_guard.state_path(self.ws, 'perf_auto_holds'), {'train': dict(families=['train', 'train-old'])})        # from version 3.3
        self.assertEqual(self.queue(dict(gpu_busy_ratio=0.9), hold_fn=mock.Mock(return_value=True))[0]['resumed'], ['train', 'train-old'])
        gpu_idle_guard._write(gpu_idle_guard.state_path(self.ws, 'perf_auto_holds'), {'train': dict(families=['second'])})
        tasks = {f'train-f{i}': dict(gpu_gib=8, line='vision', family=family, state='running') for i, family in enumerate(('first', 'second'))}
        self.tick({name: att(name, 0.9, 1.0) for name in tasks}, tasks=tasks, hold_fn=mock.Mock(return_value=True))
        self.assertIn('Auto-resumed second (train-f1 busy 90.0%)', self.log[-1], 'a job of that family')


class CommandTests(GuardCase):
    """x-sched guard"""

    def setUp(self):
        super().setUp()
        env = mock.patch.dict(os.environ, XK_STATE_DIR=self.ws)
        env.start()
        self.addCleanup(env.stop)

    def guard(self, *args):
        """(exit code, what it printed)"""
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = cli.main(['guard', *args])
        return code, out.getvalue().strip()

    def test_the_marks(self):
        marks = {'train': dict(line='vision', evidence=[]), 'eval': dict(line='audio', evidence=[])}
        gpu_idle_guard.save(marks)
        self.assertEqual(json.loads(self.guard('list')[1]), marks)
        self.assertEqual([self.guard('clear', name, '--dry-run') for name in ('train', 'other')], [(0, 'would clear'), (0, 'not marked')])
        with gpu_idle_guard._writer(None):
            self.assertEqual(self.guard('clear', 'train'), (1, 'guard busy'))
        self.assertEqual((gpu_idle_guard.load(), self.log), (marks, []))
        self.assertEqual([self.guard('clear', 'train') for _ in range(2)], [(0, 'cleared'), (0, 'not marked')])
        self.assertEqual(set(gpu_idle_guard.load()), {'eval'})
        self.assertIn('for train', self.log[0])

    def test_one_round(self):
        snap = dict(tasks={'train-f0': dict(gpu_gib=8, line='vision')}, attempts={'a': att('train-f0', 0.05, 1.0)})
        with mock.patch.object(hub_api, 'get', return_value=snap) as get, mock.patch.object(gpu_idle_guard, 'pyspy_dump', return_value=''), mock.patch.object(gpu_idle_guard.hooks, 'notify') as notify:
            for args, known in ((['--dry-run'], {}), ([], {'train'}), (['tick'], {'train'})):
                code, said = self.guard(*args)
                self.assertEqual((code, set(gpu_idle_guard.load())), (0, set(known)))
            get.assert_called_with('/v1/snapshot')
        self.assertEqual(json.loads(said)['marked'], [])
        self.assertEqual(notify.call_args.args[0], 'job')
        self.assertEqual(notify.call_count, 1)


class HubTests(unittest.TestCase):
    """How the guard asks the Hub to hold or resume a family."""

    def ask(self, action, hold, answer=None):
        """(what it returns, the request that changes something)"""
        sent = []

        def post(path, body, actor):
            self.assertEqual((path, actor), ('/v1/family', 'gpu_idle_guard'))
            if body['action'] == 'list':
                return {'holds': {'train': hold} if hold else {}}
            sent.append(body)
            if isinstance(answer, Exception):
                raise answer
            return answer
        with mock.patch.object(hub_api, 'post', post):
            return gpu_idle_guard._hub_family('train', action, reason='gpu_idle_guard: idle' if action == 'hold' else None, kind='perf' if action == 'hold' else None), sent

    def test_it_names_the_hold_that_it_has_seen(self):
        """So that the Hub can refuse if somebody else has changed it since."""
        own = dict(kind='perf', reason='gpu_idle_guard: idle')
        self.assertEqual(self.ask('hold', None, dict(held=True)), (True, [dict(family='train', action='hold', expected=dict(hold=None), **own)]))
        self.assertEqual(self.ask('resume', own, dict(resumed=True)), (True, [dict(family='train', action='resume', expected=dict(hold=own))]))
        for answer in (dict(held=False, conflict=True), {}, OSError('the Hub is away')):
            self.assertIs(self.ask('hold', None, answer)[0], False)

    def test_holds_of_others(self):
        for hold in (dict(kind='perf', reason='by hand'), dict(kind='import', reason='gpu_idle_guard: idle'), dict(kind='perf')):
            self.assertEqual(self.ask('hold', hold), (False, []))
            self.assertEqual(self.ask('resume', hold), (None, []))
        self.assertEqual(self.ask('resume', None), (None, []))


class StackTests(unittest.TestCase):
    def dump(self, slot, said):
        """(what py-spy says about `train-f0`, the command)"""
        with mock.patch.object(gpu_idle_guard.subprocess, 'run', side_effect=[said] if isinstance(said, Exception) else None, return_value=SimpleNamespace(stdout=said)) as run, \
                mock.patch.object(gpu_idle_guard.cluster_json, 'ssh_aliases', return_value={'box': None, 'gpu01': 'lab-gpu01'}):
            return gpu_idle_guard.pyspy_dump(slot, 'train-f0'), run.call_args.args[0]

    def test_here_and_on_another_machine(self):
        said = 'Process 7: python train.py\nPython v3.12\n\nThread 1 (active)\n' + '    step (train.py:9)\n' * 30
        lines, command = self.dump('box/0', said)
        self.assertEqual(lines.splitlines(), ['Thread 1 (active)', *['    step (train.py:9)'] * 19])
        self.assertEqual(command[:2], ['bash', '-c'])
        self.assertIn('XK_TASK=train-f0', command[2])
        self.assertEqual(subprocess.run(['bash', '-n', '-c', command[2]]).returncode, 0)
        for slot, host in (('gpu01/3', 'lab-gpu01'), ('gpu02/0', 'gpu02')):
            command = self.dump(slot, '')[1]
            self.assertEqual((command[0], host in command), ('ssh', True))

    @unittest.skipUnless(os.path.isdir('/proc/self'), 'only Linux has /proc')
    def test_it_asks_about_the_busiest_process_of_the_job(self):
        folder = new_folder(self)
        with open(os.path.join(folder, 'py-spy'), 'w') as script:
            script.write('#!/bin/sh\necho "$@"\n')
        os.chmod(script.name, 0o755)
        pids = []
        for task, command in (('train-f0', 'sleep 60'), ('train-f0', 'while :; do :; done'), ('train-f01', 'while :; do :; done')):
            process = subprocess.Popen(['bash', '-c', command], env={**os.environ, 'XK_TASK': task, 'XK_ATTEMPT': task + '~1'})
            self.addCleanup(process.wait)
            self.addCleanup(process.kill)
            pids.append(process.pid)
        time.sleep(1)
        with mock.patch.dict(os.environ, PATH=f'{folder}:{os.environ["PATH"]}'), mock.patch.object(gpu_idle_guard.cluster_json, 'ssh_aliases', return_value={'box': None}):
            self.assertEqual(gpu_idle_guard.pyspy_dump('box/0', 'train-f0'), f'dump --pid {pids[1]}')

    def test_it_does_not_answer(self):
        for error in (OSError('no ssh'), subprocess.TimeoutExpired('ssh', 40)):
            self.assertEqual(self.dump('box/0', error)[0], '')
