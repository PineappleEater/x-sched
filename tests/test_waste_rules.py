"""What counts as a waste of a GPU or of CPU cores."""
import unittest

from x_sched.gates.waste_rules import Usage, gpu_load, short_idle_batches, startup_s

NOW = 100_000.0


class Case(unittest.TestCase):
    def use(self, age=1200, startup=0, task=None, attempt=None, **receipt):
        """A job with a GPU of 16 GiB that has run for 20 minutes. Its GPU was busy for 10% of the last 15, and it used one of its 8 CPU cores."""
        receipt = dict(gpu_busy_ratio=0.1, window_s=900, cpu_cores_avg=1.0, cpu_granted=8.0) | receipt
        return Usage(dict(task='train-s0', state='running', started_ts=NOW - age, receipt=receipt) | (attempt or {}), dict(gpu_gib=16.0) | (task or {}), NOW, startup)

    def check(self, cases, answer):
        for expected, *changes in cases:
            for change in changes:
                with self.subTest(change):
                    self.assertEqual(answer(self.use(**change)), expected)


class VerdictTests(Case):
    def check_verdicts(self, *cases):
        self.check(cases, lambda use: use.verdict())

    def test_how_busy_it_was(self):
        self.check_verdicts(
            ('idle', {}, dict(steady_window_s=300), dict(steady_gpu_busy_ratio=0.9), dict(gpu_busy_ratio=0.149), dict(cpu_cores_avg=1.9), dict(window_s=180), dict(age=240), dict(cpu_granted=None, attempt=dict(booked=dict(cpu=8)))),
            (None, dict(gpu_busy_ratio=0.15), dict(gpu_busy_ratio=0.49), dict(cpu_cores_avg=2.0), dict(cpu_cores_avg=None), dict(cpu_granted=7.9), dict(cpu_granted=None), dict(age=239),
             dict(window_s=179), dict(steady_gpu_busy_ratio=0.0, steady_window_s=180, gpu_busy_ratio=None, window_s=None, cpu_window_s=179), dict(cpu_window_s=179), dict(task=dict(gpu_gib=0)), dict(attempt=dict(started_ts=None))),
            ('good', dict(gpu_busy_ratio=0.5), dict(gpu_busy_ratio=0.5, age=180)))

    def test_lately_counts_if_it_was_idle_at_first(self):
        samples = lambda *busy: dict(attempt=dict(samples=dict(sm=busy)))
        self.check_verdicts(('good', dict(recent_gpu_busy_p50=0.5), samples(0, 0, 0, 0.5, 0.6), dict(steady_gpu_busy_ratio=0.6, steady_window_s=180)),
                            (None, dict(recent_gpu_busy_p50=0.15), dict(recent_gpu_busy_p50=1.1), samples(0, 0, 0.4, 0.4)),
                            ('idle', dict(recent_gpu_busy_p50=0.14), samples(0, 0.7, 0.8), samples(0.9, 0.9, 0, 0, 0), dict(steady_gpu_busy_ratio=0.6, steady_window_s=179), samples(0.9, 0.9, 0.9)))
        for change, busy in ((dict(gpu_busy_ratio=0.7, recent_gpu_busy_p50=0.9), 0.7), (dict(recent_gpu_busy_p50=0.9), 0.9)):
            self.assertEqual(self.use(**change).good_load(), busy)

    def test_a_gpu_that_others_use_too(self):
        self.check_verdicts((None, dict(gpu_busy_status='unknown_colocated'), dict(vram_unattributed=True), dict(gpu_busy_attributable=False), dict(samples=0), dict(gpu_busy_ratio=1.01), dict(window_s=float('inf'))),
                            ('idle', dict(gpu_busy_status='measured', samples=5)))
        self.assertEqual(gpu_load(dict(gpu_busy_ratio=0.2, window_s=30), 30), (0.2, 30))

    def test_before_it_uses_the_gpu(self):
        self.check_verdicts((None, dict(startup_activity=True), dict(startup=1201), dict(cuda_active_ts=NOW - 179), dict(vram_peak_gib=1.4, age=899)),
                            ('idle', dict(startup=1200), dict(startup_activity=True, first_gpu_busy_ts=5), dict(startup=1201, first_gpu_busy_ts=5), dict(cuda_active_ts=NOW - 180), dict(vram_peak_gib=1.4, age=900),
                             dict(vram_peak_gib=1.5, age=899), dict(vram_peak_gib=1.4, age=899, task=dict(gpu_gib=3.9))))
        self.assertEqual([startup_s(stats) for stats in ({}, dict(gpu_startup_s=dict(p90=100)), dict(gpu_startup_s=dict(p90=2000)), dict(gpu_startup_s=dict(p90=None)))], [600, 240, 2000, 600])

    def test_while_a_model_loads(self):
        young, ready = dict(window_s=599), dict(window_s=599, health_ready=True, rate_per_s=2.0)
        for task in (dict(kind='llm-serve'), dict(requires_cap=['vllm']), dict(family='qwen-chat'), dict(card='llama'), dict(gpu_gib=24, kind='LLM-serve')):
            self.check_verdicts((None, dict(young, task=task), dict(ready, rate_per_s=0.0, task=task), dict(age=899, task=task)), ('idle', dict(task=task, window_s=600), dict(ready, task=task)))
        self.check_verdicts((None, dict(ready, task=dict(family='qwen', gpu_gib=24), vram_peak_gib=8.3), dict(age=899, task=dict(gpu_gib=24), vram_peak_gib=8.3), dict(age=899, health_ready=False),
                             dict(age=899, halving=dict(health_ready=False)), dict(age=899, halving=dict(stage='Warmup'))),
                            ('idle', dict(ready, task=dict(family='qwen', gpu_gib=24), vram_peak_gib=8.4), dict(age=899, task=dict(gpu_gib=24), vram_peak_gib=8.4), dict(age=899, task=dict(gpu_gib=19), vram_peak_gib=1.6),
                             dict(age=900, window_s=599, task=dict(gpu_gib=24), vram_peak_gib=8.3), dict(age=900, window_s=599, health_ready=False), dict(window_s=599, halving=dict(stage='loading')), dict(window_s=599, halving=dict(health_ready=True), rate_per_s=1.0, task=dict(family='qwen'))))


class CpuTests(Case):
    def test_more_cores_than_it_has(self):
        self.check(((True, dict(cpu_cores_avg=12.0), dict(cpu_cores_avg=10.0), dict(cpu_cores_avg=12.0, window_s=10, cpu_window_s=180)),
                    (False, {}, dict(cpu_cores_avg=9.9), dict(cpu_cores_avg=19.2, cpu_granted=16.0), dict(cpu_cores_avg=None), dict(cpu_cores_avg=12.0, cpu_granted=None), dict(cpu_cores_avg=12.0, age=239),
                     dict(cpu_cores_avg=12.0, window_s=179), dict(cpu_cores_avg=12.0, cpu_window_s=179))), lambda use: use.too_many_cores())

    def test_a_gpu_that_waits_for_the_cpu(self):
        busy, alone = dict(gpu_busy_ratio=0.2, cpu_cores_avg=5.7), dict(util=0.2, stacked=False, card_jobs=1, window_s=900)
        card = dict(busy, gpu_busy_ratio=None, card_util_avg=0.1, card_util_window_s=300)
        self.check(((alone, busy, dict(busy, recent_gpu_busy_p50=0.24), dict(busy, steady_gpu_busy_ratio=0.05, steady_window_s=179)), (dict(alone, card_jobs=2), dict(busy, card_jobs=2)), (dict(alone, util=0.05, window_s=200), dict(busy, steady_gpu_busy_ratio=0.05, steady_window_s=200)),
                    (dict(util=0.1, stacked=False, card_jobs=1, window_s=300), card), (dict(util=0.1, stacked=True, card_jobs=2, window_s=300), dict(card, card_jobs=2)),
                    (None, {}, dict(busy, gpu_busy_ratio=0.25), dict(busy, cpu_cores_avg=5.5), dict(busy, cpu_cores_avg=3.9, cpu_granted=4.0), dict(busy, cpu_cores_avg=None), dict(busy, cpu_granted=None), dict(busy, age=239),
                     dict(busy, window_s=179), dict(busy, cpu_window_s=179), dict(busy, recent_gpu_busy_p50=0.25), dict(busy, recent_card_util_p50=0.25), dict(busy, startup_activity=True),
                     dict(busy, vram_peak_gib=1.0, age=600), dict(busy, task=dict(family='qwen'), window_s=300))), lambda use: use.waits_for_cpu())

    def test_many_processes_on_a_gpu(self):
        own, all_jobs = dict(cuda_procs=5), dict(card_own_procs=9, card_jobs=2)
        self.check(((dict(scope='job', procs=5, card_jobs=1, limit=4), own, dict(own, age=120)), (dict(scope='card', procs=9, card_jobs=2, limit=8), all_jobs, dict(all_jobs, cuda_procs=4)),
                    (None, {}, dict(cuda_procs=4), dict(own, age=119), dict(card_own_procs=8, card_jobs=2), dict(card_own_procs=4))), lambda use: use.many_cuda_processes())
        eight = dict(cuda_procs=8, gpu_busy_ratio=0.2)
        self.check(((True, eight, dict(eight, age=240)), (False, dict(eight, cuda_procs=7), dict(eight, gpu_busy_ratio=0.25), dict(eight, age=239), dict(eight, gpu_busy_ratio=None), dict(eight, startup_activity=True),
                                                         dict(eight, vram_peak_gib=1.0, age=600), dict(eight, window_s=300, task=dict(family='qwen')), dict(card_own_procs=16))),
                   lambda use: use.processes_slow_it_down(use.many_cuda_processes()))


class StorageTests(Case):
    def test_a_process_that_hangs(self):
        hung = lambda **more: dict(d_zombies=[dict(kind='d_state', job='train-s0', age_s=130, wchan='rpc_wait') | more])
        for seen, change, minutes in (({}, dict(d_state_streak_s=120), 120), ({}, dict(d_state_s=315), 0), ({}, dict(d_state_s=120, window_s=0), 0), (hung(), dict(d_state_streak_s=100), 130),
                                      ({}, {}, None), ({}, dict(d_state_streak_s=119), None), ({}, dict(d_state_s=314), None), ({}, dict(d_state_s=119, window_s=0), None), (hung(kind='zombie'), {}, None),
                                      (hung(job='other'), {}, None), (hung(age_s=100), {}, None), (hung(), dict(gpu_busy_ratio=0.5), None), (hung(), dict(attempt=dict(reason='IMPORT_ERR: no module x')), None)):
            with self.subTest(change, seen=seen):
                found = self.use(**change).waits_for_storage('gpu01', seen)
                self.assertEqual(found and found['d_state_streak_s'], minutes)
        self.assertEqual(self.use(d_state_wchan='nfs_wait').waits_for_storage('gpu01', hung())['wchan'], 'nfs_wait')
        self.assertEqual(self.use().waits_for_storage('gpu01', hung()), dict(host='gpu01', d_state_streak_s=130, wchan='rpc_wait', host_io_stalled=False, io_mb_s=None, io_path='', io_err=''))

    def test_shared_storage_that_does_not_answer(self):
        slow = dict(io_health=dict(stalled=True, mb_s=0.5, path='/nas', err='timeout'))
        found = dict(host='gpu01', d_state_streak_s=0, wchan='', host_io_stalled=True, io_mb_s=0.5, io_path='/nas', io_err='timeout')
        for seen, change, expected in ((slow, {}, found), (dict(io_health=dict(paused=True)), {}, dict(found, io_mb_s=None, io_path='', io_err='')), (dict(shared_io_pause=dict(mb_s=1.0, path='/s')), {}, dict(found, io_mb_s=1.0, io_path='/s', io_err='')),
                                       (slow, dict(gpu_busy_ratio=0.15), None), (slow, dict(gpu_busy_ratio=None), None), (slow, dict(cpu_cores_avg=2.0), None), (dict(io_health=dict(mb_s=900)), {}, None)):
            with self.subTest(change, seen=seen):
                self.assertEqual(self.use(**change).waits_for_storage('gpu01', seen), expected)

    def test_news_from_the_job(self):
        self.check(((True, dict(log_age_s=599), dict(progress_age_s=599, log_age_s=9999), dict(attempt=dict(ckpt_ts=NOW - 599))),
                    (False, {}, dict(log_age_s=600, progress_age_s=None), dict(attempt=dict(ckpt_ts=NOW - 600)), dict(attempt=dict(ckpt_ts=0)))), lambda use: use.has_news())


class ShortJobTests(Case):
    def batch(self, *busy, **change):
        """Jobs of one family that took two minutes and ended one after the other, the last one a minute ago."""
        end = lambda i: NOW - 60 - 10 * (len(busy) - 1 - i)
        attempts = {i: dict(task=f'try-s{i}', slot='gpu01/0', state='done', started_ts=end(i) - 120, finished_ts=end(i),
                            receipt=dict(gpu_busy_ratio=b, window_s=90, cpu_cores_avg=1.0, cpu_granted=8.0)) for i, b in enumerate(busy)}
        for key, value in change.items():
            (attempts[0] if key in attempts[0] else attempts[0]['receipt'])[key] = value
        return attempts

    def test_three_jobs_that_hardly_used_the_gpu(self):
        tasks = {f'try-s{i}': dict(gpu_gib=8, line='vision', card='c', family='try') for i in range(4)}
        found = short_idle_batches(self.batch(0.1, 0.2, 0.3), tasks, NOW)['try']
        self.assertEqual((round(found['avg_busy'], 3), found['n'], [row['task'] for row in found['rows']]), (0.2, 3, ['try-s0', 'try-s1', 'try-s2']))
        self.assertEqual(found['rows'][-1], dict(task='try-s2', slot='gpu01/0', busy=0.3, cores=1.0, granted=8.0, window_s=90, fin=NOW - 60, line='vision', card='c', family='try'))
        for attempts in (self.batch(0.1, 0.1), self.batch(0.25, 0.25, 0.25), self.batch(0.1, 0.1, 0.5), self.batch(0.1, 0.1, 0.1, state='failed'), self.batch(0.1, 0.1, 0.1, started_ts=NOW - 4000, finished_ts=NOW - 3601),
                         self.batch(0.1, 0.1, 0.1, finished_ts=NOW + 1), self.batch(0.1, 0.1, 0.1, window_s=29), self.batch(0.1, 0.1, 0.1, started_ts=NOW), self.batch(0.1, 0.1, 0.1, startup_activity=True),
                         self.batch(0.1, 0.1, 0.1, health_ready=False), self.batch(0.1, 0.1, 0.1, d_state_s=60), self.batch(0.1, 0.1, 0.1, d_state_streak_s=120), self.batch(0.1, 0.1, 0.1, task='try-s1')):
            self.assertEqual(short_idle_batches(attempts, tasks, NOW), {})
        self.assertEqual(short_idle_batches(self.batch(0.1, 0.1, 0.1), {}, NOW), {}, 'they had no GPU')

    def test_only_the_last_run_of_a_job_counts(self):
        tasks = {f'try-s{i}': dict(gpu_gib=8) for i in range(4)}
        again = self.batch(0.4, 0.1, 0.1, 0.1, task='try-s1')
        for attempts in (again, dict(reversed(again.items()))):
            found = short_idle_batches(attempts, tasks, NOW)['try']
            self.assertEqual((found['n'], round(found['avg_busy'], 3)), (3, 0.1))

    def test_a_job_that_the_hub_has_forgotten(self):
        attempts = {i: dict(attempt, line='audio', family='try-old') for i, attempt in self.batch(0.1, 0.1, 0.1).items()}
        last = short_idle_batches(attempts, {f'try-s{i}': dict(gpu_gib=8) for i in range(3)}, NOW)['try']['rows'][-1]
        self.assertEqual((last['line'], last['card'], last['family']), ('audio', '', 'try-old'))
