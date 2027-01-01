"""How well the GPUs were used: `x-sched audit`."""
import json
import os
import time
import unittest
from pathlib import Path
from unittest import mock

from support.cluster import run_cli
from support.home import new_folder

from x_sched.gates import audit
from x_sched.kernel.schema import DB, Attempt, Req, Task

HOUR, DAY = 3600, 86400


class AuditCase(unittest.TestCase):
    def setUp(self):
        self.folder, self.now = Path(new_folder(self)), time.time()
        self.path = str(self.folder / 'hub.db')
        self.db = DB(self.path)
        self.addCleanup(self.db.con.close)

    def ran(self, name, *, ago=20.0, hours=1.0, state='done', gpus=1, gib=16.0, line='vision', host='gpu01', reason='', resumable=False, hdr=None, runs=1, **receipt):
        """A job started `ago` hours before now and ran for `hours`."""
        req, begin = Req(gib, 0, 8, 8, gpus), self.now - ago * HOUR
        self.db.put_task(Task(id=name, line=line, req=req, resumable=resumable, state='done', finished_ts=begin + hours * HOUR, hdr=hdr or {}))
        for n in range(runs):
            slots = [f'{host}/{i}' for i in range(gpus)] if gib else [f'{host}/cpu']
            ended = None if state == 'running' else begin + hours * HOUR
            self.db.put_attempt(Attempt(f'{name}~{n + 1}', name, host, slots[0], '0', req, state, begin, begin, ended, 0, reason, receipt=receipt, slots=slots))
        self.db.commit()

    def report(self, **options):
        return audit.audit_db(self.path, now=self.now, **options)

    def family(self, name):
        return next(row for row in self.report()['top_gpu'] if row['family'] == name)


class HoursTests(AuditCase):
    """One job ran for an hour today and kept its GPU busy for 80% of it. Three days ago another one lost two hours, because it could not use its GPU,
    and was stopped after an hour for a more urgent one, which cost nothing: it goes on from its checkpoint. The Hub has moved that job to the archive."""

    def setUp(self):
        super().setUp()
        self.ran('train-old-s0', ago=72, hours=2, state='preempted', reason='acquire failed: card not booked', resumable=True, host='gpu02', hdr=dict(kind='eval'))
        self.db.put_attempt(Attempt('train-old-s0~2', 'train-old-s0', 'gpu02', 'gpu02/0', '0', Req(16, 0, 8, 8), 'preempted', self.now - 70 * HOUR, self.now - 70 * HOUR,
                                    self.now - 69 * HOUR, None, 'preempt for high prio', slots=['gpu02/0']))
        self.db.archive(self.now)
        archive, = (self.folder / 'archive').iterdir()
        with archive.open('a') as rows:
            rows.write('{"kind": "item", "task": "train-old-s0", "i": 0, "state": "done"}\n{"kind": "attempt", "id": "train-o')        # an array has these, and the disk was full
        self.ran('train-hot-s0', ago=1.1, gpu_busy_ratio=0.8, cpu_cores_avg=1.0, cpu_granted=16.0)

    def test_hours(self):
        found = self.report()
        self.assertEqual({key: found[f'tot_{key}'] for key in ('gpu_h', 'wasted_gpu_h', 'preempt_ckpt_gpu_h', 'eff_gpu_h')}, dict(gpu_h=4.0, wasted_gpu_h=2.0, preempt_ckpt_gpu_h=1.0, eff_gpu_h=0.8))
        self.assertEqual((found['archived_loaded'], found['span_days'], self.family('train-old')['kind']), (2, 3.0, 'eval'))

    def test_the_report(self):
        out = self.folder / 'report'
        for _ in range(2):        # a second one on the same day replaces the first
            code, said, _ = run_cli(['audit', '--db', self.path, '--out-dir', str(out)])
        answer = json.loads(said)
        self.assertEqual((code, answer['tot_gpu_h'], answer['tot_waste_pct']), (0, 4.0, 50.0))
        text = Path(answer['md']).read_text()
        for line in ('- **Total GPU-hours**: `4.0 GPU\u00b7h`', '- **Recoverable GPU-hours to reach 70% target**: `1.6 GPU\u00b7h`', '| `vision` | 4.0 | 2.0 (50.0%) | 0.8 (20.0%) | 0.0 |',
                     '| `gpu02` | 2 | 0 | 0 | 0 (0 / 0 / 0) | `0.000` | 0 (`0.000`) |', '| 1 | `vision` | `train-old` | 3.0 | 16.7% | **1.6** | \u2014 / \u2014 / \u2014/16.0G | `E3_FAILURE_WASTE` |',
                     '| 2 | `vision` | `train-hot` | ? | 1.0 (25.0%) | 0.0% | 0.80 | 1.0/16 | \u2014 | 1 (1/0/0/0) | `\u2014` |'):
            self.assertIn(line, text.splitlines())
        self.assertEqual(json.loads(Path(answer['md']).with_suffix('.json').read_text())['tot_gpu_h'], 4.0)
        self.assertEqual([row.split('\t')[2] for row in Path(answer['trend']).read_text().splitlines()], ['tot_gpu_h', '4.0'])
        self.assertEqual(run_cli(['audit', '--db', self.path, '--out-dir', str(out), '--stdout'])[1].strip(), text.strip())

    def test_where_the_database_is(self):
        moved = self.folder / 'a #1?%20' / 'hub.db'
        moved.parent.mkdir()
        self.db.con.close()
        os.rename(self.path, moved)
        with mock.patch.dict(os.environ, XK_STATE_DIR=str(moved.parent)):
            self.assertEqual(json.loads(run_cli(['audit'])[1])['tot_gpu_h'], 1.0)
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()), ['a #1?%20', 'archive'], 'nothing else was made')
        with self.assertRaisesRegex(SystemExit, 'There is no database of the Hub at .*/hub.db. Run x-sched audit on the machine where the Hub runs'):
            self.report()


class WhatCountsTests(AuditCase):
    def test_every_gpu_and_only_the_last_days(self):
        self.ran('four', hours=2, gpus=4, gpu_busy_ratio=0.5)
        self.ran('long', ago=10 * 24, hours=5 * 24)
        self.ran('before', ago=9 * 24, hours=24)
        self.ran('now', ago=3, state='running')
        found = self.report()
        self.assertEqual({row['family']: row['gpu_h'] for row in found['top_gpu']}, dict(four=8.0, long=48.0, now=3.0))
        self.assertEqual((found['tot_gpu_h'], found['tot_eff_gpu_h'], found['span_days']), (59.0, 29.5, 7.0))
        self.assertEqual((self.family('four')['dur_med_m'], self.family('four')['eff_pct']), (120.0, 50.0))
        self.ran('brink', ago=7 * 24 + 1, hours=1.01)
        self.assertEqual((self.family('brink')['gpu_h'], self.family('brink')['dur_med_m'], self.report()['control_health']['done_short_under_3m_pct']), (0.01, 60.6, 0.0), 'not a short job')

    def test_what_became_of_the_runs(self):
        for state, runs in (('done', 4), ('failed', 1), ('lost', 1), ('preempted', 3), ('running', 1)):
            self.db.put_attempt(Attempt(f'j~{state}', 'j', 'a', 'a/0', '0', Req(8, 0, 1, 1), state, self.now - 99, self.now - 99, None if state == 'running' else self.now, slots=['a/0']))
            for n in range(1, runs):
                self.db.put_attempt(Attempt(f'j~{state}{n}', 'j', 'a', 'a/0', '0', Req(8, 0, 1, 1), state, self.now - 99, self.now - 99, self.now, slots=['a/0']))
        self.db.commit()
        self.assertEqual([self.family('j')[key] for key in ('n', 'ok', 'fail', 'preempted', 'running')], [10, 4, 2, 3, 1])
        self.assertIn('| 10 (4/2/3/1) |', audit.markdown(self.report()))

    def test_an_empty_database(self):
        found = self.report()
        self.assertEqual((found['scanned_attempts'], found['tot_gpu_h'], found['span_days'], found['nodes'], found['candidates']), (0, 0.0, 0.0, [], []))
        self.assertIn('## 5. Root-Cause Tags', run_cli(['audit', '--db', self.path, '--out-dir', str(self.folder), '--stdout'])[1])

    def test_why_runs_were_lost(self):
        for name, reason in (('files', 'lost: needs_files: a.bin'), ('code', 'lost: code snapshot is gone'), ('env', 'lost: env torch is missing'), ('wire', 'lost: no heartbeat'), ('colab', 'lost: remote session ended')):
            self.ran(name, state='lost', reason=reason)
        self.ran('bad', state='failed', runs=2)
        self.ran('good', hours=0.04, runs=2, cpu_cores_avg=2.0, cpu_granted=8.0)
        self.ran('good-as-well', cpu_cores_avg=6.0)
        self.ran('now', state='running')
        row, = self.report()['nodes']
        self.assertEqual({key: row[key] for key in ('attempts', 'ended', 'done', 'failed', 'lost', 'not_ready', 'not_ready_rate', 'disconnect', 'disconnect_rate')},
                         dict(attempts=11, ended=10, done=3, failed=2, lost=5, not_ready=3, not_ready_rate=0.3, disconnect=1, disconnect_rate=0.1))
        health = self.report()['control_health']
        self.assertEqual((health['lost_attempts'], health['lost_pct'], health['cpu_used_over_grant_med'], health['done_short_under_3m_pct']), (5, 45.5, 0.25, 66.7))

    def test_jobs_without_a_gpu(self):
        self.ran('prepare', gib=0.0, hours=2)
        self.ran('count', gib=0.0, hours=2, cpu_cores_avg=0.5, cpu_granted=4.0)
        found = self.report()
        self.assertEqual([(row['family'], row['core_h'], row['wall_h'], row['granted_med']) for row in found['top_cpu']], [('prepare', 16.0, 2.0, None), ('count', 1.0, 2.0, 4.0)])
        self.assertEqual((found['tot_gpu_h'], found['lines'][0]['cpu_wall_h']), (0.0, 4.0))


class TagTests(AuditCase):
    def test_what_keeps_a_family_from_using_its_gpus(self):
        slow = dict(gpu_busy_ratio=0.2, vram_peak_gib=12.0)
        for name, tags, run in (
                ('decode', ['E1_EVAL_DECODE_BOUND'], dict(slow, cpu_cores_avg=6.0, hdr=dict(kind='eval'))), ('load', ['E1_CPU_BOUND_GPU'], dict(slow, cpu_cores_avg=6.0)),
                ('between', [], dict(slow, cpu_cores_avg=3.0)), ('loop', ['E2_SINGLE_CORE_STARVED'], dict(slow, cpu_cores_avg=1.0)), ('card', ['E2_SINGLE_CORE_STARVED'], dict(card_util_avg=0.2, cpu_cores_avg=1.0)),
                ('fails', ['E3_FAILURE_WASTE'], dict(state='failed', hours=1.0)), ('fails-briefly', [], dict(state='failed', hours=0.9)),
                ('asks', ['E4_VRAM_OVERBOOK'], dict(gib=24.0, vram_peak_gib=16.0)), ('asks-a-bit', [], dict(gib=24.0, vram_peak_gib=16.1)),
                ('forks', ['E5_CUDA_CTX_BLOAT'], dict(cuda_procs_peak=5)), ('forks-less', [], dict(cuda_procs=4)),
                ('big', ['E6_PSEUDO_BUSY_CHECK'], dict(hours=10.0, gpu_busy_ratio=0.7)), ('big-and-idle', [], dict(hours=10.0, gpu_busy_ratio=0.6))):
            with self.subTest(name):
                self.ran(name, **run)
                self.assertEqual(self.family(name)['tags'], tags)
