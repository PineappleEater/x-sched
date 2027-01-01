"""How well the GPUs were used: `x-sched audit`."""
import json
import os
import time
import unittest
from pathlib import Path

from support.cluster import run_cli
from support.home import new_folder

from x_sched.gates import audit
from x_sched.kernel.schema import DB, Attempt, Req, Task

HOUR, DAY = 3600, 86400


class AuditTests(unittest.TestCase):
    """One job ran for an hour today and kept its GPU busy for 80% of it. Three days ago another one lost two hours, because it could not use its GPU,
    and was stopped after an hour for a more urgent one, which cost nothing: it goes on from its checkpoint. The Hub has moved that job to the archive."""

    def setUp(self):
        self.folder, self.now = new_folder(self), time.time()
        self.path, archive = os.path.join(self.folder, 'hub.db'), os.path.join(self.folder, 'archive')
        db, begin, req = DB(self.path, archive), self.now - HOUR - 60, Req(16, 0, 8, 8)
        db.put_task(Task(id='train-hot-s0', line='vision', req=req, state='done', finished_ts=self.now - 60))
        db.put_attempt(Attempt('train-hot-s0~1', 'train-hot-s0', 'gpu-node-a', 'gpu-node-a/0', '0', req, 'done', begin, begin, self.now - 60, 0, '',
                               receipt={'gpu_busy_ratio': 0.8, 'cpu_cores_avg': 1.0, 'cpu_granted': 16.0}))
        db.commit()
        db.con.close()
        old = self.now - 3 * DAY
        ran = dict(kind='attempt', task='train-old-s0', host='gpu-node-c', slot='gpu-node-c/0', state='preempted')
        rows = [dict(kind='task', id='train-old-s0', line='vision', req=dict(vram=16, cpu=16), resumable=True),
                dict(ran, id='train-old-s0~1', reason='acquire failed: card not booked', started_ts=old, finished_ts=old + 2 * HOUR),
                dict(ran, id='train-old-s0~2', reason='preempt for high prio', started_ts=old + 2 * HOUR, finished_ts=old + 3 * HOUR)]
        os.makedirs(archive, exist_ok=True)
        Path(archive, time.strftime('archive-%Y-%m-%d.jsonl', time.gmtime(old))).write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def test_hours(self):
        found = audit.audit_db(self.path, days=7.0, now=self.now, archive_dir=os.path.join(self.folder, 'archive'))
        self.assertEqual({key: round(found[f'tot_{key}_gpu_h'] if key else found['tot_gpu_h'], 1) for key in ('', 'wasted', 'preempt_ckpt', 'eff')},
                         {'': 4.0, 'wasted': 2.0, 'preempt_ckpt': 1.0, 'eff': 0.8})
        self.assertEqual(found['archived_loaded'], 2)
        self.assertGreaterEqual(found['span_days'], 2.9)

    def test_the_report(self):
        out = Path(self.folder, 'report')
        for _ in range(2):        # a second one on the same day replaces the first
            code, said, _ = run_cli(['audit', '--db', self.path, '--out-dir', str(out)])
        answer = json.loads(said)
        self.assertEqual((code, answer['tot_gpu_h'], answer['tot_waste_pct']), (0, 4.0, 50.0))
        text = Path(answer['md']).read_text()
        for line in ('- **Total GPU-hours**: `4.0 GPU·h`', '| `vision` | 4.0 | 2.0 (50.0%) |', '| `gpu-node-c` |', '| 1 | `vision` | `train-old` |'):
            self.assertIn(line, text)
        self.assertEqual(json.loads(Path(answer['md']).with_suffix('.json').read_text())['tot_gpu_h'], 4.0)
        self.assertEqual([row.split('\t')[2] for row in Path(answer['trend']).read_text().splitlines()], ['tot_gpu_h', '4.0'])
        self.assertIn('## 3. Top-15 GPU Job Families', run_cli(['audit', '--db', self.path, '--out-dir', str(out), '--stdout'])[1])
