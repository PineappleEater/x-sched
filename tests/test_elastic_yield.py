"""Exercise the real hub, command queue, standalone agent and CPU child process."""
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from x_sched.kernel import elastic_yield
from x_sched.kernel.agent import Agent
from x_sched.kernel.hub import Hub
from x_sched.kernel.schema import Attempt, Req, Task


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.policy = dict(base_cards=1, yield_mem_frac=0.75)
        self.card = dict(state='up', total_gib=24, used_gib=19, observed_external_gib=2)
        self.hb = dict(cards={i: self.card.copy() for i in '012'}, running={})
        self.tasks, self.attempts = {}, {}
        for name, gpu, start in [('base', '0', 9), ('old', '1', 1), ('new', '2', 2), ('legacy', '2', 3)]:
            self.tasks[name] = Task(name, state='running', req=Req(4), resumable=True,
                                    hdr=dict(elastic_yield=name != 'legacy', checkpoint_files=[name + '.pt']))
            self.attempts[name] = Attempt(name, name, 'lab', 'lab/' + gpu, gpu, state='running', started_ts=start)
            self.hb['running'][name] = dict(pid=10, yield_id=name)

    def pick(self, access=None):
        return elastic_yield.select('lab', self.hb, self.policy, access or {}, self.attempts, self.tasks)

    def test_newest_eligible_only_and_one_at_a_time(self):
        self.assertEqual(self.pick().id, 'new')
        self.attempts['new'].draining = True
        self.attempts['new'].reason = 'elastic_yield:new'
        self.assertIsNone(self.pick())
        self.attempts['new'].draining = False
        self.attempts['new'].reason = ''
        self.tasks['new'].resumable = False
        self.assertEqual(self.pick().id, 'old')
        self.tasks['old'].hdr['checkpoint_files'] = []
        self.assertIsNone(self.pick())

    def test_protected_slots_distinct_cards_and_ownership(self):
        self.hb['cards']['2']['used_gib'] = 18  # Equality is not pressure.
        self.assertIsNone(self.pick({'0': {'state': 'lent'}}))
        self.attempts['old'].host = 'elsewhere'
        self.assertIsNone(self.pick())
        self.attempts['old'].host = 'lab'
        self.attempts['old'].slots = ['lab/1', 'lab/2']
        self.assertIsNone(self.pick())
        for name in ('old', 'base'):
            del self.hb['running'][name]
        self.hb['cards']['2']['used_gib'] = 20
        self.assertIsNone(self.pick())  # Two jobs sharing one card do not exceed the base.

    def test_ambiguous_checkpoint_writers_are_skipped(self):
        self.tasks['legacy'].hdr['checkpoint_files'] = ['new.pt']
        self.assertEqual(self.pick().id, 'old')
        self.tasks['legacy'].hdr['place'] = 'other/project'  # a file of that name in another directory
        self.assertEqual(self.pick().id, 'new')
        del self.tasks['legacy'].hdr['place']
        self.tasks['old'].items = 5
        self.assertIsNone(self.pick())
        self.assertFalse(elastic_yield.opted_in("cat <<EOF\n# elastic_yield=1\nEOF", {}))

    def test_explicit_policy_and_measured_pressure_required(self):
        for base, frac in [(None, .5), (0, None), (False, .5), (-1, .5), (0, -1), (1, 1.1), (0, float('nan'))]:
            self.policy.update(base_cards=base, yield_mem_frac=frac)
            self.assertIsNone(self.pick())
        self.policy.update(base_cards=0, yield_mem_frac=0)
        self.assertEqual(self.pick().id, 'base')
        for card in self.hb['cards'].values():
            card.pop('observed_external_gib')
            card.update(external_gib=12, external_peak_gib=15)
        self.assertIsNone(self.pick())


class CpuAgent(Agent):
    def job_environment(self, c):
        env = super().job_environment(c)
        env['CUDA_VISIBLE_DEVICES'] = ''
        return env


class HandoffTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        env = patch.dict(os.environ, dict(HOME=tmp.name, XK_STATE_DIR=tmp.name, PATH=os.environ['PATH'],
                                          CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='none'), clear=True)
        env.start()
        self.addCleanup(env.stop)
        key = root / 'key'
        key.write_text('local')
        self.cfg = dict(keys={'admin': str(key)}, pools_of_host={'lab': 'pool:lab'})
        self.restart()
        self.addCleanup(lambda: self.hub.db.con.close())
        cfg = root / 'agent.json'
        cfg.write_text(json.dumps(dict(host='lab', root=str(root / 'agent'), work=tmp.name, key_file=str(key),
                                       hub='unused', cpu=16, cpu_phys=16, gpus={'0': 24}, reap_strays=False,
                                       keep_no_bytecode=True, auto_update=False, gpu_source='statusfile:' + str(root / 'gpu'))))
        self.agent = CpuAgent(str(cfg))
        self.agent.client.call = self.poll
        self.addCleanup(self.wait_children)
        self.commands = []
        self.pressure(0)

    def restart(self):
        if hasattr(self, 'hub'):
            self.hub.db.con.close()
        self.hub = Hub(self.cfg, str(self.root))
        self.hub.policy = dict(machines=dict(lab=dict(base_cards=0, yield_mem_frac=.75)))

    def poll(self, method, path, data, timeout):
        self.assertEqual((method, path), ('POST', '/v1/poll'))
        cmds = self.hub.op_poll(json.loads(json.dumps(data)), time.time())
        self.commands.extend(cmds)
        return dict(cmds=cmds)

    def pressure(self, ext, used=20):
        row = dict(ts=time.time(), mem_used_mib=used * 1024, util_pct=0)
        if ext is not None:
            row['external_mib'] = ext * 1024
        (self.root / 'gpu').write_text(json.dumps(row))
        self.agent.gs = self.agent.gpu_state()
        self.assertTrue(self.agent.sync(0))

    def wait_children(self):
        for p in list(self.agent.procs.values()):
            p.wait(timeout=7)
        self.agent.reap()

    def start(self, save='os.replace("next", "state")', rc=85):
        script = f"""#!/bin/bash
# gpu_gib=4
# resumable=1
# checkpoint_files=state
# elastic_yield=1
exec {shlex.quote(sys.executable)} -ISB - <<'PY'
import os, time
from pathlib import Path
assert not os.environ['CUDA_VISIBLE_DEVICES']
resume = os.environ['XK_RESUME_FROM']
step = int(Path(resume).read_text()) if resume else 0
with open('trace', 'a') as f:
    f.write(str(step + 1))
if not resume:
    deadline = time.monotonic() + 5
    while not Path(os.environ['XK_YIELD_FILE']).exists():
        assert time.monotonic() < deadline
        time.sleep(.01)
    Path('next').write_text('1')
    {save}
    raise SystemExit({rc})
PY
"""
        r = self.hub.op_submit([dict(name='train', script=script)], time.time())
        self.assertEqual(r['accepted'], ['train'], r)
        self.hub.round(time.time())
        self.pressure(0)
        self.assertIn('train~1', self.agent.jobs)
        self.pressure(None)  # An inferred used-minus-booked gap is not process evidence.
        self.assertEqual([c['cmd'] for c in self.commands], ['run'])
        self.pressure(2)
        self.assertEqual([c['cmd'] for c in self.commands], ['run', 'yield'])

    def test_interrupt_restart_resume_once(self):
        self.start()
        job = self.agent.jobs['train~1']
        self.assertNotIn('term_at', job)
        marker = Path(job['yield_file'])
        before = marker.stat()
        self.agent.handle(self.commands[-1])
        self.assertEqual(marker.stat(), before)
        self.pressure(2)
        self.assertEqual(self.hub.tasks['train'].state, 'running')
        self.assertEqual(len(self.commands), 2)
        self.wait_children()
        self.assertFalse(marker.exists())
        self.restart()  # Exit persisted on the agent, request persisted on the hub.
        event = self.agent.outbox[-1]
        self.hub.on_event('other', event, time.time())
        self.assertEqual(self.hub.tasks['train'].state, 'running')
        self.pressure(2)
        self.assertEqual(self.hub.attempts['train~1'].state, 'preempted')
        self.assertEqual(self.hub.tasks['train'].state, 'pending')
        self.assertEqual(self.hub.tasks['train'].tries, 0)
        self.restart()
        self.hub.on_event('lab', event, time.time())
        self.pressure(2, used=4)
        self.hub.round(time.time())
        self.assertFalse(self.hub.pending_cmds('lab'))
        self.assertEqual(self.hub.snap.tasks[0].hosts, {'lab'})
        self.pressure(0, used=0)
        self.hub.round(time.time())
        self.pressure(0)
        self.wait_children()
        self.pressure(0)
        self.assertEqual(self.hub.tasks['train'].state, 'done')
        self.assertEqual((self.root / 'trace').read_text(), '12')
        self.assertEqual([c['cmd'] for c in self.commands], ['run', 'yield', 'run'])

    def test_old_checkpoint_and_timestamp_cannot_authorize_retry(self):
        (self.root / 'state').write_text('old')
        self.start(save='pass')
        self.hub.attempts['train~1'].ckpt_ts = time.time()
        self.wait_children()
        self.pressure(0)
        self.assertEqual(self.hub.tasks['train'].state, 'failed')
        self.assertEqual((self.root / 'state').read_text(), 'old')
        self.assertEqual(len(self.hub.attempts), 1)

    def test_agent_adopts_request_and_replays_exit_after_lost_ack(self):
        self.start()
        self.agent.procs['train~1'].wait(timeout=7)
        # A restarted agent retains its running record and exit code, but not ACKs.
        self.agent = CpuAgent(str(self.root / 'agent.json'))
        self.agent.client.call = self.poll
        self.agent.reap()
        self.pressure(2)
        self.assertEqual(self.hub.tasks['train'].state, 'pending')
        self.assertEqual([c['cmd'] for c in self.commands], ['run', 'yield'])
        self.assertFalse(self.hub.pending_cmds('lab'))

    def test_unconfirmed_or_wrong_attempt_never_requeues(self):
        self.start()
        self.wait_children()
        self.agent.outbox[-1]['receipt']['yield_checkpoint']['token'] = 'another-attempt'
        self.pressure(0)
        self.assertEqual(self.hub.tasks['train'].state, 'failed')
        self.assertNotIn('_elastic_resume', self.hub.tasks['train'].hdr)

    def test_checkpoint_symlink_is_not_followed(self):
        self.start(save='Path("state").symlink_to("next")')
        self.wait_children()
        self.pressure(0)
        self.assertEqual(self.hub.tasks['train'].state, 'failed')
        self.assertTrue((self.root / 'state').is_symlink())

    def test_replaced_checkpoint_refuses_launch(self):
        self.start()
        self.wait_children()
        self.pressure(0)
        (self.root / 'state').write_text('changed')
        self.hub.round(time.time())
        self.pressure(0)
        self.assertFalse(self.agent.jobs)
        self.pressure(0)
        self.assertEqual(self.hub.tasks['train'].state, 'failed')
        self.assertEqual((self.root / 'trace').read_text(), '1')

    def test_natural_completion_wins(self):
        self.start(rc=0)
        self.wait_children()
        self.pressure(0)
        self.assertEqual(self.hub.tasks['train'].state, 'done')
        self.assertNotIn('_elastic_resume', self.hub.tasks['train'].hdr)
