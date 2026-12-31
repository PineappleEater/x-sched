"""Regression tests for checkpoint_files contract and /v1/why pre-dispatch observability:
1) checkpoint_files is an output written during training (agent ckpt_ts), NOT a pre-existing input:
   nonexistent checkpoint_files (even with stale cross-pool work-static replicas) never blocks dispatch.
2) Missing needs_files (measure rc=3) records port_measure_err and exposes exact path & host reason in /v1/why.
3) Stale replica -> deterministic stage failure (src_missing) is fed to solver (stage_det_fail),
   stops futile stage/run loops, and /v1/why never lies ready=True / 'fits now' (neither in-flight via dispatch_hold nor after det_fail).
4) solver.admit() rejects malformed paths (absolute / ~ / .. / backslash) in checkpoint_files and needs_files,
   while accepting clean relative paths.
"""
import os
import secrets
import sys
import tempfile
import time
import unittest

from x_sched.kernel import hub as H  # noqa: E402
from x_sched.kernel import hub_http as HH  # noqa: E402
from x_sched.kernel import solver as S  # noqa: E402
from x_sched.kernel.schema import Artifact, Req, Slot, Task  # noqa: E402
from test_portable import FakeSSH  # noqa: E402


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


class CheckpointContractWhyTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        td = self.td = self._td.name
        key = os.path.join(td, 'admin.key')
        _write(key, secrets.token_hex(16))
        self.dirs = {
            p: dict(work=os.path.join(td, p[5:], 'work'), data=os.path.join(td, p[5:], 'data'))
            for p in ('pool:a', 'pool:b')
        }
        for d in self.dirs.values():
            os.makedirs(d['work'])
            os.makedirs(d['data'])
        cfg = dict(
            keys=dict(admin=key),
            db=os.path.join(td, 'hub.db'),
            stale_s=60,
            pools_of_host={'a': 'pool:a', 'b': 'pool:b'},
            pools={'pool:a': {'ssh': 'host-a'}, 'pool:b': {'ssh': 'host-b'}},
            line_home={'ml': 'pool:a'},
            solver=dict(allow_stage=True),
            relay=dict(inline=True, agent_configs=os.path.join(td, 'none'), pool_dirs=self.dirs),
        )
        self.hub = H.Hub(cfg, td)
        self.hub.relay.runner = FakeSSH()
        self.now = time.time()
        for name, pool in (('a', 'pool:a'), ('b', 'pool:b')):
            self.hub.hosts[name] = dict(
                pool=pool, last=self.now, hb={}, cpu=32.0, ram=64.0,
                paused=False, caps=frozenset(), shared=[], cpu_phys=32.0,
            )
            self.hub.slots[f'{name}/0'] = Slot(f'{name}/0', name, '0', '24g', 24.0, pool)

    def tearDown(self):
        self.hub.db.con.close()
        self._td.cleanup()

    def _sub(self, name, script='#!/usr/bin/env bash\necho ok\n', **hdr):
        r = self.hub.op_submit([dict(name=name, script=script, header=hdr)], self.now)
        self.assertEqual(r['accepted'], [name], r)
        return self.hub.tasks[name]

    def _round(self, dt=1):
        for h in self.hub.hosts.values():
            h['last'] = self.now + dt
        self.hub.round(self.now + dt)

    def test_checkpoint_files_nonexistent_does_not_block_dispatch(self):
        """Resumable job declaring # checkpoint_files=runs/train/resume.pth dispatches immediately even if
        resume.pth does not exist yet and even if a stale work-static replica exists on another pool."""
        rel = 'runs/train/resume.pth'
        stale_aid = f'work-static:ml:{rel}'
        self.hub.artifacts[stale_aid] = Artifact(stale_aid, bytes=1024, kind='work-static', rels=[rel])
        self.hub.replicas[stale_aid] = {'pool:a': '$XP_WORK'}  # file deleted on pool:a

        t = self._sub(
            'train-fresh-ckpt',
            line='ml',
            gpu_gib=6.0,
            cpu=4,
            resumable='1',
            pools=['pool:b'],
            pin_reason='debug_single_host: test',
            checkpoint_files=[rel],
        )
        self.assertEqual(self.hub.unbundled_needs_files(t), [])
        self._round(1)
        self.assertNotIn(t.id, self.hub.port_wait)
        atts = [a for a in self.hub.attempts.values() if a.task == t.id]
        self.assertEqual(len(atts), 1)
        self.assertEqual(atts[0].host, 'b')

    def test_missing_needs_files_exposed_in_why_with_host_reason(self):
        """Non-portable job with nonexistent needs_files surfaces exact missing path in /v1/why and hosts[].reason."""
        rel = 'data/missing_ckpt.pth'
        t = self._sub(
            'nf-missing-nonport',
            line='ml',
            gpu_gib=6.0,
            cpu=4,
            pools=['pool:b'],
            pin_reason='debug_single_host: test',
            needs_files=[rel],
        )
        self._round(1)
        self.assertIn(t.id, self.hub.port_wait)
        # Pump relay -> measure fails (file does not exist on pool:b)
        self.hub.relay.pump()
        self._round(2)

        w = HH.why(self.hub, t.id)
        self.assertFalse(w['ready'])
        self.assertIn(rel, w.get('portable_wait', ''))
        self.assertRegex(w.get('blocked_reason', ''), rf'^needs_files missing on pool:b: /\S+/{rel}\. x-sched looks for this every minute$')
        self.assertLess(max(self.hub.port_cool.values()) - time.time(), 61)
        self.assertIn(rel, w.get('blocked_reason', ''))
        self.assertTrue(w.get('measure_failed'))
        m_entry = next(iter(w['measure_failed'].values()))
        self.assertEqual(m_entry['pool'], 'pool:b')
        self.assertEqual(m_entry['missing'], [rel])
        by_host = {r['host']: r for r in w.get('hosts', [])}
        self.assertIn('b', by_host)
        self.assertIn(rel, by_host['b'].get('reason', ''))
        self.assertNotIn('fits now', str(by_host['b']))

    def test_stale_replica_stage_det_fail_blocks_solver_and_explains_in_why(self):
        """When a stale needs_files replica exists on pool:a (deleted on disk) and job targets pool:b:
        - Round 1 (stage in flight): dispatch_hold prevents /v1/why from lying 'fits now'.
        - After relay fails with src_missing: stage_det_fail blocks solver & /v1/why explains src_missing."""
        rel = 'data/stale_ckpt.pth'
        aid = f'work-static:ml:{rel}'
        self.hub.artifacts[aid] = Artifact(aid, bytes=1024, kind='work-static', rels=[rel])
        self.hub.replicas[aid] = {'pool:a': '$XP_WORK'}  # file does NOT exist on pool:a!

        t = self._sub(
            'nf-stale-replica',
            line='ml',
            gpu_gib=6.0,
            cpu=4,
            pools=['pool:b'],
            pin_reason='debug_single_host: test',
            needs_files=[rel],
        )
        # Round 1: solver schedules stage + run; apply() holds run because deps not ready on pool:b
        self._round(1)
        self.assertEqual(t.state, 'pending')
        self.assertIn(t.id, self.hub.dispatch_hold)
        w1 = HH.why(self.hub, t.id)
        self.assertFalse(w1['ready'])
        self.assertIn('dispatch_blocked', w1)
        hb1 = {r['host']: r for r in w1['hosts']}['b']
        self.assertIn('deps not ready on pool:b', hb1.get('reason', ''))
        self.assertNotIn('slots', hb1)
        self.assertNotIn('fits now', str(hb1))

        # Pump relay -> relay_copy hits deterministic src_missing on pool:a
        self.hub.relay.pump()
        self.hub.relay.pump()
        self.assertIn((aid, 'pool:b'), self.hub.port_det_fail)

        # Round 2: solver sees stage_det_fail -> emits NO decisions, /v1/why explains src_missing cleanly
        self._round(2)
        self.assertEqual(S.solve(self.hub.snap, self.now + 2), [])
        w2 = HH.why(self.hub, t.id)
        self.assertFalse(w2['ready'])
        self.assertIn('stage_det_fail', w2)
        self.assertIn('src_missing', w2.get('blocked_reason', ''))
        hb2 = {r['host']: r for r in w2['hosts']}['b']
        self.assertIn('src_missing', hb2.get('reason', ''))
        self.assertIn(rel, hb2.get('reason', ''))
        self.assertNotIn('slots', hb2)
        self.assertNotIn('fits now', str(hb2))

    def test_portable_task_missing_needs_files_exposed_in_why(self):
        """Portable job with missing needs_files also reports exact missing path in /v1/why."""
        self.hub.port['rollout'] = ['ml']
        rel = 'data/missing_port.pth'
        t = self._sub(
            'nf-missing-port',
            line='ml',
            gpu_gib=6.0,
            cpu=4,
            needs_files=[rel],
        )
        self._round(1)
        self.hub.relay.pump()
        self._round(2)
        w = HH.why(self.hub, t.id)
        self.assertFalse(w['ready'])
        self.assertIn('needs_files missing on pool:a', w.get('blocked_reason', ''))
        self.assertIn(rel, w.get('blocked_reason', ''))
        self.assertTrue(w.get('measure_failed'))

    def test_admit_rejects_malformed_checkpoint_and_needs_files_paths(self):
        """admit() rejects absolute, tilde, traversal, and backslash paths in checkpoint_files & needs_files,
        while accepting clean relative paths."""
        for field in ('checkpoint_files', 'needs_files'):
            for bad in ('/abs/resume.pth', '~/resume.pth', '../escape.pth', 'a/../../b.pth', 'a\\b.pth'):
                task = Task('t-bad', script='echo hi\n', req=Req(4, 0, 1, 0), hdr={field: [bad]})
                why = S.admit(task, known_tasks={})
                self.assertTrue(why, f'{field}={bad!r} should be rejected')
                self.assertTrue(any(field in w and repr(bad) in w for w in why), why)
                sub = self.hub.op_submit([dict(name='sub-bad', script='#!/usr/bin/env bash\necho hi\n', header={field: [bad]})], self.now)
                self.assertEqual(sub['accepted'], [])
                self.assertIn('sub-bad', sub['rejected'])

        ok_task = Task(
            't-ok',
            script='echo hi\n',
            req=Req(4, 0, 1, 0),
            hdr={'checkpoint_files': ['runs/exp1/resume.pth'], 'needs_files': ['data/init.pth']},
        )
        self.assertEqual(S.admit(ok_task, known_tasks={}), [])


if __name__ == '__main__':
    unittest.main()
