"""Tests for Task lifecycle state machine (`lifecycle.py`) and Task.status / Task.hdr separation."""
from __future__ import annotations

import ast
import glob
import json
import os
import secrets
import tempfile
import time
import unittest

from x_sched.kernel import hub as H
from x_sched.kernel.lifecycle import (
    ARCHIVABLE_STATES,
    AUDIT_STATUS_KEYS,
    LEGACY_HDR_STATUS_KEYS,
    RETRY_FROM_STATES,
    STATUS_KEYS,
    TASK_STATES,
    TERMINAL_STATES,
    VALID_TRANSITIONS,
    InvalidTransitionError,
    TaskHdr,
    TaskStatus,
    can_transition,
    split_spec_and_status,
    transition_task,
)
from x_sched.kernel.schema import DB, TERMINAL, Attempt, Req, Slot, Task, from_doc, to_doc


class TestLifecycleFSM(unittest.TestCase):
    def test_state_sets_and_transition_table_consistency(self):
        expected = {
            'pending', 'running', 'verifying_outputs', 'outputs_missing',
            'done', 'failed', 'cancelled',
        }
        self.assertEqual(TASK_STATES, expected)
        self.assertEqual(TERMINAL_STATES, frozenset(TERMINAL))
        self.assertEqual(ARCHIVABLE_STATES, frozenset({'done', 'failed', 'cancelled'}))
        self.assertEqual(RETRY_FROM_STATES, TERMINAL_STATES)
        self.assertEqual(set(VALID_TRANSITIONS.keys()), TASK_STATES)
        for src, dsts in VALID_TRANSITIONS.items():
            self.assertIsInstance(dsts, frozenset)
            self.assertTrue(dsts.issubset(TASK_STATES), f'{src}: {dsts}')
            self.assertNotIn(src, dsts, f'self-transition should use allow_same=True: {src}')

    def test_legal_paths_and_audit_metadata(self):
        # pending -> running -> verifying_outputs -> done
        t = Task('job-ok', line='l1')
        rec1 = transition_task(t, 'running', now=100.0, reason='dispatch:job-ok~1')
        self.assertTrue(rec1.changed)
        self.assertEqual((t.state, t.finished_ts), ('running', None))
        self.assertEqual(t.status.last_transition_from, 'pending')
        self.assertEqual(t.status.last_transition_ts, 100.0)
        self.assertEqual(t.status.last_transition_reason, 'dispatch:job-ok~1')
        self.assertEqual(t.status.transitions, 1)

        transition_task(t, 'verifying_outputs', now=110.0, reason='verify_outputs')
        self.assertEqual((t.state, t.finished_ts), ('verifying_outputs', None))
        self.assertEqual(t.status.transitions, 2)

        transition_task(t, 'done', now=120.0, reason='outputs_verified')
        self.assertEqual((t.state, t.finished_ts), ('done', 120.0))
        self.assertEqual(t.status.last_transition_from, 'verifying_outputs')
        self.assertEqual(t.status.transitions, 3)

        # verifying_outputs -> outputs_missing -> pending (retry)
        t2 = Task('job-miss', line='l1')
        transition_task(t2, 'running', now=200.0)
        transition_task(t2, 'verifying_outputs', now=210.0)
        transition_task(t2, 'outputs_missing', now=220.0, reason='outputs_missing')
        self.assertEqual((t2.state, t2.finished_ts), ('outputs_missing', 220.0))
        transition_task(t2, 'pending', now=230.0, reason='retry', retry=True)
        self.assertEqual((t2.state, t2.finished_ts), ('pending', None))

        # outputs_missing -> verifying_outputs -> done (manual portable sync)
        t3 = Task('job-resync', line='l1')
        transition_task(t3, 'running', now=300.0)
        transition_task(t3, 'verifying_outputs', now=310.0)
        transition_task(t3, 'outputs_missing', now=320.0)
        transition_task(t3, 'verifying_outputs', now=330.0, reason='manual_resync')
        self.assertEqual((t3.state, t3.finished_ts), ('verifying_outputs', None))
        transition_task(t3, 'done', now=340.0, reason='outputs_verified')
        self.assertEqual((t3.state, t3.finished_ts), ('done', 340.0))

        # pending -> cancelled -> pending
        t4 = Task('job-cancel', line='l1')
        transition_task(t4, 'cancelled', now=400.0, reason='user_cancel')
        self.assertEqual((t4.state, t4.finished_ts), ('cancelled', 400.0))
        transition_task(t4, 'pending', now=410.0, reason='retry', retry=True)
        self.assertEqual((t4.state, t4.finished_ts), ('pending', None))

        # running -> pending (retryable failure) -> running -> failed -> pending
        t5 = Task('job-requeue', line='l1')
        transition_task(t5, 'running', now=500.0)
        transition_task(t5, 'pending', now=510.0, reason='requeue:failed')
        self.assertEqual((t5.state, t5.finished_ts), ('pending', None))
        transition_task(t5, 'running', now=520.0)
        transition_task(t5, 'failed', now=530.0, reason='retries_exhausted')
        self.assertEqual((t5.state, t5.finished_ts), ('failed', 530.0))
        transition_task(t5, 'pending', now=540.0, reason='retry')
        self.assertEqual((t5.state, t5.finished_ts), ('pending', None))

        # Explicit retry path from done -> pending (when post-sync outputs were missing)
        t6 = Task('job-done-retry', line='l1', state='done', finished_ts=600.0)
        with self.assertRaises(InvalidTransitionError):
            transition_task(t6, 'pending', now=610.0)
        self.assertEqual((t6.state, t6.finished_ts), ('done', 600.0))
        transition_task(t6, 'pending', now=610.0, reason='retry')
        self.assertEqual((t6.state, t6.finished_ts), ('pending', None))

        t7 = Task('job-done-retry-flag', line='l1', state='done', finished_ts=700.0)
        transition_task(t7, 'pending', now=710.0, retry=True)
        self.assertEqual((t7.state, t7.finished_ts), ('pending', None))

    def test_allow_same_semantics(self):
        t = Task('job-same', line='l1', state='verifying_outputs')
        with self.assertRaises(InvalidTransitionError):
            transition_task(t, 'verifying_outputs', now=100.0)
        rec = transition_task(t, 'verifying_outputs', now=100.0, allow_same=True, reason='dup')
        self.assertFalse(rec.changed)
        self.assertEqual(t.state, 'verifying_outputs')
        self.assertEqual(t.status.transitions, 0)

        td = Task('job-same-done', line='l1', state='done', finished_ts=555.0)
        rec2 = transition_task(td, 'done', now=999.0, allow_same=True)
        self.assertFalse(rec2.changed)
        self.assertEqual(td.finished_ts, 555.0)

    def test_exhaustive_transition_matrix_and_illegal_errors(self):
        # Verify explicit illegal transitions mentioned in spec
        for src, dst in (
            ('verifying_outputs', 'running'),
            ('verifying_outputs', 'pending'),
            ('verifying_outputs', 'failed'),
            ('done', 'running'),
            ('done', 'pending'),
            ('done', 'failed'),
            ('done', 'cancelled'),
            ('cancelled', 'running'),
            ('cancelled', 'done'),
            ('failed', 'running'),
            ('failed', 'done'),
            ('outputs_missing', 'running'),
            ('outputs_missing', 'done'),
            ('pending', 'outputs_missing'),
            ('running', 'outputs_missing'),
        ):
            t = Task(f'ill-{src}-{dst}', state=src, finished_ts=123.0 if src in TERMINAL_STATES else None)
            with self.assertRaises(InvalidTransitionError) as ctx:
                transition_task(t, dst, now=200.0)
            self.assertIsInstance(ctx.exception, ValueError)
            self.assertEqual(ctx.exception.from_state, src)
            self.assertEqual(ctx.exception.to_state, dst)
            self.assertEqual(t.state, src, 'failed transition must not mutate task.state')

        # Exhaustive matrix check across all TASK_STATES x TASK_STATES
        for src in sorted(TASK_STATES):
            for dst in sorted(TASK_STATES):
                t = Task(f'm-{src}-{dst}', state=src, finished_ts=50.0 if src in TERMINAL_STATES else None)
                expected_ok = dst in VALID_TRANSITIONS[src]
                self.assertEqual(can_transition(src, dst), expected_ok, f'{src}->{dst}')
                if expected_ok:
                    transition_task(t, dst, now=100.0)
                    self.assertEqual(t.state, dst)
                    if dst in TERMINAL_STATES:
                        self.assertEqual(t.finished_ts, 100.0)
                    else:
                        self.assertIsNone(t.finished_ts)
                else:
                    with self.assertRaises(InvalidTransitionError):
                        transition_task(t, dst, now=100.0)
                    self.assertEqual(t.state, src)

        # Unknown states
        t_unk = Task('unk', state='bogus')
        with self.assertRaises(InvalidTransitionError):
            transition_task(t_unk, 'running', now=100.0)
        t_ok = Task('ok', state='pending')
        with self.assertRaises(InvalidTransitionError):
            transition_task(t_ok, 'bogus', now=100.0)


class TestTaskStatusSeparationAndSQLiteCompat(unittest.TestCase):
    def test_status_and_hdr_read_write_through(self):
        t = Task('sep-1', line='l1', hdr={'card': 'c1', 'kind': 'train', 'outputs': ['out/a.pt']})
        self.assertIsInstance(t.hdr, TaskHdr)
        self.assertIsInstance(t.hdr, dict)
        self.assertIsInstance(t.status, TaskStatus)

        # Write via Task.status -> visible through Task.hdr
        t.status.rc0_attempts = 2
        t.status.api_dispatches = 1
        t.status.sync = {'state': 'synced', 'pool': 'pool:a'}
        t.status.sync_wait = ['parent-1']
        t.status.doomed = ['pool mismatch']
        t.status.co_loc_avoid_slots = {'node-a/0': 9999}
        self.assertEqual(t.hdr['rc0_attempts'], 2)
        self.assertEqual(t.hdr['api_dispatches'], 1)
        self.assertEqual(t.hdr['sync']['state'], 'synced')
        self.assertEqual(t.hdr['sync_wait'], ['parent-1'])
        self.assertEqual(t.hdr['doomed'], ['pool mismatch'])
        self.assertEqual(t.hdr['co_loc_avoid_slots'], {'node-a/0': 9999})

        # Write/mutate/pop via Task.hdr -> updates Task.status
        t.hdr['bad_attempts'] = 3
        t.hdr['gpu_oom_n'] = 1
        t.hdr.setdefault('gpu_oom', []).append({'old': 8.0, 'new': 12.0})
        t.hdr.setdefault('excluded', {})['node-b'] = 'env missing'
        t.hdr['pin_softened'] = {'orig': ['pool:a']}
        self.assertEqual(t.status.bad_attempts, 3)
        self.assertEqual(t.status.gpu_oom_n, 1)
        self.assertEqual(t.status.gpu_oom, [{'old': 8.0, 'new': 12.0}])
        self.assertEqual(t.status.excluded, {'node-b': 'env missing'})
        self.assertEqual(t.status.pin_softened, {'orig': ['pool:a']})

        # pools0=None presence preservation
        t.hdr.setdefault('pools0', None)
        self.assertIn('pools0', t.hdr)
        self.assertTrue(t.status.has('pools0'))
        self.assertIsNone(t.hdr['pools0'])
        self.assertIsNone(t.hdr.pop('pools0'))
        self.assertNotIn('pools0', t.hdr)
        self.assertFalse(t.status.has('pools0'))

        # Spec-only view and serialized doc keep hdr completely free of runtime status keys
        transition_task(t, 'running', now=100.0, reason='dispatch:sep-1~1')
        self.assertEqual(t.hdr.spec_dict(), {'card': 'c1', 'kind': 'train', 'outputs': ['out/a.pt']})
        for ak in AUDIT_STATUS_KEYS:
            self.assertNotIn(ak, t.hdr)
        doc = to_doc(t)
        self.assertEqual(doc['hdr'], {'card': 'c1', 'kind': 'train', 'outputs': ['out/a.pt']})
        self.assertTrue(set(doc['hdr']).isdisjoint(STATUS_KEYS))
        self.assertEqual(doc['status']['rc0_attempts'], 2)
        self.assertEqual(doc['status']['bad_attempts'], 3)
        self.assertEqual(doc['status']['sync']['state'], 'synced')
        self.assertEqual(doc['status']['transitions'], 1)
        self.assertEqual(doc['status']['last_transition_from'], 'pending')

        # Clearing via hdr.pop resets TaskStatus back to default
        popped = t.hdr.pop('sync')
        self.assertEqual(popped['state'], 'synced')
        self.assertIsNone(t.status.sync)
        self.assertNotIn('sync', t.hdr)

    def test_sqlite_roundtrip_legacy_and_new_rows(self):
        with tempfile.TemporaryDirectory() as td:
            db = DB(os.path.join(td, 'hub.db'))
            try:
                # 1. Legacy row written before v3e-2: no `status` key, runtime fields mixed into `hdr`
                legacy_doc = {
                    'id': 'legacy-task',
                    'line': 'line-a',
                    'script': '#!/bin/bash\ntrue\n',
                    'req': {'vram': 12.0, 'sm': 0.5, 'cpu': 4.0, 'ram': 16.0},
                    'state': 'outputs_missing',
                    'submit_ts': 1000.0,
                    'finished_ts': 1100.0,
                    'tries': 1,
                    'family': 'legacy-task',
                    'hdr': {
                        'card': 'card-1',
                        'kind': 'train',
                        'outputs': ['runs/legacy/out.json'],
                        'rc0_attempts': 1,
                        'api_dispatches': 2,
                        'bad_attempts': 3,
                        'gpu_oom_n': 1,
                        'gpu_oom': [{'host': 'h1', 'old': 8.0, 'new': 12.0}],
                        'co_loc_avoid_slots': {'h1/0': 2000},
                        'pin_softened': {'orig': ['pool:a'], 'tokens': ['hw']},
                        'doomed': ['missing cap'],
                        'sync_wait': ['p0'],
                        'sync': {'state': 'outputs_missing', 'pool': 'pool:a'},
                        'pools0': None,
                        'excluded': {'h2': 'quick fail'},
                    },
                }
                db.con.execute(
                    'REPLACE INTO tasks VALUES(?,?,?,?)',
                    ('legacy-task', 'outputs_missing', 1100.0, json.dumps(legacy_doc)),
                )
                db.commit()

                loaded = db.load()['tasks']['legacy-task']
                self.assertEqual(loaded.state, 'outputs_missing')
                self.assertEqual(loaded.req.gpus, 1)
                self.assertEqual(loaded.hdr.spec_dict(), {
                    'card': 'card-1', 'kind': 'train', 'outputs': ['runs/legacy/out.json'],
                })
                # All legacy status keys migrated to TaskStatus
                self.assertEqual(loaded.status.rc0_attempts, 1)
                self.assertEqual(loaded.status.api_dispatches, 2)
                self.assertEqual(loaded.status.bad_attempts, 3)
                self.assertEqual(loaded.status.gpu_oom_n, 1)
                self.assertEqual(loaded.status.gpu_oom, [{'host': 'h1', 'old': 8.0, 'new': 12.0}])
                self.assertEqual(loaded.status.co_loc_avoid_slots, {'h1/0': 2000})
                self.assertEqual(loaded.status.pin_softened, {'orig': ['pool:a'], 'tokens': ['hw']})
                self.assertEqual(loaded.status.doomed, ['missing cap'])
                self.assertEqual(loaded.status.sync_wait, ['p0'])
                self.assertEqual(loaded.status.sync, {'state': 'outputs_missing', 'pool': 'pool:a'})
                self.assertTrue(loaded.status.has('pools0'))
                self.assertIsNone(loaded.status.pools0)
                self.assertEqual(loaded.status.excluded, {'h2': 'quick fail'})
                # Backward-compat read-through via loaded.hdr[...]
                self.assertEqual(loaded.hdr['rc0_attempts'], 1)
                self.assertEqual(loaded.hdr['sync']['state'], 'outputs_missing')
                self.assertIn('pools0', loaded.hdr)
                self.assertIsNone(loaded.hdr['pools0'])

                # Re-persist migrated row -> SQLite JSON now separates `hdr` and `status`
                transition_task(loaded, 'verifying_outputs', now=1200.0, reason='manual_resync')
                db.put_task(loaded)
                db.commit()

                raw_doc = json.loads(
                    db.con.execute('SELECT doc FROM tasks WHERE id=?', ('legacy-task',)).fetchone()[0]
                )
                self.assertEqual(raw_doc['hdr'], {
                    'card': 'card-1', 'kind': 'train', 'outputs': ['runs/legacy/out.json'],
                })
                self.assertIn('status', raw_doc)
                self.assertEqual(raw_doc['status']['rc0_attempts'], 1)
                self.assertIn('pools0', raw_doc['status'])
                self.assertIsNone(raw_doc['status']['pools0'])
                self.assertEqual(raw_doc['status']['last_transition_from'], 'outputs_missing')
                self.assertEqual(raw_doc['status']['transitions'], 1)

                # Reload new-format row and verify full fidelity
                reloaded = db.load()['tasks']['legacy-task']
                self.assertEqual(reloaded.state, 'verifying_outputs')
                self.assertIsNone(reloaded.finished_ts)
                self.assertEqual(reloaded.status.rc0_attempts, 1)
                self.assertEqual(reloaded.status.transitions, 1)
                self.assertEqual(reloaded.status.last_transition_from, 'outputs_missing')
                self.assertTrue(reloaded.status.has('pools0'))
                self.assertIn('pools0', reloaded.hdr)

                # Forward compatibility: unknown keys in `status` are ignored on load
                raw_doc['status']['future_field_v9'] = {'nested': True}
                ft = from_doc(Task, raw_doc)
                self.assertEqual(ft.status.rc0_attempts, 1)
                self.assertFalse(ft.status.has('future_field_v9'))

                # 2. Brand-new Task round-trip
                t_new = Task(
                    'new-task', line='line-b', req=Req(vram=24.0, cpu=8.0, gpus=2),
                    hdr={'card': 'c2', 'kind': 'eval'},
                )
                transition_task(t_new, 'running', now=2000.0, reason='dispatch:new-task~1')
                t_new.status.rc0_attempts = 1
                transition_task(t_new, 'done', now=2100.0, reason='attempt_done')
                db.put_task(t_new)
                db.commit()

                t_new_rt = db.load()['tasks']['new-task']
                self.assertEqual(t_new_rt.state, 'done')
                self.assertEqual(t_new_rt.finished_ts, 2100.0)
                self.assertEqual(t_new_rt.status.rc0_attempts, 1)
                self.assertEqual(t_new_rt.status.transitions, 2)
                self.assertEqual(t_new_rt.status.last_transition_reason, 'attempt_done')
                self.assertEqual(t_new_rt.hdr.spec_dict(), {'card': 'c2', 'kind': 'eval'})
            finally:
                db.con.close()

    def test_split_spec_and_status_precedence(self):
        spec, st = split_spec_and_status(
            {'card': 'c1', 'rc0_attempts': 1, 'bad_attempts': 2},
            {'rc0_attempts': 5},
        )
        self.assertEqual(spec, {'card': 'c1'})
        self.assertEqual(st.rc0_attempts, 5, 'explicit status takes precedence over legacy hdr')
        self.assertEqual(st.bad_attempts, 2, 'missing keys still migrate from legacy hdr')


class TestHubLifecycleIntegration(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        td = self.td = self._td.name
        key = os.path.join(td, 'admin.key')
        with open(key, 'w') as f:
            f.write(secrets.token_hex(16))
        cfg = dict(
            keys=dict(admin=key),
            db=os.path.join(td, 'hub.db'),
            stale_s=60,
            pools_of_host={'a': 'pool:a'},
            pools={'pool:a': {'ssh': 'host-a'}},
        )
        self.hub = H.Hub(cfg, td)
        self.now = time.time()
        self.hub.hosts['a'] = dict(
            pool='pool:a', last=self.now, hb={}, cpu=16.0, ram=64.0,
            paused=False, caps=frozenset(), shared=[], cpu_phys=16.0,
        )
        self.hub.slots['a/0'] = Slot('a/0', 'a', '0', '24g', 24.0, 'pool:a')
        self.hub.slots['a/cpu'] = Slot('a/cpu', 'a', None, 'cpu', 0.0, 'pool:a')

    def tearDown(self):
        self.hub.db.con.close()
        self._td.cleanup()

    def test_hub_routes_transitions_through_fsm(self):
        res = self.hub.op_submit([dict(name='j1', script='#!/bin/bash\n# line=l1\n# cpu=1\n# max_retries=2\ntrue\n')], self.now)
        self.assertEqual(res['accepted'], ['j1'])
        t = self.hub.tasks['j1']
        self.assertEqual(t.state, 'pending')
        self.assertEqual(t.status.transitions, 0)

        # Round dispatches j1 -> running
        self.hub.round(self.now + 1)
        self.assertEqual(t.state, 'running')
        self.assertEqual(t.status.last_transition_from, 'pending')
        self.assertEqual(t.status.transitions, 1)

        # Attempt fails (retryable) -> back to pending
        a1 = next(a for a in self.hub.attempts.values() if a.task == 'j1')
        self.hub.end_attempt(a1, 1, self.now + 200, 'rc=1')
        self.assertEqual(t.state, 'pending')
        self.assertEqual(t.status.last_transition_from, 'running')
        self.assertEqual(t.status.bad_attempts, 1)

        # Cancel pending -> cancelled
        self.hub.op_cancel('j1', self.now + 210)
        self.assertEqual(t.state, 'cancelled')
        self.assertEqual(t.finished_ts, self.now + 210)

        # Illegal finish_task on terminal task is rejected by FSM
        with self.assertRaises(InvalidTransitionError):
            self.hub.finish_task(t, 'done', self.now + 220)

        # Retry cancelled -> pending clears status counters and finished_ts
        self.hub.op_retry('j1', self.now + 230)
        self.assertEqual(t.state, 'pending')
        self.assertIsNone(t.finished_ts)
        self.assertEqual(t.status.bad_attempts, 0)
        self.assertEqual(t.status.last_transition_reason, 'retry')

        # Complete via running -> done
        a2 = Attempt('j1~2', 'j1', 'a', 'a/cpu', None, t.req, 'running', self.now + 240, self.now + 240)
        self.hub.attempts[a2.id] = a2
        transition_task(t, 'running', now=self.now + 240, reason='dispatch:j1~2')
        self.hub.end_attempt(a2, 0, self.now + 250, '')
        self.assertEqual(t.state, 'done')
        self.assertEqual(t.status.rc0_attempts, 1)

        # Done task cannot be illegally failed or run
        with self.assertRaises(InvalidTransitionError):
            self.hub.finish_task(t, 'failed', self.now + 260)

    def test_no_direct_task_state_mutations_in_hub_modules(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        task_names = {'t', 'task', 'sib', 'parent'}

        def _iter_targets(node):
            if isinstance(node, (ast.Tuple, ast.List)):
                for elt in node.elts:
                    yield from _iter_targets(elt)
            else:
                yield node

        parts = sorted(glob.glob(os.path.join(root, 'x_sched', 'kernel', 'hub*.py')))
        self.assertGreater(len(parts), 10)
        for path in parts:
            rel = os.path.relpath(path, root)
            with open(path, encoding='utf-8') as fh:
                tree = ast.parse(fh.read(), filename=rel)
            for node in ast.walk(tree):
                targets = []
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        targets.extend(_iter_targets(tgt))
                elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                    targets.extend(_iter_targets(node.target))
                for tgt in targets:
                    if (
                        isinstance(tgt, ast.Attribute)
                        and tgt.attr == 'state'
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id in task_names
                    ):
                        self.fail(f'Direct {tgt.value.id}.state assignment found in {rel}:{tgt.lineno}')


if __name__ == '__main__':
    unittest.main()
