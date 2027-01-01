"""Regression tests for output verification diagnostics, rclone crash handling, per-host 429 egress
backoff, failure log retention, multi-profile VRAM receipts, and sustained D-state confirmation.
"""
import json
import os
import secrets
import sys
import tempfile
import time
import unittest
from unittest import mock


from x_sched.kernel import agent as A  # noqa: E402
from x_sched.kernel import hub as H  # noqa: E402
from x_sched.kernel import hub_http as HH  # noqa: E402
from x_sched.gates import perf_gate as PG  # noqa: E402
from x_sched.kernel import relay as R  # noqa: E402
from x_sched.kernel import resumable_transfer as RT  # noqa: E402
from x_sched.kernel.schema import Artifact, Attempt, Req, Slot  # noqa: E402
from test_portable import FakeSSH  # noqa: E402


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def _write_proc_entry(proc_dir, pid, *, comm, state, ppid, start_ticks, wchan='0', pgrp=None):
    pdir = os.path.join(proc_dir, str(pid))
    os.makedirs(pdir, exist_ok=True)
    pg = pgrp if pgrp is not None else pid
    fields = [state, str(ppid), str(pg), str(pg)] + ['0'] * 15 + [str(start_ticks), '0', '0']
    with open(os.path.join(pdir, 'stat'), 'w', encoding='utf-8') as fh:
        fh.write(f'{pid} ({comm}) ' + ' '.join(fields) + '\n')
    with open(os.path.join(pdir, 'wchan'), 'w', encoding='utf-8') as fh:
        fh.write(wchan + '\n')


class OutputVerificationTransferTests(unittest.TestCase):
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
            relay=dict(inline=True, agent_configs=os.path.join(td, 'none'), pool_dirs=self.dirs, verify_timeout_s=60.0),
        )
        self.hub = H.Hub(cfg, td)
        self.hub.relay.runner = FakeSSH()
        self.now = time.time()
        for name, pool in (('a', 'pool:a'), ('b', 'pool:b')):
            self.hub.hosts[name] = dict(
                pool=pool, last=self.now, hb={}, cpu=32.0, ram=64.0,
                paused=False, caps=frozenset(), shared=[], cpu_phys=32.0,
            )
            self.hub.slots[f'{name}/0'] = Slot(f'{name}/0', name, '0', '48g', 48.0, pool)

    def tearDown(self):
        self.hub.db.con.close()
        self._td.cleanup()

    def _sub(self, name, script='#!/usr/bin/env bash\necho ok\n', **hdr):
        r = self.hub.op_submit([dict(name=name, script=script, header=hdr)], self.now)
        self.assertEqual(r['accepted'], [name], r)
        return self.hub.tasks[name]

    def test_verifying_outputs_dst_conflict_and_timeout(self):
        alerts = []
        self.hub.alert_line = lambda line, msg, **kw: alerts.append((line, msg))
        rel = 'runs/ml-bench-phi4-r3/results.json'
        _write(os.path.join(self.dirs['pool:a']['work'], rel), '{"old": 1}\n')
        _write(os.path.join(self.dirs['pool:b']['work'], rel), '{"new": 2}\n')

        t = self._sub('ml-bench-phi4-r3', line='ml', gpu_gib=4.0, home='a', outputs=[rel])
        a = Attempt('ml-bench-phi4-r3~1', t.id, 'b', 'b/0', '0', Req(4, 0, 1, 0), 'done', self.now - 30, self.now - 2)
        self.hub.attempts[a.id] = a
        t.state = 'verifying_outputs'
        self.hub.on_task_done(t, 'b', self.now, started_ts=self.now - 30)
        self.hub.relay.pump()
        self.hub.relay.pump()
        self.hub.relay.pump()

        self.assertEqual(t.state, 'outputs_missing')
        self.assertIn(f'pool:a already has another version of {rel}. x-sched does not replace results.', t.hdr['sync']['detail'])
        self.assertNotIn('check base task id', alerts[-1][1])

        t_tmo = self._sub('ml-tmo-check', line='ml', gpu_gib=4.0, home='a', outputs=['runs/ml-tmo-check/out.json'])
        t_tmo.state = 'verifying_outputs'
        t_tmo.hdr['sync'] = dict(state='sync_failed', pool='pool:a', err='transient ssh drop', ts=round(self.now - 10), verify_since=round(self.now - 120))
        a_tmo = Attempt('ml-tmo-check~1', t_tmo.id, 'b', 'b/0', '0', Req(4, 0, 1, 0), 'done', self.now - 200, self.now - 120)
        self.hub.attempts[a_tmo.id] = a_tmo
        self.hub.sync_tick(self.now)
        self.assertEqual(t_tmo.state, 'outputs_missing')
        self.assertIn('timed out', t_tmo.hdr['sync']['detail'])

    def test_rclone_crash_sanitized_and_per_host_429_backoff(self):
        pref = RT.rclone_cmd_prefix({'rclone': 'rclone', 'conf': '/tmp/r.conf'})
        self.assertIn('GOMAXPROCS=4', pref)
        raw_crash = "fatal error: runtime.newosproc\n    0x7f0ab4a56bda\nrdx    0x0\nrdi    0x2\nrsp    0x7f0a86ffc7b8\n"
        summary = R.Relay.summarize_rclone_err(raw_crash)
        self.assertIn('rclone_crash(node_fault)', summary)
        self.assertNotIn('rdx    0x0', summary)
        self.assertTrue(self.hub.relay._note_remote_drive_err('pool:a', raw_crash))

        res_bo = self.hub.drive.op_lease(
            {'action': 'backoff', 'scope': 'host', 'host': 'node-a', 'reason': '429 automated queries', 'wait_s': 900},
            self.now,
        )
        self.assertIn('node-a', res_bo['host_backoffs'])
        self.assertFalse(self.hub.drive.op_lease({'action': 'acquire', 'host': 'node-a', 'holder': 'u1', 'line': 'ml'}, self.now + 5)['granted'])
        self.assertTrue(self.hub.drive.op_lease({'action': 'acquire', 'host': 'node-b', 'holder': 'u1', 'line': 'ml'}, self.now + 5)['granted'])

    def test_failure_log_retained_why_artifacts_and_perf_receipt_profiles(self):
        ag = A.Agent.__new__(A.Agent)
        ag.root = os.path.join(self.td, 'ag_root')
        ag.work = os.path.join(self.td, 'ag_work')
        os.makedirs(os.path.join(ag.root, 'logs'), exist_ok=True)
        os.makedirs(os.path.join(ag.root, 'running'), exist_ok=True)
        os.makedirs(ag.work, exist_ok=True)
        ag.host = 'node-a'
        ag.cfg = {'reap_strays': False}
        ag.jobs = {'job1~1': {'attempt': 'job1~1', 'name': 'job1', 't0': self.now - 10, 'gpu': '0', 'gpu_gib': 20, 'rcpt': {}}}
        ag.procs = {}
        ag.waiting = {}
        emitted = []
        ag.emit = lambda ev, **kw: emitted.append((ev, kw))
        ag.receipt = lambda j, final=True: {'window_s': 10.0}
        _write(os.path.join(ag.root, 'logs', 'job1.log'), 'line 1\nBrokenPipeError: pipe closed\n')
        ag.finish(ag.jobs['job1~1'], 141)
        self.assertIn('SIGPIPE', emitted[0][1]['reason'])
        self.assertTrue(os.path.isfile(emitted[0][1]['receipt']['fail_log']))

        self.hub.artifacts['model-14b-awq'] = Artifact('model-14b-awq', kind='dataset', bytes=1024)
        self.hub.replicas['model-14b-awq'] = {'pool:a': '/storage/models/14b', 'pool:b': '/data/models/14b'}
        t = self._sub('job-art-why', line='ml', gpu_gib=20.0, needs=['model-14b-awq'])
        self.hub.round(self.now + 1)
        w = HH.why(self.hub, t.id)
        self.assertEqual(w['artifact_pools']['model-14b-awq']['pool:a'], '/storage/models/14b')

        rec_multi = os.path.join(self.td, 'perf-multi.md')
        _write(rec_multi, """
model: model-14b-awq
dtype: awq
gpu_busy: 0.85
vram_peak: 18.45/48 GiB
vram_peak[phi4/bf16/8192]: 33.12/48 GiB
weights_gib[phi4/bf16/8192]: 27.31 GiB
step_s: 0.5 s/step
cpu_util: 0.80
amp: on
tf32: on
num_workers: on
pin_memory: on
prefetch: on
batch_fill: on
compile: n/a — eager
no_thread_pin: on
preprocess_parallel: n/a — text
request_concurrency: on
""")
        sp_low = dict(name='bench-phi4', script='export DTYPE=bf16 MAX_LEN=8192\npython3 run.py\n', header={'gpu_gib': 22, 'kind': 'eval', 'perf_receipt': 'perf-multi.md'})
        with mock.patch.dict(os.environ, {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'}):
            probs_low, _, _ = PG.all_gpu_problems([sp_low], [sp_low['header']], [{'perf_receipt': 'perf-multi.md', 'kind': 'eval'}], self.td, now=self.now)
        self.assertTrue(any('model weights exceed request' in x for x in probs_low), probs_low)

    def test_dz_sustained_d_state_and_transient_daemon_filter(self):
        proc = os.path.join(self.td, 'fake_proc')
        os.makedirs(proc)
        hz = int(os.sysconf('SC_CLK_TCK') or 100)
        t0 = 10 * 86400.0
        old_start = int((t0 - 32.1 * 3600) * hz)
        _write_proc_entry(proc, 187486, comm='hermes', state='D', ppid=1, start_ticks=old_start, wchan='folio_wait_bit_common')
        _write_proc_entry(proc, 200001, comm='python3', state='D', ppid=1, start_ticks=old_start, wchan='rpc_wait_bit_killable')
        _write(os.path.join(proc, 'uptime'), f'{t0} 0.0\n')

        ag = A.Agent.__new__(A.Agent)
        ag.cfg = {'d_zombie_min_age_s': 86400.0}
        self.assertEqual(ag.scan_d_zombies({200001: ('hung-job', 'ml')}, proc=proc), [])
        _write(os.path.join(proc, 'uptime'), f'{t0 + 30.0} 0.0\n')
        _write_proc_entry(proc, 187486, comm='hermes', state='S', ppid=1, start_ticks=old_start, wchan='do_epoll_wait')
        self.assertEqual(ag.scan_d_zombies({200001: ('hung-job', 'ml')}, proc=proc), [])
        _write(os.path.join(proc, 'uptime'), f'{t0 + 65.0} 0.0\n')
        _write_proc_entry(proc, 187486, comm='hermes', state='D', ppid=1, start_ticks=old_start, wchan='folio_wait_bit_common')
        zs = ag.scan_d_zombies({200001: ('hung-job', 'ml')}, proc=proc)
        self.assertEqual([z['pid'] for z in zs], [200001])


if __name__ == '__main__':
    unittest.main()
