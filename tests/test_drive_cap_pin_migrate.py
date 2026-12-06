"""Regression tests for SF-20261204-0341-a747:
1. Drive reachability capability probe (`drive` / `no_drive`) in agent.py + auto-routing
   `rclone` / Drive jobs away from `no_drive` hosts in hub.py / solver.py.
2. `soften_pin` & `auto_unpin` shared-FS hardcoded absolute-path guard (even under
   `no_privacy_rules=True` / `eval_holdout`) + `shared_fs_pool` pin_reason enum.
3. Host/machine-level `migrate` (`--to <host> --replace`, `host:<name>`, `hosts_set`/`hosts_add`,
   returning back to full pool via `--to pool:<id> --replace`) across both GPU and CPU `best_fast`
   paths without solver cache collisions.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
XK = os.path.dirname(HERE) if os.path.isfile(os.path.join(os.path.dirname(HERE), 'hub.py')) else os.path.join(os.path.dirname(HERE), 'x_sched', 'kernel')
sys.path.insert(0, XK)
sys.path.insert(0, HERE)

import agent as A  # noqa: E402
import hub as H  # noqa: E402
import solver  # noqa: E402
import xctl  # noqa: E402
from schema import Req, SlotV, TaskV  # noqa: E402


def mk_hub(td: str) -> H.Hub:
    cfg = dict(
        db=os.path.join(td, 'hub.db'),
        archive_dir=os.path.join(td, 'archive'),
        events=os.path.join(td, 'events.jsonl'),
        view=os.path.join(td, 'view.json'),
        code_dir=os.path.join(td, 'code'),
        keys={},
        stale_s=600,
        pin_soften={'enabled': True},
    )
    return H.Hub(cfg, td)


def add_host(hub: H.Hub, name: str, pool: str, now: float, *,
             cards: dict[str, float] | None = None, cpu: float = 32.0,
             ram: float = 128.0, caps: list[str] | None = None,
             load1m: float = 0.0):
    gpus = {idx: dict(tier='80g', limit_gib=gib, state='up') for idx, gib in (cards or {}).items()}
    hub.op_poll(dict(host=name, hb=dict(
        pool=pool, cpu=cpu, cpu_phys=cpu, ram_gib=ram,
        paused=False, caps=list(caps or []), cards=gpus, running=[], load1m=load1m,
    )), now)


class DriveCapPinMigrateTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        self.now = time.time()
        self.hub = mk_hub(self.td)

    def tearDown(self):
        self._td.cleanup()

    # ------------------------------------------------------------------ Fix 1: drive / no_drive cap
    def test_agent_detect_capabilities_drive_probe_and_overrides(self):
        ag = A.Agent.__new__(A.Agent)
        ag.cfg = {'caps': []}
        with mock.patch.object(A.shutil, 'which', return_value=None), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop('XK_SKIP_DRIVE_PROBE', None)
            with mock.patch.object(ag, '_probe_drive_access', return_value=True):
                ag.detect_capabilities()
            self.assertIn('drive', ag.caps)
            self.assertNotIn('no_drive', ag.caps)

            with mock.patch.object(ag, '_probe_drive_access', return_value=False):
                ag.detect_capabilities()
            self.assertIn('no_drive', ag.caps)
            self.assertNotIn('drive', ag.caps)

            # Manual config override wins without probing
            ag.cfg = {'caps': ['no_drive']}
            with mock.patch.object(ag, '_probe_drive_access', side_effect=AssertionError('must not probe when overridden')):
                ag.detect_capabilities()
            self.assertEqual(ag.caps, ['no_drive'])

            # drive_probe=False skips probing cleanly
            ag.cfg = {'caps': [], 'drive_probe': False}
            with mock.patch.object(ag, '_probe_drive_access', side_effect=AssertionError('must not probe when disabled')):
                ag.detect_capabilities()
            self.assertEqual(ag.caps, [])

    def test_rclone_job_avoids_no_drive_host_while_regular_job_uses_it(self):
        # 3 hosts in the same shared pool: node-bad has no_drive, node-good1/2 have drive
        add_host(self.hub, 'node-bad', 'pool:shared', self.now, cards={'0': 80.0}, cpu=64, load1m=0.0, caps=['no_drive'])
        add_host(self.hub, 'node-good', 'pool:shared', self.now, cards={'0': 80.0}, cpu=32, load1m=4.0, caps=['drive'])

        self.assertTrue(H.script_needs_drive('#!/bin/bash\nrclone copy gdrive-own:a /tmp/a\n'))
        self.assertTrue(H.script_needs_drive('#!/bin/bash\npython3 run.py --rclone-conf /tmp/rclone-local.conf\n'))
        self.assertFalse(H.script_needs_drive('#!/bin/bash\n# comment mentions rclone gdrive-own:\npython3 run.py\n'))

        # Job invoking rclone (no explicit requires_cap=drive!) must auto-require drive and skip node-bad
        rclone_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=0\n# cpu=4\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: shared scratch\n'
            'python3 extract.py --rclone-conf /storage/work/rclone-local.conf\n'
        )
        res = self.hub.op_submit([{'name': 'drv-auto', 'script': rclone_script}], self.now)
        self.assertEqual(res['accepted'], ['drv-auto'])

        # Regular job without rclone can freely land on the lower-cost node-bad
        plain_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=0\n# cpu=4\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: shared scratch\n'
            'python3 extract.py --mode local\n'
        )
        res2 = self.hub.op_submit([{'name': 'plain-job', 'script': plain_script}], self.now)
        self.assertEqual(res2['accepted'], ['plain-job'])

        snap = self.hub.build_snapshot(self.now)
        decs = {d.task: d.slot for d in solver.solve(snap, self.now) if d.kind == 'run'}
        self.assertEqual(decs['drv-auto'], 'node-good/cpu', 'rclone job must avoid no_drive host node-bad')
        self.assertEqual(decs['plain-job'], 'node-bad/cpu', 'non-Drive job should still use idle no_drive host')

        # explain() / why() gives explicit no_drive message
        self.hub.snap = snap
        self.hub.publish(self.now, 0.0, 0)
        ex = solver.explain(snap, 'drv-auto', self.now)
        bad_row = next(r for r in ex['hosts'] if r['host'] == 'node-bad')
        self.assertIn('no_drive', bad_row['reason'])

    def test_rclone_job_backward_compat_when_no_host_probed_drive(self):
        add_host(self.hub, 'legacy-a', 'pool:shared', self.now, cards={'0': 24.0}, caps=[])
        sc = '#!/usr/bin/env bash\n# line=line-a\n# gpu_gib=0\nrclone copy gdrive-own:x /tmp/x\n'
        self.hub.op_submit([{'name': 'drv-legacy', 'script': sc}], self.now)
        snap = self.hub.build_snapshot(self.now)
        decs = [d for d in solver.solve(snap, self.now) if d.kind == 'run']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'legacy-a/cpu')

    # ------------------------------------------------------------------ Fix 2: soften_pin & shared_fs_pool
    def test_soften_pin_keeps_hardcoded_shared_fs_paths_even_under_no_privacy_rules(self):
        self.hub.cfg['no_privacy_rules'] = True
        self.hub.policy = {'no_privacy_rules': True, 'colab': {'enabled': True}}
        add_host(self.hub, 'v1', 'pool:shared', self.now, cards={'0': 80.0})
        add_host(self.hub, 'q1', 'pool:other', self.now, cards={'0': 24.0})
        add_host(self.hub, 'colab', 'pool:drive', self.now, cards={'0': 22.0}, caps=['colab'])

        # 1) eval_holdout + hardcoded unaliased /storage/... absolute path MUST NOT soften (neither to pool:other nor Colab)
        hard_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=0\n# pools=pool:shared\n'
            '# pin_reason=eval_holdout: shared fs paths\n'
            '/storage/env/bin/python -u extract.py --out-dir /storage/exp/out\n'
        )
        res = self.hub.op_submit([{'name': 'hard-path-eval', 'script': hard_script}], self.now)
        self.assertEqual(res['accepted'], ['hard-path-eval'])
        t = self.hub.tasks['hard-path-eval']
        self.assertEqual(t.pools, ['pool:shared'], 'unaliased host absolute path must prevent pin softening')
        self.assertNotIn('pin_softened', t.hdr)
        self.assertIn('pin_kept_why', t.hdr)

        # 2) shared_fs_pool enum is accepted by pin_gate and NEVER softened even without abs paths in bash wrapper
        sfs_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=8\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: reads shared cluster storage inside python\n'
            'python3 run_shared.py\n'
        )
        res2 = self.hub.op_submit([{'name': 'sfs-job', 'script': sfs_script}], self.now)
        self.assertEqual(res2['accepted'], ['sfs-job'])
        t2 = self.hub.tasks['sfs-job']
        self.assertEqual(t2.pools, ['pool:shared'])
        self.assertNotIn('pin_softened', t2.hdr)

        # 3) Portable eval_holdout job using ${XK_STAGE_DS:-/storage/ds} STILL softens cleanly!
        port_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=8\n# pools=pool:shared\n'
            '# pin_reason=eval_holdout: portable env fallback\n'
            'DATA="${XK_STAGE_DS:-/storage/ds}"\n'
            'python3 run.py --data "$DATA"\n'
        )
        res3 = self.hub.op_submit([{'name': 'portable-eval', 'script': port_script}], self.now)
        self.assertEqual(res3['accepted'], ['portable-eval'])
        t3 = self.hub.tasks['portable-eval']
        self.assertIsNone(t3.pools, 'portable ${XK_STAGE_*:-...} fallback must still allow pin softening')
        self.assertIn('pin_softened', t3.hdr)

    def test_host_credentials_pin_and_secret_script_never_soften_under_no_privacy_rules(self):
        """SF-20261206-2000-1528: host_credentials enum + local secret refs stay hard-pinned; softened API/sealed job restores pin on first off-pool failure."""
        self.hub.cfg['no_privacy_rules'] = True
        self.hub.policy = {'no_privacy_rules': True, 'colab': {'enabled': True}}
        add_host(self.hub, 'node-1', 'pool:shared', self.now, cards={'0': 80.0})
        add_host(self.hub, 'other-1', 'pool:other', self.now, cards={'0': 80.0})

        hc_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# kind=api\n# gpu_gib=0\n# pools=pool:shared\n'
            '# pin_reason=host_credentials: API secrets only on orchestrator\n'
            'python3 run_api.py\n'
        )
        r1 = self.hub.op_submit([{'name': 'api-hc', 'script': hc_script}], self.now)
        self.assertEqual(r1['accepted'], ['api-hc'])
        t1 = self.hub.tasks['api-hc']
        self.assertEqual(t1.pools, ['pool:shared'])
        self.assertNotIn('pin_softened', t1.hdr)

        sec_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# kind=api\n# gpu_gib=0\n# pools=pool:shared\n'
            '# pin_reason=sealed_data: local deepseek env\n'
            'source "$HOME/orch/.secrets/deepseek.env"\n'
            'python3 run_api.py\n'
        )
        r2 = self.hub.op_submit([{'name': 'api-sec-ref', 'script': sec_script}], self.now)
        self.assertEqual(r2['accepted'], ['api-sec-ref'])
        t2 = self.hub.tasks['api-sec-ref']
        self.assertEqual(t2.pools, ['pool:shared'])
        self.assertNotIn('pin_softened', t2.hdr)
        self.assertIn('本机凭据', t2.hdr.get('pin_kept_why', ''))

        soft_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# kind=api\n# gpu_gib=0\n# max_retries=3\n# pools=pool:shared\n'
            '# pin_reason=sealed_data: credentials loaded inside python helper\n'
            'python3 launch_wrapper.py\n'
        )
        r3 = self.hub.op_submit([{'name': 'api-soft-restore', 'script': soft_script}], self.now)
        self.assertEqual(r3['accepted'], ['api-soft-restore'])
        t3 = self.hub.tasks['api-soft-restore']
        self.assertIsNone(t3.pools)
        self.assertIn('pin_softened', t3.hdr)

        att = H.Attempt(
            id='api-soft-restore~1', task='api-soft-restore', host='other-1', slot='other-1/cpu',
            state='running', dispatched_ts=self.now, started_ts=self.now + 1,
        )
        self.hub.attempts[att.id] = att
        t3.state = 'running'
        self.hub.end_attempt(att, 1, self.now + 12, 'exit=1: FileNotFoundError deepseek.env')
        self.assertEqual(t3.pools, ['pool:shared'])
        self.assertEqual(t3.state, 'pending')
        self.assertNotIn('pin_softened', t3.hdr)
        self.assertEqual(t3.hdr['pin_restored']['orig'], ['pool:shared'])
        self.assertEqual(t3.hdr['pin_restored']['failed_host'], 'other-1')

    # ------------------------------------------------------------------ Fix 3: host-level migrate
    def test_migrate_machine_level_target_cpu_and_gpu_without_cache_collision(self):
        # Multi-host pool:shared with 3 nodes: node-2 is completely idle/huge, node-1 is slightly busier
        add_host(self.hub, 'node-1', 'pool:shared', self.now, cards={'0': 80.0}, cpu=32, load1m=8.0)
        add_host(self.hub, 'node-2', 'pool:shared', self.now, cards={'0': 80.0}, cpu=64, load1m=0.0)
        add_host(self.hub, 'node-3', 'pool:shared', self.now, cards={'0': 80.0}, cpu=64, load1m=0.0)
        add_host(self.hub, 'other-1', 'pool:other', self.now, cards={'0': 80.0}, cpu=64, load1m=0.0)

        cpu_sc = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=0\n# cpu=4\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: multi-host shared fs\n'
            'python3 run.py\n'
        )
        gpu_sc = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=8\n# cpu=4\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: multi-host shared fs\n'
            'python3 train.py\n'
        )
        self.hub.op_submit([
            {'name': 'cpu-pin', 'script': cpu_sc},
            {'name': 'cpu-sib', 'script': cpu_sc},
            {'name': 'gpu-pin', 'script': gpu_sc},
        ], self.now)

        # Migrate cpu-pin & gpu-pin to single machine node-1 (--replace)
        r1 = self.hub.op_update('cpu-pin', {'pools_set': ['node-1']})
        r2 = self.hub.op_update('gpu-pin', {'pools_set': ['host:node-1']})
        self.assertEqual(r1['pools'], ['pool:shared'])
        self.assertEqual(r1['hdr']['target_hosts'], ['node-1'])
        self.assertEqual(r2['pools'], ['pool:shared'])
        self.assertEqual(r2['hdr']['target_hosts'], ['node-1'])

        snap = self.hub.build_snapshot(self.now)
        decs = {d.task: d.slot for d in solver.solve(snap, self.now) if d.kind == 'run'}
        # cpu-pin & gpu-pin MUST land strictly on node-1 even though node-2/node-3 have lower CPU cost
        self.assertEqual(decs['cpu-pin'], 'node-1/cpu')
        self.assertEqual(decs['gpu-pin'], 'node-1/0')
        # cpu-sib (same pool, no target_hosts) must NOT suffer best_fast/elig cache collision and takes idle node-2 or node-3
        self.assertIn(decs['cpu-sib'], ('node-2/cpu', 'node-3/cpu'))

        # why() exposes target_hosts and per-host rejection reason
        self.hub.snap = snap
        self.hub.publish(self.now, 0.0, 0)
        w = H.why(self.hub, 'cpu-pin', unpin=True)
        self.assertEqual(w.get('target_hosts'), ['node-1'])
        n2_row = next(r for r in w['hosts'] if r['host'] == 'node-2')
        self.assertIn('not in target hosts', n2_row['reason'])

        # pools_add on host-pinned task appends node-3 while keeping node-2 excluded
        r3 = self.hub.op_update('cpu-pin', {'pools_add': ['node-3']})
        self.assertEqual(r3['hdr']['target_hosts'], ['node-1', 'node-3'])

        # pools_set with pool:shared clears target_hosts back to full pool
        r4 = self.hub.op_update('cpu-pin', {'pools_set': ['pool:shared']})
        self.assertEqual(r4['pools'], ['pool:shared'])
        self.assertNotIn('target_hosts', r4['hdr'])

        # Mixed target: node-1 + pool:other -> expands pool:other hosts cleanly
        r5 = self.hub.op_update('cpu-pin', {'pools_set': ['node-1', 'pool:other']})
        self.assertEqual(r5['pools'], ['pool:other', 'pool:shared'])
        self.assertEqual(r5['hdr']['target_hosts'], ['node-1', 'other-1'])

        # Unknown host raises ValueError
        with self.assertRaises(ValueError):
            self.hub.op_update('cpu-pin', {'pools_set': ['host:does-not-exist']})

    def test_xctl_migrate_output_includes_hosts_when_pinned(self):
        fake_host_resp = {'pools': ['pool:shared'], 'hdr': {'target_hosts': ['node-1']}}
        fake_pool_resp = {'pools': ['pool:shared'], 'hdr': {}}
        with mock.patch.object(xctl, 'post', return_value=fake_host_resp), \
             mock.patch('builtins.print') as mprint:
            xctl.main(['migrate', 'job-a', '--to', 'node-1', '--replace'])
            out = json.loads(mprint.call_args[0][0])
            self.assertEqual(out['job-a'], {'pools': ['pool:shared'], 'hosts': ['node-1']})

        with mock.patch.object(xctl, 'post', return_value=fake_pool_resp), \
             mock.patch('builtins.print') as mprint:
            xctl.main(['migrate', 'job-a', '--to', 'pool:shared', '--replace'])
            out = json.loads(mprint.call_args[0][0])
            self.assertEqual(out['job-a'], ['pool:shared'])


if __name__ == '__main__':
    unittest.main()
