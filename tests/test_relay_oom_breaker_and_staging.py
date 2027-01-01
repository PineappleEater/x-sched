"""Relay, OOM escalation, failure breaker and staging regression tests:
1) HTTP CONNECT proxy health check (_proxy_can_connect / _local_drive_env)
2) Same-path re-run add-only sync preservation stops infinite sync_tick retry loop
3) Sibling VRAM escalation on GPU_OOM (OOM_QUOTA) prevents sibling cascades
4) Quick-fail (<120s) family circuit breaker trips at quick_breaker_n=3 while ignoring Colab stage_fail
5) batched_clustered_partial_spearman_ci exactness & speed
"""
import math
import os
import random
import secrets
import socket
import sys
import tempfile
import threading
import time
import unittest
import importlib.util
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None

from own_home import setUpModule  # noqa: E402, F401
from x_sched.client import code_files, hub_api, send_code
from x_sched.kernel import hub as H  # noqa: E402
from x_sched.kernel import relay as R  # noqa: E402
from x_sched.kernel.schema import Artifact, Attempt, Slot  # noqa: E402
from x_sched.perf_kit import batched_clustered_partial_spearman_ci  # noqa: E402


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


class RelayOomBreakerStagingTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        td = self.td = self._td.name
        key = os.path.join(td, 'admin.key')
        _write(key, secrets.token_hex(16))
        self.dirs = {p: dict(work=os.path.join(td, p[5:], 'work'), data=os.path.join(td, p[5:], 'data')) for p in ('pool:a', 'pool:b')}
        for d in self.dirs.values():
            os.makedirs(d['work'])
            os.makedirs(d['data'])
        cfg = dict(
            keys=dict(admin=key),
            db=os.path.join(td, 'hub.db'),
            stale_s=60,
            pools_of_host={'a': 'pool:a', 'b': 'pool:b'},
            pools={'pool:a': {'ssh': 'host-a'}, 'pool:b': {'ssh': 'host-b'}},
            line_home={'sm': 'pool:a'},
            relay=dict(inline=True, agent_configs=os.path.join(td, 'none'), pool_dirs=self.dirs),
        )
        self.hub = H.Hub(cfg, td)
        self.now = time.time()
        for name, pool in (('a', 'pool:a'), ('b', 'pool:b')):
            self.hub.hosts[name] = dict(pool=pool, last=self.now, hb={}, cpu=32.0, ram=64.0, paused=False, caps=frozenset(), shared=[], cpu_phys=0.0)
            self.hub.slots[f'{name}/0'] = Slot(f'{name}/0', name, '0', '24g', 24.0, pool)

    def tearDown(self):
        self.hub.db.con.close()
        self._td.cleanup()

    def _sub(self, name, script='#!/usr/bin/env bash\nexit 1\n', **hdr):
        r = self.hub.op_submit([dict(name=name, script=script, header=hdr)], self.now)
        self.assertEqual(r['accepted'], [name], r)
        return self.hub.tasks[name]

    def test_proxy_can_connect_rejects_502_and_accepts_200(self):
        def serve_once(status_line):
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(('127.0.0.1', 0))
            srv.listen(1)
            port = srv.getsockname()[1]

            def worker():
                try:
                    conn, _ = srv.accept()
                    with conn:
                        conn.recv(512)
                        conn.sendall(status_line + b'\r\n\r\n')
                finally:
                    srv.close()

            threading.Thread(target=worker, daemon=True).start()
            return f'http://127.0.0.1:{port}'

        bad_url = serve_once(b'HTTP/1.1 502 Bad Gateway')
        self.assertFalse(R.Relay._proxy_can_connect(bad_url, timeout=1.0))

        ok_url = serve_once(b'HTTP/1.1 200 Connection established')
        self.assertTrue(R.Relay._proxy_can_connect(ok_url, timeout=1.0))

    def test_deterministic_relay_errors_stop_immediately_while_network_retries(self):
        cases = [
            ('run792-r0', 'dst_conflict', 'sha256 mismatch on pool:a: 111122223333 != aaaa1111bbbb (add-only: existing differing files on destination were preserved)'),
            ('run792-r1', 'src_missing', 'transfer pool:b->pool:a: tar: runs/r792/out.json: Cannot stat: No such file or directory'),
            ('run792-r2', 'arg_too_long', 'OSError: [Errno 7] Argument list too long'),
        ]
        for idx, (tname, expected_kind, err_msg) in enumerate(cases):
            t = self._sub(
                tname,
                f'#!/usr/bin/env bash\necho new > "$XP_WORK/runs/{tname}/out.json"\n',
                line='sm', gpu_gib=4.0, outputs=[f'runs/{tname}/out.json'],
            )
            t.state = 'done'
            self.hub.done_host[t.id] = 'b'
            art = Artifact(f'work:{tname}', f'{idx:032x}', 12, 'normal', 'work', None, [f'runs/{tname}/out.json'], 'work', self.now)
            self.hub.artifacts[art.id] = art
            self.hub.replicas[art.id] = {'pool:b': '$XP_WORK'}
            t.hdr['sync'] = dict(state='syncing', pool='pool:a', src='pool:b', sha=art.sha256, ts=round(self.now))

            job = dict(kind='copy', key=('copy', art.id, 'pool:a'), aid=art.id, src='pool:b', dst='pool:a',
                       purpose='sync', task=t.id, add_only=True, result=dict(ok=False, err=err_msg))
            self.hub.on_relay(job)

            sync_info = t.hdr['sync']
            self.assertEqual(sync_info['state'], 'sync_failed')
            self.assertTrue(sync_info['deterministic'])
            self.assertEqual(sync_info['err_kind'], expected_kind)
            self.assertTrue(sync_info.get('action'))
            self.assertEqual(self.hub.port_cool.get(('fail', art.id, 'pool:a'), 0), 0)
            self.hub.sync_tick(self.now + 7200)
            self.hub.backfill(self.now + 7200)
            self.assertFalse(self.hub.relay_copy(art.id, 'pool:b', 'pool:a', self.now + 7200, purpose='sync', task=t.id))
            self.assertEqual(t.hdr['sync']['state'], 'sync_failed')

        tn = self._sub('run792-net', '#!/usr/bin/env bash\necho ok > "$XP_WORK/runs/net/o.json"\n',
                       line='sm', gpu_gib=4.0, outputs=['runs/net/o.json'])
        art_n = Artifact('work:run792-net', 'f' * 32, 8, 'normal', 'work', None, ['runs/net/o.json'], 'work', self.now)
        self.hub.artifacts[art_n.id] = art_n
        self.hub.replicas[art_n.id] = {'pool:b': '$XP_WORK'}
        tn.hdr['sync'] = dict(state='syncing', pool='pool:a', src='pool:b', sha=art_n.sha256, ts=round(self.now))
        self.hub.on_relay(dict(kind='copy', key=('copy', art_n.id, 'pool:a'), aid=art_n.id, src='pool:b', dst='pool:a',
                               purpose='sync', task=tn.id, result=dict(ok=False, err='ssh: Connection timed out')))
        self.assertFalse(tn.hdr['sync']['deterministic'])
        self.assertEqual(tn.hdr['sync']['err_kind'], 'network')
        self.assertEqual(self.hub.port_cool.get(('fail', art_n.id, 'pool:a')), 1)

    def test_gpu_oom_escalate_propagates_to_pending_siblings(self):
        t0 = self._sub('oomfam-s0', line='sm', gpu_gib=6.0)
        t1 = self._sub('oomfam-s1', line='sm', gpu_gib=6.0)
        t2 = self._sub('oomfam-s2', line='sm', gpu_gib=12.0)
        t0.state = 'running'
        a0 = Attempt('oomfam-s0~1', 'oomfam-s0', 'a', 'a/0', '0', t0.req, 'running', self.now - 30, self.now - 30)
        a0.receipt = {'vram_peak_gib': 5.9}
        self.hub.attempts[a0.id] = a0
        self.hub.end_attempt(a0, 1, self.now, 'GPU_OOM: OOM_QUOTA(5.9G/6G) CUDA out of memory')

        self.assertEqual((t0.state, t0.req.vram), ('pending', 10.0))
        self.assertEqual(t1.req.vram, 10.0)
        self.assertEqual(t2.req.vram, 12.0)

    def test_quick_fail_breaker_trips_at_3_and_ignores_colab_stage_fail(self):
        self.hub.pool_of['colab'] = 'pool:drive'
        self.hub.hosts['colab'] = dict(pool='pool:drive', last=self.now, hb={}, cpu=8.0, ram=16.0,
                                       paused=False, caps=frozenset({'colab'}), shared=[], cpu_phys=0.0)
        self.hub.slots['colab/0'] = Slot('colab/0', 'colab', '0', 't4', 15.0, 'pool:drive', frozenset({'colab'}))
        for i in range(4):
            self._sub(f'qfam-s{i}', line='sm', gpu_gib=2.0, max_retries=0)
        t0 = self.hub.tasks['qfam-s0']
        for k in range(3):
            t0.state = 'running'
            ac = Attempt(f'qfam-s0~c{k}', 'qfam-s0', 'colab', 'colab/0', '0', t0.req, 'running', self.now, self.now)
            self.hub.attempts[ac.id] = ac
            self.hub.end_attempt(ac, 76, self.now + 10, 'rc=76')
        self.assertNotIn(t0.family, self.hub.breaker.fam_hold)

        for i in range(3):
            ti = self.hub.tasks[f'qfam-s{i}']
            ti.state = 'running'
            ai = Attempt(f'qfam-s{i}~1', ti.id, 'a', 'a/0', '0', ti.req, 'running', self.now + 20, self.now + 20)
            self.hub.attempts[ai.id] = ai
            self.hub.end_attempt(ai, 2, self.now + 35, 'rc=2')
            if i < 2:
                self.assertNotIn(ti.family, self.hub.breaker.fam_hold)
        self.assertIn(t0.family, self.hub.breaker.fam_hold)
        self.assertEqual(self.hub.breaker.fam_hold[t0.family].get('kind'), 'quick')

    @unittest.skipUnless(_HAS_NUMPY, "numpy is optional; bootstrap CI path needs it")
    def test_batched_clustered_partial_spearman_ci(self):
        rng = random.Random(7)
        clusters = [f'subj-{i // 10}' for i in range(200)]
        cov = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(200)]
        sig = [rng.gauss(0, 1) for _ in range(200)]
        ref = [0.6 * cov[i][0] + 0.7 * sig[i] + 0.2 * rng.gauss(0, 1) for i in range(200)]
        c0 = [0.6 * cov[i][0] + 0.1 * sig[i] + rng.gauss(0, 1) for i in range(200)]
        c1 = [0.6 * cov[i][0] + 0.65 * sig[i] + 0.2 * rng.gauss(0, 1) for i in range(200)]
        out = batched_clustered_partial_spearman_ci(
            [c0, c1], ref, cov, clusters, baseline_idx=0, n_boot=300, seed=11, device='cpu'
        )
        self.assertEqual(len(out), 2)
        self.assertEqual((out[1]['n'], out[1]['n_clusters']), (200, 20))
        self.assertGreater(out[1]['rho'], out[0]['rho'] + 0.25)
        self.assertGreater(out[1]['delta_ci_low'], 0.0)
        self.assertTrue(math.isfinite(out[1]['delta_p_two_sided']))

    def test_pack_code_zeroes_gzip_mtime_and_dedupes_shards(self):
        from unittest import mock
        src = tempfile.mkdtemp()
        os.makedirs(os.path.join(src, 'proj'))
        _write(os.path.join(src, 'proj', 'main.py'), 'print(42)\n')
        with mock.patch('time.time', return_value=1700000000.0):
            sha1, b1 = code_files.pack_code(['proj'], src)
        with mock.patch('time.time', return_value=1700099999.0):
            sha2, b2 = code_files.pack_code(['proj'], src)
        self.assertEqual(b1[4:8], b'\x00\x00\x00\x00')
        self.assertEqual((sha1, b1), (sha2, b2))
        posts = []
        specs = [dict(name=f's{i}', script='#!/usr/bin/env bash\n# code=proj\nexit 0\n', header={}) for i in range(5)]
        with mock.patch.object(hub_api, 'post', side_effect=lambda p, o, actor=None: posts.append(o['sha'])):
            send_code.ship_code(specs, root=src)
        self.assertEqual(posts, [sha1])
        self.assertEqual({s['header']['code_sha'] for s in specs}, {sha1})

    def test_bwrap_mounts_and_debug_single_host_guard(self):
        import io
        from contextlib import redirect_stderr
        from x_sched.kernel import xctl
        from x_sched.kernel.schema import header
        from x_sched.gates import perf_gate
        from x_sched.perf_kit import bwrap_mounts, bwrap_ro_bind_args

        td = tempfile.mkdtemp()
        real_dir = os.path.join(td, 'nas', '.envpack', 'python', 'cpython-3.10.12-real', 'bin')
        shim_dir = os.path.join(td, 'nas', '.envpack', 'python', 'cpython-3.10-shim', 'bin')
        venv_dir = os.path.join(td, 'envs', 'sm-vllm', 'bin')
        for d in (real_dir, shim_dir, venv_dir):
            os.makedirs(d, exist_ok=True)
        real_py = os.path.join(real_dir, 'python3.10')
        _write(real_py, '#!/bin/sh\nexit 0\n')
        os.chmod(real_py, 0o755)
        os.symlink('../../cpython-3.10.12-real/bin/python3.10', os.path.join(shim_dir, 'python3.10'))
        venv_py = os.path.join(venv_dir, 'python')
        os.symlink(os.path.join(shim_dir, 'python3.10'), venv_py)
        mounts = bwrap_mounts(venv_py, include_system=False)
        for sub in ('envs/sm-vllm', 'nas/.envpack/python/cpython-3.10-shim', 'nas/.envpack/python/cpython-3.10.12-real'):
            exp = os.path.normpath(os.path.join(td, sub))
            self.assertTrue(any(exp == m or exp.startswith(m.rstrip('/') + '/') for m in mounts), (exp, mounts))
        self.assertEqual(len(bwrap_ro_bind_args(venv_py, include_system=False)), 3 * len(mounts))

        formal_spec = [dict(
            name='sm793-raw20-main-14b-s2',
            script='#!/usr/bin/env bash\n# kind=eval\n# ckpts=4\n# gpu_gib=12\n# est_h=0.8\n# perf_exempt=validated short eval\n# pools=pool:a\n# pin_reason=debug_single_host: leftover\necho ok\n',
            header={},
        )]
        rf = perf_gate.check(formal_spec, header, self.td)
        self.assertTrue(any('debug_single_host' in p and 'hw_timing_fairness' in p for p in rf['problems']), rf['problems'])

        cp_spec = [dict(
            name='sm793-cp-bad',
            script='#!/usr/bin/env bash\n# kind=eval\n# ckpts=4\n# gpu_gib=8\n# est_h=0.2\n# perf_probe=1\ncp -a /storage/data/toolbox /tmp/tb\n',
            header={},
        )]
        rcp = perf_gate.check(cp_spec, header, self.td)
        self.assertTrue(any('nas_cp_tree' in p and 'stage_bundle_to_local_tmp' in p for p in rcp['problems']), rcp['problems'])

        self.hub.cfg['pin_soften'] = dict(enabled=True, debug_max_est_s=3600.0, debug_max_24h=1)
        self.hub.op_submit([dict(name='dbg-s0', script='#!/usr/bin/env bash\nsleep 1\n',
                                 header=dict(line='sm', gpu_gib=4.0, est_s=600, pools=['pool:a'], pin_reason='debug_single_host: s0'))], self.now)
        r2 = self.hub.op_submit([dict(name='dbg-s1', script='#!/usr/bin/env bash\nsleep 1\n',
                                      header=dict(line='sm', gpu_gib=4.0, est_s=600, pools=['pool:a'], pin_reason='debug_single_host: s1'))], self.now + 1)
        self.assertIn('warnings', r2)
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            xctl.show_submit(r2, as_json=False)
        self.assertIn('WARNING dbg-s1: PIN_SOFTENED', err_buf.getvalue())

    def test_stage_register_pool_validation_and_job_env_stage_paths(self):
        import argparse
        import json
        from x_sched.kernel import agent as A
        from x_sched.client import staging

        with self.assertRaisesRegex(ValueError, r"unknown pool 'pool:aa'.*pool:a"):
            self.hub.op_stage(dict(register=dict(id='sots-d3-resp', sha256='ab' * 32, bytes=1024,
                                                 pool='pool:aa', path='/data/sots-d3')), self.now)
        self.assertNotIn('sots-d3-resp', self.hub.artifacts)

        self.hub.op_stage(dict(register=dict(id='sots-d3-resp', sha256='ab' * 32, bytes=1024,
                                             pool='a', path='$XP_DATA/stage/sots-d3-resp')), self.now)
        self.assertEqual(self.hub.replicas['sots-d3-resp']['pool:a'], '$XP_DATA/stage/sots-d3-resp')

        fake_snap = lambda _p: dict(slots={'a/0': {'host': 'node-alpha', 'pool': 'pool:alpha'}}, artifacts={})
        self.assertEqual(
            staging.resolve_pool(argparse.Namespace(pool=None, path='phd-data/sm/raw', remote=None, allow_unknown_pool=False), snap_fn=fake_snap),
            'pool:drive',
        )
        self.assertEqual(
            staging.resolve_pool(argparse.Namespace(pool='auto', path='/data/x', remote='user@node-alpha-direct', allow_unknown_pool=False), snap_fn=fake_snap),
            'pool:alpha',
        )
        # 12-02: client delegates authoritative unknown-pool rejection to hub (which knows shared pools)
        self.assertEqual(
            staging.resolve_pool(argparse.Namespace(pool='pool:alph', path='/data/x', remote=None, allow_unknown_pool=False), snap_fn=fake_snap),
            'pool:alph',
        )
        prod_snap = lambda _p: dict(hosts={'hub-host': {'pool': 'pool:hub'}, 'node-a': {'pool': 'pool:alpha'}},
                                    slots={'hub-host/0': {'host': 'hub-host'}, 'node-a/0': {'host': 'node-a'}})
        for pl in ('pool:hub', 'pool:alpha-shared'):
            self.assertEqual(staging.resolve_pool(argparse.Namespace(pool=pl, path='/x', remote=None, allow_unknown_pool=False),
                                                      snap_fn=prod_snap), pl)
        self.assertEqual(staging.resolve_pool(argparse.Namespace(pool='auto', path='/x', remote='node-a', allow_unknown_pool=False),
                                                  snap_fn=prod_snap), 'pool:alpha')

        t = self._sub('sots-p2r2-d3', '#!/usr/bin/env bash\necho "$XK_STAGE_SOTS_D3_RESP"\n',
                      line='sm', gpu_gib=4.0, needs=['sots-d3-resp'])
        sp = self.hub.task_stage_paths(t, 'a', 'pool:a')
        self.assertEqual(sp, {'sots-d3-resp': '$XP_DATA/stage/sots-d3-resp'})

        key = os.path.join(self.td, 'admin.key')
        ag_root = os.path.join(self.td, 'ag_root')
        xp_data = os.path.join(self.td, 'xp_data_dir')
        os.makedirs(xp_data, exist_ok=True)
        ag_cfg = os.path.join(self.td, 'agent_test.json')
        with open(ag_cfg, 'w') as f:
            json.dump(dict(host='a', hub='http://127.0.0.1:9', key_file=key, root=ag_root,
                           work=self.dirs['pool:a']['work'], env={'XP_DATA': xp_data}), f)
        ag = A.Agent(ag_cfg)
        env = ag.job_environment(dict(
            name='sots-p2r2-d3', task='sots-p2r2-d3', attempt='sots-p2r2-d3~1',
            gpu='0', gpu_gib=4.0, cpu=2, stage_paths=sp,
            wait_stage=['legacy-ds.v1', 'code:deadbeef'],
        ))
        self.assertEqual(env['XK_STAGE_SOTS_D3_RESP'], os.path.join(xp_data, 'stage/sots-d3-resp'))
        self.assertEqual(env['XK_STAGE_LEGACY_DS_V1'], os.path.join(xp_data, 'legacy-ds.v1'))
        self.assertNotIn('XK_STAGE_CODE_DEADBEEF', env)
        parsed = json.loads(env['XK_STAGE_PATHS'])
        self.assertEqual(parsed, {
            'legacy-ds.v1': os.path.join(xp_data, 'legacy-ds.v1'),
            'sots-d3-resp': os.path.join(xp_data, 'stage/sots-d3-resp'),
        })

    def test_stage_bundle_refreshes_mtime_and_recovers_from_tmpwatch_eviction(self):
        from x_sched.perf_kit import pack_dir_tar_zst, stage_bundle_to_local_tmp

        td = tempfile.mkdtemp()
        src_tb = os.path.join(td, 'nas', 'toolbox')
        os.makedirs(os.path.join(src_tb, 'mne'), exist_ok=True)
        stub = os.path.join(src_tb, 'mne', '__init__.pyi')
        _write(stub, 'def read_raw() -> None: ...\n')
        old_ts = time.time() - 30 * 86400
        os.utime(stub, (old_ts, old_ts))

        arc = pack_dir_tar_zst(src_tb)
        cache_dir = os.path.join(td, 'local_tmp')
        t_before = time.time()
        staged = stage_bundle_to_local_tmp(arc, cache_root=cache_dir)
        staged_stub = os.path.join(staged, 'mne', '__init__.pyi')
        self.assertTrue(os.path.isfile(staged_stub))
        self.assertGreaterEqual(os.path.getmtime(staged_stub), t_before - 5.0)

        os.remove(staged_stub)
        staged2 = stage_bundle_to_local_tmp(arc, cache_root=cache_dir)
        self.assertEqual(staged2, staged)
        self.assertTrue(os.path.isfile(staged_stub))

    def test_preplacement_needs_files_prewarm_and_code_snapshot_path_rules(self):
        import base64
        import gzip
        import hashlib
        import io
        import json
        import tarfile
        from x_sched.kernel import agent as A
        from x_sched.kernel.schema import Attempt, Req
        from test_portable import FakeSSH

        self.hub.relay.runner = FakeSSH()
        self.hub.cfg['solver'] = dict(allow_stage=True)
        seed_rel = 'data/ood/seed.npz'
        _write(os.path.join(self.dirs['pool:a']['work'], seed_rel), 'seed-bytes-v1')

        hog = self._sub('hog-a', '#!/usr/bin/env bash\nsleep 10\n', line='sm', gpu_gib=24.0, exclusive_gpu='1')
        hog.state = 'running'
        self.hub.attempts['hog-a~1'] = Attempt('hog-a~1', 'hog-a', 'a', 'a/0', '0', Req(24, 1, 1, 0), 'running', self.now, self.now)

        t_nf = self._sub('nf-prewarm', '#!/usr/bin/env bash\ncat data/ood/seed.npz\n',
                         line='sm', gpu_gib=4.0, needs_files=[seed_rel])

        self.hub.round(self.now + 1)
        self.assertEqual(t_nf.state, 'pending')
        self.assertIn('nf-prewarm', self.hub.port_wait)
        self.assertEqual([a for a in self.hub.attempts if a.startswith('nf-prewarm~')], [])

        self.hub.relay.pump()
        aid = f'work-static:sm:{seed_rel}'
        self.assertIn('pool:a', self.hub.replicas.get(aid, {}))

        self.hub.round(self.now + 2)
        self.assertEqual(t_nf.state, 'pending')
        self.assertEqual([a for a in self.hub.attempts if a.startswith('nf-prewarm~')], [])

        self.hub.relay.pump()
        self.hub.relay.pump()
        self.assertIn('pool:b', self.hub.replicas.get(aid, {}))
        self.assertEqual(open(os.path.join(self.dirs['pool:b']['work'], seed_rel)).read(), 'seed-bytes-v1')

        self.hub.round(self.now + 3)
        nf_atts = [v for k, v in self.hub.attempts.items() if k.startswith('nf-prewarm~')]
        self.assertEqual(len(nf_atts), 1)
        self.assertEqual(nf_atts[0].host, 'b')

        self.hub.cfg['pin_soften'] = dict(enabled=True, hw_fairness_group=True)
        t_pin = self._sub('keep-pin-25gb', '#!/usr/bin/env bash\nsleep 1\n',
                          line='rl', gpu_gib=8.0, pools=['pool:a'],
                          pin_reason='hw_timing_fairness: 25gb local', needs=['unreg-25gb'])
        self.assertEqual(set(t_pin.pools or []), {'pool:a'})

        self.assertIsNone(code_files.norm_code_rel('sub/../../escape.py'))
        self.assertEqual(code_files.norm_code_rel('./pkg\\mod.py'), 'pkg/mod.py')

        def _make_tgz(arcname: str, payload: bytes = b'print(1)\n', sym_target: str | None = None) -> tuple[str, str]:
            buf = io.BytesIO()
            with gzip.GzipFile(filename='', mode='wb', fileobj=buf, mtime=0) as gz:
                with tarfile.open(fileobj=gz, mode='w') as tf:
                    ti = tarfile.TarInfo(name=arcname)
                    if sym_target is not None:
                        ti.type = tarfile.SYMTYPE
                        ti.linkname = sym_target
                        tf.addfile(ti)
                    else:
                        ti.size = len(payload)
                        tf.addfile(ti, io.BytesIO(payload))
            raw = buf.getvalue()
            return hashlib.sha256(raw).hexdigest(), base64.b64encode(raw).decode()

        bad_sha, bad_b64 = _make_tgz('a/../../evil.py')
        with self.assertRaisesRegex(ValueError, 'code snapshot unsafe path'):
            self.hub.put_code(bad_sha, bad_b64)
        sym_sha, sym_b64 = _make_tgz('a/link.py', sym_target='/etc/passwd')
        with self.assertRaisesRegex(ValueError, 'code snapshot unsafe path'):
            self.hub.put_code(sym_sha, sym_b64)

        key = os.path.join(self.td, 'admin.key')
        ag_work = os.path.join(self.td, 'ag_work_sym')
        nas_dir = os.path.join(self.td, 'nas_shared_sub')
        os.makedirs(ag_work, exist_ok=True)
        os.makedirs(nas_dir, exist_ok=True)
        os.symlink(nas_dir, os.path.join(ag_work, 'nas_pkg'))
        os.symlink('/nonexistent_other_host_mount/data_dir', os.path.join(ag_work, 'dangling_dir'))
        os.symlink('/etc', os.path.join(ag_work, 'etc_escape'))
        ag_cfg = os.path.join(self.td, 'ag_sym.json')
        with open(ag_cfg, 'w') as f:
            json.dump(dict(host='a', hub='http://127.0.0.1:9', key_file=key,
                           root=os.path.join(self.td, 'ag_sym_root'), work=ag_work,
                           allowed_symlink_roots=[nas_dir]), f)
        ag = A.Agent(ag_cfg)

        ok_buf = io.BytesIO()
        with tarfile.open(fileobj=ok_buf, mode='w:gz') as tf:
            for nm, body in (('nas_pkg/run.py', b'x=1\n'), ('dangling_dir/README.md', b'healed\n')):
                ti = tarfile.TarInfo(name=nm)
                ti.size = len(body)
                tf.addfile(ti, io.BytesIO(body))
        ok_buf.seek(0)
        with tarfile.open(fileobj=ok_buf, mode='r:gz') as tf:
            self.assertIn('would replace dangling_dir', ag._apply_tar_stream(tf)[1])      # the link may be the user's
        ag.cfg['code_sync'] = True                                                       # the workspace belongs to x-sched
        ok_buf.seek(0)
        with tarfile.open(fileobj=ok_buf, mode='r:gz') as tf:
            written_n, err = ag._apply_tar_stream(tf)
        self.assertIsNone(err)
        self.assertEqual(written_n, 2)
        self.assertEqual(open(os.path.join(nas_dir, 'run.py')).read(), 'x=1\n')
        self.assertFalse(os.path.islink(os.path.join(ag_work, 'dangling_dir')))
        self.assertEqual(open(os.path.join(ag_work, 'dangling_dir', 'README.md')).read(), 'healed\n')

        esc_buf = io.BytesIO()
        with tarfile.open(fileobj=esc_buf, mode='w:gz') as tf:
            ti = tarfile.TarInfo(name='etc_escape/pwn.py')
            ti.size = 2
            tf.addfile(ti, io.BytesIO(b'1\n'))
        esc_buf.seek(0)
        with tarfile.open(fileobj=esc_buf, mode='r:gz') as tf:
            _, err_esc = ag._apply_tar_stream(tf)
        self.assertIn('unsafe path', err_esc or '')

    def test_op_stage_copy_and_unregister_unregistered_artifact_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, r"artifact 'gitbundle-015084ae' is not registered.*xctl stage register"):
            self.hub.op_stage(dict(artifact='gitbundle-015084ae', to_pool='pool:b'), self.now)

        orig_enabled = self.hub.relay.enabled
        self.hub.relay.enabled = False
        try:
            with self.assertRaisesRegex(ValueError, r"artifact 'gitbundle-015084ae' is not registered"):
                self.hub.op_stage(dict(artifact='gitbundle-015084ae', to_pool='pool:b'), self.now)
            with self.assertRaisesRegex(ValueError, r"artifact 'gitbundle-015084ae' is not registered"):
                self.hub.send_stage('gitbundle-015084ae', 'pool:b', 'b', self.now)
        finally:
            self.hub.relay.enabled = orig_enabled

        self.hub.op_stage(dict(register=dict(id='empty-art', sha256='cd' * 32, bytes=512)), self.now)
        with self.assertRaisesRegex(ValueError, r"artifact 'empty-art' has no registered replica"):
            self.hub.op_stage(dict(artifact='empty-art', to_pool='pool:b'), self.now)

        with self.assertRaisesRegex(ValueError, r"artifact 'gitbundle-015084ae' is not registered"):
            self.hub.op_stage(dict(unregister=dict(id='gitbundle-015084ae')), self.now)

    def test_missing_code_snapshot_gate_alerts_line_on_timeout_without_releasing(self):
        import base64
        import gzip
        import hashlib
        import io
        import tarfile

        sent_alerts = []
        self.hub.cfg['code_dir'] = os.path.join(self.td, 'code')
        self.hub.alert_line = lambda line, msg, where='hub', dedup='': sent_alerts.append((line, msg, dedup))

        def _beat(ts):
            for hv in self.hub.hosts.values():
                hv['last'] = ts

        buf = io.BytesIO()
        with gzip.GzipFile(filename='', mode='wb', fileobj=buf, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w') as tf:
                ti = tarfile.TarInfo(name='pkg/run.py')
                ti.size = 6
                tf.addfile(ti, io.BytesIO(b'x = 1\n'))
        raw = buf.getvalue()
        real_sha = hashlib.sha256(raw).hexdigest()

        t = self._sub('sm-missing-code', '#!/usr/bin/env bash\npython3 pkg/run.py\n',
                      line='sm', gpu_gib=4.0, code_sha=real_sha)

        _beat(self.now)
        self.hub.round(self.now)
        self.assertEqual(t.state, 'pending')
        self.assertIn('code_gate_since', t.hdr)
        self.assertEqual(sent_alerts, [])
        self.assertEqual([a for a in self.hub.attempts if a.startswith('sm-missing-code~')], [])

        _beat(self.now + 3605)
        self.hub.round(self.now + 3605)
        self.assertEqual(t.state, 'pending')
        self.assertEqual(len(sent_alerts), 1)
        self.assertEqual(sent_alerts[0][0], 'sm')
        self.assertIn('keeping task held', sent_alerts[0][1])
        self.assertEqual([a for a in self.hub.attempts if a.startswith('sm-missing-code~')], [])

        _beat(self.now + 4000)
        self.hub.round(self.now + 4000)
        self.assertEqual(len(sent_alerts), 1)

        self.hub.put_code(real_sha, base64.b64encode(raw).decode())
        _beat(self.now + 4010)
        self.hub.round(self.now + 4010)
        self.assertNotIn('code_gate_since', t.hdr)
        self.assertNotIn('code_gate_alerted', t.hdr)
        self.assertEqual(len([a for a in self.hub.attempts if a.startswith('sm-missing-code~')]), 1)


if __name__ == '__main__':
    unittest.main()
