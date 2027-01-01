"""Copies between nodes that cannot reach each other."""
import os
import socket
import threading
import time
import unittest
from unittest import mock

from support.home import new_folder
from support.hubs import HubCase, round_, submit
from support.relay import RelayCase, write

from x_sched.kernel import drive, hub_why, relay_commands, relay_runner, schema, solver
from x_sched.kernel.relay import Relay
from x_sched.kernel.schema import Artifact


class PortableCase(RelayCase):
    config = dict(portable_legacy_env=[['rl-eval-', 'env-x']])
    relay = dict(env_auto_build=True, link_bps={'pool:a': 400000}, link_max={'pool:a': 1})

    def setUp(self):
        envs = new_folder(self)
        write(os.path.join(envs, 'build_env.sh'), '#!/bin/bash\nset -e\nmkdir -p "$2/$1/bin"\nprintf "#!/bin/sh\\n" > "$2/$1/bin/python"\n'
                                                       'chmod +x "$2/$1/bin/python"\necho "ENV_OK $1 0123456789abcdef"\n')
        write(os.path.join(envs, 'env-x', 'lock.txt'), 'torch==2.8\n')
        self.config = dict(self.config, envs_dir=envs)
        super().setUp()

    TRAIN = '#!/bin/bash\n# line=rl\n# outputs=ng/ck/m3-f0/train-v1/last_model.pth,ng/ck/m3-f0/train-v1/complete.json\ntrue\n'
    EVAL = ('#!/bin/bash\n# line=rl\n# code=ng\ncd "$XP_WORK"\nexec "$XP_PY" ng/export.py --output-dir "$XP_WORK/ng/exports/m3/mcd/f0" '
            '--checkpoint "$XP_WORK/ng/ck/m3-f0/train-v1/last_model.pth" --refs "$XP_WORK/frozen/score"\n')


class CopyTests(PortableCase):
    def test_copy_verifies_sha_moves_aside_and_skips_identical(self):
        A, B = self.dirs['pool:a']['work'], self.dirs['pool:b']['work']
        write(os.path.join(A, 'x/out/f.txt'), 'new\n')
        write(os.path.join(B, 'x/out/f.txt'), 'stale\n')
        sha = self.hub.relay.measure('pool:a', [('k', 'work', ['x/out'])])['k']['sha']
        job = dict(kind='copy', key=('copy', 'w', 'pool:b'), aid='w', src='pool:a', dst='pool:b', root='work', rels=['x/out'], sha=sha)
        res = self.hub.relay.do_copy(job)
        self.assertTrue(res['ok'], res)
        self.assertEqual(open(os.path.join(B, 'x/out/f.txt')).read(), 'new\n')
        aside = [n for n in os.listdir(os.path.join(B, 'x')) if n.startswith('out.pre-xk-')]
        self.assertEqual(len(aside), 1, 'old content moved aside and preserved, not deleted')
        self.assertEqual(open(os.path.join(B, 'x', aside[0], 'f.txt')).read(), 'stale\n')
        pipes = [c for c in self.fake.calls if c[0] == 'pipe']
        self.assertEqual(pipes, [('pipe', 'host-a', 'host-b', 400000.0)], 'relayed via hub with link rate limit on pool:a end')
        self.assertTrue(self.hub.relay.do_copy(job).get('skipped'), 'identical content skipped without retransfer')

    def test_sha_mismatch_detected(self):
        A, B = self.dirs['pool:a']['work'], self.dirs['pool:b']['work']
        write(os.path.join(A, 'y/f'), 'abc\n')
        sha = self.hub.relay.measure('pool:a', [('k', 'work', ['y'])])['k']['sha']
        self.fake.corrupt = lambda: write(os.path.join(B, 'y/f'), 'tampered\n')
        res = self.hub.relay.do_copy(dict(kind='copy', key=1, aid='y', src='pool:a', dst='pool:b', root='work', rels=['y'], sha=sha))
        self.assertFalse(res['ok'])
        self.assertIn('sha256 mismatch', res['err'])

    def test_add_only_keeps_existing_files(self):
        A, B = self.dirs['pool:a']['work'], self.dirs['pool:b']['work']
        write(os.path.join(A, 'z/f.txt'), 'new\n')
        write(os.path.join(A, 'z/g.txt'), 'add\n')
        write(os.path.join(B, 'z/f.txt'), 'new\n')                # Existing identical file: skipped, missing files filled
        sha = self.hub.relay.measure('pool:a', [('k', 'work', ['z'])])['k']['sha']
        res = self.hub.relay.do_copy(dict(kind='copy', key=1, aid='z', src='pool:a', dst='pool:b', root='work', rels=['z'], sha=sha, add_only=True))
        self.assertTrue(res['ok'], res)
        self.assertEqual(open(os.path.join(B, 'z/g.txt')).read(), 'add\n', 'missing file filled')
        write(os.path.join(B, 'z/f.txt'), 'old-keep\n')           # Existing differing file: add-only preserves it and flags sha mismatch
        res = self.hub.relay.do_copy(dict(kind='copy', key=2, aid='z', src='pool:a', dst='pool:b', root='work', rels=['z'], sha=sha, add_only=True))
        self.assertFalse(res['ok'])
        self.assertEqual(res['err'], 'pool:b already has another version of z/f.txt')
        self.assertEqual(open(os.path.join(B, 'z/f.txt')).read(), 'old-keep\n', 'never overwrite existing file')

    def test_source_changed_after_register_is_resealed(self):
        """If source is modified after registration and destination matches current source, reseal instead of retrying sha mismatch forever."""
        A = self.dirs['pool:a']['work']
        write(os.path.join(A, 'r/f.txt'), 'v1\n')
        old = self.hub.relay.measure('pool:a', [('k', 'work', ['r'])])['k']['sha']
        write(os.path.join(A, 'r/extra.txt'), 'later\n')
        res = self.hub.relay.do_copy(dict(kind='copy', key=3, aid='r', src='pool:a', dst='pool:b', root='work', rels=['r'], sha=old, add_only=True))
        self.assertTrue(res['ok'], res)
        self.assertEqual(res['resealed']['old'], old)
        self.assertNotEqual(res['sha'], old)

    def test_link_concurrency_cap(self):
        rl = self.hub.relay
        rl.inline, gate = False, threading.Event()
        rl._exec = lambda job: gate.wait(5)
        for i in range(3):
            rl.submit(dict(kind='copy', key=('copy', f'w{i}', 'pool:a'), aid=f'w{i}', src='pool:b', dst='pool:a'))
        rl.submit(dict(kind='copy', key=('copy', 'z', 'pool:b'), aid='z', src='pool:c', dst='pool:b'))
        self.assertEqual(rl.pump(), 2, 'pool:a link cap 1 + other link 1')
        self.assertEqual(sorted(k[1] for k in rl.running), ['w0', 'z'])
        gate.set()

    def test_bw_recorded(self):
        self.hub.relay.observe_bw('pool:a', 'pool:b', 4e6, 2.0)
        self.assertEqual(self.hub.relay.bw_table()['pool:a->pool:b'], 2e6)
        self.assertEqual(self.hub.relay.bw_table()['pool:b->pool:a'], 400000.0, 'unmeasured link uses configured rate cap')

    def test_copies_are_as_fast_as_they_can_be(self):
        """Unless the settings say something else, for all links or for some of them."""
        def speeds(**relay):
            relay = Relay({'relay': dict(inline=True, pool_dirs=self.dirs, **relay), 'pools': {'pool:a': {'ssh': 'a'}, 'pool:b': {'ssh': 'b'}}})
            there, back = ('pool:a', 'pool:b'), ('pool:b', 'pool:a')
            return relay.hub_bps_cap(*there), relay.hub_bps_cap(*back), {k: v for k, v in relay.bw_table().items() if 'drive' not in k}
        self.assertEqual(speeds(), (0, 0, {}))
        self.assertEqual(speeds(link_bps={'pool:a->pool:b': 3e6}), (3e6, 0, {'pool:a->pool:b': 3e6}))
        self.assertEqual(speeds(default_bps=5e6, link_bps={'pool:a->pool:b': 0}), (0, 5e6, {'pool:b->pool:a': 5e6}))


class RecoveryTests(PortableCase):
    def test_lost_relay_jobs_are_requeued_after_restart(self):
        """After hub restart loses in-memory relay queue, sync_recover re-enqueues tasks stuck in syncing/measuring."""
        t = self.submit('rl-train-m3-f0', self.TRAIN)
        Bw = self.dirs['pool:b']['work']
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/last_model.pth'), 'weights')
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/complete.json'), '{}')
        self.finish_on(t, 'b')
        self.assertEqual(t.hdr['sync']['state'], 'synced')
        now = time.time()
        t.hdr['sync'] = dict(state='syncing', pool='pool:a', src='pool:b', ts=now - 600)   # Simulate lost relay queue during home sync
        os.remove(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1/last_model.pth'))
        self.hub.replicas['work:rl-train-m3-f0'].pop('pool:a', None)
        self.assertEqual(self.hub.sync_recover(now), 1)
        self.assertTrue(self.hub.relay.busy(('copy', 'work:rl-train-m3-f0', 'pool:a')), 're-enqueued')
        self.hub.relay.pump()
        self.assertEqual(t.hdr['sync']['state'], 'synced', 'inline relay completes sync to home')
        t.hdr['sync'] = dict(state='syncing', pool='pool:a', src='pool:b', ts=now - 10)
        self.assertEqual(self.hub.sync_recover(now), 0, 'fresh syncing task untouched')


class LocalRunner(relay_runner.Runner):
    """Redirect any SSH alias to local bash for real tar/bash end-to-end tests."""
    def argv(self, alias, cmd='bash -s'):
        return ['bash', '-c', cmd] if cmd != 'bash -s' else ['bash', '-s']


class LongListTests(unittest.TestCase):
    def test_relay_long_rels_shared_and_pipe_no_arg_max(self):
        td = new_folder(self)
        src_d = os.path.join(td, 'src')
        dst_d = os.path.join(td, 'dst')
        os.makedirs(os.path.join(src_d, 'many'), exist_ok=True)
        rels = []
        # 220 files with long paths (~26 KB total) -> triggers needs_file_list + bash -s + tar -T
        for i in range(220):
            name = f'many/unit_{i:04d}_' + ('a' * 95) + '.txt'
            p = os.path.join(src_d, name)
            with open(p, 'w') as f:
                f.write(f'payload-{i}\n')
            rels.append(name)
        self.assertTrue(relay_commands.needs_file_list(rels))
        cfg = dict(
            pools={'pool:a': {'ssh': ''}, 'pool:b': {'ssh': ''}},
            relay=dict(
                enabled=True, inline=True,
                pool_dirs={'pool:a': {'work': src_d}, 'pool:b': {'work': dst_d}},
                shared_fs=[{'pools': ['pool:a', 'pool:b'], 'prefix': td, 'run_on': 'pool:a', 'max': 2}],
            ),
        )
        rl = Relay(cfg, runner=LocalRunner())
        m = rl.measure('pool:a', [('x', 'work', rels)])['x']
        self.assertEqual(m['rc'], 0)
        self.assertEqual(m['files'], 220)
        # 1. Shared-fs bypass path
        job = dict(kind='copy', key=('copy', 'work:t1', 'pool:b'), aid='work:t1',
                   src='pool:a', dst='pool:b', root='work', rels=rels, sha=m['sha'],
                   _route='shared:pool:a+pool:b')
        res = rl.do_copy(job)
        self.assertTrue(res.get('ok'), res)
        self.assertEqual(res.get('sha'), m['sha'])
        # 2. Normal pipe path (no bypass)
        dst_d2 = os.path.join(td, 'dst2')
        cfg2 = dict(
            pools={'pool:a': {'ssh': ''}, 'pool:b': {'ssh': ''}},
            relay=dict(enabled=True, inline=True,
                       pool_dirs={'pool:a': {'work': src_d}, 'pool:b': {'work': dst_d2}}),
        )
        rl2 = Relay(cfg2, runner=LocalRunner())
        job2 = dict(kind='copy', key=('copy', 'work:t2', 'pool:b'), aid='work:t2',
                    src='pool:a', dst='pool:b', root='work', rels=rels, sha=m['sha'])
        res2 = rl2.do_copy(job2)
        self.assertTrue(res2.get('ok'), res2)
        self.assertEqual(res2.get('sha'), m['sha'])


class ErrorTests(RelayCase):
    line = 'sm'

    def test_a_proxy_for_drive_is_used_while_it_works(self):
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

        others = dict(HTTPS_PROXY='http://other:1', https_proxy='http://other:1', NO_PROXY='*.googleapis.com')
        with mock.patch.dict(os.environ, others), mock.patch.dict(drive._TRIED, clear=True):
            self.assertEqual(drive.environment('')['HTTPS_PROXY'], 'http://other:1', 'rclone uses the proxy of the user')
            for status, works in ((b'HTTP/1.1 502 Bad Gateway', False), (b'HTTP/1.1 200 Connection established', True)):
                proxy = serve_once(status)
                for _ in range(2):                                   # the second time it is known
                    found = {name: value for name, value in drive.environment(proxy).items() if name.lower().endswith('_proxy')}
                    self.assertEqual(found, dict(HTTPS_PROXY=proxy, HTTP_PROXY=proxy) if works else {})
            tried, works = drive._TRIED[proxy]
            drive._TRIED[proxy] = tried - 60, works
            self.assertEqual(drive.proxy_variables(proxy), {}, 'a minute later it is gone')
            short = serve_once(status).partition('//')[2]
            self.assertEqual([drive.proxy_answers(odd) for odd in (short, 'localhost:1', 'proxy', 'http://proxy:x')], [True, False, False, False])

    def test_deterministic_relay_errors_stop_immediately_while_network_retries(self):
        cases = [
            ('run792-r0', 'dst_conflict', 'sha256 mismatch on pool:a: 111122223333 != aaaa1111bbbb (add-only: existing differing files on destination were preserved)'),
            ('run792-r1', 'src_missing', 'transfer pool:b->pool:a: tar: runs/r792/out.json: Cannot stat: No such file or directory'),
            ('run792-r2', 'arg_too_long', 'OSError: [Errno 7] Argument list too long'),
        ]
        for idx, (tname, expected_kind, err_msg) in enumerate(cases):
            t = self.submit(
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

        tn = self.submit('run792-net', '#!/usr/bin/env bash\necho ok > "$XP_WORK/runs/net/o.json"\n',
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


class RouteTests(HubCase):
    def test_measured_relay_bw_beats_static_hub_cfg_bw(self):
        self.hub.relay.enabled = True
        self.hub.relay.pools = {'pool:a': dict(ssh='a', work='/w'), 'pool:b': dict(ssh='b', work='/w')}
        self.hub.relay.bw = {'pool:a->pool:b': 42000.0}
        self.hub.cfg['bw'] = {'pool:a->pool:b': 4_000_000.0, 'pool:drive->pool:a': 15_000_000.0}
        s = round_(self.hub, self.now)
        self.assertEqual(s.bw['pool:a->pool:b'], 42000.0, 'measured bandwidth must override static config')
        self.assertEqual(s.bw['pool:drive->pool:a'], 15_000_000.0, 'unmeasured route keeps static fallback')

    def test_nothing_starts_where_a_copy_has_just_failed(self):
        self.hub.cfg['solver'] = {'allow_stage': True}
        self.hub.artifacts['work-static:sm:foo'] = schema.Artifact('work-static:sm:foo', bytes=1024, kind='work-static', rels=['foo'])
        self.hub.replicas['work-static:sm:foo'] = {'pool:a': '$XP_WORK'}
        self.hub.port_cool[('work-static:sm:foo', 'pool:b')] = self.now + 600
        self.hub.port_err[('work-static:sm:foo', 'pool:b')] = 'sha mismatch'
        job = submit(self.hub, 'cool-task', self.now, gpu_gib=4, pools=['pool:b'], pin_reason='debug_single_host: test', needs=['work-static:sm:foo'])
        self.assertEqual(solver.solve(round_(self.hub, self.now), self.now), [])
        reason = {row['host']: row['reason'] for row in hub_why.why(self.hub, job.id)['hosts']}['b']
        self.assertIn('cooling', reason)
        self.assertIn('sha mismatch', reason)

    def test_standby_off_host_skips_revive_and_relay_but_resumes_on_use(self):
        # Powered-off standby host: registered in config; when offline with all cards off, skip revive/measure SSH; resumes on card enable or heartbeat
        self.hub.pools_of['cloud-4gpu'] = ['pool:cloud']
        self.hub.pool_of['cloud-4gpu'] = 'pool:cloud'
        self.hub.hosts['cloud-4gpu'] = dict(pool='pool:cloud', last=self.now - 3600, paused=False, caps=frozenset(), cpu=32, ram=64)
        self.hub.policy['gpu_access'] = {'cloud-4gpu': {'0': {'state': 'off'}, '1': {'state': 'off'}}}
        self.hub.cfg['revive'] = {'cloud-4gpu': 'echo should-not-run'}
        self.assertTrue(self.hub.host_all_off('cloud-4gpu'))
        self.assertTrue(self.hub.pool_standby_off('pool:cloud', self.now))
        self.hub.revive(self.now)
        self.assertNotIn('cloud-4gpu', self.hub.revived)
        # Automatically exits standby once host boots and sends a heartbeat
        self.hub.hosts['cloud-4gpu']['last'] = self.now - 5
        self.assertFalse(self.hub.pool_standby_off('pool:cloud', self.now))
        # Or toggling any card back to 'use' in the panel immediately clears standby silence
        self.hub.hosts['cloud-4gpu']['last'] = self.now - 3600
        self.hub.policy['gpu_access']['cloud-4gpu']['0']['state'] = 'use'
        self.assertFalse(self.hub.host_all_off('cloud-4gpu'))
        self.assertFalse(self.hub.pool_standby_off('pool:cloud', self.now))


class LargeFileTests(unittest.TestCase):
    def test_a_node_that_must_not_upload_them(self):
        """Large files pass through the machine of the Hub. The node uploads the others itself."""
        limit = {'rclone': 'rclone', 'conf': '/tmp/eph.conf', 'direct_upload_max_bytes': 2 * 2**30}
        relay = Relay({'relay': dict(inline=True, local_pools=['pool:hub'], drive_hub=True, drive_ephemeral={'pool:edge': limit}),
                       'pools': {'pool:edge': {'ssh': 'edge', 'data': '/data'}}}, runner=mock.MagicMock())
        relay._eph_push = mock.Mock(return_value=True)
        relay.runner.argv = lambda alias, cmd='': [alias or 'here', cmd]
        relay.runner.run.return_value, relay.runner.pipe.return_value = (0, '', ''), (0, 1024, 1.0, '')
        job = dict(src='pool:edge', src_base='/data', rels=['big.bin'], drive_dir='x-sched/line-a/runs/2026-12-09/big')
        for size, through_the_hub in ((512 * 2**20, False), (5 * 2**30, True)):
            with self.subTest(size=size):
                relay.runner.pipe.reset_mock()
                relay._eph_push.reset_mock()
                self.assertTrue(relay.do_drive_push({**job, 'bytes': size})['ok'])
                self.assertEqual((relay.runner.pipe.called, relay._eph_push.called), (through_the_hub, not through_the_hub))


class LoginTests(unittest.TestCase):
    def started(self, **relay):
        """Of four copies that go to different nodes, all from `pool:hub`: how many run at the same time."""
        pools = {f'pool:{name}': {'ssh': name, 'work': '/w'} for name in ('gpu', 'gpu-big', 'nas', 'other')}
        rl = Relay({'relay': dict(inline=True, local_pools=['pool:hub'], max_total=9, **relay), 'pools': pools}, runner=LocalRunner())
        rl.inline, release = False, threading.Event()
        self.addCleanup(release.set)
        rl._exec = lambda job: release.wait(5)
        for pool in pools:
            rl.submit(dict(kind='copy', key=pool, aid=pool, src='pool:hub', dst=pool))
        rl.pump()
        return sorted(key[5:] for key in rl.running), rl.runner.login_server

    def test_nodes_with_the_same_login_server(self):
        """Some servers lock out who logs in too often. `ssh_gates` says which nodes have the same one."""
        same = {'pool:gpu': 'login1', 'pool:gpu-big': 'login1', 'pool:nas': 'login1', 'pool:gone': 'login1'}
        self.assertEqual(self.started(ssh_gate_max=1), (['gpu', 'gpu-big', 'nas', 'other'], {}))
        self.assertEqual(self.started(ssh_gate_max=1, ssh_gates=same), (['gpu', 'other'], dict.fromkeys(('gpu', 'gpu-big', 'nas'), 'login1')))
        self.assertEqual(self.started(ssh_gate_max=2, ssh_gates=same)[0], ['gpu', 'gpu-big', 'other'])

    def test_logins_there_come_one_after_the_other(self):
        runner, waits = relay_runner.Runner(), []
        runner.login_server, runner._pace_last = {'gpu': 'login1', 'gpu-big': 'login1'}, {}
        with mock.patch.object(relay_runner.time, 'sleep', waits.append), mock.patch.object(relay_runner.time, 'monotonic', lambda: 100.0):
            for host in ('gpu', 'other', 'gpu-big'):
                runner._pace_ssh(['ssh', host, 'true'])
        self.assertEqual(waits, [runner.ssh_pace_s])
