"""Network storage that hangs."""
import os
import threading
import unittest

from support.agents import new_agent
from support.home import new_folder
from support.hubs import new_hub

from x_sched.gates import gpu_idle_guard
from x_sched.kernel import agent as A


class SlowStorageTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)
        self.now = 1_800_000_000.0

    def test_detect_net_fs_paths_prefers_real_nfs_over_autofs(self):
        mounts = os.path.join(self.td, 'mounts')
        work_nfs = os.path.join(self.td, 'storage', 'shared', 'work')
        work_ext4 = os.path.join(self.td, 'local', 'ssd', 'work')
        os.makedirs(work_nfs, exist_ok=True)
        os.makedirs(work_ext4, exist_ok=True)
        mp_nfs = os.path.realpath(os.path.join(self.td, 'storage', 'shared'))
        mp_ext4 = os.path.realpath(os.path.join(self.td, 'local', 'ssd'))
        with open(mounts, 'w') as f:
            f.write('/dev/nvme0 / ext4 rw 0 0\n')
            f.write(f'/dev/nvme1 {mp_ext4} ext4 rw 0 0\n')
            f.write(f'systemd-1 {mp_nfs} autofs rw 0 0\n')
            f.write(f'nas:/mnt/shared {mp_nfs} nfs rw,vers=3 0 0\n')
        got = A.detect_net_fs_paths([work_nfs, work_ext4], mounts_path=mounts)
        self.assertEqual(got, [os.path.realpath(work_nfs)])

    def test_agent_io_probe_hysteresis_timeout_and_recovery(self):
        ag = new_agent(self.td, io_probe={
            'paths': [self.td],
            'min_mb_s': 5.0,
            'stall_mb_s': 1.5,
            'resume_mb_s': 10.0,
            'pause_rounds': 2,
            'resume_rounds': 2,
            'timeout_s': 0.15,
        })
        self.assertFalse(ag.run_io_probe(self.now, probe_fn=lambda p: (3.0, p))['paused'])
        self.assertTrue(ag.run_io_probe(self.now + 60, probe_fn=lambda p: (2.5, p))['paused'])
        self.assertTrue(ag.paused())
        self.assertTrue(ag.run_io_probe(self.now + 120, probe_fn=lambda p: (40.0, p))['paused'])
        self.assertFalse(ag.run_io_probe(self.now + 180, probe_fn=lambda p: (45.0, p))['paused'])
        gate = threading.Event()
        r = ag.run_io_probe(self.now + 240, probe_fn=lambda p: (gate.wait(2.0), (0.0, p))[1])
        gate.set()
        self.assertTrue(r['paused'])
        self.assertTrue(r['stalled'])

    def test_meta_probe_immediate_stall_oscillation_and_local_nvme_env(self):
        ms = A.measure_dir_meta_ms(self.td, host='node-a', n_files=8)
        self.assertGreaterEqual(ms, 0.0)
        self.assertTrue(os.path.isdir(os.path.join(self.td, '.xk_io_meta.node-a')))

        ag = new_agent(self.td, io_probe={'paths': [self.td]})
        r_meta = ag.run_io_probe(self.now, probe_fn=lambda p: (50.0, p, 2400.0))
        self.assertTrue(r_meta['paused'])
        self.assertTrue(r_meta['stalled'])
        self.assertEqual(r_meta['status'], 'IO_DEGRADED')
        self.assertIn('IO_DEGRADED', ag.pause_reason())

        r_rec1 = ag.run_io_probe(self.now + 30, probe_fn=lambda p: (60.0, p, 120.0))
        self.assertTrue(r_rec1['paused'])
        r_rec2 = ag.run_io_probe(self.now + 60, probe_fn=lambda p: (60.0, p, 90.0))
        self.assertFalse(r_rec2['paused'])

        r_4mb = ag.run_io_probe(self.now + 90, probe_fn=lambda p: (1.8, p, 50.0))
        self.assertTrue(r_4mb['paused'])
        ag.run_io_probe(self.now + 120, probe_fn=lambda p: (60.0, p, 50.0))
        ag.run_io_probe(self.now + 150, probe_fn=lambda p: (60.0, p, 50.0))

        r_b1 = ag.run_io_probe(self.now + 180, probe_fn=lambda p: (6.8, p, 100.0))
        self.assertEqual(r_b1['bad_streak'], 1)
        r_mid = ag.run_io_probe(self.now + 210, probe_fn=lambda p: (14.0, p, 100.0))
        self.assertEqual(r_mid['bad_streak'], 1)
        r_b2 = ag.run_io_probe(self.now + 240, probe_fn=lambda p: (6.5, p, 100.0))
        self.assertTrue(r_b2['paused'])
        self.assertEqual(r_b2['status'], 'IO_DEGRADED')

        # Normal-baseline NAS (>= min_mb_s 12, < resume_mb_s 20) with healthy meta unpauses after 2 consecutive rounds
        ag.run_io_probe(self.now + 270, probe_fn=lambda p: (15.0, p, 100.0))
        r_rec_base = ag.run_io_probe(self.now + 300, probe_fn=lambda p: (14.6, p, 100.0))
        self.assertFalse(r_rec_base['paused'])

        # Verified local NVMe mirror takes priority over NAS env_path
        nas_env = os.path.join(self.td, 'nas_env', 'demo-env')
        os.makedirs(os.path.join(nas_env, 'bin'), exist_ok=True)
        nas_py = os.path.join(nas_env, 'bin', 'python')
        with open(nas_py, 'w') as f:
            f.write('#!/bin/sh\necho nas\n')
        os.chmod(nas_py, 0o755)
        loc_env = os.path.join(ag.path('local_envs'), 'demo-env')
        os.makedirs(os.path.join(loc_env, 'bin'), exist_ok=True)
        loc_py = os.path.join(loc_env, 'bin', 'python')
        with open(loc_py, 'w') as f:
            f.write('#!/bin/sh\necho local\n')
        os.chmod(loc_py, 0o755)
        self.assertEqual(ag.env_python({'env': 'demo-env', 'env_path': nas_env}), nas_py)
        with open(os.path.join(loc_env, '.env_ok'), 'w') as f:
            f.write('lock_sha256=abc123\ntag=demo-env\n')
        self.assertEqual(ag.env_python({'env': 'demo-env', 'env_path': nas_env}), loc_py)
        self.assertEqual(ag.env_python({'env': 'demo-env', 'env_path': nas_env, 'env_sha': 'abc123'}), loc_py)
        self.assertEqual(ag.env_python({'env': 'demo-env', 'env_path': nas_env, 'env_sha': 'zzz999'}), nas_py)

    def test_hub_shared_nas_peer_auto_pause_and_idle_guard_io_stall_exemption(self):
        hub = new_hub(self.td, pools_of_host={})
        card_a = {'0': dict(tier='l40s', limit_gib=44.0, state='up')}
        card_b = {'0': dict(tier='h200', limit_gib=140.0, state='up')}
        card_c = {'0': dict(tier='a800', limit_gib=80.0, state='up')}
        hub.op_poll({'host': 'node-a', 'hb': dict(pool='pool:a', shared_pools=['pool:shared-nas'], cpu=16, ram_gib=128, paused=False, cards=card_a)}, self.now)
        hub.op_poll({'host': 'node-b', 'hb': dict(pool='pool:b', shared_pools=['pool:shared-nas'], cpu=16, ram_gib=128, paused=False, cards=card_b)}, self.now)
        hub.op_poll({'host': 'node-c', 'hb': dict(pool='pool:c', shared_pools=[], cpu=16, ram_gib=128, paused=False, cards=card_c)}, self.now)
        alerts = []
        hub.alert_line = lambda line, msg, **kw: alerts.append((line, msg, kw))
        hub.op_poll({'host': 'node-a', 'hb': dict(
            pool='pool:a', shared_pools=['pool:shared-nas'], cpu=16, ram_gib=128, paused=True, cards=card_a,
            io_health=dict(ok=False, paused=True, stalled=True, mb_s=0.3, meta_ms=2965.0, min_mb_s=12.0,
                           resume_mb_s=20.0, meta_resume_ms=400.0, resume_rounds=2, path='/storage/shared', err='timeout', ts=self.now + 10),
        )}, self.now + 10)
        self.assertEqual(len(alerts), 1)
        self.assertIn('2 consecutive rounds >= 12 MB/s and meta <= 400ms', alerts[0][1])
        self.assertNotIn('>= 20 MB/s', alerts[0][1])
        snap = hub.build_snapshot(self.now + 10)
        self.assertTrue(snap.hosts['node-a'].paused)
        self.assertTrue(snap.hosts['node-b'].paused)
        self.assertFalse(snap.hosts['node-c'].paused)

        posts = []
        # IO stall requires two consecutive blocked ticks before alerting; first tick only increments streak
        r0 = gpu_idle_guard.tick(
            dict(
                tasks={'exp-phase': dict(gpu_gib=16, line='line-a', family='exp-phase')},
                attempts={'exp-phase~1': dict(
                    task='exp-phase', host='node-a', slot='node-a/0', state='running', started_ts=self.now - 1800,
                    receipt=dict(gpu_busy_ratio=0.0, cpu_cores_avg=0.0, cpu_granted=16.0, window_s=1200,
                                 d_state_s=1100.0, d_state_streak_s=1100.0, d_state_wchan='folio_wait_bit_common'),
                )},
                hosts={'node-a': dict(io_health=dict(paused=True, stalled=True, mb_s=0.3, path='/storage/shared', err='timeout'))},
            ),
            ws=self.td, now=self.now,
            post=lambda line, text, **k: posts.append((line, text, k)),
            dump=lambda *a: '',
        )
        self.assertEqual(r0['io_stall'], [])
        r = gpu_idle_guard.tick(
            dict(
                tasks={'exp-phase': dict(gpu_gib=16, line='line-a', family='exp-phase')},
                attempts={'exp-phase~1': dict(
                    task='exp-phase', host='node-a', slot='node-a/0', state='running', started_ts=self.now - 1800,
                    receipt=dict(gpu_busy_ratio=0.0, cpu_cores_avg=0.0, cpu_granted=16.0, window_s=1200,
                                 d_state_s=1100.0, d_state_streak_s=1100.0, d_state_wchan='folio_wait_bit_common'),
                )},
                hosts={'node-a': dict(io_health=dict(paused=True, stalled=True, mb_s=0.3, path='/storage/shared', err='timeout'))},
            ),
            ws=self.td, now=self.now,
            post=lambda line, text, **k: posts.append((line, text, k)),
            dump=lambda *a: '',
        )
        self.assertEqual(r['marked'], [])
        self.assertEqual(r['held'], [])
        self.assertEqual(len(r['io_stall']), 1)
        self.assertEqual(gpu_idle_guard.load(self.td), {})
        self.assertIn('[IO_STALL]', posts[0][1])
