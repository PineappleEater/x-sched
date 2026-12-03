"""Tests for non-blocking NAS/shared-storage read-throughput probe, shared-pool pause propagation,
per-job kernel D-state tracking, and IO-stall exemption in gpu_idle_guard."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from x_sched.kernel import agent as A  # noqa: E402
from x_sched.kernel import hub as H  # noqa: E402
from x_sched.kernel import solver as S  # noqa: E402
from x_sched.gates import gpu_idle_guard as G  # noqa: E402


def _make_hub(td):
    key = os.path.join(td, 'admin.key')
    with open(key, 'wb') as f:
        f.write(b'test-key')
    cfg = {
        'db': os.path.join(td, 'hub.db'),
        'log': os.path.join(td, 'hub.jsonl'),
        'code_dir': os.path.join(td, 'code'),
        'keys': {'admin': key},
        'pools': {'pool:a': {}, 'pool:b': {}, 'pool:c': {}, 'pool:shared-nas': {}},
        'relay': {'enabled': False},
    }
    return H.Hub(cfg)


def _make_agent(td, extra_cfg=None):
    key = os.path.join(td, 'agent.key')
    with open(key, 'wb') as f:
        f.write(b'test-key')
    work = os.path.join(td, 'work')
    data = os.path.join(td, 'data')
    os.makedirs(work, exist_ok=True)
    os.makedirs(data, exist_ok=True)
    cfg = {
        'host': 'node-a',
        'pool': 'pool:a',
        'root': os.path.join(td, 'agent'),
        'work': work,
        'data': data,
        'hub': 'http://127.0.0.1:1',
        'key_file': key,
        'gpu_source': 'none',
    }
    if extra_cfg:
        cfg.update(extra_cfg)
    cfg_path = os.path.join(td, 'agent.json')
    with open(cfg_path, 'w') as f:
        json.dump(cfg, f)
    return A.Agent(cfg_path)


class NasIoStallGuardTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        self.now = 1_800_000_000.0

    def tearDown(self):
        self._td.cleanup()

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
        ag = _make_agent(self.td, {
            'io_probe': {
                'paths': [self.td],
                'min_mb_s': 5.0,
                'stall_mb_s': 1.5,
                'resume_mb_s': 10.0,
                'pause_rounds': 2,
                'resume_rounds': 2,
                'timeout_s': 0.15,
            }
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

    def test_hub_shared_nas_peer_auto_pause_and_idle_guard_io_stall_exemption(self):
        hub = _make_hub(self.td)
        card_a = {'0': dict(tier='l40s', limit_gib=44.0, state='up')}
        card_b = {'0': dict(tier='h200', limit_gib=140.0, state='up')}
        card_c = {'0': dict(tier='a800', limit_gib=80.0, state='up')}
        hub.op_poll({'host': 'node-a', 'hb': dict(pool='pool:a', shared_pools=['pool:shared-nas'], cpu=16, ram_gib=128, paused=False, cards=card_a)}, self.now)
        hub.op_poll({'host': 'node-b', 'hb': dict(pool='pool:b', shared_pools=['pool:shared-nas'], cpu=16, ram_gib=128, paused=False, cards=card_b)}, self.now)
        hub.op_poll({'host': 'node-c', 'hb': dict(pool='pool:c', shared_pools=[], cpu=16, ram_gib=128, paused=False, cards=card_c)}, self.now)
        hub.op_poll({'host': 'node-a', 'hb': dict(
            pool='pool:a', shared_pools=['pool:shared-nas'], cpu=16, ram_gib=128, paused=True, cards=card_a,
            io_health=dict(ok=False, paused=True, stalled=True, mb_s=0.3, path='/storage/shared', err='timeout', ts=self.now + 10),
        )}, self.now + 10)
        snap = hub.build_snapshot(self.now + 10)
        self.assertTrue(snap.hosts['node-a'].paused)
        self.assertTrue(snap.hosts['node-b'].paused)
        self.assertFalse(snap.hosts['node-c'].paused)

        posts = []
        r = G.tick(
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
        self.assertEqual(G.load(self.td), {})
        self.assertIn('【IO 卡死】', posts[0][1])


if __name__ == '__main__':
    unittest.main()
