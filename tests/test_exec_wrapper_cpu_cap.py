import json
import tempfile
import time
import unittest
from pathlib import Path

from x_sched.kernel import agent


def _make_stub_agent(cfg, *, load1m=None, phys=20, jobs=None, cards=None):
    a = agent.Agent.__new__(agent.Agent)
    a.host = cfg.get('host', 'remote-proxy')
    a.cfg = dict(cfg)
    a.jobs = dict(jobs or {})
    a.waiting = {}
    a.seq = 0
    a.caps = list(cfg.get('caps', []))
    a.sha = 'test-sha'
    a.host_load1m = load1m
    a.cpu_view = (None, phys)
    a.d_zombies = [12345]
    a._disk_write_err = None
    a.io_health = None
    a.memrow = None
    a.gs = None
    a.gpus = {}
    a.pause_reason = lambda: ''
    a.paused = lambda: False
    a.cards = lambda now=None: dict(cards or {})
    return a


class ExecWrapperCpuCapTest(unittest.TestCase):
    def test_remote_proxy_ignores_local_overload_brake(self):
        """exec_wrapper proxy host must NOT clamp remote CPU to 1 when proxy host load1m >= 1.35 * phys."""
        cards = {
            '0': dict(state='down', limit_gib=22.0),
            '4': dict(state='up', limit_gib=38.0),
        }
        a = _make_stub_agent(
            dict(host='colab', pool='pool:drive', cpu=30, exec_wrapper=['python3', 'runner.py']),
            load1m=31.5,
            phys=20,
            cards=cards,
        )
        hb = a.heartbeat()
        self.assertEqual(hb['cpu'], 30.0)
        self.assertEqual(hb['cpu_phys'], 30.0)
        self.assertIsNone(hb['load1m'])
        self.assertEqual(hb['d_zombies'], [])

    def test_remote_proxy_scales_with_up_slot_telemetry_and_default_per_slot(self):
        """Online remote VM slots scale CPU capacity using fresh telemetry cpu_n or >=8 cores/slot."""
        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / 'gpu-status.json'
            tf.write_text(json.dumps({
                'ts': time.time(),
                'ok': True,
                'gpus': {
                    '2': {'cpu_n': 12},
                    '4': {'cpu_n': 12},
                    '6': {},
                },
            }))
            cards = {
                '2': dict(state='up', limit_gib=78.0),
                '4': dict(state='up', limit_gib=38.0),
                '6': dict(state='up', limit_gib=92.0),
                '0': dict(state='down', limit_gib=22.0),
            }
            # 12 + 12 + 8 (fallback for slot 6) = 32 > configured base 16
            a = _make_stub_agent(
                dict(host='colab', pool='pool:drive', cpu=16, exec_wrapper=['python3', 'runner.py'],
                     telemetry_statusfile=str(tf)),
                load1m=40.0,
                phys=20,
                cards=cards,
            )
            self.assertEqual(a.cpu_cap(cards=cards), 32.0)

    def test_remote_proxy_without_explicit_cpu_still_allows_default_4_cpu(self):
        cards = {'4': dict(state='up', limit_gib=38.0)}
        a = _make_stub_agent(
            dict(host='colab', pool='pool:drive', exec_wrapper=['python3', 'runner.py']),
            load1m=50.0,
            phys=20,
            cards=cards,
        )
        self.assertGreaterEqual(a.cpu_cap(cards=cards), 8.0)

    def test_local_host_still_applies_overload_brake(self):
        """Non-exec_wrapper local hosts keep exact existing overload brake behavior."""
        a = _make_stub_agent(
            dict(host='local-node', pool='pool:local', cpu=20),
            load1m=31.5,
            phys=20,
            cards={},
        )
        hb = a.heartbeat()
        self.assertEqual(hb['cpu'], 1.0)
        self.assertEqual(hb['cpu_phys'], 20)
        self.assertEqual(hb['load1m'], 31.5)
        self.assertEqual(hb['d_zombies'], [12345])

    def test_local_host_nice_dominated_overload_unblocks_reclaimable_cores(self):
        """High load1m caused by low-priority nice (NI>0) background jobs must not lock out NI=0 GPU jobs."""
        cards = {
            '1': dict(state='up', limit_gib=79.5),
            '5': dict(state='up', limit_gib=79.5),
        }
        a = _make_stub_agent(
            dict(host='shared-gpu-host', pool='pool:shared', cpu=218),
            load1m=277.9,
            phys=128,
            cards=cards,
        )
        # 12.3% us + 2.6% sy = 14.9% non-nice; 72.1% ni + 12.9% id = 85.0% reclaimable
        a.cpu_nice_view = (14.9, 85.0)
        cap = a.cpu_cap(cards=cards)
        self.assertAlmostEqual(cap, 108.8, places=1)
        self.assertGreaterEqual(cap, 16.0)

    def test_local_host_genuine_ni0_saturation_still_triggers_brake(self):
        """Genuine NI=0 CPU saturation (high us+sy, low ni+id) must still clamp to overload floor."""
        cards = {'1': dict(state='up', limit_gib=79.5)}
        a = _make_stub_agent(
            dict(host='shared-gpu-host', pool='pool:shared', cpu=128),
            load1m=210.0,
            phys=128,
            cards=cards,
        )
        a.cpu_nice_view = (94.0, 6.0)
        self.assertEqual(a.cpu_cap(cards=cards), 1.0)

    def test_local_host_iowait_storm_still_triggers_brake(self):
        """D-state iowait storm (low us+sy, low ni+id, high iowait) must still clamp to overload floor."""
        cards = {'1': dict(state='up', limit_gib=79.5)}
        a = _make_stub_agent(
            dict(host='shared-gpu-host', pool='pool:shared', cpu=128),
            load1m=250.0,
            phys=128,
            cards=cards,
        )
        # 5% us+sy, 5% ni+id, 90% iowait
        a.cpu_nice_view = (5.0, 5.0)
        self.assertEqual(a.cpu_cap(cards=cards), 1.0)

    def test_parse_proc_stat_line_excludes_guest_double_count(self):
        # cpu user nice system idle iowait irq softirq steal guest guest_nice
        line = 'cpu  100 700 20 150 10 5 15 0 999 888'
        parsed = agent.Agent._parse_proc_stat_line(line)
        self.assertEqual(parsed, (140, 850, 1000))
        self.assertIsNone(agent.Agent._parse_proc_stat_line('intr 1 2 3'))


if __name__ == '__main__':
    unittest.main()
