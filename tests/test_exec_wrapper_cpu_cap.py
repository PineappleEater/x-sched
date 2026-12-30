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


if __name__ == '__main__':
    unittest.main()
