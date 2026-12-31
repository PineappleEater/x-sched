import subprocess
import unittest
from unittest.mock import patch

from x_sched.kernel import agent


def _stub_agent():
    a = agent.Agent.__new__(agent.Agent)
    a.host = 'h200-node'
    a.cfg = {'host': 'h200-node', 'pool': 'pool:h200', 'gpu_source': 'nvidia-smi:/usr/bin/nvidia-smi', 'slot_mode': 'reserve'}
    a.gpus = {
        '0': {'limit_gib': 136.0, 'total_gib': 141.0, 'tier': '141g'},
        '1': {'limit_gib': 136.0, 'total_gib': 141.0, 'tier': '141g'},
    }
    a.jobs = {}
    a.waiting = {}
    a.seq = 0
    a.caps = []
    a.sha = 'test-sha'
    a.work = '/tmp'
    a.gs = None
    a.host_load1m = 1.0
    a.cpu_view = (10.0, 64.0)
    a.d_zombies = []
    a._disk_write_err = None
    a.io_health = None
    a.memrow = None
    a.pause_reason = lambda: ''
    a.paused = lambda: False
    a._pol = lambda k, d=None: d
    a.cu_gate = lambda idx: True
    return a


class NvmlMismatchLibcudaFallbackTest(unittest.TestCase):
    def test_nvml_mismatch_falls_back_to_libcuda_and_marks_cards_up(self):
        a = _stub_agent()
        bad = subprocess.CompletedProcess(
            ['nvidia-smi'], 18,
            stdout='Failed to initialize NVML: Driver/library version mismatch\nNVML library version: 580.196\n',
            stderr='',
        )
        fake_raw = {
            '0': {'total_mib': 143155.2, 'used_mib': 64184.3, 'free_mib': 78970.9, 'name': 'NVIDIA H200'},
            '1': {'total_mib': 143155.2, 'used_mib': 43560.9, 'free_mib': 99594.3, 'name': 'NVIDIA H200'},
        }
        with patch.object(subprocess, 'run', return_value=bad), patch.object(agent, '_probe_gpus_via_libcuda', return_value=fake_raw):
            gs = a.gpu_state()
            self.assertIsNotNone(gs)
            self.assertEqual(set(gs.keys()), {'0', '1'})
            self.assertAlmostEqual(gs['0']['free'], 78970.9 / 1024.0, places=2)
            self.assertEqual(gs['0']['nvml_fallback'], 'libcuda')
            self.assertIn('Driver/library version mismatch', a.nvml_mismatch)
            a.gs = gs
            cards = a.cards()
            self.assertEqual(cards['0']['state'], 'up')
            self.assertEqual(cards['1']['state'], 'up')
            hb = a.heartbeat()
            self.assertIn('nvml_mismatch', hb)
            rows, uu = a._gpu_basic()
            self.assertEqual(len(rows), 2)
            self.assertEqual(uu, {})

    def test_non_mismatch_nvidia_smi_error_stays_fail_closed(self):
        a = _stub_agent()
        err = subprocess.CompletedProcess(['nvidia-smi'], 9, stdout='', stderr='Unable to determine the device handle: GPU is lost')
        with patch.object(subprocess, 'run', return_value=err), patch.object(agent, '_probe_gpus_via_libcuda') as mocked:
            self.assertIsNone(a.gpu_state())
            mocked.assert_not_called()
            self.assertIsNone(getattr(a, 'nvml_mismatch', None))

    def test_nvml_mismatch_when_libcuda_also_fails_stays_fail_closed(self):
        a = _stub_agent()
        bad = subprocess.CompletedProcess(['nvidia-smi'], 18, stdout='Failed to initialize NVML: Driver/library version mismatch', stderr='')
        with patch.object(subprocess, 'run', return_value=bad), patch.object(agent, '_probe_gpus_via_libcuda', return_value=None):
            self.assertIsNone(a.gpu_state())


if __name__ == '__main__':
    unittest.main()
