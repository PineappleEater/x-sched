"""Regression tests for 90% host CPU-only cap with dynamic per-active-GPU CPU reservation."""
import unittest

from x_sched.kernel import solver
from x_sched.kernel.schema import HostV, Req, RunV, SlotV, Snapshot, TaskV

NOW = 1_798_572_000.0


def _node_128(busy_gpus=0, *, host_cpu=120.0, cpu_phys=128.0, tasks=()):
    slots = [SlotV('node-a/cpu', 'node-a', None, 'cpu')]
    for g in range(8):
        slots.append(SlotV(f'node-a/{g}', 'node-a', str(g), '24g', 24.0))
    runs = [
        RunV(f'g{g}~1', f'g{g}', f'node-a/{g}', 'node-a', 'vision', 5, Req(16.0, 0.5, 4.0, 8.0), NOW - 60.0)
        for g in range(busy_gpus)
    ]
    hosts = {'node-a': HostV('node-a', 'pool:a', host_cpu, ram=512.0, cpu_phys=cpu_phys)}
    return Snapshot(tuple(slots), hosts, tuple(tasks), tuple(runs))


class TestDynamicCpuCap90Pct(unittest.TestCase):
    def test_idle_gpus_allow_cpu_only_jobs_up_to_90_percent_115_of_128(self):
        t64 = TaskV('cpu-64', 'line-x', 5, Req(0.0, 0.0, 64.0, 32.0), NOW - 10.0, kind='cpu')
        t51 = TaskV('cpu-51', 'line-y', 5, Req(0.0, 0.0, 51.0, 32.0), NOW - 5.0, kind='cpu')
        t1 = TaskV('cpu-1', 'line-z', 5, Req(0.0, 0.0, 1.0, 4.0), NOW - 1.0, kind='cpu')
        snap = _node_128(busy_gpus=0, tasks=(t64, t51, t1))
        decs = solver.solve(snap, NOW)
        # 64 + 51 = 115 <= floor(128 * 0.90) = 115 -> both admitted; extra 1 core blocked at 115/115
        self.assertEqual([(d.kind, d.task, d.slot) for d in decs], [
            ('run', 'cpu-64', 'node-a/cpu'),
            ('run', 'cpu-51', 'node-a/cpu'),
        ])

    def test_active_gpus_dynamically_reserve_8_cores_each(self):
        # 4 active GPUs -> 4 * 8 = 32 reserved -> cpu_lim = 115 - 32 = 83 cores (64-core fits; 84-core blocked)
        t64 = TaskV('cpu-64', 'line-x', 5, Req(0.0, 0.0, 64.0, 32.0), NOW - 10.0, kind='cpu')
        self.assertEqual(
            [(d.kind, d.task) for d in solver.solve(_node_128(busy_gpus=4, tasks=(t64,)), NOW)],
            [('run', 'cpu-64')],
        )
        t84 = TaskV('cpu-84', 'line-x', 5, Req(0.0, 0.0, 84.0, 32.0), NOW - 10.0, kind='cpu')
        self.assertEqual(solver.solve(_node_128(busy_gpus=4, tasks=(t84,)), NOW), [])
        why = solver.explain(_node_128(busy_gpus=4, tasks=(t84,)), 'cpu-84', NOW)['hosts'][0]['reason']
        self.assertIn('0/83', why)
        self.assertIn('active GPU', why)

    def test_same_round_gpu_placement_tightens_cpu_reserve_immediately(self):
        # Priority 1 GPU job lands on node-a/0 first -> active GPUs becomes 1 -> cpu_lim drops 115 -> 107
        t_gpu = TaskV('gpu-p1', 'vision', 1, Req(16.0, 0.5, 4.0, 8.0), NOW - 20.0, kind='train-small')
        t_cpu = TaskV('cpu-110', 'line-x', 5, Req(0.0, 0.0, 110.0, 32.0), NOW - 10.0, kind='cpu')
        decs = solver.solve(_node_128(busy_gpus=0, tasks=(t_gpu, t_cpu)), NOW)
        self.assertEqual([(d.kind, d.task) for d in decs], [('run', 'gpu-p1')])


if __name__ == '__main__':
    unittest.main()
