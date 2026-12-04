"""Regression tests for SF-20261204-2326-9196:
1. Preheat / declared VRAM booking protection: solver.demand() & hub.build_snapshot() must NOT
   shrink booked VRAM to ~0.5G during host RAM preheat (or below declared/calibrated VRAM for
   heavy/packed/strict/idle-GPU tasks), preventing two 54G jobs from being double-packed onto one 78G GPU.
2. CO_LOCATION_OOM classification in agent.py + hub.py: shared-card contention (peer job or foreign
   process) well below declared VRAM must re-queue at original VRAM onto another card (via avoid_slots)
   without triggering 1.5x VRAM inflation, sibling bump, or OOM_EXCEEDS_POOL_MAX.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
XK = os.path.dirname(HERE) if os.path.isfile(os.path.join(os.path.dirname(HERE), 'hub.py')) else os.path.join(os.path.dirname(HERE), 'x_sched', 'kernel')
sys.path.insert(0, XK)
sys.path.insert(0, HERE)

import agent as A  # noqa: E402
import hub as H  # noqa: E402
import solver  # noqa: E402
from schema import Attempt, Req  # noqa: E402


def mk_hub(td: str) -> H.Hub:
    cfg = dict(
        db=os.path.join(td, 'hub.db'),
        archive_dir=os.path.join(td, 'archive'),
        events=os.path.join(td, 'events.jsonl'),
        view=os.path.join(td, 'view.json'),
        code_dir=os.path.join(td, 'code'),
        keys={},
        stale_s=600,
    )
    return H.Hub(cfg, td)


def add_host(hub: H.Hub, name: str, pool: str, now: float, *, cards: dict[str, float], cpu: float = 64.0, ram: float = 512.0):
    gpus = {idx: dict(tier='80g', limit_gib=gib, state='up') for idx, gib in cards.items()}
    hub.op_poll(dict(host=name, hb=dict(
        pool=pool, cpu=cpu, cpu_phys=cpu, ram_gib=ram,
        paused=False, caps=[], cards=gpus, running=[], load1m=0.0,
    )), now)


class ColocOomAndVramBookingTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        self.now = time.time()
        self.hub = mk_hub(self.td)

    def tearDown(self):
        self._td.cleanup()

    def test_demand_does_not_collapse_vram_during_ram_preheat(self):
        req = Req(54.0, 0.0, 8.0, 80.0)
        # 1) CUDA context only (~0.502G) at age=182s (just past measure_after_s=180s)
        d_ctx = solver.demand(req, 182.0, {'vram': [0.502] * 13})
        self.assertEqual(d_ctx.vram, 54.0, 'cold CUDA context during RAM preheat must NOT shrink booked VRAM')

        # 2) Weights loaded (12G) but GPU util still 0% (still in data preheat)
        d_idle = solver.demand(req, 240.0, {'vram': [12.0] * 10, 'sm': [0.0] * 10})
        self.assertEqual(d_idle.vram, 54.0, 'zero GPU compute preheat must NOT shrink booked VRAM')

        # 3) Active GPU compute with real VRAM usage still calibrates downward normally
        d_active = solver.demand(Req(20.0, 0.0, 4.0, 16.0), 240.0, {'vram': [4.0, 5.0, 6.0], 'sm': [0.5]})
        self.assertAlmostEqual(d_active.vram, 6.9)

    def test_two_54g_jobs_never_double_packed_on_78g_card_during_preheat(self):
        add_host(self.hub, 'node-a', 'pool:shared', self.now, cards={'1': 78.0})
        sc = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=54\n# cpu=8\n# host_mem_gib=80\n'
            '# kind=train-small\n# packed=5\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: shared scratch\n'
            'python3 train.py\n'
        )
        res = self.hub.op_submit([{'name': 'uv-a1', 'script': sc}, {'name': 'uv-a2', 'script': sc}], self.now)
        self.assertEqual(set(res['accepted']), {'uv-a1', 'uv-a2'})

        # Simulate uv-a1 running on node-a/1 for 185s still in RAM preheat (vram=0.502G)
        t1 = self.hub.tasks['uv-a1']
        t1.state = 'running'
        a1 = Attempt('uv-a1~1', 'uv-a1', 'node-a', 'node-a/1', '1', Req(54.0, 0.0, 8.0, 80.0),
                     'running', self.now - 185.0, self.now - 185.0, samples={'vram': [0.502] * 13})
        self.hub.attempts[a1.id] = a1

        snap = self.hub.build_snapshot(self.now)
        # uv-a1 must stay booked at 54G; uv-a2 (54G) MUST NOT fit onto node-a/1 (54+54=108 > 78)
        self.assertEqual(self.hub.booked['uv-a1~1'].vram, 54.0)
        decs = [d for d in solver.solve(snap, self.now) if d.kind == 'run']
        self.assertEqual(decs, [], 'second 54G job must NOT stack onto 78G card during peer RAM preheat')

    def test_agent_classifies_co_location_oom_distinct_from_quota_and_physical(self):
        ag = A.Agent.__new__(A.Agent)
        ag.gpus = {'1': {'total_gib': 80.0}, '0': {'total_gib': 24.0}}
        ag.jobs = {
            'a1~1': {'attempt': 'a1~1', 'gpu': '1', 'gpu_gib': 54.0},
            'a2~1': {'attempt': 'a2~1', 'gpu': '1', 'gpu_gib': 54.0},
        }
        coloc_ln = (
            'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.34 GiB. '
            'GPU 0 has a total capacity of 79.33 GiB of which 1.58 GiB is free. '
            'Process 1449530 has 52.10 GiB memory in use.'
        )
        # 1) Peer job present on same GPU -> CO_LOCATION_OOM
        tag_peer = ag.classify_gpu_oom(ag.jobs['a2~1'], coloc_ln, peak_gib=26.432)
        self.assertTrue(tag_peer.startswith('CO_LOCATION_OOM('), tag_peer)
        self.assertIn('26.4G/54G', tag_peer)

        # 2) Foreign process (no peer job in ag.jobs) -> STILL CO_LOCATION_OOM
        ag.jobs = {'a2~1': {'attempt': 'a2~1', 'gpu': '1', 'gpu_gib': 54.0}}
        tag_ext = ag.classify_gpu_oom(ag.jobs['a2~1'], coloc_ln, peak_gib=26.432)
        self.assertTrue(tag_ext.startswith('CO_LOCATION_OOM('), tag_ext)
        self.assertIn('other=52.1G', tag_ext)

        # 3) Zero-sample startup crash on full shared card -> STILL CO_LOCATION_OOM
        tag_zero = ag.classify_gpu_oom(ag.jobs['a2~1'], coloc_ln, peak_gib=0.0)
        self.assertTrue(tag_zero.startswith('CO_LOCATION_OOM('), tag_zero)

        # 4) Genuine memory_fraction quota hit -> STILL OOM_QUOTA
        quota_ln = (
            'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 256.00 MiB. '
            'GPU 0 has a total capacity of 23.65 GiB of which 10.20 GiB is free. 14.00 GiB allowed'
        )
        tag_q = ag.classify_gpu_oom({'attempt': 'q~1', 'gpu': '0', 'gpu_gib': 14.0}, quota_ln, peak_gib=13.8)
        self.assertTrue(tag_q.startswith('OOM_QUOTA('), tag_q)

        # 5) Genuine physical full-card OOM -> STILL OOM_PHYSICAL
        phys_ln = (
            'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.00 GiB. '
            'GPU 0 has a total capacity of 23.65 GiB of which 120.00 MiB is free.'
        )
        tag_p = ag.classify_gpu_oom({'attempt': 'p~1', 'gpu': '0', 'gpu_gib': 24.0}, phys_ln, peak_gib=23.5)
        self.assertTrue(tag_p.startswith('OOM_PHYSICAL('), tag_p)

    def test_hub_coloc_oom_requeues_without_inflation_or_pool_max_kill_and_avoids_slot(self):
        # Simulate pool max momentarily shrunk to 65.52G (exact incident condition!) with 2 cards
        add_host(self.hub, 'node-a', 'pool:shared', self.now, cards={'1': 65.52, '2': 65.52})
        sc = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=54\n# cpu=8\n# host_mem_gib=80\n'
            '# kind=train-small\n# packed=5\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: shared scratch\n'
            'python3 train.py\n'
        )
        self.hub.op_submit([
            {'name': 'uv-a1', 'script': sc},
            {'name': 'uv-a2', 'script': sc},
            {'name': 'uv-a3', 'script': sc},
        ], self.now)
        t1, t2, t3 = self.hub.tasks['uv-a1'], self.hub.tasks['uv-a2'], self.hub.tasks['uv-a3']
        t1.state = 'running'
        t2.state = 'running'
        a1 = Attempt('uv-a1~1', 'uv-a1', 'node-a', 'node-a/1', '1', Req(54.0, 0.0, 8.0, 80.0),
                     'running', self.now - 560.0, self.now - 560.0)
        a2 = Attempt('uv-a2~1', 'uv-a2', 'node-a', 'node-a/1', '1', Req(54.0, 0.0, 8.0, 80.0),
                     'running', self.now - 380.0, self.now - 380.0, receipt={'vram_peak_gib': 26.432})
        self.hub.attempts[a1.id] = a1
        self.hub.attempts[a2.id] = a2

        # Even if an old agent reported OOM_QUOTA(26.4G/54G) on the shared slot, hub MUST detect CO_LOCATION_OOM!
        old_agent_reason = (
            'GPU_OOM: OOM_QUOTA(26.4G/54G) torch.OutOfMemoryError: CUDA out of memory. '
            'Tried to allocate 2.34 GiB. GPU 0 has a total capacity of 79.33 GiB of which 1.58 GiB is free. '
            'Process 1449530 has 5'
        )
        self.hub.end_attempt(a2, 1, self.now, old_agent_reason)

        self.assertEqual(t2.state, 'pending', 'co-location OOM must re-queue pending, NOT kill as OOM_EXCEEDS_POOL_MAX')
        self.assertEqual(t2.req.vram, 54.0, 'co-location OOM must keep original 54G request, NOT inflate 1.5x to 81G')
        self.assertEqual(t2.tries, 0, 'co-location OOM must not consume retries')
        self.assertEqual(t2.hdr.get('gpu_oom_n', 0), 0)
        self.assertEqual(t2.hdr.get('co_loc_oom_n'), 1)
        self.assertEqual(t3.req.vram, 54.0, 'pending sibling must NOT be inflated on co-location OOM')
        self.assertIn('node-a/1', t2.hdr.get('co_loc_avoid_slots') or {})
        self.assertIn('CO_LOCATION_OOM', a2.reason)

        # Even if node-a/1 becomes completely free (a1 finishes), avoid_slots steers uv-a2 to node-a/2!
        a1.state = 'done'
        t1.state = 'done'
        t3.state = 'cancelled'
        snap = self.hub.build_snapshot(self.now + 1.0)
        decs = [d for d in solver.solve(snap, self.now + 1.0) if d.kind == 'run' and d.task == 'uv-a2']
        self.assertEqual(len(decs), 1)
        self.assertEqual(decs[0].slot, 'node-a/2', 'co_loc_avoid_slots must steer re-queued job away from congested slot')


if __name__ == '__main__':
    unittest.main()
