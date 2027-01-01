"""Out of memory: whose fault it was, and how the job runs again."""
import signal
import subprocess
from pathlib import Path
from unittest import mock

from support.agents import bare_agent
from support.hubs import HubCase, add_host, run_att, submit
from support.proc import write_process
from support.relay import RelayCase

from x_sched.kernel import agent as A, hub_attempts, schema, solver
from x_sched.kernel.schema import Attempt, Req


class LargestGpuTests(HubCase):
    nodes = {'a': [24.0], 'b': [80.0]}

    def _fail(self, t, slot, reason, peak=None):
        a = run_att(self.hub, t, slot, self.now - 300, receipt=dict(vram_peak_gib=peak) if peak else None)
        self.hub.end_attempt(a, 1, self.now, reason)
        return a

    def test_pinned_pool_oom_exceeds_pool_max_fails_immediately(self):
        t = submit(self.hub, 'pin-oom-1', self.now, gpu_gib=21.0, kind='eval',
                   pools=['pool:a'], pin_reason='vram_physical_min: data only on pool:a')
        a = self._fail(t, 'a/0', 'GPU_OOM: OOM_PHYSICAL(23.5G/24G) CUDA out of memory', peak=23.5)
        self.assertEqual(t.state, 'failed')
        self.assertIn('OOM_EXCEEDS_POOL_MAX', a.reason)

    def test_pinned_pool_quota_oom_escalates_within_pool_then_fails_at_cap(self):
        t = submit(self.hub, 'pin-oom-2', self.now, gpu_gib=14.0, kind='eval',
                   pools=['pool:a'], pin_reason='debug_single_host: pin a')
        self._fail(t, 'a/0', 'GPU_OOM: OOM_QUOTA(13.8G/14G) CUDA out of memory. 14.00 GiB allowed', peak=13.8)
        self.assertEqual((t.state, t.req.vram), ('pending', 21.0))
        a2 = self._fail(t, 'a/0', 'GPU_OOM: OOM_QUOTA(20.9G/21G) CUDA out of memory. 21.00 GiB allowed', peak=20.9)
        self.assertEqual(t.state, 'failed')
        self.assertIn('OOM_EXCEEDS_POOL_MAX', a2.reason)

    def test_agent_classifies_quota_vs_physical_oom(self):
        ag = bare_agent(gpus={'0': {'total_gib': 24.0}})
        q = ag.classify_gpu_oom(dict(gpu='0', gpu_gib=14.0),
                                'CUDA out of memory. 10.00 GiB is free. 14.00 GiB allowed', peak_gib=13.8)
        p = ag.classify_gpu_oom(dict(gpu='0', gpu_gib=24.0),
                                'CUDA out of memory. 100.00 MiB is free.', peak_gib=23.5)
        self.assertEqual(q, 'OOM_QUOTA(13.8G/14G)')
        self.assertEqual(p, 'OOM_PHYSICAL(23.5G/24G)')


class SharedGpuTests(HubCase):
    nodes, config = {}, dict(stale_s=600, pools_of_host={})

    def test_agent_classifies_co_location_oom_distinct_from_quota_and_physical(self):
        ag = bare_agent(
            gpus={'1': {'total_gib': 80.0}, '0': {'total_gib': 24.0}},
            jobs={
                'a1~1': {'attempt': 'a1~1', 'gpu': '1', 'gpu_gib': 54.0},
                'a2~1': {'attempt': 'a2~1', 'gpu': '1', 'gpu_gib': 54.0},
            },
        )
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
        add_host(self.hub, 'node-a', 'pool:shared', self.now, {'1': 65.52, '2': 65.52}, tier='80g', cpu=64.0, ram=512.0)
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


class LargerRequestTests(HubCase):
    nodes, config = {'a': [40.0], 'b': [80.0], 'colab': [40.0]}, dict(pin_soften={'enabled': True})

    def test_oom_quota_exact_single_hop_escalation(self):
        self.assertEqual(hub_attempts.GPU_OOM_MAX, 2)
        t = submit(self.hub, 'oom-q1', self.now, gpu_gib=14.0, kind='eval')
        a = run_att(self.hub, t, 'a/0', self.now - 300, receipt=dict(vram_peak_gib=20.0))
        self.hub.end_attempt(a, 1, self.now, 'GPU_OOM: OOM_QUOTA(52.9G/35.2G) process killed')
        self.assertEqual(t.state, 'pending')
        self.assertEqual(t.hdr.get('gpu_oom_n'), 1)
        self.assertEqual(t.tries, 0)
        # 52.9 * 1.15 = 60.835 -> rounded to 60.8 (jumps straight past 40G onto 80G card in 1 hop)
        self.assertAlmostEqual(t.req.vram, 60.8, places=1)


class OtherCodeTests(HubCase):
    nodes = {'a': [24.0], 'b': [80.0]}

    def test_other_code_does_not_inherit_the_larger_request(self):
        self.assertNotEqual(schema.calib_key('exp-p3r3-d2'), schema.calib_key('exp-p3r2-d2'))
        failed, same, other = (submit(self.hub, f'exp-v-s{i}', self.now, gpu_gib=14.0, code_sha=sha) for i, sha in enumerate(('aaa', 'aaa', 'bbb')))
        self.hub.end_attempt(run_att(self.hub, failed, 'a/0', self.now - 300, receipt=dict(vram_peak_gib=22.0)), 1, self.now, 'GPU_OOM: CUDA out of memory')
        self.assertGreater(same.req.vram, 14.0)
        self.assertEqual(other.req.vram, 14.0)


class SiblingTests(RelayCase):
    line = 'sm'

    def test_gpu_oom_escalate_propagates_to_pending_siblings(self):
        t0 = self.submit('oomfam-s0', line='sm', gpu_gib=6.0)
        t1 = self.submit('oomfam-s1', line='sm', gpu_gib=6.0)
        t2 = self.submit('oomfam-s2', line='sm', gpu_gib=12.0)
        t0.state = 'running'
        a0 = Attempt('oomfam-s0~1', 'oomfam-s0', 'a', 'a/0', '0', t0.req, 'running', self.now - 30, self.now - 30)
        a0.receipt = {'vram_peak_gib': 5.9}
        self.hub.attempts[a0.id] = a0
        self.hub.end_attempt(a0, 1, self.now, 'GPU_OOM: OOM_QUOTA(5.9G/6G) CUDA out of memory')

        self.assertEqual((t0.state, t0.req.vram), ('pending', 10.0))
        self.assertEqual(t1.req.vram, 10.0)
        self.assertEqual(t2.req.vram, 12.0)


class HostMemoryTests(HubCase):
    nodes = {'a': [24.0], 'b': [80.0]}

    def test_a_node_without_memory_is_not_the_fault_of_the_job(self):
        job = submit(self.hub, 'serve', self.now, gpu_gib=16.0)
        for i in range(4):
            attempt = run_att(self.hub, job, 'b/0', self.now - 100 + i)
            self.hub.end_attempt(attempt, 143, self.now + i, 'HOST_OOM_PREVENTED')
            self.assertEqual(attempt.receipt['failure_class'], 'infra')
        self.assertNotIn(job.family, self.hub.breaker.fam_hold)

    def test_memory_of_children_in_other_process_groups_counts(self):
        proc = Path(self.td, 'proc')
        (proc / 'self').mkdir(parents=True)
        for pid, parent, mib in ((1000, 1, 512), (1001, 1000, 20 * 1024)):
            write_process(proc, pid, state='S', ppid=parent)
            (proc / str(pid) / 'smaps_rollup').write_text(f'Pss_Anon: {mib * 1024} kB\nPss_Shmem: 0 kB\nPss_File: 0 kB\n')
        self.assertAlmostEqual(A.measure_jobs([1000], proc=str(proc))[1000].gib, 20.5)


class ProtectionTests(HubCase):
    def test_oom_memory_protect_sacrifices_cpu_before_gpu(self):
        # Real children: the agent only signals a PID whose owner and start time match the recorded job.
        procs = [subprocess.Popen(['sleep', '60'], start_new_session=True) for _ in range(2)]
        self.addCleanup(lambda: [(p.kill(), p.wait()) for p in procs])
        gpu_pid, cpu_pid = (p.pid for p in procs)
        ag = bare_agent(
            cfg=dict(mem_floor_gib=16.0, oom_batch_max=1), oom_last=0.0, mem={gpu_pid: 40.0, cpu_pid: 12.0},
            jobs={
                'gpu-job~1': dict(attempt='gpu-job~1', name='gpu-job', slot='gpu-cluster/0', gpu='0',
                                  pid=gpu_pid, filler=False, t0=self.now - 100, ckpt_ts=0, est_s=3600),
                'cpu-job~1': dict(attempt='cpu-job~1', name='cpu-job', slot='gpu-cluster/cpu', gpu=None,
                                  pid=cpu_pid, filler=False, t0=self.now - 500, ckpt_ts=0, est_s=3600),
            },
        )
        for job in ag.jobs.values():
            ag._record_job_start_ticks(job, job['pid'])
        killed = []
        with mock.patch.object(A, 'effective_available_gib', return_value=(4.0, 128.0)), \
             mock.patch('os.killpg', side_effect=lambda pid, sig: killed.append((pid, sig))), \
             mock.patch.object(ag, 'save_job'), \
             mock.patch.object(ag, 'emit'):
            ag.memory_protect(self.now)
        # Even if GPU job uses 40G and CPU job only 12G (and ran longer), sacrifice CPU job first to protect GPU job
        self.assertEqual(killed, [(cpu_pid, signal.SIGTERM)])
