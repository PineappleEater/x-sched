"""End-to-end tests for single-host multi-GPU (gpus: N) gang scheduling across schema, solver, hub, agent, xctl, and simulator."""
from __future__ import annotations

import argparse
import ast
import json
import os
import tempfile
import unittest
from pathlib import Path

from x_sched.client import job_spec
from x_sched.kernel import agent as A
from x_sched.kernel import hub as H
from x_sched.kernel import solver
from x_sched.kernel.schema import (
    Attempt,
    Decision,
    HostV,
    Req,
    RunV,
    Slot,
    SlotV,
    Snapshot,
    Task,
    TaskV,
    from_doc,
    header,
    task_from_header,
    to_doc,
)
from x_sched.sim.engine import SimConfig, simulate
from x_sched.sim.trace import Trace, TraceHost, TraceSlot, TraceTask

NOW = 20000.0


def _host(name: str, pool: str | None = None, cpu: float = 64.0, ram: float = 256.0, caps=()):
    p = pool or f'pool:{name}'
    return HostV(name=name, pool=p, cpu=cpu, ram=ram, paused=False, caps=frozenset(caps), pools=frozenset({p}), cpu_phys=cpu)


def _gpu(host: str, idx: int, vram: float = 80.0, tier: str = '80g', state: str = 'up',
         acquire_cost: float = 0.0, boot_s: float = 0.0, quota_group: str = ''):
    return SlotV(
        id=f'{host}/{idx}',
        host=host,
        index=str(idx),
        tier=tier,
        vram=vram,
        state=state,
        acquire_cost=acquire_cost,
        boot_s=boot_s,
        quota_group=quota_group,
    )


def _task(tid: str, *, line: str = 'line-a', priority: int = 5, vram: float = 20.0, sm: float = 0.0,
          cpu: float = 16.0, ram: float = 32.0, gpus: int = 1, submit_ts: float = NOW,
          est_s: float = 3600.0, kind: str = 'train-large', exclusive: bool = False,
          pools=None, resumable: bool = True, filler: bool = False):
    return TaskV(
        id=tid,
        line=line,
        priority=priority,
        req=Req(vram, sm, cpu, ram, gpus),
        submit_ts=submit_ts,
        filler=filler,
        exclusive=exclusive,
        resumable=resumable,
        pools=frozenset(pools) if pools is not None else None,
        est_s=est_s,
        family=tid,
        kind=kind,
    )


def _run(rid: str, tid: str, slot: str, *, slots=(), host: str | None = None, line: str = 'line-a',
         priority: int = 5, vram: float = 20.0, sm: float = 0.8, cpu: float = 8.0, ram: float = 16.0,
         gpus: int | None = None, started_ts: float = NOW - 100.0, est_s: float = 3600.0,
         exclusive: bool = False, kind: str = 'train-small'):
    sids = tuple(slots) if slots else (slot,)
    ng = gpus if gpus is not None else len(sids)
    return RunV(
        id=rid,
        task=tid,
        slot=sids[0],
        host=host or sids[0].split('/', 1)[0],
        line=line,
        priority=priority,
        D=Req(vram, sm, cpu, ram, ng),
        started_ts=started_ts,
        est_s=est_s,
        exclusive=exclusive,
        kind=kind,
        slots=sids,
    )


class MultiGpuSchemaAndCliTests(unittest.TestCase):
    def test_req_defaults_and_backward_compat_from_doc(self):
        r4 = Req(16.0, 0.5, 4.0, 8.0)
        self.assertEqual(r4.gpus, 1)

        r5 = Req(24.0, 0.0, 16.0, 64.0, 4)
        self.assertEqual(r5.gpus, 4)

        legacy_task_doc = {
            'id': 'legacy-job',
            'line': 'line-a',
            'script': '#!/bin/bash\necho ok\n',
            'req': {'vram': 12.0, 'sm': 0.0, 'cpu': 4.0, 'ram': 16.0},
        }
        t = from_doc(Task, legacy_task_doc)
        self.assertEqual(t.req.gpus, 1)

        legacy_att_doc = {
            'id': 'legacy-job~1',
            'task': 'legacy-job',
            'host': 'gpu-node-a',
            'slot': 'gpu-node-a/0',
            'D': {'vram': 12.0, 'sm': 0.0, 'cpu': 4.0, 'ram': 16.0},
        }
        att = from_doc(Attempt, legacy_att_doc)
        self.assertEqual(att.D.gpus, 1)
        self.assertEqual(att.slots, [])

        # Round-trip new fields.
        t4 = Task(id='gang4', req=Req(30.0, 0.0, 16.0, 64.0, 4))
        self.assertEqual(from_doc(Task, to_doc(t4)).req.gpus, 4)
        a4 = Attempt(id='gang4~1', task='gang4', host='gpu-node-b', slot='gpu-node-b/0',
                     gpu='0', D=Req(30.0, 0.0, 16.0, 64.0, 4),
                     slots=['gpu-node-b/0', 'gpu-node-b/1', 'gpu-node-b/2', 'gpu-node-b/3'])
        a4_rt = from_doc(Attempt, to_doc(a4))
        self.assertEqual(a4_rt.slots, ['gpu-node-b/0', 'gpu-node-b/1', 'gpu-node-b/2', 'gpu-node-b/3'])
        self.assertEqual(a4_rt.D.gpus, 4)

    def test_header_and_task_from_header_parse_gpus(self):
        script = '#!/usr/bin/env bash\n# line=line-a\n# gpu_gib=24\n# gpus=4\n# cpu=16\n# host_mem_gib=64\ntorchrun train.py\n'
        h = header(script)
        self.assertEqual(h['gpus'], 4)
        t = task_from_header('ddp-train', script, h, NOW)
        self.assertEqual(t.req.gpus, 4)
        self.assertEqual(t.req.vram, 24.0)
        self.assertEqual(t.req.cpu, 16.0)
        self.assertEqual(t.req.ram, 64.0)

        h_default = header('#!/usr/bin/env bash\n# gpu_gib=10\necho ok\n')
        self.assertEqual(h_default['gpus'], 1)

        with self.assertRaises(ValueError):
            header('#!/usr/bin/env bash\n# gpus=four\necho ok\n')

    def test_xctl_submit_and_plan_preserve_gpus(self):
        p = argparse.ArgumentParser()
        job_spec.submit_args(p)
        args = p.parse_args(['--name', 'ddp-job', '--cmd', 'torchrun train.py', '--gpu-gib', '24', '--gpus', '4', '--cpu', '16'])
        sp = job_spec.spec_from_args(args)
        self.assertEqual(sp['header']['gpus'], 4)
        self.assertEqual(sp['header']['gpu_gib'], 24.0)

        with tempfile.TemporaryDirectory() as td:
            plan_path = os.path.join(td, 'plan.json')
            plan = {
                'version': 1,
                'line': 'line-a',
                'defaults': {'gpu_gib': 24.0, 'gpus': 4, 'cpu': 16, 'est_h': 2.0},
                'jobs': [
                    {'name': 'ddp-s0', 'cmd': 'echo run0'},
                    {'name': 'single-s1', 'cmd': 'echo run1', 'gpus': 1},
                ],
            }
            with open(plan_path, 'w') as fh:
                json.dump(plan, fh)
            specs = job_spec.plan_specs(plan_path)
            self.assertEqual(specs[0]['header']['gpus'], 4)
            self.assertEqual(specs[1]['header']['gpus'], 1)

    def test_admit_validates_gpus(self):
        script = '#!/bin/bash\necho ok\n'
        # gpus < 1 rejected
        t0 = Task(id='bad0', script=script, req=Req(16.0, 0.0, 4.0, 0.0, 0))
        self.assertTrue(any('gpus=0' in w for w in solver.admit(t0, known_tasks={})))

        tneg = Task(id='badn', script=script, req=Req(16.0, 0.0, 4.0, 0.0, -2))
        self.assertTrue(any('gpus=-2' in w for w in solver.admit(tneg, known_tasks={})))

        # gpus > 1 with vram <= 0 rejected
        t_novram = Task(id='novram', script=script, req=Req(0.0, 0.0, 8.0, 0.0, 2))
        self.assertTrue(any('gpu_gib > 0' in w for w in solver.admit(t_novram, known_tasks={})))

        # gpus > max host GPUs on allowed pools rejected
        t4 = Task(id='need4', script=script, req=Req(24.0, 0.0, 16.0, 0.0, 4))
        self.assertEqual(solver.admit(t4, known_tasks={}, host_gpu_caps={'pool:a': 2, 'pool:b': 4}), [])
        why = solver.admit(t4, known_tasks={}, host_gpu_caps={'pool:a': 2})
        self.assertTrue(any('gpus=4' in w for w in why))

        t4_pinned = Task(id='need4-pin', script=script, req=Req(24.0, 0.0, 16.0, 0.0, 4), pools=['pool:a'])
        why_pin = solver.admit(t4_pinned, known_tasks={}, host_gpu_caps={'pool:a': 2, 'pool:b': 4})
        self.assertTrue(any('gpus=4' in w for w in why_pin))


class MultiGpuSolverTests(unittest.TestCase):
    def test_gang_placement_2gpu_and_4gpu_on_heterogeneous_hosts(self):
        # gpu-node-a has 2 GPUs; gpu-node-b has 4 GPUs; gpu-node-c has 2 GPUs.
        hosts = {
            'gpu-node-a': _host('gpu-node-a', cpu=64, ram=256),
            'gpu-node-b': _host('gpu-node-b', cpu=128, ram=512),
            'gpu-node-c': _host('gpu-node-c', cpu=64, ram=256),
        }
        slots = (
            _gpu('gpu-node-a', 0, 80.0), _gpu('gpu-node-a', 1, 80.0),
            _gpu('gpu-node-b', 0, 80.0), _gpu('gpu-node-b', 1, 80.0),
            _gpu('gpu-node-b', 2, 80.0), _gpu('gpu-node-b', 3, 80.0),
            _gpu('gpu-node-c', 0, 80.0), _gpu('gpu-node-c', 1, 80.0),
        )
        t4 = _task('train-4g', priority=1, vram=40.0, cpu=32.0, ram=128.0, gpus=4)
        t2 = _task('train-2g', priority=2, vram=40.0, cpu=16.0, ram=64.0, gpus=2)
        s = Snapshot(slots=slots, hosts=hosts, tasks=(t4, t2), running=())

        decs = solver.solve(s, NOW)
        runs = {d.task: d for d in decs if d.kind == 'run'}
        self.assertIn('train-4g', runs)
        self.assertIn('train-2g', runs)

        # 4-GPU task must land on gpu-node-b with all 4 distinct GPUs.
        d4 = runs['train-4g']
        self.assertEqual(d4.slots, ('gpu-node-b/0', 'gpu-node-b/1', 'gpu-node-b/2', 'gpu-node-b/3'))
        self.assertEqual(d4.slot, 'gpu-node-b/0')

        # 2-GPU task must land on one of the 2-GPU hosts (never split across hosts).
        d2 = runs['train-2g']
        self.assertEqual(len(d2.slots), 2)
        self.assertEqual(len({x.split('/')[0] for x in d2.slots}), 1)
        self.assertIn(d2.slots[0].split('/')[0], ('gpu-node-a', 'gpu-node-c'))

    def test_never_splits_across_hosts_when_only_2_plus_2_free(self):
        hosts = {
            'gpu-node-a': _host('gpu-node-a'),
            'gpu-node-b': _host('gpu-node-b'),
        }
        slots = (
            _gpu('gpu-node-a', 0, 80.0), _gpu('gpu-node-a', 1, 80.0),
            _gpu('gpu-node-b', 0, 80.0), _gpu('gpu-node-b', 1, 80.0),
        )
        t4 = _task('train-4g', vram=24.0, cpu=16.0, gpus=4)
        s = Snapshot(slots=slots, hosts=hosts, tasks=(t4,), running=())
        self.assertEqual([d for d in solver.solve(s, NOW) if d.kind == 'run'], [])

        ex = solver.explain(s, 'train-4g', NOW)
        for row in ex['hosts']:
            self.assertIn('2/4', row['reason'])

    def test_refusal_when_3_of_4_free_and_explain_reports_3_of_4(self):
        hosts = {'gpu-node-a': _host('gpu-node-a', cpu=64, ram=256)}
        slots = tuple(_gpu('gpu-node-a', i, 80.0) for i in range(4))
        # One heavy running job occupies gpu-node-a/0 (recent start -> stack_gate blocks heavy stacking).
        r0 = _run('r0', 'prev-job', 'gpu-node-a/0', vram=40.0, sm=0.9, cpu=8.0, ram=16.0, started_ts=NOW - 60.0, est_s=1800.0)
        t4 = _task('train-4g', vram=40.0, cpu=16.0, ram=64.0, gpus=4)
        # Also include a 1-GPU task with identical per-card demand to verify dominance pruning does not block it.
        t1 = _task('train-1g', priority=6, vram=40.0, cpu=16.0, ram=64.0, gpus=1)
        s = Snapshot(slots=slots, hosts=hosts, tasks=(t4, t1), running=(r0,))

        decs = solver.solve(s, NOW)
        runs = [d for d in decs if d.kind == 'run']
        self.assertEqual([d.task for d in runs], ['train-1g'])

        ex = solver.explain(s, 'train-4g', NOW)
        self.assertTrue(ex['ready'])
        self.assertEqual(len(ex['hosts']), 1)
        row = ex['hosts'][0]
        self.assertIn('3/4', row['reason'])
        self.assertIn('4 GPUs', row['reason'])
        self.assertIsNotNone(row['queue_s'])
        self.assertGreater(row['queue_s'], 0.0)

    def test_prefers_clean_empty_gang_over_stacking_and_avoids_straggler(self):
        hosts = {
            'gpu-node-a': _host('gpu-node-a', cpu=128, ram=512),
            'gpu-node-b': _host('gpu-node-b', cpu=128, ram=512),
        }
        # gpu-node-a is faster (141g) but card 0 has a light job; gpu-node-b has 4 completely empty 80g cards.
        slots = (
            _gpu('gpu-node-a', 0, 136.0, tier='141g'),
            _gpu('gpu-node-a', 1, 136.0, tier='141g'),
            _gpu('gpu-node-a', 2, 136.0, tier='141g'),
            _gpu('gpu-node-a', 3, 136.0, tier='141g'),
            _gpu('gpu-node-b', 0, 80.0, tier='80g'),
            _gpu('gpu-node-b', 1, 80.0, tier='80g'),
            _gpu('gpu-node-b', 2, 80.0, tier='80g'),
            _gpu('gpu-node-b', 3, 80.0, tier='80g'),
        )
        light_run = _run('r0', 'light-eval', 'gpu-node-a/0', vram=8.0, sm=0.1, cpu=4.0, ram=8.0, kind='eval')
        t4 = _task('train-4g', vram=32.0, cpu=16.0, ram=64.0, gpus=4)
        s = Snapshot(
            slots=slots,
            hosts=hosts,
            tasks=(t4,),
            running=(light_run,),
            tier_speed={'80g': 0.8, '141g': 0.55},
        )
        decs = solver.solve(s, NOW)
        runs = [d for d in decs if d.kind == 'run']
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].slots, ('gpu-node-b/0', 'gpu-node-b/1', 'gpu-node-b/2', 'gpu-node-b/3'))

        # On a single 6-GPU host where GPUs 0 and 1 have high foreign util, pick clean GPUs 2,3,4,5.
        hosts6 = {'gpu-node-a': _host('gpu-node-a', cpu=128, ram=512)}
        slots6 = tuple(_gpu('gpu-node-a', i, 80.0) for i in range(6))
        s6 = Snapshot(
            slots=slots6,
            hosts=hosts6,
            tasks=(t4,),
            running=(),
            slot_util={'gpu-node-a/0': 0.9, 'gpu-node-a/1': 0.85},
        )
        decs6 = solver.solve(s6, NOW)
        self.assertEqual(decs6[0].slots, ('gpu-node-a/2', 'gpu-node-a/3', 'gpu-node-a/4', 'gpu-node-a/5'))

    def test_starvation_reservation_reserves_4_gpus_and_blocks_1gpu_stealing(self):
        # gpu-node-a has 4 GPUs: 2 empty, 2 busy (finishing soon).
        # gpu-node-b has 4 GPUs: all 4 busy (finishing much later).
        # gpu-node-c has 2 empty GPUs (cannot run 4-GPU task, so 1-GPU tasks can still run there).
        hosts = {
            'gpu-node-a': _host('gpu-node-a', cpu=128, ram=512),
            'gpu-node-b': _host('gpu-node-b', cpu=128, ram=512),
            'gpu-node-c': _host('gpu-node-c', cpu=64, ram=256),
        }
        slots = (
            _gpu('gpu-node-a', 0, 80.0), _gpu('gpu-node-a', 1, 80.0),
            _gpu('gpu-node-a', 2, 80.0), _gpu('gpu-node-a', 3, 80.0),
            _gpu('gpu-node-b', 0, 80.0), _gpu('gpu-node-b', 1, 80.0),
            _gpu('gpu-node-b', 2, 80.0), _gpu('gpu-node-b', 3, 80.0),
            _gpu('gpu-node-c', 0, 80.0), _gpu('gpu-node-c', 1, 80.0),
        )
        running = (
            _run('ra2', 'old-a2', 'gpu-node-a/2', vram=40.0, sm=0.9, started_ts=NOW - 3300.0, est_s=3600.0),
            _run('ra3', 'old-a3', 'gpu-node-a/3', vram=40.0, sm=0.9, started_ts=NOW - 3200.0, est_s=3600.0),
            _run('rb0', 'old-b0', 'gpu-node-b/0', vram=40.0, sm=0.9, started_ts=NOW - 100.0, est_s=7200.0),
            _run('rb1', 'old-b1', 'gpu-node-b/1', vram=40.0, sm=0.9, started_ts=NOW - 100.0, est_s=7200.0),
            _run('rb2', 'old-b2', 'gpu-node-b/2', vram=40.0, sm=0.9, started_ts=NOW - 100.0, est_s=7200.0),
            _run('rb3', 'old-b3', 'gpu-node-b/3', vram=40.0, sm=0.9, started_ts=NOW - 100.0, est_s=7200.0),
        )
        # Starving 4-GPU task waited 2000s >= reserve_after_s (1200s).
        t4 = _task('starve-4g', line='line-a', priority=3, vram=40.0, cpu=16.0, ram=64.0, gpus=4, submit_ts=NOW - 2000.0)
        # Multiple lower-priority 1-GPU jobs arrive and would otherwise steal gpu-node-a/0 and gpu-node-a/1.
        t1s = tuple(
            _task(f'small-{i}', line='line-b', priority=5, vram=20.0, cpu=4.0, ram=16.0, gpus=1, submit_ts=NOW)
            for i in range(4)
        )
        s = Snapshot(slots=slots, hosts=hosts, tasks=(t4,) + t1s, running=running)
        decs = solver.solve(s, NOW)

        # All 4 slots on fastest-clearing eligible host gpu-node-a must be reserved for starve-4g.
        for i in range(4):
            self.assertEqual(solver.LAST_STARVE.get(f'gpu-node-a/{i}'), 'starve-4g')

        # 1-GPU jobs must NOT land on gpu-node-a (reserved!), only on gpu-node-c.
        runs = [d for d in decs if d.kind == 'run']
        self.assertEqual(len(runs), 2)
        for d in runs:
            self.assertTrue(d.slot.startswith('gpu-node-c/'), f'1-GPU job stole reserved host: {d}')

    def test_running_gang_accounts_all_slots_and_host_cpu_once(self):
        hosts = {'gpu-node-a': _host('gpu-node-a', cpu=32.0, ram=128.0)}
        slots = tuple(_gpu('gpu-node-a', i, 80.0) for i in range(4))
        # A 2-GPU running job occupies slots 0 and 1, using 24 GiB per GPU, 16 CPU total, 64 GiB RAM total.
        r_gang = _run(
            'rg0', 'gang2', 'gpu-node-a/0',
            slots=('gpu-node-a/0', 'gpu-node-a/1'),
            vram=24.0, sm=0.9, cpu=16.0, ram=64.0, gpus=2,
            started_ts=NOW - 60.0,
        )
        # Another 2-GPU job needs 16 CPU and 64 GiB RAM -> fits exactly if host CPU/RAM was counted ONCE (not 2x)!
        t2 = _task('gang2-b', vram=24.0, cpu=16.0, ram=64.0, gpus=2)
        s = Snapshot(slots=slots, hosts=hosts, tasks=(t2,), running=(r_gang,))

        rnd = solver._Round(s, NOW)
        self.assertAlmostEqual(rnd.hu['gpu-node-a'][0], 16.0)
        self.assertAlmostEqual(rnd.hu['gpu-node-a'][1], 64.0)
        self.assertAlmostEqual(rnd.lv['line-a'][0], 48.0)   # 24 * 2 GPUs
        self.assertEqual(rnd.su['gpu-node-a/0'][2], 1)
        self.assertEqual(rnd.su['gpu-node-a/1'][2], 1)
        self.assertEqual(rnd.su['gpu-node-a/2'][2], 0)
        self.assertEqual(rnd.su['gpu-node-a/3'][2], 0)

        decs = solver.solve(s, NOW)
        runs = [d for d in decs if d.kind == 'run']
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].slots, ('gpu-node-a/2', 'gpu-node-a/3'))

    def test_acquirable_gang_emits_acquire_and_respects_quota(self):
        hosts = {'gpu-node-a': _host('gpu-node-a', cpu=64, ram=256)}
        slots = (
            _gpu('gpu-node-a', 0, 80.0, state='up'),
            _gpu('gpu-node-a', 1, 80.0, state='acquirable', boot_s=30.0, quota_group='qg'),
            _gpu('gpu-node-a', 2, 80.0, state='acquirable', boot_s=30.0, quota_group='qg'),
            _gpu('gpu-node-a', 3, 80.0, state='acquirable', boot_s=30.0, quota_group='qg'),
        )
        t4 = _task('gang4', vram=40.0, cpu=16.0, ram=64.0, gpus=4)
        # Quota only allows 2 acquirable -> total usable = 1 up + 2 acquirable = 3 < 4 -> refused!
        s_tight = Snapshot(slots=slots, hosts=hosts, tasks=(t4,), running=(), quotas={'qg': 2})
        self.assertEqual(solver.solve(s_tight, NOW), [])
        ex_tight = solver.explain(s_tight, 'gang4', NOW)
        self.assertIn('3/4', ex_tight['hosts'][0]['reason'])

        # Quota allows 3 acquirable -> emits 3 acquires, reserves all 4 slots, no run yet!
        s_ok = Snapshot(slots=slots, hosts=hosts, tasks=(t4,), running=(), quotas={'qg': 3})
        decs = solver.solve(s_ok, NOW)
        self.assertEqual([d.kind for d in decs], ['acquire', 'acquire', 'acquire'])
        self.assertEqual({d.slot for d in decs}, {'gpu-node-a/1', 'gpu-node-a/2', 'gpu-node-a/3'})

    def test_reclaim_on_multiple_gang_slots_emits_single_kill(self):
        hosts = {'gpu-node-a': _host('gpu-node-a')}
        slots = (
            _gpu('gpu-node-a', 0, 80.0, state='reclaim'),
            _gpu('gpu-node-a', 1, 80.0, state='reclaim'),
        )
        r_gang = _run('rg0', 'gang2', 'gpu-node-a/0', slots=('gpu-node-a/0', 'gpu-node-a/1'), gpus=2)
        s = Snapshot(slots=slots, hosts=hosts, tasks=(), running=(r_gang,))
        decs = solver.solve(s, NOW)
        kills = [d for d in decs if d.kind == 'kill']
        self.assertEqual(len(kills), 1)
        self.assertEqual(kills[0].attempt, 'rg0')


class MultiGpuHubAgentRoundTripTests(unittest.TestCase):
    def test_agent_remains_standalone_no_xsched_imports(self):
        agent_path = Path(A.__file__)
        tree = ast.parse(agent_path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith('x_sched'), f'agent.py imports {alias.name}')
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                self.assertEqual(node.level, 0, 'agent.py must not use relative imports')
                self.assertFalse(mod.startswith('x_sched'), f'agent.py imports from {mod}')

    def test_hub_and_agent_round_trip_env_and_vram_booking(self):
        with tempfile.TemporaryDirectory() as td:
            key_path = os.path.join(td, 'admin.key')
            with open(key_path, 'wb') as fh:
                fh.write(b'test-secret-key')
            cfg = {
                'keys': {'admin': key_path, 'gpu-node-a': key_path},
                'admins': ['admin'],
                'db': os.path.join(td, 'hub.db'),
                'pools_of_host': {'gpu-node-a': ['pool:node-a']},
            }
            hub = H.Hub(cfg, base=td)
            now = NOW
            hub.hosts['gpu-node-a'] = {
                'pool': 'pool:node-a',
                'cpu': 64.0,
                'cpu_phys': 64.0,
                'ram': 256.0,
                'paused': False,
                'caps': frozenset(),
                'shared': [],
                'last': now,
                'hb': {},
                'load1m': 0.5,
            }
            for i in range(4):
                sid = f'gpu-node-a/{i}'
                hub.slots[sid] = Slot(sid, 'gpu-node-a', str(i), '80g', 80.0, 'pool:node-a', 'up')

            # Submit a 4-GPU task.
            script = '#!/usr/bin/env bash\n# line=line-a\n# gpu_gib=24\n# gpus=4\n# cpu=16\n# host_mem_gib=64\necho train\n'
            res = hub.op_submit([{'name': 'ddp-4g', 'script': script}], now)
            self.assertEqual(res['accepted'], ['ddp-4g'])
            self.assertEqual(res['rejected'], {})

            # Also verify hub.op_submit rejects gpus=8 when max single-host GPUs is 4.
            bad_res = hub.op_submit([{'name': 'ddp-8g', 'script': script.replace('# gpus=4', '# gpus=8')}], now)
            self.assertIn('ddp-8g', bad_res['rejected'])

            # Run a hub scheduling round.
            hub.round(now)
            cmds = hub.pending_cmds('gpu-node-a')
            run_cmds = [c for c in cmds if c.get('cmd') == 'run']
            self.assertEqual(len(run_cmds), 1)
            cmd = run_cmds[0]
            self.assertEqual(cmd['task'], 'ddp-4g')
            self.assertEqual(cmd['gpu'], '0')
            self.assertEqual(cmd['gpus'], ['0', '1', '2', '3'])

            att = hub.attempts[cmd['attempt']]
            self.assertEqual(att.slot, 'gpu-node-a/0')
            self.assertEqual(att.slots, ['gpu-node-a/0', 'gpu-node-a/1', 'gpu-node-a/2', 'gpu-node-a/3'])

            # Next build_snapshot exposes RunV.slots and marks all 4 slots busy (idle_since=None).
            snap2 = hub.build_snapshot(now + 5.0)
            self.assertEqual(len(snap2.running), 1)
            self.assertEqual(snap2.running[0].slots, ('gpu-node-a/0', 'gpu-node-a/1', 'gpu-node-a/2', 'gpu-node-a/3'))
            self.assertEqual(snap2.running[0].D.gpus, 4)
            for i in range(4):
                self.assertIsNone(hub.slots[f'gpu-node-a/{i}'].idle_since)

            # Agent environment setup + VRAM grant across all 4 GPUs.
            ag_dir = os.path.join(td, 'agent')
            os.makedirs(ag_dir, exist_ok=True)
            ag_cfg = {
                'host': 'gpu-node-a',
                'pool': 'pool:node-a',
                'hub': 'http://127.0.0.1:1',
                'key_file': key_path,
                'root': os.path.join(ag_dir, 'root'),
                'work': ag_dir,
                'gpus': {
                    str(i): {'tier': '80g', 'total_gib': 80.0, 'limit_gib': 76.0}
                    for i in range(4)
                },
            }
            ag_cfg_path = os.path.join(ag_dir, 'agent.json')
            with open(ag_cfg_path, 'w') as fh:
                json.dump(ag_cfg, fh)
            ag = A.Agent(ag_cfg_path)
            ag.gs = {
                '0': {'used': 0.0, 'util': 0.0, 'ext': 0.0},
                '1': {'used': 0.0, 'util': 0.0, 'ext': 0.0},
                '2': {'used': 40.0, 'util': 10.0, 'ext': 40.0},  # Tighter card constrains per-GPU burst cap.
                '3': {'used': 0.0, 'util': 0.0, 'ext': 0.0},
            }

            env = ag.job_environment(cmd)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0,1,2,3')
            self.assertEqual(env['XP_GPUS'], '4')
            self.assertEqual(env['XP_GPU_INDICES'], '0,1,2,3')
            self.assertEqual(env['MASTER_ADDR'], '127.0.0.1')
            port = int(env['MASTER_PORT'])
            self.assertGreater(port, 1024)
            self.assertLessEqual(port, 65535)

            # On card 2: lim = 80 - 40 - 2 = 38 GiB, gib = 24 GiB, avail_extra = (38 - 24) * 0.75 = 10.5, want_extra = 12 -> cap = 32.0 or 34.5.
            # On clean cards: cap = 24 + 12 = 36.0. Min across 4 GPUs is card 2's cap = 34.5.
            self.assertAlmostEqual(cmd['vram_cap_gib'], 34.5, places=2)

            # Configurable master_port override works.
            cmd_cfg = dict(cmd, master_port=29511)
            env_cfg = ag.job_environment(cmd_cfg)
            self.assertEqual(env_cfg['MASTER_PORT'], '29511')

            hub.db.con.close()


class MultiGpuSimulatorTests(unittest.TestCase):
    def test_simulator_mixed_1gpu_and_4gpu_jobs(self):
        trace = Trace(
            hosts={
                'gpu-node-a': TraceHost(host='gpu-node-a', pool='pool:a', cpu=128.0, ram=512.0, cpu_phys=128.0),
                'gpu-node-b': TraceHost(host='gpu-node-b', pool='pool:b', cpu=64.0, ram=256.0, cpu_phys=64.0),
            },
            slots=[
                TraceSlot(slot=f'gpu-node-a/{i}', host='gpu-node-a', pool='pool:a', tier='80g', vram=80.0)
                for i in range(4)
            ] + [
                TraceSlot(slot=f'gpu-node-b/{i}', host='gpu-node-b', pool='pool:b', tier='80g', vram=80.0)
                for i in range(2)
            ],
            tasks=[
                # Two initial 1-GPU jobs on gpu-node-a/gpu-node-b
                TraceTask(
                    id='single-0', family='f-s', line='line-b', kind='train-small',
                    req=Req(30.0, 0.8, 8.0, 16.0, 1), priority=5, est_s=600.0, submit_ts=0.0,
                ),
                TraceTask(
                    id='single-1', family='f-s', line='line-b', kind='train-small',
                    req=Req(30.0, 0.8, 8.0, 16.0, 1), priority=5, est_s=600.0, submit_ts=0.0,
                ),
                # A 4-GPU training job submitted right at t=0
                TraceTask(
                    id='gang-4g', family='f-gang', line='line-a', kind='train-large',
                    req=Req(40.0, 0.9, 32.0, 128.0, 4), priority=2, est_s=1000.0, submit_ts=0.0,
                ),
                # Additional 1-GPU jobs arriving while gang-4g runs
                TraceTask(
                    id='single-2', family='f-s', line='line-b', kind='train-small',
                    req=Req(30.0, 0.8, 8.0, 16.0, 1), priority=5, est_s=400.0, submit_ts=100.0,
                ),
                TraceTask(
                    id='single-3', family='f-s', line='line-b', kind='train-small',
                    req=Req(30.0, 0.8, 8.0, 16.0, 1), priority=5, est_s=400.0, submit_ts=100.0,
                ),
            ],
        )
        res = simulate(trace, SimConfig(round_s=10.0))
        self.assertEqual(res.metrics.tasks_completed, 5)

        gang_rec = res.tasks['gang-4g']
        self.assertEqual(len(gang_rec.slots_used), 4)
        self.assertEqual(set(gang_rec.slots_used), {f'gpu-node-a/{i}' for i in range(4)})
        # Must NOT run 4x faster — wall_run_s must equal est_s (1000s), not 250s!
        self.assertAlmostEqual(gang_rec.wall_run_s, 1000.0, delta=1e-3)
        self.assertAlmostEqual(gang_rec.solo_work_s, 1000.0, delta=1e-3)

        # Total GPU-seconds: gang-4g uses 4 * 1000 = 4000; single-0/1 use 2 * 600 = 1200; single-2/3 use 2 * 400 = 800 -> 6000 GPU-s.
        self.assertAlmostEqual(res.metrics.gpu_busy_hours, 6000.0 / 3600.0, delta=1e-3)

        # Trace JSONL round-trip preserves req.gpus.
        from x_sched.sim.trace import trace_from_rows
        rows = (
            [h.to_row() for h in trace.hosts.values()]
            + [sl.to_row() for sl in trace.slots]
            + [t.to_row() for t in trace.tasks]
        )
        rt = trace_from_rows(rows)
        by_id = {t.id: t for t in rt.tasks}
        self.assertEqual(by_id['gang-4g'].req.gpus, 4)
        self.assertEqual(by_id['single-0'].req.gpus, 1)


if __name__ == '__main__':
    unittest.main()
