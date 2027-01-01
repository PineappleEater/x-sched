"""CPU cores: how many a job gets, and lending those that it does not use."""
import contextlib
import io
import json
import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import Mock, patch

from support.agents import bare_agent
from support.home import new_folder
from support.hubs import HubCase, round_, run_att, submit

from x_sched import cli, mcp_server
from x_sched.client import hub_api
from x_sched.kernel import agent as A, hub as H, schema, solver
from x_sched.kernel.agent import Agent
from x_sched.kernel.schema import HostV, Req, RunV, SlotV, Snapshot, TaskV

NOW = 1_798_572_000.0


def mk(busy, cores, cfg=None, jobs=None):
    a = bare_agent(cfg=dict(cfg or {}), lock=threading.RLock(), jobs=dict(jobs or {}), cpu_view=(busy, cores))
    return a


class GrantTests(unittest.TestCase):
    def test_idle_host_gives_half_of_free_capped(self):
        self.assertEqual(mk(10, 64).cpu_grant(dict(cpu=2)), 16.0)          # ~53 free cores -> half 26 -> capped at 16
        self.assertEqual(mk(80, 64).cpu_grant(dict(cpu=2)), 4.0)           # 12.8 - 4 free -> half 4
        self.assertEqual(mk(99, 64).cpu_grant(dict(cpu=6)), 6.0)           # Saturated: never below declared

    def test_recent_grants_are_reserved_and_switch_off(self):
        j = dict(t0=time.time(), cpu_extra=40)
        self.assertEqual(mk(10, 64, jobs={'x': j}).cpu_grant(dict(cpu=2)), 6.0)   # 57.6 - 4 - 40 = 13.6 -> half 6
        self.assertEqual(mk(10, 64, cfg=dict(cpu_burst=False)).cpu_grant(dict(cpu=2)), 2.0)
        self.assertEqual(mk(None, None).cpu_grant(dict(cpu=3)), 3.0)

    def test_stacked_gpu_splits_per_card_burst_cap_and_load_brake(self):
        # 8-GPU host shape: 128 cores / 8 cards -> 16/card; 2 stacked cap 8, 3 cap 5, 4 floor 4
        gpus = {str(i): dict(total_gib=80, limit_gib=79.5, tier='80g') for i in range(8)}
        a = mk(10, 128)
        a.gpus = gpus
        self.assertEqual(a.cpu_grant(dict(cpu=4, gpu='0', gpu_gib=12)), 16.0)
        a.jobs['j1'] = dict(t0=0, gpu='0', cpu=4, cpu_extra=0)
        self.assertEqual(a.cpu_grant(dict(cpu=4, gpu='0', gpu_gib=12)), 8.0)
        a.jobs['j2'] = dict(t0=0, gpu='0', cpu=4, cpu_extra=0)
        self.assertEqual(a.cpu_grant(dict(cpu=4, gpu='0', gpu_gib=12)), 5.0)
        a.jobs['j3'] = dict(t0=0, gpu='0', cpu=4, cpu_extra=0)
        self.assertEqual(a.cpu_grant(dict(cpu=4, gpu='0', gpu_gib=12)), 4.0)
        # Explicit --cpu 16 is never silently lowered
        self.assertEqual(a.cpu_grant(dict(cpu=16, gpu='0', gpu_gib=12)), 16.0)
        # 1-min load >= 0.75 * 128 (96) trips elastic burst back to declared value
        a_hi = mk(10, 128)
        a_hi.gpus = gpus
        a_hi.host_load1m = 100.0
        self.assertEqual(a_hi.cpu_grant(dict(cpu=4, gpu='1', gpu_gib=12)), 4.0)

    def test_cpu_cap_overload_soft_brake(self):
        a = mk(50, 128, cfg=dict(cpu=218, cpu_auto=False),
               jobs={'j1': dict(cpu=16, cpu_cores=13.0), 'j2': dict(cpu=16, cpu_cores=20.0)})
        a.host_load1m = 120.0                                              # < 1.35 * 128 (172.8): keep 218
        self.assertEqual(a.cpu_cap(), 218.0)
        a.host_load1m = 193.0                                              # >= 172.8: brake to running cores 16 + 20 = 36
        self.assertEqual(a.cpu_cap(), 36.0)

    def test_stacked_receipt_records_card_util_and_cuda_procs(self):
        a = mk(20, 128)
        a.root = new_folder(self)
        for d in ('peaks', 'progress', 'memory', 'checkpoints'):
            os.makedirs(os.path.join(a.root, d), exist_ok=True)
        a.gpu_state = lambda: {'0': dict(used=40.0, util=14.0, temp=55.0, ext=0.0, own={101: 12.0, 102: 12.0},
                                         own_procs={101: 16, 102: 1}, card_own_procs=17)}
        t0 = 1000.0
        j1 = dict(attempt='a1', name='rawpng-f0', pid=101, t0=t0, gpu='0', gpu_gib=12, cpu=16, cpu_granted=16, rcpt={})
        j2 = dict(attempt='a2', name='rawpng-f1', pid=102, t0=t0, gpu='0', gpu_gib=12, cpu=16, cpu_granted=16, rcpt={})
        a.jobs = {'a1': j1, 'a2': j2}
        with mock.patch.object(A, 'measure_jobs', return_value={101: A.JobUse(10.0), 102: A.JobUse(10.0)}):
            for k in range(7):
                a.sample(t0 + 200 + k * 60)
        rc = a.receipt(j1)
        self.assertNotIn('gpu_busy_ratio', rc, 'do not fabricate exclusive gpu_busy_ratio when card is stacked')
        self.assertAlmostEqual(rc['card_util_avg'], 0.14, places=3)
        self.assertEqual(rc['card_jobs'], 2)
        self.assertEqual(rc['cuda_procs'], 16)
        self.assertEqual(rc['cuda_procs_peak'], 16)
        self.assertEqual(rc['card_own_procs'], 17)


class LendTests(HubCase):
    def lowcpu(self, name='stdoff-f1-v14', slot='a/0', age=1800, avg=1.16, granted=16.0, window=1200, samples=None, cpu=16):
        t = submit(self.hub, name, self.now, gpu_gib=8, cpu=cpu)
        return t, run_att(self.hub, t, slot, self.now - age, samples=samples,
                          receipt=dict(cpu_cores_avg=avg, cpu_granted=granted, window_s=window, gpu_busy_ratio=0.04))

    def booked(self, s, task):
        return {r.task: r.D for r in s.running}[task]

    def test_lend_lowers_cpu_keeps_vram(self):
        t, a = self.lowcpu()
        s = round_(self.hub, self.now)
        D = self.booked(s, t.id)
        self.assertEqual(D.cpu, 3.0, 'max(2, ceil(2×1.16)) = 3')
        self.assertEqual(D.vram, 8.0, 'VRAM booking unaffected')
        v = self.hub.view['attempts'][a.id]
        self.assertEqual(v['booked']['cpu'], 3.0)
        self.assertEqual(v['cpu_lent']['orig'], 16.0)

    def test_min_two_cores(self):
        t, _ = self.lowcpu(avg=0.3)
        self.assertEqual(self.booked(round_(self.hub, self.now), t.id).cpu, 2.0)

    def test_no_lend_when_short_window_or_busy_cpu_or_cpu_job(self):
        t1, _ = self.lowcpu('x-short-v1', age=600, window=300)
        t2, _ = self.lowcpu('x-busy-v1', slot='b/0', avg=6.0)
        t3 = submit(self.hub, 'x-cpuonly', self.now, cpu=16)
        run_att(self.hub, t3, 'a/cpu', self.now - 3600, receipt=dict(cpu_cores_avg=1.0, cpu_granted=16, window_s=3000))
        s = round_(self.hub, self.now)
        self.assertEqual(self.booked(s, t1.id).cpu, 16.0)
        self.assertEqual(self.booked(s, t2.id).cpu, 16.0)
        self.assertEqual(self.booked(s, t3.id).cpu, 16.0, 'only lend CPU from GPU jobs')

    def test_restore_when_usage_rises_then_cooldown(self):
        t, a = self.lowcpu()
        round_(self.hub, self.now)
        a.samples['cpu_now'] = [9.0] * 20                       # Usage rose: >= 0.8 * 3
        s = round_(self.hub, self.now + 60)
        self.assertEqual(self.booked(s, t.id).cpu, 16.0)
        self.assertNotIn('cpu_lent', self.hub.view['attempts'][a.id])
        a.samples['cpu_now'] = [1.0] * 20                       # Dropped again: do not re-lend during cooldown
        s = round_(self.hub, self.now + 120)
        self.assertEqual(self.booked(s, t.id).cpu, 16.0)
        s = round_(self.hub, self.now + 120 + 1900)
        self.assertEqual(self.booked(s, t.id).cpu, 3.0)

    def test_recent_samples_block_lend(self):
        t, _ = self.lowcpu(samples={'cpu_now': [12.0] * 20})   # Low average but currently using 12 cores: do not lend
        self.assertEqual(self.booked(round_(self.hub, self.now), t.id).cpu, 16.0)

    def test_release_on_finish(self):
        t, a = self.lowcpu()
        round_(self.hub, self.now)
        self.assertIn(a.id, self.hub.cpu_lend)
        a.state = 'done'
        round_(self.hub, self.now + 60)
        self.assertNotIn(a.id, self.hub.cpu_lend)

    def test_lent_cores_let_new_job_fit(self):
        # 32-core host: two 16-core GPU jobs fill it; after lending, a third 8-core GPU job fits (drop host b)
        self.hub.hosts.pop('b'); [self.hub.slots.pop(k) for k in list(self.hub.slots) if k.startswith('b/')]
        self.hub.slots['a/1'] = type(self.hub.slots['a/0'])('a/1', 'a', '1', '24g', 24.0, 'pool:a')
        self.hub.slots['a/2'] = type(self.hub.slots['a/0'])('a/2', 'a', '2', '24g', 24.0, 'pool:a')
        self.lowcpu('x-a-v1', slot='a/0')
        self.lowcpu('x-b-v1', slot='a/1', avg=12.0)
        submit(self.hub, 'x-new', self.now, gpu_gib=8, cpu=8)
        s = round_(self.hub, self.now)
        used = sum(r.D.cpu for r in s.running)
        self.assertEqual(used, 3.0 + 16.0)
        self.assertLessEqual(used + 8, 32, 'lent cores leave room for new 8-core job on host')

    def test_disabled_by_cfg(self):
        self.hub.cfg['cpu_lend'] = dict(enabled=False)
        t, _ = self.lowcpu()
        self.assertEqual(self.booked(round_(self.hub, self.now), t.id).cpu, 16.0)

    def test_cpu_upward_adjust_books_burst_and_overuse(self):
        # 1. Warmup (<180s): declared 8 cores, burst granted 16 -> immediately book 16 cores
        t1 = submit(self.hub, 'rawpng-warm', self.now, gpu_gib=12, cpu=8)
        run_att(self.hub, t1, 'a/0', self.now - 60, receipt=dict(cpu_granted=16.0))
        # 2. Past warmup: declared 8 cores, measured 12.7 -> calibrate up to 12.7 * 1.15 = 14.61
        t2 = submit(self.hub, 'rawpng-steady', self.now, gpu_gib=12, cpu=8)
        run_att(self.hub, t2, 'b/0', self.now - 600, samples={'cpu_now': [12.7] * 10},
                receipt=dict(cpu_granted=16.0, cpu_cores_avg=12.7, cpu_window_s=480))
        # 3. Light job granted 16 burst cores but uses 0.8 -> after 3m warmup revert to declared 8 cores
        t3 = submit(self.hub, 'light-burst', self.now, gpu_gib=8, cpu=8)
        run_att(self.hub, t3, 'a/0', self.now - 400, samples={'cpu_now': [0.8] * 10},
                receipt=dict(cpu_granted=16.0, cpu_cores_avg=0.8, cpu_window_s=280))
        # 4. Over-core job (declared 16, measured 20) -> book up to 23.0 cores
        t4 = submit(self.hub, 'exp-over', self.now, gpu_gib=16, cpu=16)
        run_att(self.hub, t4, 'b/0', self.now - 1200, samples={'cpu_now': [20.0] * 10},
                receipt=dict(cpu_granted=16.0, cpu_cores_avg=20.0, cpu_window_s=900))
        s = round_(self.hub, self.now)
        self.assertEqual(self.booked(s, t1.id).cpu, 16.0)
        self.assertAlmostEqual(self.booked(s, t2.id).cpu, round(12.7 * 1.15, 2), places=2)
        self.assertEqual(self.booked(s, t3.id).cpu, 8.0)
        self.assertEqual(self.booked(s, t4.id).cpu, 23.0)


class WarmUpTests(HubCase):
    def test_cpu_lend_configurable_warmup(self):
        self.hub.cfg['cpu_lend'] = dict(window_s=240, warmup_s=60)
        t = submit(self.hub, 'short-lend-f0', self.now, gpu_gib=8, cpu=16)
        run_att(self.hub, t, 'a/0', self.now - 320,
                receipt=dict(cpu_cores_avg=1.0, cpu_granted=16.0, window_s=240))
        snap = round_(self.hub, self.now)
        D = {r.task: r.D for r in snap.running}[t.id]
        self.assertEqual(D.cpu, 2.0)


class HeaderTests(HubCase):
    def test_perf_probe_kept_in_task_header_and_snapshot(self):
        submit(self.hub, 'x-smoke', self.now, gpu_gib=8, perf_probe=1, card='c1')
        submit(self.hub, 'x-real', self.now, gpu_gib=8, card='c1')
        round_(self.hub, self.now)
        self.assertEqual(self.hub.view['tasks']['x-smoke'].get('perf_probe'), 1)
        self.assertNotIn('perf_probe', self.hub.view['tasks']['x-real'])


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


class CapTests(unittest.TestCase):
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


def _make_stub_agent(cfg, *, load1m=None, phys=20, jobs=None, cards=None):
    a = bare_agent(
        host=cfg.get('host', 'remote-proxy'), cfg=dict(cfg), jobs=dict(jobs or {}), waiting={}, seq=0, caps=list(cfg.get('caps', [])), sha='test-sha', host_load1m=load1m,
        cpu_view=(None, phys), d_zombies=[12345], _disk_write_err=None, io_health=None, memrow=None, gs=None, gpus={}, pause_reason=lambda: '', paused=lambda: False,
        cards=lambda now=None: dict(cards or {}),
    )
    return a


class RemoteNodeTests(unittest.TestCase):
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
        td = new_folder(self)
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
        parsed = Agent._parse_proc_stat_line(line)
        self.assertEqual(parsed, (140, 850, 1000))
        self.assertIsNone(Agent._parse_proc_stat_line('intr 1 2 3'))


class FirstJobTests(unittest.TestCase):
    def test_overload_retains_capacity_for_implicit_cpu_only(self):
        node = bare_agent(cfg={"cpu": 12}, jobs={}, cpu_view=(98, 12), host_load1m=30)
        self.assertEqual(node.cpu_cap(), 1)
        for args, params, expected in [
            (["--cpu-only"], {"cpu_only": True}, node.cpu_cap()),
            (["--gpu", "0"], {"gpu_gib": 0}, 1),
            (["--cpu-only", "--cpu", "3"], {"cpu_only": True, "cpu": 3}, 3),
            ([], {}, 4),
        ]:
            with self.subTest(args=args), patch.object(hub_api, "post", return_value={}) as post:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(["run", *args, "--", "echo", "ok"]), 0)
                self.assertEqual(post.call_args.args[1]["tasks"][0]["header"]["cpu"], expected)
                client = Mock()
                client.call.return_value = {}
                with patch.object(mcp_server, "_hub_client_or_hint", return_value=(client, {})):
                    mcp_server._tool_run_job(dict(cmd="echo ok", **params))
                self.assertEqual(client.call.call_args.args[2]["tasks"][0]["header"]["cpu"], expected)

    def test_explicit_script_header_wins_over_implicit_cpu_floor(self):
        hdr = schema.header("# cpu=6\ntrue")
        self.assertEqual(schema.submission_cpu(None, 0, hdr), 6)
        self.assertEqual(schema.submission_cpu(3, 0, hdr), 3)


class PlacementTests(HubCase):
    def test_cpu_smart_routing_avoids_control_plane_and_low_ram_oom_hosts(self):
        hs = {
            'hub-host': HostV('hub-host', 'pool:desk', 28.0, 96.0, cpu_phys=28.0, load1m=1.0),
            'gpu-cluster': HostV('gpu-cluster', 'pool:gpu-cluster', 64.0, 128.0, cpu_phys=64.0, load1m=2.0),
            'gpu-node-b': HostV('gpu-node-b', 'pool:rtx', 96.0, 500.0, cpu_phys=96.0, load1m=4.0),
            'gpu-node-a': HostV('gpu-node-a', 'pool:a800', 218.0, 1880.0, cpu_phys=128.0, load1m=10.0),
        }
        sl = tuple(SlotV(f'{h}/cpu', h, None, 'cpu', 0.0) for h in hs)
        # Normal CPU jobs route to high-RAM / low-load gpu-node-a and gpu-node-b rather than saturating hub-host or small-RAM gpu-cluster
        tasks = tuple(TaskV(f'cpu-{i}', 'sm', 5, Req(0.0, 0.0, 8.0, 8.0), self.now + i) for i in range(4))
        decs = H.solver.solve(Snapshot(sl, hs, tasks, (), params={'cpu_control_hosts': ('hub-host',)}), self.now)
        chosen = [d.slot.split('/')[0] for d in decs]
        self.assertTrue(all(h in ('gpu-node-a', 'gpu-node-b') for h in chosen), f'expected big-RAM compute hosts, got {chosen}')
        # When gpu-node-a load1m spikes, automatically shift to idle gpu-node-b
        hs_hot = dict(hs)
        hs_hot['gpu-node-a'] = HostV('gpu-node-a', 'pool:a800', 218.0, 1880.0, cpu_phys=128.0, load1m=240.0)
        d_hot = H.solver.solve(Snapshot(sl, hs_hot, (TaskV('cpu-hot', 'sm', 5, Req(0.0, 0.0, 4.0, 4.0), self.now),), (), params={'cpu_control_hosts': ('hub-host',)}), self.now)
        self.assertEqual(d_hot[0].slot.split('/')[0], 'gpu-node-b')
