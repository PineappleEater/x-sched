"""How much GPU memory counts as taken."""
import json
import unittest
from pathlib import Path
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder
from support.hubs import HubCase, add_host, round_, run_att, submit

from x_sched.kernel import hub as H, schema, solver, vram_truth
from x_sched.kernel.hub import Hub
from x_sched.kernel.schema import Attempt, Req


class VramTruthTests(unittest.TestCase):
    def test_effective_vram_gib_cases(self):
        self.assertEqual(vram_truth.effective_vram_gib(26.0, 21.5, 22.0), 21.5)
        self.assertEqual(vram_truth.effective_vram_gib(26.0, 21.5, 22.64), 21.64)
        self.assertEqual(vram_truth.effective_vram_gib(26.0, 21.5, 44.0), 26.0)
        self.assertEqual(vram_truth.effective_vram_gib(26.0, 16.0, 44.0), 20.0)
        self.assertEqual(vram_truth.effective_vram_gib(26.0, 21.5, 24.0), 23.0)
        self.assertEqual(vram_truth.effective_vram_gib(26.0, None, 22.64), 26.0)
        self.assertEqual(vram_truth.effective_vram_gib(26.0, 26.0, 22.0), 26.0)
        self.assertEqual(vram_truth.effective_vram_gib(0.0, 0.0, None), 0.0)

    def test_preflight_vram_fits_parity(self):
        fits, need, why = vram_truth.preflight_vram_fits(21.5, 26.0, 22.64)
        self.assertTrue(fits, why)
        self.assertEqual(need, 21.5)

        fits_tight, need_tight, why_tight = vram_truth.preflight_vram_fits(21.5, 26.0, 22.0)
        self.assertTrue(fits_tight, why_tight)
        self.assertEqual(need_tight, 21.5)
        self.assertIn("tight_margin", why_tight)

        fits_stale, need_stale, why_stale = vram_truth.preflight_vram_fits(None, 26.0, 22.64)
        self.assertFalse(fits_stale)
        self.assertEqual(need_stale, 26.0)
        self.assertIn("insufficient_vram", why_stale)

        self.assertEqual(vram_truth.preflight_vram_fits(0.0, 0.0, 0.0)[:2], (True, 0.0))
        self.assertEqual(vram_truth.preflight_vram_fits(21.5, 26.0, None)[0], True)
        # Documented wire convention: dispatch_vram_gib=0.0 means uncalibrated/unset -> falls back to declared.
        fits_unset, need_unset, _ = vram_truth.preflight_vram_fits(0.0, 26.0, 22.64)
        self.assertFalse(fits_unset)
        self.assertEqual(need_unset, 26.0)

    def test_agent_preflight_uses_clamped_dispatch_vram(self):
        ag = bare_agent(cfg={}, gpus={"3": {"total_gib": 24.0, "limit_gib": 24.0}}, gs={"3": {"used": 1.36}})

        fits_ok, need_ok, _ = ag._preflight_vram_check({"gpu": "3", "gpu_gib": 21.5, "declared_gpu_gib": 26.0})
        self.assertTrue(fits_ok)
        self.assertEqual(need_ok, 21.5)

        fits_bad, need_bad, why_bad = ag._preflight_vram_check({"gpu": "3", "gpu_gib": 0.0, "declared_gpu_gib": 26.0})
        self.assertFalse(fits_bad)
        self.assertEqual(need_bad, 26.0)
        self.assertIn("insufficient_vram", why_bad)

        # Lower limit_gib=22.0 with used=1.36 leaves free=20.64G, which must reject 21.5G.
        ag.gpus = {"3": {"total_gib": 24.0, "limit_gib": 22.0}}
        fits_lim, need_lim, why_lim = ag._preflight_vram_check({"gpu": "3", "gpu_gib": 21.5, "declared_gpu_gib": 26.0})
        self.assertFalse(fits_lim)
        self.assertEqual(need_lim, 21.5)
        self.assertIn("insufficient_vram", why_lim)

        # Missing live telemetry fails open instead of spuriously rejecting mock agents.
        ag.gs = {}
        self.assertTrue(ag._preflight_vram_check({"gpu": "3", "gpu_gib": 26.0})[0])

    def test_audit_data_bundle_manifest_and_dir(self):
        td = new_folder(self)
        d = Path(td)
        clean_manifest = d / "clean.json"
        clean_manifest.write_text(
            json.dumps({"files": [{"path": "shard_0.tar", "size_bytes": 1024 * 1024}]}),
            encoding="utf-8",
        )
        res_clean = vram_truth.audit_data_bundle(str(clean_manifest))
        self.assertTrue(res_clean["ok"], res_clean)
        self.assertEqual(res_clean["bloat_findings"], [])

        bloat_manifest = d / "bloat.json"
        gib = 1024 ** 3
        bloat_manifest.write_text(
            json.dumps({
                "files": [
                    {"path": "raw/clip_s36_u8.npy", "size_bytes": 12 * gib},
                    {"path": "logs/train.log", "size_bytes": 1024},
                    {"path": "ckpt/model.pt.bak", "size_bytes": 2 * gib},
                ]
            }),
            encoding="utf-8",
        )
        res_bloat = vram_truth.audit_data_bundle(str(bloat_manifest))
        self.assertFalse(res_bloat["ok"])
        self.assertGreater(res_bloat["total_gib"], 10.0)
        kinds = {f["kind"] for f in res_bloat["bloat_findings"]}
        self.assertEqual(kinds, {"monolith_bundle", "suspicious_file"})
        self.assertTrue(res_bloat["split_advice"])
        self.assertEqual(len(res_bloat["largest_files"]), 3)

        sub = d / "bundle"
        sub.mkdir()
        (sub / "run.log").write_bytes(b"abc")
        res_dir = vram_truth.audit_data_bundle(str(sub), max_hot_gib=1.0)
        self.assertFalse(res_dir["ok"])
        self.assertEqual(res_dir["bloat_findings"][0]["path"], "run.log")

        res_missing = vram_truth.audit_data_bundle(str(d / "nope.json"))
        self.assertFalse(res_missing["ok"])
        self.assertEqual(res_missing["bloat_findings"][0]["kind"], "bundle_missing")


class NextToAnotherJobTests(HubCase):
    def test_a_job_gets_at_most_what_is_left_on_the_gpu(self):
        run_att(self.hub, submit(self.hub, 'first', self.now - 900, gpu_gib=4), 'a/0', self.now - 900)
        self.seed_fam('second', vram=[13.0] * 5)
        job = submit(self.hub, 'second', self.now, gpu_gib=22, pools=['pool:a'], pin_reason='debug_single_host: test')
        self.hub.round(self.now + 1)
        command, = [c for c in self.hub.pending_cmds('a') if c['name'] == job.id]
        self.assertEqual(command['gpu_gib'], 19.0, '24 GiB less the first job and a margin; without it 1.25 times what is known would be 19.5')


class PreheatTests(HubCase):
    nodes, config = {}, dict(stale_s=600, pools_of_host={})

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
        add_host(self.hub, 'node-a', 'pool:shared', self.now, {'1': 78.0}, tier='80g', cpu=64.0, ram=512.0)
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


class MeasuredTests(unittest.TestCase):
    def test_measurements_that_do_not_change_a_request(self):
        hub = Hub.__new__(Hub)
        hub.cfg, hub._runstats_warned, hub.log = {}, {}, mock.Mock()
        script = "#!/usr/bin/env bash\n# gpu_gib=22\n# measured_estimates_exempt=1\necho ok\n"
        exempt = schema.task_from_header('bench-32b-rep2', script, schema.header(script), 1000.0)
        self.assertEqual(exempt.hdr['measured_estimates_exempt'], '1')
        exempt.hdr['_measured_vram'] = True
        large, small = (schema.Task('bench-32b', family='bench-32b', est_s=3600, req=schema.Req(gib), hdr={'_measured_vram': True}) for gib in (22.0, 18.0))
        seen = {'dur_s': {'p50': 3600}, 'vram_gib': {'p95': 37.0, 'n': 9}}
        vram = lambda job, **how: hub._measured_estimates(job, job.req, seen, adjust_vram=True, **how)[1].vram
        self.assertEqual((vram(exempt), vram(large), vram(small, from_coarse=True)), (22.0, 22.0, 18.0))
        self.assertAlmostEqual(vram(small, from_coarse=False), 44.4, places=1)


class AgentTests(HubCase):
    def test_calibrated_req_pushed_to_agent_and_no_cpu_burst_back(self):
        self.hub.slots['a/0'].vram = 80.0
        t = submit(self.hub, 'eval-lowcpu-s1', self.now, gpu_gib=40, cpu=16)
        self.hub.fam[(schema.fam_key(t), '24g')] = dict(vram=[8.0, 9.0, 10.0], cpu=[1.0, 1.1, 1.2])
        round_(self.hub, self.now)
        # 1. apply() dispatches calibrated cpu=4, cpu_calibrated=True, and +25% buffered VRAM limit (not raw 40G/16-core)
        self.hub.apply(H.solver.Decision('run', t.id, 'a/0'), self.now)
        cmd = [c for c in self.hub.pending_cmds('a') if c.get('cmd') == 'run'][-1]
        self.assertEqual(cmd['cpu'], 4.0)
        self.assertTrue(cmd['cpu_calibrated'])
        self.assertLess(cmd['gpu_gib'], 20.0)
        self.assertEqual(self.hub.attempts[cmd['attempt']].D.cpu, 4.0)
        # 2. agent.cpu_grant() respects cpu_calibrated and does not burst back to 16 cores on idle host
        ag = bare_agent(cfg={}, lock=__import__('threading').RLock(), jobs={}, cpu_view=(5.0, 128.0), gpus={'0': dict(total_gib=80, limit_gib=79.5, tier='80g')})
        self.assertEqual(ag.cpu_grant(cmd), 4.0)
        # 3. Even if an older agent reports cpu_granted=16 during warmup, cpu_upward_adjust does not inflate back to 16 unless actual usage spikes
        att = self.hub.attempts[cmd['attempt']]
        att.state, att.started_ts = 'running', self.now - 40
        att.receipt = dict(cpu_granted=16.0)
        s2 = round_(self.hub, self.now)
        booked = {r.task: r.D for r in s2.running}[t.id]
        self.assertEqual(booked.cpu, 4.0)
        att.samples = {'cpu_now': [10.0] * 5}
        s3 = round_(self.hub, self.now)
        self.assertAlmostEqual({r.task: r.D for r in s3.running}[t.id].cpu, 11.5, places=2)
