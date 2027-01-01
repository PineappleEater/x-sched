"""The simulator, which replays a day of a cluster."""
from __future__ import annotations

import ast
import contextlib
import gzip
import io
import json
import time
import unittest
from pathlib import Path

from support.home import new_folder

from x_sched import cli
from x_sched.kernel.schema import Req
from x_sched.sim import SimConfig, Trace, TraceAttempt, TraceHost, TraceSlot, TraceTask, generate_synthetic_trace, load_trace, proportional_slowdown, save_trace, simulate


def _strip_wall_timings(d: dict) -> dict:
    """Remove non-deterministic wall-clock measurements for exact equality checks."""
    out = dict(d)
    for k in ("solver_time_per_round_ms", "solver_p95_round_ms", "solver_total_s", "sim_wall_s"):
        out.pop(k, None)
    return out


class TestSimulator(unittest.TestCase):
    def test_never_imports_hub(self):
        """`x_sched.sim` must stay pure and never import `x_sched.kernel.hub`."""
        sim_dir = Path(__file__).resolve().parent.parent / "x_sched" / "sim"
        for py in sorted(sim_dir.glob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("hub", alias.name.split("."), f"{py.name} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn("hub", mod.split("."), f"{py.name} imports from {mod}")
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "hub", f"{py.name} imports {alias.name}")

    def test_determinism(self):
        """Identical trace and config must yield identical scheduling metrics."""
        tr1 = generate_synthetic_trace(80, seed=123)
        tr2 = generate_synthetic_trace(80, seed=123)

        r1 = simulate(tr1, SimConfig(round_s=2.0, params={"pack": 0.90}))
        r2 = simulate(tr2, SimConfig(round_s=2.0, params={"pack": 0.90}))

        self.assertEqual(_strip_wall_timings(r1.metrics.to_dict()), _strip_wall_timings(r2.metrics.to_dict()))
        self.assertEqual(r1.decisions_count, r2.decisions_count)
        self.assertEqual(r1.fam_sm_final, r2.fam_sm_final)
        for tid in r1.tasks:
            self.assertEqual(r1.tasks[tid].slots_used, r2.tasks[tid].slots_used)
            self.assertEqual(r1.tasks[tid].first_start_ts, r2.tasks[tid].first_start_ts)
            self.assertEqual(r1.tasks[tid].finish_ts, r2.tasks[tid].finish_ts)

    def test_trace_roundtrip_jsonl_and_gz(self):
        """Trace serialization preserves slots, hosts, tasks, and attempts (.jsonl and .jsonl.gz)."""
        orig = generate_synthetic_trace(30, seed=9)
        td = new_folder(self)
        for name in ("sample.jsonl", "sample.jsonl.gz"):
            p = Path(td) / name
            save_trace(orig, p)
            loaded = load_trace(p)
            self.assertEqual(len(loaded.slots), len(orig.slots))
            self.assertEqual(len(loaded.tasks), len(orig.tasks))
            self.assertEqual(len(loaded.attempts), len(orig.attempts))
            r_orig = simulate(orig)
            r_load = simulate(loaded)
            self.assertEqual(
                _strip_wall_timings(r_orig.metrics.to_dict()),
                _strip_wall_timings(r_load.metrics.to_dict()),
            )

    def test_dependency_ordering_after(self):
        """Children via `after=` must never start before all parents finish (chain + fan-in)."""
        slots = [
            TraceSlot("gpu-node-a/0", "gpu-node-a", "pool:alpha", "80g", 78.0, True),
            TraceSlot("gpu-node-a/1", "gpu-node-a", "pool:alpha", "80g", 78.0, True),
            TraceSlot("gpu-node-a/cpu", "gpu-node-a", "pool:alpha", "cpu", 0.0, False),
        ]
        # Submit children at t=0 with higher priority than parents to prove ordering is enforced.
        tasks = [
            TraceTask("p1", "fam-p", "line-a", "train-small", Req(16.0, 0.7, 4.0, 8.0), priority=5, est_s=100.0, submit_ts=0.0),
            TraceTask("p2", "fam-p", "line-a", "train-small", Req(16.0, 0.7, 4.0, 8.0), priority=5, est_s=160.0, submit_ts=0.0),
            TraceTask("mid", "fam-m", "line-a", "eval", Req(8.0, 0.3, 4.0, 8.0), priority=1, est_s=50.0, submit_ts=0.0, after=("p1",)),
            TraceTask("join", "fam-j", "line-a", "cpu", Req(0.0, 0.0, 2.0, 4.0), priority=0, est_s=40.0, submit_ts=0.0, after=("mid", "p2")),
        ]
        attempts = [
            TraceAttempt("p1", "gpu-node-a/0", "80g", 0.0, 100.0, 0, gpu_busy=0.75),
            TraceAttempt("p2", "gpu-node-a/1", "80g", 0.0, 160.0, 0, gpu_busy=0.75),
            TraceAttempt("mid", "gpu-node-a/0", "80g", 100.0, 150.0, 0, gpu_busy=0.25),
            TraceAttempt("join", "gpu-node-a/cpu", "cpu", 160.0, 200.0, 0),
        ]
        res = simulate(Trace(slots=slots, tasks=tasks, attempts=attempts), SimConfig(round_s=2.0))
        self.assertEqual(res.metrics.tasks_completed, 4)

        p1, p2, mid, join = res.tasks["p1"], res.tasks["p2"], res.tasks["mid"], res.tasks["join"]
        self.assertIsNotNone(p1.finish_ts)
        self.assertIsNotNone(p2.finish_ts)
        self.assertGreaterEqual(mid.first_start_ts, p1.finish_ts - 1e-6)
        self.assertGreaterEqual(join.first_start_ts, mid.finish_ts - 1e-6)
        self.assertGreaterEqual(join.first_start_ts, p2.finish_ts - 1e-6)
        self.assertAlmostEqual(res.metrics.makespan_s, 200.0, places=3)

    def test_idle_card_hours_while_waiting_constraint(self):
        """Crafted case: a GPU task waits due to a pool pin while another card sits idle."""
        slots = [
            TraceSlot("gpu-node-a/0", "gpu-node-a", "pool:alpha", "80g", 78.0, True),
            TraceSlot("gpu-node-b/0", "gpu-node-b", "pool:beta", "80g", 78.0, True),
        ]
        # Both tasks pinned to pool:alpha and exclusive -> task-2 must wait 100s while gpu-node-b/0 is idle.
        tasks_pinned = [
            TraceTask("j1", "fam-a", "line-a", "train-large", Req(40.0, 0.9, 4.0, 16.0), est_s=100.0, submit_ts=0.0, pools=("pool:alpha",), exclusive=True),
            TraceTask("j2", "fam-a", "line-a", "train-large", Req(40.0, 0.9, 4.0, 16.0), est_s=100.0, submit_ts=0.0, pools=("pool:alpha",), exclusive=True),
        ]
        attempts = [
            TraceAttempt("j1", "gpu-node-a/0", "80g", 0.0, 100.0, 0, gpu_busy=0.9),
            TraceAttempt("j2", "gpu-node-a/0", "80g", 100.0, 200.0, 0, gpu_busy=0.9),
        ]
        res_pinned = simulate(Trace(slots=slots, tasks=tasks_pinned, attempts=attempts), SimConfig(round_s=2.0))
        self.assertEqual(res_pinned.metrics.tasks_completed, 2)
        self.assertAlmostEqual(res_pinned.metrics.makespan_s, 200.0, places=3)
        self.assertAlmostEqual(res_pinned.metrics.gpu_busy_hours, 200.0 / 3600.0, places=4)
        # During [0, 100], gpu-node-b/0 is idle while ready GPU task j2 waits -> 100s = 0.0278 card-h.
        self.assertAlmostEqual(res_pinned.metrics.idle_card_hours_while_waiting, 100.0 / 3600.0, places=4)

        # Unconstrained control: j2 can use gpu-node-b/0 immediately -> zero idle waste.
        tasks_free = [
            TraceTask("j1", "fam-a", "line-a", "train-large", Req(40.0, 0.9, 4.0, 16.0), est_s=100.0, submit_ts=0.0, pools=("pool:alpha",), exclusive=True),
            TraceTask("j2", "fam-a", "line-a", "train-large", Req(40.0, 0.9, 4.0, 16.0), est_s=100.0, submit_ts=0.0, pools=None, exclusive=True),
        ]
        res_free = simulate(Trace(slots=slots, tasks=tasks_free, attempts=attempts), SimConfig(round_s=2.0))
        self.assertAlmostEqual(res_free.metrics.makespan_s, 100.0, places=3)
        self.assertAlmostEqual(res_free.metrics.idle_card_hours_while_waiting, 0.0, places=4)

    def test_regression_two_heavy_jobs_same_round_4card_host_spread(self):
        """Regression: two heavy jobs submitted in the same round on a 4-card host land on different cards."""
        hosts = {
            "gpu-node-a": TraceHost("gpu-node-a", "pool:alpha", cpu=128.0, ram=512.0, cpu_phys=128.0),
        }
        slots = [
            TraceSlot(f"gpu-node-a/{i}", "gpu-node-a", "pool:alpha", "80g", 78.0, True)
            for i in range(4)
        ] + [TraceSlot("gpu-node-a/cpu", "gpu-node-a", "pool:alpha", "cpu", 0.0, False)]
        # Both fit on one 78 GiB card by VRAM (20 + 20 <= 78), but both are heavy compute submitted together.
        tasks = [
            TraceTask("heavy-1", "tr-model", "line-a", "train-small", Req(20.0, 0.0, 4.0, 16.0), est_s=600.0, submit_ts=0.0),
            TraceTask("heavy-2", "tr-model", "line-a", "train-small", Req(20.0, 0.0, 4.0, 16.0), est_s=600.0, submit_ts=0.0),
        ]
        attempts = [
            TraceAttempt("heavy-1", "gpu-node-a/0", "80g", 0.0, 600.0, 0, gpu_busy=0.88),
            TraceAttempt("heavy-2", "gpu-node-a/1", "80g", 0.0, 600.0, 0, gpu_busy=0.86),
        ]
        # Even with a tight host_baseline=1 and tier_over=3.0, heavy jobs must spread to distinct empty cards.
        cfg = SimConfig(round_s=2.0, params={"host_baseline": {"gpu-node-a": 1}, "tier_over": 3.0})
        res = simulate(Trace(slots=slots, hosts=hosts, tasks=tasks, attempts=attempts), cfg)

        self.assertEqual(res.metrics.tasks_completed, 2)
        s1 = res.tasks["heavy-1"].slots_used
        s2 = res.tasks["heavy-2"].slots_used
        self.assertEqual(len(s1), 1)
        self.assertEqual(len(s2), 1)
        self.assertNotEqual(s1[0], s2[0], f"heavy jobs stacked onto same card: {s1} vs {s2}")
        self.assertAlmostEqual(res.tasks["heavy-1"].first_start_ts, 0.0, places=3)
        self.assertAlmostEqual(res.tasks["heavy-2"].first_start_ts, 0.0, places=3)
        self.assertAlmostEqual(res.metrics.mean_coloc_slowdown, 1.0, places=4)
        self.assertAlmostEqual(res.metrics.makespan_s, 600.0, places=3)

    def test_coloc_slowdown_proportional_and_pluggable(self):
        """Co-located jobs slow proportionally when sum(sm) > 1.0, and accept a custom slowdown model."""
        slots = [TraceSlot("gpu-node-a/0", "gpu-node-a", "pool:alpha", "80g", 78.0, True)]
        # Declare light req.sm=0.3 so solver allows co-location immediately, while true gpu_busy=0.75 each
        # (sum=1.5 -> 1.5x proportional slowdown).
        tasks = [
            TraceTask("e1", "ev-fam", "line-a", "eval", Req(10.0, 0.3, 4.0, 8.0), est_s=100.0, submit_ts=0.0),
            TraceTask("e2", "ev-fam", "line-b", "eval", Req(10.0, 0.3, 4.0, 8.0), est_s=100.0, submit_ts=0.0),
        ]
        attempts = [
            TraceAttempt("e1", "gpu-node-a/0", "80g", 0.0, 100.0, 0, gpu_busy=0.75),
            TraceAttempt("e2", "gpu-node-a/0", "80g", 0.0, 100.0, 0, gpu_busy=0.75),
        ]
        tr = Trace(slots=slots, tasks=tasks, attempts=attempts)

        res_prop = simulate(tr, SimConfig(round_s=2.0, slowdown_fn=proportional_slowdown))
        self.assertAlmostEqual(res_prop.metrics.makespan_s, 150.0, places=3)
        self.assertAlmostEqual(res_prop.metrics.mean_coloc_slowdown, 1.5, places=3)
        self.assertAlmostEqual(res_prop.metrics.per_line_gpu_share["line-a"], 0.5, places=3)
        self.assertAlmostEqual(res_prop.metrics.per_line_gpu_share["line-b"], 0.5, places=3)

        # Pluggable no-contention model: slowdown = 1.0 regardless of SM sum.
        res_ideal = simulate(tr, SimConfig(round_s=2.0, slowdown_fn=lambda _sms: 1.0))
        self.assertAlmostEqual(res_ideal.metrics.makespan_s, 100.0, places=3)
        self.assertAlmostEqual(res_ideal.metrics.mean_coloc_slowdown, 1.0, places=3)

    def test_causal_fam_sm_requires_two_samples(self):
        """`fam_sm` is populated causally only after >=2 completions with measured `gpu_busy`."""
        slots = [TraceSlot("gpu-node-a/0", "gpu-node-a", "pool:alpha", "80g", 78.0, True)]
        # One completion: fam_sm must remain empty.
        tr_one = Trace(
            slots=slots,
            tasks=[TraceTask("a1", "fam-x", "line-a", "eval", Req(8.0, 0.0, 4.0, 8.0), est_s=50.0, submit_ts=0.0)],
            attempts=[TraceAttempt("a1", "gpu-node-a/0", "80g", 0.0, 50.0, 0, gpu_busy=0.20)],
        )
        res_one = simulate(tr_one)
        self.assertNotIn("fam-x", res_one.fam_sm_final)

        # Two sequential completions: fam_sm records mean(0.20, 0.24) = 0.22.
        tr_two = Trace(
            slots=slots,
            tasks=[
                TraceTask("a1", "fam-x", "line-a", "eval", Req(8.0, 0.0, 4.0, 8.0), est_s=50.0, submit_ts=0.0),
                TraceTask("a2", "fam-x", "line-a", "eval", Req(8.0, 0.0, 4.0, 8.0), est_s=50.0, submit_ts=60.0),
            ],
            attempts=[
                TraceAttempt("a1", "gpu-node-a/0", "80g", 0.0, 50.0, 0, gpu_busy=0.20),
                TraceAttempt("a2", "gpu-node-a/0", "80g", 60.0, 110.0, 0, gpu_busy=0.24),
            ],
        )
        res_two = simulate(tr_two)
        self.assertIn("fam-x", res_two.fam_sm_final)
        self.assertAlmostEqual(res_two.fam_sm_final["fam-x"], 0.22, places=3)

    def test_tier_speed_and_preemption(self):
        """Verify tier_speed runtime scaling and filler preemption by urgent tasks."""
        slots = [TraceSlot("gpu-node-a/0", "gpu-node-a", "pool:alpha", "24g", 22.0, True)]
        tasks = [
            TraceTask("filler", "f-low", "line-b", "train-small", Req(18.0, 0.8, 4.0, 8.0), priority=9, filler=True, resumable=True, est_s=500.0, submit_ts=0.0),
            TraceTask("urgent", "f-hi", "line-a", "train-small", Req(18.0, 0.8, 4.0, 8.0), priority=1, filler=False, resumable=False, est_s=100.0, submit_ts=50.0),
        ]
        # Measured on 80g tier (speed 1.0); simulated on 24g tier (speed 2.0) -> durations double.
        attempts = [
            TraceAttempt("filler", "ref/0", "80g", 0.0, 200.0, 0, gpu_busy=0.8),
            TraceAttempt("urgent", "ref/0", "80g", 0.0, 50.0, 0, gpu_busy=0.8),
        ]
        cfg = SimConfig.from_params({"tier_speed": {"80g": 1.0, "24g": 2.0}}, round_s=2.0)
        res = simulate(Trace(slots=slots, tasks=tasks, attempts=attempts), cfg)

        self.assertEqual(res.metrics.tasks_completed, 2)
        self.assertGreaterEqual(res.metrics.preemptions, 1)
        # Urgent starts right after preemption (~52s) and finishes in 100s (50 * 2.0) BEFORE filler!
        u_rec, f_rec = res.tasks["urgent"], res.tasks["filler"]
        self.assertLess(u_rec.finish_ts, f_rec.finish_ts)
        self.assertAlmostEqual(u_rec.wall_run_s, 100.0, places=2)
        # Resumable filler preserves its 50s of completed work and runs total 400s (200 * 2.0).
        self.assertAlmostEqual(f_rec.wall_run_s, 400.0, places=2)

    def test_synthetic_smoke_under_2s_and_cli_compare(self):
        """Smoke test: small synthetic trace runs < 2s; CLI --compare/--out/--md work cleanly."""
        t0 = time.process_time()
        tr = generate_synthetic_trace(50, seed=7)
        res = simulate(tr)
        elapsed = time.process_time() - t0

        self.assertLess(elapsed, 2.0, f"small synthetic smoke took {elapsed:.2f}s (> 2.0s)")
        self.assertEqual(res.metrics.tasks_total, 50)
        self.assertEqual(res.metrics.tasks_completed, 50)
        self.assertGreater(res.metrics.gpu_busy_hours, 0.0)
        self.assertGreater(res.metrics.solver_rounds, 0)

        td = new_folder(self)
        out_json = Path(td) / "report.json"
        out_md = Path(td) / "report.md"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main([
                "sim",
                "--synthetic", "40",
                "--seed", "7",
                "--params", '{"pack": 0.92}',
                "--compare", '{"stack_heavy": false}',
                "--until", "2.0",
                "--out", str(out_json),
                "--md", str(out_md),
            ])
        self.assertEqual(rc, 0)
        stdout = buf.getvalue()
        self.assertIn("Baseline", stdout)
        self.assertIn("Compare", stdout)
        self.assertIn("Delta", stdout)

        doc = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertIn("baseline", doc)
        self.assertIn("compare", doc)
        self.assertIn("deltas", doc)
        self.assertLessEqual(doc["baseline"]["metrics"]["makespan_h"], 2.0 + 1e-6)

        md = out_md.read_text(encoding="utf-8")
        self.assertIn("# x-sched Simulation Report", md)
        self.assertIn("| Metric | Baseline | Compare | Delta |", md)

    def test_mistakes_in_the_command(self):
        """Each gets one line that says what is wrong. With a time in milliseconds, the simulation would not end."""
        folder = Path(new_folder(self))
        for name, text in dict(empty='{"x": 1}', words="hello", nameless='{"type": "task"}', slotless='{"type": "slot"}', ms='{"type": "task", "id": "a", "submit_ts": 1700000000000}',
                               half='{"type": "task", "id": "a"}\n{oops\n', after='{"type": "task", "id": "a", "after": 5}', settings='{"scoring": ').items():
            (folder / name).write_text(text)
        (folder / "cut.gz").write_bytes(gzip.compress(b'{"type": "task", "id": "a"}\n' * 99)[:-9])
        for args, expected in ((["--trace", "nowhere"], "--trace: cannot read nowhere: No such file"), (["--trace", "empty"], "--trace: empty has no tasks"),
                               (["--trace", "words"], "--trace: words: line 1 is not JSON"), (["--trace", "half"], "--trace: half: line 2 is not JSON"),
                               (["--trace", "nameless"], "--trace: nameless: a row has no 'id'"), (["--trace", "slotless"], "a row has no 'slot'"), (["--trace", "ms"], "in milliseconds"),
                               (["--params", "nowhere"], "--params: cannot read nowhere: No such file"), (["--params", "settings"], "--params: settings is not JSON"),
                               (["--compare", "{bad"], "--compare: this is not JSON"), (["--params", "[1]"], "--params needs a JSON object"),
                               (["--params", '{"tier_speed": 5}'], "--params: tier_speed needs a number"), (["--compare", '{"quotas": {"a": "b"}}'], "--compare: quotas needs a number"),
                               (["--params", '{"round_s": -1}'], "--params: round_s has to be a number of seconds, and not -1"), (["--params", '{"round_s": "x"}'], "not 'x'"),
                               (["--round-s", "-1"], "--round-s: this has to be a number, 0 or more, and not -1"), (["--until", "nan"], "--until: this has to be a number, 0 or more, and not nan"),
                               (["--trace", "after"], 'a value of the wrong kind in {"type": "task", "id": "a", "after": 5} ('), (["--trace", "cut.gz"], "cut.gz: the file is damaged, or only a part of it was copied"),
                               (["--synthetic", "-1"], "--synthetic N must be >= 0")):
            source = [] if args[0] in ("--trace", "--synthetic") else ["--synthetic", "2"]
            flag, value = args
            said = io.StringIO()
            with self.subTest(args=args), contextlib.redirect_stderr(said), self.assertRaises(SystemExit) as stop:
                cli.main(["sim", *source, flag, f"{folder}/{value}" if flag == "--trace" or value.isalpha() and value != "nan" else value])
            self.assertIn(expected, f"{stop.exception.code} {said.getvalue()}".replace(f"{folder}/", ""))
