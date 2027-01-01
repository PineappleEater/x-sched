"""Tests for 64-color FIFO auto-line palette, Colab default burn priority, and agent PPID attribution guards."""
import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from x_sched.kernel import agent as A
from x_sched.kernel import solver, solver_plugins
from x_sched.kernel.schema import HostV, Req, SlotV, Snapshot, TaskV
from x_sched.panel import line_palette as lp


def _write_fake_proc(root: Path, pid: int, *, ppid: int, pgrp: int, sid: int, start_ticks: int, env=None) -> None:
    pdir = root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    # 52-field /proc/<pid>/stat where fields after ') ' are state(0), ppid(1), pgrp(2), sid(3), ..., starttime(19)
    rest = ["S", str(ppid), str(pgrp), str(sid)] + ["0"] * 15 + [str(start_ticks)] + ["0"] * 5
    (pdir / "stat").write_text(f"{pid} (python3) " + " ".join(rest) + "\n", encoding="utf-8")
    env_bytes = b"".join(f"{k}={v}\0".encode() for k, v in (env or {}).items())
    (pdir / "environ").write_bytes(env_bytes)


class TestLinePalette64Fifo(unittest.TestCase):
    def test_64_colors_auto_register_and_fifo_eviction(self):
        self.assertEqual(len(lp.PALETTE_64), 64)
        for light, dark in lp.PALETTE_64:
            self.assertRegex(light, r"^#[0-9a-f]{6}$")
            self.assertRegex(dark, r"^#[0-9a-f]{6}$")

        with tempfile.TemporaryDirectory() as td:
            reg = lp.LinePaletteRegistry(Path(td) / "line-colors.json", seeds=[
                {"id": "vision", "name": "Vision", "light": "#2a78d6", "dark": "#3987e5", "prefixes": ["vis-"]},
            ])
            # Arbitrary new project name is auto-registered, never dropped to 'other'
            self.assertEqual(reg.resolve_and_register("MyLab-V2", name="run-1"), "mylab-v2")
            self.assertEqual(reg.resolve_and_register("2027-audio", name="run-2"), "l-2027-audio")
            self.assertEqual(reg.resolve_and_register("external", name="vis-1"), "other")
            self.assertEqual(reg.resolve_and_register("", name="vis-1"), "vision")

            # Fill to 64 slots, then verify 65th evicts oldest ('vision', color_idx=0) via strict FIFO
            for i in range(61):
                reg.register(f"proj-{i}", f"Proj-{i}", now=1000.0 + i)
            self.assertEqual(len(reg.export_lines()) - 1, 64)
            ent65 = reg.register("proj-65", "Proj-65", now=2000.0)
            self.assertEqual(ent65["color_idx"], 0)
            ids = [x["id"] for x in reg.export_lines()[:-1]]
            self.assertEqual(len(ids), 64)
            self.assertNotIn("vision", ids)
            self.assertEqual(ids[-1], "proj-65")

            # Reload from disk keeps exact FIFO order
            reg2 = lp.LinePaletteRegistry(Path(td) / "line-colors.json")
            self.assertEqual(
                [(x["id"], x["color_idx"]) for x in reg2.export_lines()[:-1]],
                [(x["id"], x["color_idx"]) for x in reg.export_lines()[:-1]],
            )


class TestColabBurnPriority(unittest.TestCase):
    def test_colab_auto_formal_job_prefers_colab_under_burn_even_with_moderate_urgency(self):
        now = 1_800_000_000.0
        hosts = {
            "local-a": HostV("local-a", "pool:a", 64.0, 256.0, False, frozenset()),
            "colab": HostV("colab", "pool:drive", 30.0, 0.0, False, frozenset({"colab"})),
        }
        slots = (
            SlotV("local-a/0", "local-a", "0", "24g", 24.0, "up", 0.0, 0.0, "", None, 60.0),
            SlotV("colab/2", "colab", "2", "a100", 38.0, "acquirable", 3.5, 150.0, "", None, 60.0),
        )
        t_auto = TaskV(
            id="portable-eval", line="vision", priority=5,
            req=Req(18.0, 0.5, 4.0, 16.0), submit_ts=now - 30.0,
            pools=None, privacy_tier="normal",
            requires_cap=frozenset({solver_plugins.COLAB_CAP, solver_plugins.COLAB_AUTO}),
            est_s=3600.0, kind="eval", family="portable-eval",
        )
        # 1) When local-a/0 is idle (state=='up') and Colab is only acquirable/booting,
        #    idle local GPU immediately takes the task instead of deferring on Colab boot.
        snap = Snapshot(
            slots=slots, hosts=hosts, tasks=(t_auto,), running=(),
            tier_speed={"24g": 0.85, "a100": 0.65},
            params=dict(colab_burn=True, colab_open_a100=True, colab_urgency=0.22, colab_score_mult=0.55),
        )
        decs = solver.solve(snap, now)
        self.assertEqual([(d.kind, d.slot) for d in decs], [("run", "local-a/0")])

        # 2) When Colab slot is already `up`, burn mode routes non-filler portable tasks to Colab first.
        slots_up = (
            slots[0],
            SlotV(id="colab/2", host="colab", index="2", tier="a100", vram=38.0,
                  state="up", acquire_cost=3.5, boot_s=0.0, quota_group="", idle_since=None, release_idle_s=60.0),
        )
        snap_up = Snapshot(
            slots=slots_up, hosts=hosts, tasks=(t_auto,), running=(),
            tier_speed={"24g": 0.85, "a100": 0.65},
            params=dict(colab_burn=True, colab_open_a100=True, colab_urgency=0.22, colab_score_mult=0.55),
        )
        self.assertEqual([(d.kind, d.slot) for d in solver.solve(snap_up, now)], [("run", "colab/2")])

        # 3) When all local slots are unavailable, burn mode immediately acquires Colab (skipping gain gate).
        snap_cold = Snapshot(
            slots=(slots[1],), hosts={"colab": hosts["colab"]}, tasks=(t_auto,), running=(),
            tier_speed={"24g": 0.85, "a100": 0.65},
            params=dict(colab_burn=True, colab_open_a100=True, colab_urgency=0.22, colab_score_mult=0.55),
        )
        self.assertEqual([(d.kind, d.slot) for d in solver.solve(snap_cold, now)], [("acquire", "colab/2")])

        # 4) Filler job still prefers idle local GPU even against an up Colab slot
        t_filler = TaskV(
            id="bg-filler", line="vision", priority=9,
            req=Req(18.0, 0.5, 4.0, 16.0), submit_ts=now - 30.0,
            pools=None, privacy_tier="normal", filler=True,
            requires_cap=frozenset({solver_plugins.COLAB_CAP, solver_plugins.COLAB_AUTO}),
            est_s=3600.0, kind="eval", family="bg-filler",
        )
        snap_f = Snapshot(
            slots=slots_up, hosts=hosts, tasks=(t_filler,), running=(),
            tier_speed={"24g": 0.85, "a100": 0.65},
            params=dict(colab_burn=True, colab_open_a100=True, colab_urgency=0.22, colab_score_mult=0.55),
        )
        decs_f = solver.solve(snap_f, now)
        self.assertEqual([(d.kind, d.slot) for d in decs_f], [("run", "local-a/0")])


class TestAgentDetachedAttributionAndSignalGuards(unittest.TestCase):
    def test_ppid_chain_and_identity_verified_signal_boundaries(self):
        my_uid = os.getuid()
        foreign_uid = my_uid + 1000
        with tempfile.TemporaryDirectory() as td:
            proc = Path(td) / "proc"
            proc.mkdir()
            # Job root 50000 -> detached setsid child 50010 (different pgrp/sid)
            _write_fake_proc(proc, 50000, ppid=1, pgrp=50000, sid=50000, start_ticks=1000)
            _write_fake_proc(proc, 50010, ppid=50000, pgrp=50010, sid=50010, start_ticks=1050)
            self.assertEqual(A.job_group(50010, {50000}, proc=str(proc), uid=my_uid), 50000)

            tree = A.collect_job_descendants(50000, proc=str(proc), uid=my_uid, root_start_ticks=1000)
            self.assertIn(50010, tree)

            # 1) kill_strays with explicit empty expected_ticks must NOT signal unverified PID
            sent = []
            with mock.patch("os.kill", side_effect=lambda p, s: sent.append((p, s))), \
                    mock.patch.object(A, "_alive", return_value=True):
                A.kill_strays([777001], grace=0.0, expected_ticks={}, proc=str(proc), uid=my_uid)
            self.assertEqual(sent, [])

            # 2) _signal_job skips reused root PID, foreign UID root, and agent own pgrp
            ag = object.__new__(A.Agent)
            ag.jobs = {}
            ag.root = td

            # Reused root PID (ticks 9999 != 1000)
            _write_fake_proc(proc, 60000, ppid=1, pgrp=60000, sid=60000, start_ticks=9999)
            job_reused = dict(attempt="a~1", name="a", pid=60000, pid_start_ticks=1000, desc_pids={})
            ag.jobs["a~1"] = job_reused
            sent_pg = []
            with mock.patch("os.killpg", side_effect=lambda p, s: sent_pg.append((p, s))), \
                    mock.patch("os.kill"):
                ag._signal_job(job_reused, signal.SIGTERM, proc=str(proc))
            self.assertEqual(sent_pg, [])

            # Foreign UID root
            _write_fake_proc(proc, 60001, ppid=1, pgrp=60001, sid=60001, start_ticks=1000)
            job_foreign = dict(attempt="b~1", name="b", pid=60001, pid_start_ticks=1000, desc_pids={})
            ag.jobs["b~1"] = job_foreign
            with mock.patch.object(A, "_proc_uid", side_effect=lambda p, pr='/proc': foreign_uid if int(p) == 60001 else my_uid), \
                    mock.patch("os.killpg", side_effect=lambda p, s: sent_pg.append((p, s))), \
                    mock.patch("os.kill"):
                ag._signal_job(job_foreign, signal.SIGTERM, proc=str(proc))
            self.assertEqual(sent_pg, [])

            # Agent own process group
            own_pg = os.getpgrp()
            _write_fake_proc(proc, own_pg, ppid=1, pgrp=own_pg, sid=own_pg, start_ticks=1000)
            job_self = dict(attempt="c~1", name="c", pid=own_pg, pid_start_ticks=1000, desc_pids={})
            ag.jobs["c~1"] = job_self
            with mock.patch.object(A, "_proc_uid", return_value=my_uid), \
                    mock.patch("os.killpg", side_effect=lambda p, s: sent_pg.append((p, s))), \
                    mock.patch("os.kill"):
                ag._signal_job(job_self, signal.SIGTERM, proc=str(proc))
            self.assertEqual(sent_pg, [])


class TestHubStaleAttemptAndOpenA100(unittest.TestCase):
    def test_stale_attempt_exit_does_not_revert_running_replacement(self):
        from x_sched.kernel import hub as hub_mod
        from x_sched.kernel.schema import Attempt, Task
        with tempfile.TemporaryDirectory() as td:
            h = hub_mod.Hub({'db': os.path.join(td, 'h.db'), 'keys': {}, 'relay': {'enabled': False}})
            self.addCleanup(h.db.con.close)
            now = 1_800_000_000.0
            t = Task(id='job-1', line='vision', priority=5, script='echo hi', req=Req(16, 0.5, 4, 16), submit_ts=now, state='running')
            h.tasks['job-1'] = t
            h.db.put_task(t)
            a1 = Attempt(id='job-1~1', task='job-1', host='h1', slot='h1/0', state='running', dispatched_ts=now - 20)
            a2 = Attempt(id='job-1~2', task='job-1', host='h2', slot='h2/0', state='running', dispatched_ts=now - 5)
            h.attempts[a1.id] = a1
            h.attempts[a2.id] = a2
            h.db.put_attempt(a1)
            h.db.put_attempt(a2)
            # Delayed exit of old attempt ~1 must NOT revert task state while ~2 is alive
            h.end_attempt(a1, 1, now, 'delayed old exit')
            self.assertEqual(h.tasks['job-1'].state, 'running')
            # solver_params respects colab.open_a100 policy toggle
            h.policy = {'colab': {'open_a100': True}}
            self.assertTrue(h.solver_params(now)['colab_open_a100'])


if __name__ == "__main__":
    unittest.main()
