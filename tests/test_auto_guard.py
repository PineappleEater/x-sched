"""The guard that looks after jobs now and then, and what a person starts with the same command."""
import copy
import io
import json
import os
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from support.home import new_folder

from x_sched import cli
from x_sched.client import hub_api
from x_sched.cluster import daemons, deploy
from x_sched.gates import auto_guard, gpu_idle_guard
from x_sched.kernel.hub import Hub


class AutoGuardTests(unittest.TestCase):
    def setUp(self):
        tmp = new_folder(self)
        self.state = Path(tmp) / "state"
        self.state.mkdir()
        env = mock.patch.dict(os.environ, HOME=tmp, XK_STATE_DIR=str(self.state),
                              XK_CLUSTER_CONFIG=str(self.state / "cluster.json"),
                              CUDA_VISIBLE_DEVICES="", XK_AUTO_GUARD="1", XK_GPU_IDLE_GUARD="1")
        env.start()
        self.addCleanup(env.stop)
        self.now = time.time()
        self.hold = mock.Mock(return_value=True)
        self.tasks = {f"train-f{i}": dict(gpu_gib=8, line="lab", family="train",
                                          state="running" if i < 2 else "pending") for i in range(3)}
        self.attempts = {
            name: dict(task=name, state="running", host="cpu-test", started_ts=self.now - 1200,
                       receipt=dict(gpu_busy_ratio=0.05, window_s=500, cpu_cores_avg=1, cpu_granted=8))
            for name in ("train-f0", "train-f1")
        }
        self.snap = dict(ts=self.now, tasks=self.tasks, attempts=self.attempts)
        log = mock.patch.object(gpu_idle_guard, "_log_op")
        log.start()
        self.addCleanup(log.stop)

    def tick(self, **kwargs):
        return gpu_idle_guard.tick(self.snap, ws=self.state, now=self.now, post=mock.Mock(), dump=lambda *_: "",
                          hold_fn=self.hold, startup_stats={}, **kwargs)

    def test_holds_once_then_retries_recovery_with_steady_only_receipt(self):
        self.tasks["other"] = dict(state="pending", family="other", gpu_gib=8)
        original = copy.deepcopy(self.snap)
        self.assertEqual(self.tick()["held"], ["train"])
        self.assertEqual(self.tick()["held"], [])
        self.hold.assert_called_once_with("train", "hold", reason=mock.ANY, kind="perf")
        self.assertEqual(original, self.snap)
        self.attempts["train-f0"]["receipt"] = dict(steady_gpu_busy_ratio=0.5, steady_window_s=180)
        self.hold.side_effect = [False, True]
        self.assertEqual(self.tick()["resumed"], [])
        self.assertEqual(self.tick()["resumed"], ["train"])
        self.assertEqual(self.tick()["resumed"], [])
        self.hold.assert_called_with("train", "resume")
        self.assertEqual(gpu_idle_guard.load(self.state), {})

    def test_never_holds_mixed_or_unrelated_queues(self):
        for change in (dict(gpu_gib=0), dict(line="other"), dict(family="other"), dict(state="running")):
            with self.subTest(change=change):
                with mock.patch.dict(self.tasks["train-f2"], change):
                    self.assertEqual(self.tick()["held"], [])
        self.tasks["train-f3"] = dict(self.tasks["train-f2"], gpu_gib=0)
        self.assertEqual(self.tick()["held"], [])
        self.hold.assert_not_called()

    def test_only_healthy_sibling_resumes_and_prevents_repeated_marks(self):
        self.assertEqual(self.tick()["held"], ["train"])
        self.attempts["train-f1"]["receipt"]["gpu_busy_ratio"] = 0.7
        with mock.patch.dict(self.tasks["train-f1"], line="other"):
            self.assertEqual(self.tick()["resumed"], [])
        self.assertEqual(self.tick()["resumed"], ["train"])
        self.assertEqual(self.tick()["marked"], [])

    def test_cold_unknown_and_stalled_receipts_cannot_hold(self):
        for change in (dict(startup_activity=True), dict(gpu_busy_ratio=-1), dict(window_s=10),
                       dict(gpu_busy_status="unknown_colocated"), dict(gpu_busy_attributable=False),
                       dict(d_state_streak_s=240),
                       dict(gpu_busy_ratio=None, card_util_avg=0, card_util_window_s=500, cpu_cores_avg=8)):
            with self.subTest(change=change):
                for attempt in self.attempts.values():
                    attempt["receipt"] = dict(gpu_busy_ratio=0.01, window_s=500, cpu_cores_avg=1,
                                              cpu_granted=8, cuda_procs=10) | change
                result = self.tick()
                self.assertEqual((result["marked"], result["held"]), ([], []))
        self.hold.assert_not_called()

    def test_writer_exclusion_and_dry_run(self):
        self.assertEqual(self.tick(dry=True)["held"], ["train"])
        self.assertFalse(list(self.state.iterdir()))
        with gpu_idle_guard._writer(self.state):
            self.assertEqual(self.tick()["skipped"], "guard busy")
        self.hold.assert_not_called()

    def test_guard_cannot_overwrite_or_clear_a_concurrent_operator_hold(self):
        target = mock.Mock(breaker=mock.Mock(fam_hold={"train": {"reason": "manual"}}))
        for op, expected in (("hold", None), ("resume", {"kind": "perf", "reason": "gpu_idle_guard: idle"})):
            result = Hub.op_family(target, "train", op, expected={"hold": expected})
            self.assertTrue(result["conflict"])
        self.assertFalse(target.breaker.mock_calls)

    def test_manual_and_breaker_holds_are_preserved(self):
        for record in ({"reason": "manual"}, {"kind": "import"}, {"kind": "perf", "reason": "operator"}):
            with mock.patch.object(hub_api, "post", return_value={"holds": {"train": record}}) as post:
                self.assertFalse(gpu_idle_guard._hub_family("train", "hold"))
                self.assertFalse(gpu_idle_guard._hub_family("train", "resume"))
                self.assertEqual([c.args[1]["action"] for c in post.call_args_list], ["list", "list"])

    def test_stale_empty_and_cpu_only_snapshots_skip_tick(self):
        with mock.patch.object(hub_api, "client") as client, mock.patch.object(gpu_idle_guard, "tick") as tick:
            cpu = {k: dict(t, gpu_gib=0) for k, t in self.tasks.items()}
            client.return_value.call.side_effect = [{}, dict(self.snap, ts=self.now - 600),
                                                    dict(self.snap, tasks=cpu), self.snap]
            for _ in range(4):
                auto_guard.check_once(self.state)
            tick.assert_called_once()
            self.assertEqual(tick.call_args.kwargs["dump"]("node", "task"), "")
            self.assertEqual(tick.call_args.kwargs["ws"], self.state)

    def test_retries_after_error_and_stops_during_wait(self):
        stop = mock.Mock()
        stop.is_set.side_effect = [False, False, True]
        with mock.patch.object(auto_guard, "check_once", side_effect=[OSError(), None]) as check, self.assertLogs():
            auto_guard.run(self.state, stop)
        self.assertEqual(check.call_count, 2)
        self.assertEqual(stop.wait.call_args_list, [mock.call(auto_guard.INTERVAL_S)] * 2)

    def test_cli_opt_out_and_dry_run_do_not_spawn(self):
        result = dict(ok=True, state_dir=str(self.state), hub={"url": "http://127.0.0.1:1"})
        (self.state / "cluster.json").write_text("{}")
        with mock.patch.object(deploy, "deploy_cluster", return_value=result), \
                mock.patch.object(auto_guard.subprocess, "Popen") as spawn, redirect_stdout(io.StringIO()):
            for flag in ("--dry-run", "--no-guard"):
                self.assertEqual(cli.main(["up", "--json", flag, str(self.state / "cluster.json")]), 0)
            with mock.patch.dict(os.environ, XK_AUTO_GUARD="off"):
                self.assertEqual(auto_guard.ensure(result)["status"], "disabled")
            (self.state / "cluster.json").write_text(json.dumps({"defaults": {"auto_guard": False}}))
            self.assertEqual(auto_guard.ensure(result)["status"], "disabled")
            spawn.assert_not_called()

    def test_up_replaces_the_guard_of_an_older_version(self):
        for folder in ("pids", "logs", "_xpool/perf"):
            (self.state / folder).mkdir(parents=True)
        (self.state / "_xpool/perf/idle_families.json").write_text('{"train": {"line": "vision"}}')
        cluster = dict(state_dir=str(self.state), hub={"url": "http://127.0.0.1:1"})
        self.addCleanup(auto_guard.ensure, cluster, disabled=True)
        old = auto_guard.ensure(cluster)
        self.assertEqual((old["status"], auto_guard.ensure(cluster)), ("started", dict(status="already_running", pid=old["pid"])))
        self.assertEqual(gpu_idle_guard.load(self.state), {"train": {"line": "vision"}}, "what 3.4 has marked")
        (self.state / "pids/guard.started").write_text("started by an older version")
        new = auto_guard.ensure(cluster)
        self.assertEqual((new["status"], daemons.pid_alive(old["pid"]), daemons.pid_alive(new["pid"])), ("restarted", False, True))
        self.assertEqual(auto_guard.ensure(cluster, disabled=True), {"status": "disabled"})
        self.assertEqual((daemons.pid_alive(new["pid"]), (self.state / "pids/guard.pid").exists()), (False, False))

    def test_up_reuses_one_guard_and_down_stops_it(self):
        config = self.state / "cluster.json"
        config.write_text(json.dumps({"state_dir": str(self.state)}))
        (self.state / "pids").mkdir()
        (self.state / "logs").mkdir()
        result = dict(ok=True, state_dir=str(self.state), hub={"url": "http://127.0.0.1:1"})

        def inherit_lock(*args, pass_fds, **kwargs):
            # Simulate the worker retaining the lock after its launcher exits.
            self.addCleanup(os.close, os.dup(pass_fds[0]))
            return mock.Mock(pid=12345)

        stopped = []

        def kill(pid, sig):
            if sig:
                stopped.append((pid, sig))
            elif stopped:
                raise ProcessLookupError(pid)

        with mock.patch.object(deploy, "deploy_cluster", return_value=result), \
                mock.patch.object(auto_guard.subprocess, "Popen", side_effect=inherit_lock) as spawn, \
                mock.patch.object(daemons, "process_command", return_value=f"python -m x_sched.gates.auto_guard {self.state}"), \
                mock.patch.object(os, "kill", side_effect=kill), redirect_stdout(io.StringIO()):
            for expected in ("started", "already_running"):
                self.assertEqual(cli.main(["up", str(config), "--json"]), 0)
                self.assertEqual(result["guard"]["status"], expected)
            spawn.assert_called_once()
            self.assertEqual(spawn.call_args.kwargs["env"]["XK_STATE_DIR"], str(self.state))
            self.assertEqual(cli.main(["down", str(config), "--json"]), 0)
            self.assertEqual(stopped, [(12345, auto_guard.signal.SIGTERM)])
            self.assertFalse((self.state / "pids/guard.pid").exists())
