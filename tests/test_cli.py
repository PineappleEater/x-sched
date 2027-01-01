"""The command line."""
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from support.cluster import StateCase, free_port, run_cli
from support.home import new_folder

from x_sched import cli
from x_sched.client import hub_api, job_command
from x_sched.cluster import hardware
from x_sched.kernel import xctl


class CommandTests(unittest.TestCase):
    def test_help_groups_everyday_and_advanced_commands(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["--help"])
        self.assertEqual(rc, 0)
        txt = buf.getvalue()
        self.assertIn("Everyday commands:", txt)
        self.assertIn("Advanced / ops commands:", txt)
        for cmd in ("up", "run", "ps", "logs", "cancel", "why", "node"):
            self.assertIn(cmd, txt)

    def test_parse_gib_and_auto_job_name(self):
        self.assertAlmostEqual(job_command.parse_gib("12G"), 12.0)
        self.assertAlmostEqual(job_command.parse_gib("16GiB"), 16.0)
        self.assertAlmostEqual(job_command.parse_gib("4096M"), 4.0)
        self.assertAlmostEqual(job_command.parse_gib("0"), 0.0)
        name = job_command.auto_job_name(["python3", "train_resnet.py", "--lr", "1e-3"])
        self.assertTrue(name.startswith("train-resnet-"), name)
        name2 = job_command.auto_job_name(["torchrun", "--nproc_per_node=2", "finetune.py"])
        self.assertTrue(name2.startswith("finetune-"), name2)

    def test_client_auto_discovers_xctl_json_without_env_sh(self):
        td = new_folder(self)
        sdir = Path(td) / "xk"
        wdir = Path(td) / "work"
        wdir.mkdir()
        port = free_port()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["init", str(sdir), "--host", "devbox", "--work", str(wdir), "--port", str(port), "--panel-port", "0"])
        self.assertEqual(rc, 0)
        self.assertIn("Initialized x-sched cluster", buf.getvalue())
        self.assertTrue((sdir / "xctl.json").is_file())

        # Clear XK_HUB / XK_KEY_FILE / XK_ID; only point XK_STATE_DIR at sdir
        clean_env = {k: v for k, v in os.environ.items() if k not in ("XK_HUB", "XK_KEY_FILE", "XK_ID", "XK_CLUSTER_CONFIG")}
        clean_env["XK_STATE_DIR"] = str(sdir)
        with mock.patch.dict(os.environ, clean_env, clear=True):
            hub_url, who, key_file = hub_api.resolve_client_config()
            self.assertEqual(hub_url, f"http://127.0.0.1:{port}")
            self.assertEqual(who, "admin")
            self.assertEqual(Path(key_file).resolve(), (sdir / "keys" / "admin.key").resolve())

    def test_node_add_probes_hardware_and_node_rm_cleans_cluster_json(self):
        td = new_folder(self)
        sdir = Path(td) / "xk"
        cpath = sdir / "cluster.json"
        fake_hw = {
            "ok": True,
            "hostname": "gpu01",
            "cpus": 64,
            "ram_gib": 256.0,
            "gpus": [
                {"index": "0", "name": "NVIDIA A800", "total_gib": 80.0, "limit_gib": 78.0, "tier": "80g"},
                {"index": "1", "name": "NVIDIA A800", "total_gib": 80.0, "limit_gib": 78.0, "tier": "80g"},
            ],
            "work": "~/workspace",
            "python": "/usr/bin/python3",
        }
        clean_env = {k: v for k, v in os.environ.items() if k not in ("XK_CLUSTER_CONFIG",)}
        clean_env["XK_STATE_DIR"] = str(sdir)
        with mock.patch.dict(os.environ, clean_env, clear=True), \
             mock.patch.object(hardware, "probe_host_hardware", return_value=fake_hw):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["node", "add", "gpu01", "--config", str(cpath), "--no-deploy"])
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("Added node gpu01 (2x NVIDIA A800 80GB, 64 CPU, 256 GiB RAM)", buf.getvalue())
            cdoc = json.loads(cpath.read_text(encoding="utf-8"))
            self.assertIn("gpu01", cdoc["nodes"])
            self.assertEqual(cdoc["nodes"]["gpu01"]["cpu"], 64)
            self.assertEqual(len(cdoc["nodes"]["gpu01"]["gpus"]), 2)

            buf_rm = io.StringIO()
            with redirect_stdout(buf_rm):
                rc_rm = cli.main(["node", "rm", "gpu01", "--config", str(cpath)])
            self.assertEqual(rc_rm, 0, buf_rm.getvalue())
            self.assertIn("Removed node gpu01", buf_rm.getvalue())
            cdoc2 = json.loads(cpath.read_text(encoding="utf-8"))
            self.assertNotIn("gpu01", cdoc2["nodes"])


class JobCommandsTests(StateCase):
    def test_run_ps_logs_cancel(self):
        """The commands find the Hub by the state directory alone."""
        self.init()
        hub = self.start_hub()
        rc, out, err = run_cli(["run", "--gpu", "12G", "--json", "--", "python", "train.py", "--lr", "1e-3"])
        self.assertEqual(rc, 0, err)
        info = json.loads(out)
        name = info["name"]
        self.assertTrue(info["ok"])
        self.assertTrue(name.startswith("train-"))
        self.assertEqual(info["gpu_gib"], 12.0)

        rc, out, err = run_cli(["ps"])
        self.assertEqual(rc, 0, err)
        self.assertIn(name, out)
        self.assertIn("12.0G", out)

        self.write_log(hub, name, "epoch 1 loss=0.42\nepoch 2 loss=0.21\n")
        rc, out, err = run_cli(["logs", name, "-n", "10"])
        self.assertEqual(rc, 0, err)
        self.assertIn("epoch 2 loss=0.21", out)

        rc, out, err = run_cli(["cancel", name])
        self.assertEqual(rc, 0, err)
        self.assertIn(f"Cancelled {name}", out)
        self.assertEqual(hub.tasks[name].state, "cancelled")


class OutputTests(unittest.TestCase):
    SNAP = {
        "tasks": {"big-run": {"state": "pending", "gpu_gib": 40.0, "cpu": 4, "line": "nlp"},
                  "ddp-run": {"state": "running", "gpu_gib": 70.0, "cpu": 8, "line": "nlp", "submit_ts": 1.0}},
        "attempts": {"ddp-run~1": {"task": "ddp-run", "host": "gpu-node-b", "slot": "gpu-node-b/0", "state": "running",
                                   "dispatched_ts": 2.0, "started_ts": 2.0, "slots": ["gpu-node-b/0", "gpu-node-b/1"]}},
    }
    WHY = {"task": "big-run", "state": "pending", "ready": True, "hosts": [
        {"host": "gpu-node-a", "reason": "", "slots": ["gpu-node-a/0: state down", "gpu-node-a/2: card has 1 heavy job(s)"], "queue_s": 1500.0},
        {"host": "workstation", "reason": "card limit 30.0 GiB < request 40.0 GiB"},
    ]}

    def _get(self, path, *a, **k):
        if path.startswith("/v1/why/ddp-run"):
            return {"task": "ddp-run", "state": "running", "hosts": []}
        if path.startswith("/v1/why/"):
            return dict(self.WHY)
        if path == "/v1/snapshot":
            return json.loads(json.dumps(self.SNAP))
        if path.startswith("/v1/task/"):
            name = path.rsplit("/", 1)[1]
            return {"task": dict(self.SNAP["tasks"][name], id=name), "attempts": [dict(a, id=i) for i, a in self.SNAP["attempts"].items() if a["task"] == name]}
        if path == "/v1/telemetry":
            return {"hosts": {"gpu-node-b": {"progress": {"ddp-run": {"done": 500, "total": 1000, "ts": 200.0, "t0": 100.0, "stage": "train"}}}}}
        raise AssertionError(path)

    def test_why_pending_explains_each_host_in_plain_text(self):
        buf = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=self._get), mock.patch.dict(os.environ, {"NO_COLOR": "1"}), redirect_stdout(buf):
            rc = cli.main(["why", "big-run"])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("big-run  pending  40 GiB VRAM · 4 CPU · line nlp", out)
        self.assertIn("gpu-node-a   card has 1 heavy job(s) (1 more GPU is not free either); a GPU frees in ~25m", out)
        self.assertIn("✗ workstation  GPUs too small (30 GiB usable < 40 GiB requested)", out)
        self.assertIn("earliest start ~25m", out)
        self.assertNotIn("\033[", out)

    def test_why_running_shows_slot_and_progress(self):
        buf = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=self._get), mock.patch.dict(os.environ, {"NO_COLOR": "1"}), redirect_stdout(buf):
            cli.main(["why", "ddp-run"])
        self.assertIn("placed on gpu-node-b/0", buf.getvalue())
        self.assertIn("50%", buf.getvalue())
        self.assertIn("ETA 2m", buf.getvalue())

    def test_ps_shows_gang_slots_and_colors_only_when_forced(self):
        buf = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=self._get), mock.patch.dict(os.environ, {"NO_COLOR": "", "FORCE_COLOR": ""}), redirect_stdout(buf):
            cli.main(["ps"])
        self.assertIn("gpu-node-b/0,1", buf.getvalue())
        self.assertNotIn("\033[", buf.getvalue())
        buf = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=self._get), mock.patch.dict(os.environ, {"NO_COLOR": "", "FORCE_COLOR": "1"}), redirect_stdout(buf):
            cli.main(["ps"])
        self.assertIn("\033[32m", buf.getvalue())


class ErrorTests(unittest.TestCase):
    def test_legacy_migration_subcommand_is_gone(self):
        with self.assertRaises(SystemExit):
            xctl.main(['import-v3', '--db', 'x', '--blobs', 'y'])
        self.assertNotIn('import-v3', xctl.__doc__)
