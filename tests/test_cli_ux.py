"""Tests for v3.1 zero-friction CLI UX:
- Auto-discovered client config (no `source ~/.xkernel/env.sh` needed)
- `x-sched up` auto-initializing ~/.xkernel on first run + human-readable output
- `x-sched run`, `x-sched ps`, `x-sched logs`, `x-sched cancel`, `x-sched why`
- `x-sched node add` (SSH hardware probe) and `x-sched node rm`
"""
from __future__ import annotations

import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from x_sched import cli as xcli
from x_sched.client import hub_api, job_command
from x_sched.kernel import cluster as cluster_mod
from x_sched.kernel import hub as hub_mod
from x_sched.kernel import hub_http


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class CliUxTests(unittest.TestCase):
    def test_help_groups_everyday_and_advanced_commands(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = xcli.main(["--help"])
        self.assertEqual(rc, 0)
        txt = buf.getvalue()
        self.assertIn("Everyday commands:", txt)
        self.assertIn("Advanced / ops commands:", txt)
        for cmd in ("up", "run", "ps", "logs", "cancel", "why", "node"):
            self.assertIn(cmd, txt)

    def test_parse_gib_and_auto_job_name(self):
        self.assertAlmostEqual(job_command._parse_gib("12G"), 12.0)
        self.assertAlmostEqual(job_command._parse_gib("16GiB"), 16.0)
        self.assertAlmostEqual(job_command._parse_gib("4096M"), 4.0)
        self.assertAlmostEqual(job_command._parse_gib("0"), 0.0)
        name = job_command._auto_job_name(["python3", "train_resnet.py", "--lr", "1e-3"])
        self.assertTrue(name.startswith("train-resnet-"), name)
        name2 = job_command._auto_job_name(["torchrun", "--nproc_per_node=2", "finetune.py"])
        self.assertTrue(name2.startswith("finetune-"), name2)

    def test_client_auto_discovers_xctl_json_without_env_sh(self):
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "xk"
            wdir = Path(td) / "work"
            wdir.mkdir()
            port = _free_port()
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = xcli.main(["init", str(sdir), "--host", "devbox", "--work", str(wdir), "--port", str(port), "--panel-port", "0"])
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

    def test_end_to_end_run_ps_logs_cancel_without_env_sh(self):
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "xk"
            wdir = Path(td) / "work"
            wdir.mkdir()
            port = _free_port()

            with redirect_stdout(io.StringIO()):
                rc = xcli.main(["init", str(sdir), "--host", "devbox", "--work", str(wdir), "--port", str(port), "--panel-port", "0"])
            self.assertEqual(rc, 0)

            h = hub_mod.Hub(json.loads((sdir / "hub.json").read_text(encoding="utf-8")))
            loop_th = threading.Thread(target=h.loop, daemon=True)
            loop_th.start()
            srv = ThreadingHTTPServer(("127.0.0.1", port), hub_http.make_handler(h))
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                clean_env = {k: v for k, v in os.environ.items() if k not in ("XK_HUB", "XK_KEY_FILE", "XK_ID", "XK_CLUSTER_CONFIG")}
                clean_env["XK_STATE_DIR"] = str(sdir)
                with mock.patch.dict(os.environ, clean_env, clear=True):
                    # 1) Submit with zero boilerplate (`x-sched run --gpu 12G python train.py --lr 1e-3`)
                    out_run = io.StringIO()
                    with redirect_stdout(out_run):
                        rc = xcli.main(["run", "--gpu", "12G", "--json", "--", "python", "train.py", "--lr", "1e-3"])
                    self.assertEqual(rc, 0, out_run.getvalue())
                    info = json.loads(out_run.getvalue())
                    self.assertTrue(info["ok"])
                    self.assertTrue(info["name"].startswith("train-"))
                    self.assertEqual(info["gpu_gib"], 12.0)
                    job_name = info["name"]

                    # 2) `x-sched ps` lists the submitted job cleanly
                    out_ps = io.StringIO()
                    with redirect_stdout(out_ps):
                        rc_ps = xcli.main(["ps"])
                    self.assertEqual(rc_ps, 0)
                    self.assertIn(job_name, out_ps.getvalue())
                    self.assertIn("12.0G", out_ps.getvalue())

                    # 3) `x-sched logs` reads local agent log file
                    acfg = json.loads((sdir / "agent-devbox.json").read_text(encoding="utf-8"))
                    log_dir = Path(os.path.expanduser(acfg["root"])) / "logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    (log_dir / f"{job_name}.log").write_text("epoch 1 loss=0.42\nepoch 2 loss=0.21\n", encoding="utf-8")
                    # Seed an attempt so /v1/task/<job> knows which host ran it
                    from x_sched.kernel import schema as _schema
                    h.attempts[f"{job_name}~1"] = _schema.Attempt(
                        id=f"{job_name}~1", task=job_name, host="devbox", slot="devbox/0",
                        state="running", dispatched_ts=time.time(), started_ts=time.time(),
                    )
                    out_logs = io.StringIO()
                    with redirect_stdout(out_logs):
                        rc_logs = xcli.main(["logs", job_name, "-n", "10"])
                    self.assertEqual(rc_logs, 0)
                    self.assertIn("epoch 2 loss=0.21", out_logs.getvalue())

                    # 4) `x-sched cancel` cancels cleanly
                    out_can = io.StringIO()
                    with redirect_stdout(out_can):
                        rc_can = xcli.main(["cancel", job_name])
                    self.assertEqual(rc_can, 0)
                    self.assertIn(f"Cancelled {job_name}", out_can.getvalue())
                    self.assertEqual(h.tasks[job_name].state, "cancelled")
            finally:
                srv.shutdown()
                srv.server_close()
                h.stop()
                loop_th.join(timeout=2.0)

    def test_node_add_probes_hardware_and_node_rm_cleans_cluster_json(self):
        with tempfile.TemporaryDirectory() as td:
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
                 mock.patch.object(cluster_mod, "probe_host_hardware", return_value=fake_hw):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = xcli.main(["node", "add", "gpu01", "--config", str(cpath), "--no-deploy"])
                self.assertEqual(rc, 0, buf.getvalue())
                self.assertIn("Added node gpu01 (2x NVIDIA A800 80GB, 64 CPU, 256 GiB RAM)", buf.getvalue())
                cdoc = json.loads(cpath.read_text(encoding="utf-8"))
                self.assertIn("gpu01", cdoc["nodes"])
                self.assertEqual(cdoc["nodes"]["gpu01"]["cpu"], 64)
                self.assertEqual(len(cdoc["nodes"]["gpu01"]["gpus"]), 2)

                buf_rm = io.StringIO()
                with redirect_stdout(buf_rm):
                    rc_rm = xcli.main(["node", "rm", "gpu01", "--config", str(cpath)])
                self.assertEqual(rc_rm, 0, buf_rm.getvalue())
                self.assertIn("Removed node gpu01", buf_rm.getvalue())
                cdoc2 = json.loads(cpath.read_text(encoding="utf-8"))
                self.assertNotIn("gpu01", cdoc2["nodes"])


if __name__ == "__main__":
    unittest.main()
