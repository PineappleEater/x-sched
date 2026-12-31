"""End-to-end tests for unified `cluster.json`, `x-sched init/up/down/tunnel/install-skill`, and `perf_gate_mode`."""
from __future__ import annotations

import io
import json
import os
import socket
import stat
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from own_home import setUpModule  # noqa: F401

from x_sched import cli as xcli
from x_sched.kernel import cluster, view, xctl

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ClusterConfigAndDeployTests(unittest.TestCase):
    def setUp(self):
        self._saved_env = dict(os.environ)
        cluster.reset_profile_cache()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved_env)
        cluster.reset_profile_cache()

    def test_render_cluster_idempotency_preserves_keys_and_live_policy(self):
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "xk"
            doc = cluster.scaffold_cluster_doc(
                host="box-a",
                nodes=["gpu-b"],
                work=str(Path(td) / "work"),
                port=18891,
                state_dir=str(sdir),
            )
            cpath = Path(td) / "cluster.json"
            cpath.write_text(json.dumps(doc), encoding="utf-8")

            r1 = cluster.render_cluster(cpath)
            self.assertTrue(r1["ok"])
            admin_key = (sdir / "keys" / "admin.key")
            self.assertEqual(stat.S_IMODE(admin_key.stat().st_mode), 0o600)
            orig_secret = admin_key.read_text(encoding="utf-8")

            # Simulate live Web Panel edit bumping policy revision & lending a GPU
            pol_p = sdir / "policy.json"
            pol = json.loads(pol_p.read_text(encoding="utf-8"))
            pol["revision"] = 9
            pol["gpu_access"] = {"gpu-b": {"0": {"state": "lent"}}}
            pol_p.write_text(json.dumps(pol), encoding="utf-8")

            # Add a third node and re-render
            doc["nodes"]["gpu-c"] = {
                "ssh": "gpu-c",
                "pool": "pool:gpu-c",
                "work": "/opt/work",
                "slot_mode": "shared",
                "tunnel": True,
            }
            cpath.write_text(json.dumps(doc), encoding="utf-8")
            r2 = cluster.render_cluster(cpath)
            self.assertIn("gpu-c", r2["hosts"])
            self.assertEqual(admin_key.read_text(encoding="utf-8"), orig_secret)

            pol_after = json.loads(pol_p.read_text(encoding="utf-8"))
            self.assertEqual(pol_after["revision"], 9)
            self.assertEqual(pol_after["gpu_access"]["gpu-b"]["0"]["state"], "lent")
            self.assertIn("gpu-c", pol_after["machines"])

            ag_c = json.loads((sdir / "agent-gpu-c.json").read_text(encoding="utf-8"))
            self.assertEqual(ag_c["hub"], "http://127.0.0.1:18891")

    def test_render_cluster_propagates_probed_gpu_inventory_to_agent(self):
        # Regression: GPUs probed by `x-sched node add` were stored in cluster.json but never reached agent-*.json,
        # so the agent registered zero GPU slots and GPU jobs could never be placed.
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "xk"
            doc = cluster.scaffold_cluster_doc(host="box-a", nodes=["gpu-b"], work=str(Path(td) / "work"), state_dir=str(sdir))
            doc["nodes"]["gpu-b"]["gpus"] = {
                "0": {"total_gib": 80.0, "limit_gib": 78.0, "tier": "80g"},
                "1": {"total_gib": 80.0, "limit_gib": 78.0, "tier": "80g"},
            }
            doc["nodes"]["gpu-b"]["env"] = {"HF_HOME": "/data/hf"}
            doc["nodes"]["box-a"]["gpu_total_gib"] = 32.0
            cluster.render_cluster(doc)
            ag_b = json.loads((sdir / "agent-gpu-b.json").read_text(encoding="utf-8"))
            self.assertEqual(sorted(ag_b["gpus"]), ["0", "1"])
            self.assertEqual(ag_b["gpus"]["1"]["limit_gib"], 78.0)
            self.assertEqual(ag_b["gpus"]["1"]["tier"], "80g")
            self.assertEqual(ag_b["env"], {"HF_HOME": "/data/hf"})
            ag_a = json.loads((sdir / "agent-box-a.json").read_text(encoding="utf-8"))
            self.assertNotIn("gpus", ag_a)
            self.assertEqual(ag_a["gpu_total_gib"], 32.0)

    def test_a_new_cluster_does_not_take_the_current_directory_for_its_workspace(self):
        with tempfile.TemporaryDirectory() as td:
            os.environ.update(HOME=td, XK_STATE_DIR=str(Path(td) / "xk"))
            path, created = cluster.ensure_default_cluster(probe_local=False)
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(created)
            self.assertEqual({doc["hub"]["work"], *(n["work"] for n in doc["nodes"].values())}, {str(Path(td).resolve() / "workspace")})

    def test_normalize_line_rules_and_prefixes(self):
        prof = {
            "line_rules": [
                {"target": "alpha2", "lines": ["alpha2", "legacy-alpha"], "prefixes": ["a2-"]},
                {"target": "med", "prefixes": ["med-", "ecg-"]},
                {"target": "vis", "prefixes": ["vis-", "img-"], "only_when_empty": True},
            ],
            "line_prefixes": {"nlp-": "nlp"},
        }
        self.assertEqual(cluster.normalize_line("legacy-alpha", "foo", profile=prof), "alpha2")
        self.assertEqual(cluster.normalize_line("vis", "a2-run1", profile=prof), "alpha2")
        self.assertEqual(cluster.normalize_line("nlp", "ecg-eval", profile=prof), "med")
        # `only_when_empty: True` must NOT override an explicit non-empty line
        self.assertEqual(cluster.normalize_line("nlp", "vis-probe", profile=prof), "nlp")
        self.assertEqual(cluster.normalize_line("other", "xp-xp-vis-probe", profile=prof), "vis")
        self.assertEqual(cluster.normalize_line("", "nlp-bert", profile=prof), "nlp")

    def test_perf_gate_mode_warn_vs_enforce(self):
        with tempfile.TemporaryDirectory() as td:
            os.environ["XK_CODE_ROOT"] = td
            specs = [{
                "name": "untagged-gpu-job",
                "script": "#!/usr/bin/env bash\npython3 -c 'print(1)'\n",
                "header": {"gpu_gib": 8.0, "cpu": 4, "est_h": 0.5},
            }]
            os.environ["XK_PERF_GATE_MODE"] = "warn"
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                verdict = xctl.perf_check(specs)
            self.assertEqual(verdict, "warn")
            self.assertIn("[perf_gate warn]", err_buf.getvalue())

            os.environ["XK_PERF_GATE_MODE"] = "enforce"
            with self.assertRaises(SystemExit):
                xctl.perf_check([{
                    "name": "untagged-gpu-job-2",
                    "script": "#!/usr/bin/env bash\npython3 -c 'print(1)'\n",
                    "header": {"gpu_gib": 8.0, "cpu": 4, "est_h": 0.5},
                }])

    def test_deploy_local_cluster_and_submit_job_e2e(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sdir = td_p / "state"
            wdir = td_p / "work"
            port = _free_port()
            doc = cluster.scaffold_cluster_doc(
                host="local-node",
                work=str(wdir),
                port=port,
                panel_port=0,
                state_dir=str(sdir),
                gate_mode="off",
            )
            doc["nodes"]["local-node"]["gpu_source"] = "mock:0:24576:0"
            doc["nodes"]["local-node"]["mem_floor_gib"] = 0.5
            doc["nodes"]["local-node"]["disk_floor_gib"] = 0.5
            cpath = td_p / "cluster.json"
            cpath.write_text(json.dumps(doc), encoding="utf-8")

            try:
                up = cluster.deploy_cluster(cpath, start_panel=False, wait_s=6.0)
                self.assertTrue(up["ok"], msg=json.dumps(up))
                self.assertIn("local-node", up["nodes_online"])

                os.environ["XK_HUB"] = up["hub"]["url"]
                os.environ["XK_KEY_FILE"] = str(sdir / "keys" / "admin.key")
                os.environ["XK_CLUSTER_CONFIG"] = str(sdir / "cluster.json")
                os.environ["XK_PERF_GATE_MODE"] = "off"

                marker = wdir / "hello_e2e.txt"
                out_buf = io.StringIO()
                with redirect_stdout(out_buf):
                    xctl.main([
                        "submit",
                        "--name", "e2e-smoke",
                        "--gpu-gib", "0",
                        "--cpu", "1",
                        "--est-h", "0.01",
                        "--cmd", f"echo E2E_OK > {marker}",
                    ])

                deadline = time.time() + 8.0
                while time.time() < deadline and not marker.is_file():
                    time.sleep(0.1)
                self.assertTrue(marker.is_file(), "submitted smoke job did not produce output file")
                self.assertEqual(marker.read_text(encoding="utf-8").strip(), "E2E_OK")
            finally:
                down = cluster.stop_cluster(cpath)
                self.assertTrue(down["ok"])

    def test_remote_ssh_bootstrap_and_tunnel_lifecycle_mocked(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sdir = td_p / "hub_state"
            remote_home = td_p / "remote_node_home"
            remote_home.mkdir()
            fake_ssh = td_p / "fake_ssh.sh"
            fake_ssh.write_text(
                "#!/usr/bin/env bash\n"
                "for arg in \"$@\"; do\n"
                # Keep the arguments in the command line, as ssh does: a tunnel is recognized by them.
                f"  if [ \"$arg\" = \"-N\" ]; then exec {sys.executable} -c 'import time; time.sleep(30)' \"$@\"; fi\n"
                "done\n"
                "cmd=\"${@: -1}\"\n"
                f"HOME={remote_home} exec bash -c \"$cmd\"\n",
                encoding="utf-8",
            )
            fake_ssh.chmod(0o755)

            port = _free_port()
            doc = cluster.scaffold_cluster_doc(
                host="ctrl",
                nodes=["remote-gpu"],
                work=str(td_p / "ctrl_work"),
                port=port,
                panel_port=0,
                state_dir=str(sdir),
                gate_mode="warn",
            )
            doc["nodes"]["ctrl"]["gpu_source"] = "mock:"
            doc["nodes"]["remote-gpu"]["work"] = str(remote_home / "work")
            doc["nodes"]["remote-gpu"]["state_dir"] = str(remote_home / ".xkernel")
            doc["nodes"]["remote-gpu"]["gpu_source"] = "mock:0:49152:0"
            doc["nodes"]["remote-gpu"]["python"] = sys.executable
            cpath = td_p / "cluster.json"
            cpath.write_text(json.dumps(doc), encoding="utf-8")

            try:
                up = cluster.deploy_cluster(cpath, start_panel=False, ssh_bin=str(fake_ssh), wait_s=6.0)
                self.assertTrue(up["ok"], msg=json.dumps(up))
                self.assertIn("ctrl", up["nodes_online"])
                self.assertIn("remote-gpu", up["nodes_online"])

                # Verify remote zero-install files & strict 0600 key permissions
                rkey = remote_home / ".xkernel" / "keys" / "remote-gpu.key"
                self.assertTrue((remote_home / ".xkernel" / "agent.py").is_file())
                self.assertEqual(stat.S_IMODE(rkey.stat().st_mode), 0o600)

                t_chk = cluster.manage_tunnels(cpath, action="check", ssh_bin=str(fake_ssh))
                self.assertEqual(len(t_chk), 1)
                self.assertEqual(t_chk[0]["status"], "up")
            finally:
                cluster.stop_cluster(cpath, ssh_bin=str(fake_ssh))
                # Stop the mocked remote agent spawned under remote_home
                rpid_f = remote_home / ".xkernel" / "pids" / "agent-remote-gpu.pid"
                if rpid_f.is_file():
                    try:
                        os.kill(int(rpid_f.read_text().strip()), 15)
                    except OSError:
                        pass

    def test_cli_install_skill(self):
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = xcli.main(["install-skill", "--target", td, "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            for sname in ("x-sched", "x-sched-deploy"):
                md = Path(td) / sname / "SKILL.md"
                self.assertTrue(md.is_file())
                txt = md.read_text(encoding="utf-8")
                self.assertTrue(txt.startswith("---\nname: " + sname))

    def test_colab_settings_defaults_and_profile_override(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            rc_bin = home / ".local" / "bin" / "rclone"
            rc_bin.parent.mkdir(parents=True)
            rc_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            rc_bin.chmod(0o755)
            rc_conf = home / ".config" / "rclone" / "own-client.conf"
            rc_conf.parent.mkdir(parents=True)
            rc_conf.write_text("[gdrive-own]\ntype = drive\n", encoding="utf-8")

            os.environ["HOME"] = str(home)
            os.environ["PATH"] = ""
            cfg = cluster.colab_settings(profile={})
            self.assertEqual(cfg["rclone"], "~/.local/bin/rclone")
            self.assertEqual(cfg["rclone_conf"], "~/.config/rclone/own-client.conf")

            explicit = {
                "hub": {"work": "/opt/lab-work"},
                "home_alias": {"pool:shared-nas": "pool:node-a"},
                "colab": {
                    "rclone": "~/.local/bin/rclone",
                    "rclone_conf": "~/orch/rclone-token.conf",
                },
            }
            cfg2 = cluster.colab_settings(profile=explicit)
            self.assertEqual(cfg2["rclone"], "~/.local/bin/rclone")
            self.assertEqual(cfg2["rclone_conf"], "~/orch/rclone-token.conf")
            self.assertEqual(cluster.hub_work_default(profile=explicit), "/opt/lab-work")
            self.assertEqual(cluster.home_aliases(profile=explicit), {"pool:shared-nas": "pool:node-a"})

    def test_modules_use_generic_defaults_without_cluster_profile(self):
        import subprocess
        probe = (
            "import types\n"
            "from x_sched.kernel import colab, portable, runstats, view, xctl\n"
            "assert isinstance(colab.RCLONE, str) and colab.RCLONE\n"
            "assert isinstance(colab.TOKEN_CONF, str) and colab.TOKEN_CONF\n"
            "assert runstats._default_stats_remote() == ''\n"
            "assert xctl._cluster_mod() is not None\n"
            "assert view.PANEL_TO_XK == {}\n"
            "assert view.line_tag('ml', 'ml-1') == 'ml'\n"
            "class DummyHub(portable.PortableHub):\n"
            "    def __init__(self):\n"
            "        self.cfg = {'relay': {'home_alias': {'pool:shared': 'pool:main'}}}\n"
            "        self.relay = types.SimpleNamespace(pools={'pool:main': {'work': '/tmp'}})\n"
            "    def line_home(self, line): return 'pool:fallback'\n"
            "t = types.SimpleNamespace(id='j1', line='ml', hdr={'home': 'pool:shared'})\n"
            "assert DummyHub().task_home(t) == 'pool:main'\n"
            "print('DEFAULTS_OK')\n"
        )
        env = dict(os.environ, XK_CLUSTER_CONFIG="none",
                   PYTHONPATH=os.pathsep.join([str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
        r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False, env=env)
        self.assertEqual(r.returncode, 0, msg=f"stdout={r.stdout}\nstderr={r.stderr}")
        self.assertIn("DEFAULTS_OK", r.stdout)


if __name__ == "__main__":
    unittest.main()
