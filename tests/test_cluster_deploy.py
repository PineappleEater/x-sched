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

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "x_sched").is_dir():
    sys.path.insert(0, str(ROOT))
    from x_sched import cli as xcli
    from x_sched.kernel import cluster, view, xctl
else:
    # Running inside standalone `tools/xkernel/tests`
    XK_DIR = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(XK_DIR))
    import cluster  # type: ignore[no-redef]
    import view  # type: ignore[no-redef]
    import xctl  # type: ignore[no-redef]
    xcli = None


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
                "  if [ \"$arg\" = \"-N\" ]; then exec sleep 30; fi\n"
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
        if xcli is None:
            self.skipTest("x_sched.cli only present in full x-sched package")
        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = xcli.main(["install-skill", "--target", td])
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

    def test_modules_fail_safe_when_cluster_absent(self):
        import shutil
        import subprocess
        kdir = str(Path(cluster.__file__).resolve().parent)
        probe = (
            "import sys, types\n"
            f"sys.path.insert(0, {kdir!r})\n"
            "sys.modules['cluster'] = None\n"
            "import colab, runstats, xctl, portable\n"
            "assert isinstance(colab.RCLONE, str) and colab.RCLONE\n"
            "assert isinstance(colab.TOKEN_CONF, str) and colab.TOKEN_CONF\n"
            "assert runstats._default_stats_remote() == ''\n"
            "assert xctl._cluster_mod() is None\n"
            "class DummyHub(portable.PortableHub):\n"
            "    def __init__(self):\n"
            "        self.cfg = {'relay': {'home_alias': {'pool:shared': 'pool:main'}}}\n"
            "        self.relay = types.SimpleNamespace(pools={'pool:main': {'work': '/tmp'}})\n"
            "    def line_home(self, line): return 'pool:fallback'\n"
            "t = types.SimpleNamespace(id='j1', line='ml', hdr={'home': 'pool:shared'})\n"
            "assert DummyHub().task_home(t) == 'pool:main'\n"
            "print('FAILSAFE_OK')\n"
        )
        r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, msg=f"stdout={r.stdout}\nstderr={r.stderr}")
        self.assertIn("FAILSAFE_OK", r.stdout)

        # Also verify view.py works when cluster.py is not present in the same directory
        with tempfile.TemporaryDirectory() as td:
            shutil.copy2(Path(view.__file__), Path(td) / "view.py")
            vprobe = (
                "import sys\n"
                f"sys.path.insert(0, {td!r})\n"
                "import view\n"
                "assert view._cluster() is None\n"
                "assert view.PANEL_TO_XK == {}\n"
                "assert view.line_tag('ml', 'ml-1') == 'ml'\n"
                "print('VIEW_OK')\n"
            )
            r2 = subprocess.run([sys.executable, "-c", vprobe], capture_output=True, text=True, check=False)
            self.assertEqual(r2.returncode, 0, msg=f"stdout={r2.stdout}\nstderr={r2.stderr}")
            self.assertIn("VIEW_OK", r2.stdout)

    def test_git_mirror_mac_excludes_prod_code_dirs(self):
        import subprocess
        mirror_sh = Path(__file__).resolve().parents[3] / "tools" / "scripts" / "git_mirror.sh"
        if not mirror_sh.is_file():
            self.skipTest("git_mirror.sh only present in workspace repo")
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            def _git(*args):
                return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
            _git("init", "-q")
            _git("config", "user.name", "Test")
            _git("config", "user.email", "test@example.com")
            (repo / "tools" / "xkernel").mkdir(parents=True)
            (repo / "tools" / "scripts").mkdir(parents=True)
            (repo / "notes").mkdir(parents=True)
            (repo / ".gitignore").write_text("_xpool/\n", encoding="utf-8")
            (repo / "tools" / "xkernel" / "portable.py").write_text("v1\n", encoding="utf-8")
            (repo / "notes" / "doc.md").write_text("v1\n", encoding="utf-8")
            _git("add", "-A")
            _git("commit", "-qm", "init")

            # Dirty prod code (modified + untracked) alongside a normal doc edit
            (repo / "tools" / "xkernel" / "portable.py").write_text("v2-draft\n", encoding="utf-8")
            (repo / "tools" / "xkernel" / "cluster.py").write_text("unreviewed\n", encoding="utf-8")
            (repo / "tools" / "scripts" / "draft_tool.py").write_text("draft\n", encoding="utf-8")
            (repo / "notes" / "doc.md").write_text("v2-doc\n", encoding="utf-8")

            env = dict(os.environ, XK_GIT_MIRROR_WS=str(repo), XK_GIT_MIRROR_NO_PUSH="1")
            res = subprocess.run(["bash", str(mirror_sh), "mac"], env=env, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")

            committed = _git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").stdout.splitlines()
            self.assertEqual(committed, ["notes/doc.md"])
            status = _git("status", "--short", "-uall").stdout
            self.assertIn("tools/xkernel/portable.py", status)
            self.assertIn("tools/xkernel/cluster.py", status)
            self.assertIn("tools/scripts/draft_tool.py", status)


if __name__ == "__main__":
    unittest.main()
