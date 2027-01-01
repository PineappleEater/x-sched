"""One cluster.json for everything: `init`, `up`, `down`, `tunnel` and the settings that they write."""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from support.cluster import free_port
from support.home import (
    new_folder,
    setUpModule,  # noqa: F401
)
from support.wait import wait_until

from x_sched import cli
from x_sched.client import checks, code_files, hub_api
from x_sched.cluster import cluster_json, connections, deploy, render
from x_sched.kernel import xctl
from x_sched.kernel.relay import Relay

ROOT = Path(__file__).resolve().parents[1]


class ClusterConfigAndDeployTests(unittest.TestCase):
    def setUp(self):
        self._saved_env = dict(os.environ)
        cluster_json.reset_profile_cache()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved_env)
        cluster_json.reset_profile_cache()

    def test_render_cluster_idempotency_preserves_keys_and_live_policy(self):
        td = new_folder(self)
        sdir = Path(td) / "xk"
        doc = render.scaffold_cluster_doc(
            host="box-a",
            nodes=["gpu-b"],
            work=str(Path(td) / "work"),
            port=18891,
            state_dir=str(sdir),
        )
        cpath = Path(td) / "cluster.json"
        cpath.write_text(json.dumps(doc), encoding="utf-8")

        r1 = render.render_cluster(cpath)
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
        r2 = render.render_cluster(cpath)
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
        td = new_folder(self)
        sdir = Path(td) / "xk"
        doc = render.scaffold_cluster_doc(host="box-a", nodes=["gpu-b"], work=str(Path(td) / "work"), state_dir=str(sdir))
        doc["nodes"]["gpu-b"]["gpus"] = {
            "0": {"total_gib": 80.0, "limit_gib": 78.0, "tier": "80g"},
            "1": {"total_gib": 80.0, "limit_gib": 78.0, "tier": "80g"},
        }
        doc["nodes"]["gpu-b"]["env"] = {"HF_HOME": "/data/hf"}
        doc["nodes"]["box-a"]["gpu_total_gib"] = 32.0
        render.render_cluster(doc)
        ag_b = json.loads((sdir / "agent-gpu-b.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(ag_b["gpus"]), ["0", "1"])
        self.assertEqual(ag_b["gpus"]["1"]["limit_gib"], 78.0)
        self.assertEqual(ag_b["gpus"]["1"]["tier"], "80g")
        self.assertEqual(ag_b["env"], {"HF_HOME": "/data/hf"})
        ag_a = json.loads((sdir / "agent-box-a.json").read_text(encoding="utf-8"))
        self.assertNotIn("gpus", ag_a)
        self.assertEqual(ag_a["gpu_total_gib"], 32.0)

    def test_a_new_cluster_does_not_take_the_current_directory_for_its_workspace(self):
        td = new_folder(self)
        os.environ.update(HOME=td, XK_STATE_DIR=str(Path(td) / "xk"))
        path, created = deploy.ensure_default_cluster(probe_local=False)
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(created)
        self.assertEqual({doc["hub"]["work"], *(n["work"] for n in doc["nodes"].values())}, {str(Path(td).resolve() / "workspace")})

    def test_perf_gate_mode_warn_vs_enforce(self):
        td = new_folder(self)
        os.environ["XK_CODE_ROOT"] = td
        specs = [{
            "name": "untagged-gpu-job",
            "script": "#!/usr/bin/env bash\npython3 -c 'print(1)'\n",
            "header": {"gpu_gib": 8.0, "cpu": 4, "est_h": 0.5},
        }]
        os.environ["XK_PERF_GATE_MODE"] = "warn"
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            self.assertEqual(checks.ask_gates(specs)["perf_gate"].verdict, "warn")
        self.assertIn("Warning: perf_gate: ", err_buf.getvalue())

        os.environ["XK_PERF_GATE_MODE"] = "enforce"
        with self.assertRaises(SystemExit):
            checks.ask_gates([{
                "name": "untagged-gpu-job-2",
                "script": "#!/usr/bin/env bash\npython3 -c 'print(1)'\n",
                "header": {"gpu_gib": 8.0, "cpu": 4, "est_h": 0.5},
            }])

    def test_deploy_local_cluster_and_submit_job_e2e(self):
        td = new_folder(self)
        td_p = Path(td)
        sdir = td_p / "state"
        wdir = td_p / "work"
        port = free_port()
        doc = render.scaffold_cluster_doc(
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
            up = deploy.deploy_cluster(cpath, start_panel=False, wait_s=6.0)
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

            wait_until(marker.is_file)
            self.assertEqual(marker.read_text(encoding="utf-8").strip(), "E2E_OK")
        finally:
            down = deploy.stop_cluster(cpath)
            self.assertTrue(down["ok"])

    def test_remote_ssh_bootstrap_and_tunnel_lifecycle_mocked(self):
        td = new_folder(self)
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

        port = free_port()
        doc = render.scaffold_cluster_doc(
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
            up = deploy.deploy_cluster(cpath, start_panel=False, ssh_bin=str(fake_ssh), wait_s=6.0)
            self.assertTrue(up["ok"], msg=json.dumps(up))
            self.assertIn("ctrl", up["nodes_online"])
            self.assertIn("remote-gpu", up["nodes_online"])

            # Verify remote zero-install files & strict 0600 key permissions
            rkey = remote_home / ".xkernel" / "keys" / "remote-gpu.key"
            self.assertTrue((remote_home / ".xkernel" / "agent.py").is_file())
            self.assertEqual(stat.S_IMODE(rkey.stat().st_mode), 0o600)

            t_chk = connections.manage_tunnels(cpath, action="check", ssh_bin=str(fake_ssh))
            self.assertEqual(len(t_chk), 1)
            self.assertEqual(t_chk[0]["status"], "up")
        finally:
            deploy.stop_cluster(cpath, ssh_bin=str(fake_ssh))
            # Stop the mocked remote agent spawned under remote_home
            rpid_f = remote_home / ".xkernel" / "pids" / "agent-remote-gpu.pid"
            if rpid_f.is_file():
                try:
                    os.kill(int(rpid_f.read_text().strip()), 15)
                except OSError:
                    pass

    def test_cli_install_skill(self):
        td = new_folder(self)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["install-skill", "--target", td, "--json"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["ok"])
        for sname in ("x-sched", "x-sched-deploy"):
            md = Path(td) / sname / "SKILL.md"
            self.assertTrue(md.is_file())
            txt = md.read_text(encoding="utf-8")
            self.assertTrue(txt.startswith("---\nname: " + sname))

    def test_where_google_drive_is(self):
        home = Path(new_folder(self))
        os.environ.update(HOME=str(home), PATH="")
        for name in ("XDG_CONFIG_HOME", "RCLONE_CONFIG"):
            os.environ.pop(name, None)
        usual = dict(remote="gdrive", folder="x-sched", proxy="", rclone="rclone", rclone_conf=f"{home}/.config/rclone/rclone.conf")
        self.assertEqual(cluster_json.drive_settings({}), usual)
        program = home / ".local" / "bin" / "rclone"
        program.parent.mkdir(parents=True)
        program.touch()
        self.assertEqual(cluster_json.drive_settings({}), dict(usual, rclone=str(program)))
        program = home / "bin" / "rclone"
        program.parent.mkdir()
        program.touch(0o755)
        os.environ.update(PATH=str(program.parent))
        self.assertEqual(cluster_json.drive_settings({})["rclone"], str(program))
        (home / ".rclone.conf").touch()                        # the places where rclone looks, the last one first
        self.assertEqual(cluster_json.drive_settings({})["rclone_conf"], f"{home}/.rclone.conf")
        os.environ.update(XDG_CONFIG_HOME=f"{home}/conf")
        (home / "conf" / "rclone").mkdir(parents=True)
        (home / "conf" / "rclone" / "rclone.conf").touch()
        self.assertEqual(cluster_json.drive_settings({})["rclone_conf"], f"{home}/conf/rclone/rclone.conf")
        os.environ.update(RCLONE_CONFIG="/srv/rclone.conf")
        self.assertEqual(cluster_json.drive_settings({})["rclone_conf"], "/srv/rclone.conf")
        said = dict(remote="cloud", folder="/lab/x-sched/", proxy="http://proxy:8080", rclone="~/rclone", rclone_conf="~/r.conf")
        want = dict(remote="cloud", folder="lab/x-sched", proxy="http://proxy:8080", rclone=f"{home}/rclone", rclone_conf=f"{home}/r.conf")
        self.assertEqual(cluster_json.drive_settings(dict(drive=said)), want)
        os.environ.update(XK_RCLONE="/opt/rclone", XK_RCLONE_CONF="~/other.conf")
        self.assertEqual(cluster_json.drive_settings(dict(drive=said)), dict(want, rclone="/opt/rclone", rclone_conf=f"{home}/other.conf"))

    def test_settings_that_had_another_place_up_to_3_4(self):
        state = Path(new_folder(self)) / "state"
        os.environ.update(XK_CLUSTER_CONFIG=str(state.parent / "cluster.json"))
        drive = dict(remote="cloud", rclone="/opt/rclone", rclone_conf="/srv/r.conf")
        for before in (dict(colab=dict(rclone_remote="cloud", rclone="/opt/rclone", rclone_conf="/srv/r.conf")),
                       dict(relay=dict(drive_remote="cloud", rclone="/opt/rclone", rclone_conf="/srv/r.conf", drive_proxy="http://proxy:8080", drive_prefix="lab", envs_src="/srv/envs"))):
            cluster_json.replace_json(state.parent / "cluster.json", dict(before, state_dir=str(state)))
            render.render_cluster(state.parent / "cluster.json")
            hub, want = json.loads((state / "hub.json").read_text()), dict(drive, proxy="http://proxy:8080", folder="lab") if "relay" in before else drive
            self.assertEqual((hub["drive"], hub.get("envs_dir")), (want, "/srv/envs" if "relay" in before else None))
            said = cluster_json.drive_settings()                    # for the commands and for Colab
            self.assertEqual({key: said[key] for key in want}, want)
            relay = Relay(dict(hub, relay=dict(hub["relay"], inline=True)))
            self.assertEqual([relay.drive[key] for key in ("remote", "rclone", "conf", "proxy")], [said[key] for key in ("remote", "rclone", "rclone_conf", "proxy")])
        now = dict(before, drive=dict(remote="mine"))
        self.assertEqual(cluster_json.load_doc_and_source(now)[0]["drive"], dict(want, remote="mine"), "what it says in the new place counts")
        for odd in (dict(drive=["x"], colab=dict(rclone="/opt/rclone")), dict(relay=3)):
            self.assertEqual(cluster_json.load_doc_and_source(odd)[0], odd)

    def test_settings_for_colab(self):
        os.environ.update(HOME="/u/me", XK_STATE_DIR="~/state")
        self.assertEqual(cluster_json.colab_settings({}), dict(
            deny_inputs=(), extra_red_patterns=(), bridge_module="colab_bridge", helpers=(), balance_file="/u/me/state/colab/balance.json", claims_dir="/u/me/state/colab/claims"))
        said = dict(deny_inputs=["scores"], bridge_module="my_colab", balance_file="~/units.json", claims_dir="/srv/claims")
        found = cluster_json.colab_settings(dict(colab=said, colab_deny_inputs=["others"]))
        self.assertEqual((found["deny_inputs"], found["bridge_module"], found["balance_file"], found["claims_dir"]), (("scores",), "my_colab", "/u/me/units.json", "/srv/claims"))
        self.assertEqual(cluster_json.colab_settings(dict(colab_deny_inputs=["others"]))["deny_inputs"], ("others",))

    def test_where_cluster_json_is_looked_for(self):
        home = Path(new_folder(self)).resolve()
        os.environ.pop("XK_CLUSTER_CONFIG", None)
        os.environ.update(HOME=str(home), XK_STATE_DIR=str(home / "state"))
        self.assertIsNone(cluster_json.find_cluster_config())
        for folder in (".xkernel", "state"):                   # the second one counts more
            (home / folder).mkdir()
            (home / folder / "cluster.json").write_text("{}", encoding="utf-8")
            self.assertEqual(cluster_json.find_cluster_config(), home / folder / "cluster.json")
        os.environ["XK_CLUSTER_CONFIG"] = "none"
        self.assertIsNone(cluster_json.find_cluster_config())

    def test_every_shell_finds_the_state_directory(self):
        """Also one that has not read env.sh, and a cron job."""
        home = Path(new_folder(self))
        for name in ("XK_CLUSTER_CONFIG", "XK_STATE_DIR", "XK_HUB", "XK_ID", "XK_KEY_FILE"):
            os.environ.pop(name, None)
        os.environ.update(HOME=str(home))
        mine = home / ".xkernel" / "cluster.json"
        self.assertEqual((cluster_json.state_dir(), cluster_json.state_dir_of({})), (str(mine.parent), mine.parent.resolve()))
        self.assertEqual(cluster_json.config_arg(mine), f" --config {mine}", "there is none yet")
        cluster_json.replace_json(mine, ["not", "settings"])
        self.assertEqual(hub_api.resolve_client_config(), ("http://127.0.0.1:18800", "admin", f"{mine.parent}/keys/admin.key"))
        cluster_json.replace_json(mine, dict(state_dir="~/big/xk", hub=dict(host="box", listen="0.0.0.0:9000"), code_exclude=["^data/"]))
        self.assertEqual(hub_api.resolve_client_config(), ("http://127.0.0.1:9000", "admin", f"{home}/big/xk/keys/admin.key"), "before the first `up`")
        render.render_cluster(mine)
        cluster_json.replace_json(mine, dict(json.loads(mine.read_text()), code_exclude=["^data/", "^private/"]))
        self.assertEqual((cluster_json.state_dir(), cluster_json.find_cluster_config()), (f"{home}/big/xk", mine))
        self.assertEqual(Path(hub_api.client_file()["state_dir"]), (home / "big/xk").resolve())
        cluster_json.replace_json(home / "big/xk/xctl.json", dict(hub="http://192.0.2.5:9001", id="me", key_file="~/me.key"))
        self.assertEqual(hub_api.resolve_client_config(), ("http://192.0.2.5:9001", "me", f"{home}/me.key"), "what `up` has saved")
        os.environ.update(XK_HUB="http://192.0.2.6:9002", XK_ID="you", XK_KEY_FILE="~/you.key")
        self.assertEqual(hub_api.resolve_client_config(), ("http://192.0.2.6:9002", "you", f"{home}/you.key"))
        for file, arg in ((mine, ""), (home / "big/xk/cluster.json", ""), (home / "other/cluster.json", f" --config {home}/other/cluster.json")):
            self.assertEqual(cluster_json.config_arg(file), arg, "for the commands that `up` suggests")
        self.assertEqual(code_files.not_code("private/x.py"), "excluded", "and the settings that people edit, not the copy there")
        os.environ.update(XK_STATE_DIR="~/other")
        self.assertEqual(cluster_json.state_dir(), f"{home}/other")
        for where, name in ((cluster_json.code_dir, "code"), (cluster_json.envs_dir, "envs")):
            self.assertEqual((where({}), where({f"{name}_dir": "~/elsewhere"})), (f"{home}/other/{name}", f"{home}/elsewhere"))

    def test_settings_with_little_to_them(self):
        self.assertEqual(cluster_json.hub_work_default(profile={"hub": {"work": "/opt/lab-work"}}), "/opt/lab-work")
        self.assertEqual(cluster_json.home_aliases(profile={"home_alias": {"pool:shared-nas": "pool:node-a"}}), {"pool:shared-nas": "pool:node-a"})

    def test_modules_use_generic_defaults_without_cluster_profile(self):
        probe = (
            "import types\n"
            "from x_sched.cluster import cluster_json\n"
            "from x_sched.kernel import colab_drive, hub_outputs, runstats, xctl\n"
            "assert colab_drive.REMOTE == 'gdrive:' and colab_drive.CACHE.startswith('x-sched/')\n"
            "assert cluster_json.stats_remote() == ''\n"
            "class DummyHub(hub_outputs.HubOutputsMixin):\n"
            "    def __init__(self):\n"
            "        self.cfg = {'relay': {'home_alias': {'pool:shared': 'pool:main'}}}\n"
            "        self.relay, self.pool_of = types.SimpleNamespace(pools={'pool:main': {'work': '/tmp'}}), {}\n"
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
