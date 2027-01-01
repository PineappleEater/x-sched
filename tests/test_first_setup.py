"""The first `x-sched init`, `up` and `node add` find the GPUs, stay off ports that others use, and keep what the user has set."""
from __future__ import annotations

import io
import json
import os
import signal
import socket
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from test_config_rules import _make_hub
from test_remote_node import TUNNEL, ClusterCase, free_port

from x_sched import cli
from x_sched.client import hub_api, job_report
from x_sched.cluster import connections, daemons, deploy, hardware
from x_sched.kernel import agent, hub_http, schema

# One card here, two on the remote machine. The file `used` says how many MiB other programs use, and `broken` what nvidia-smi complains about.
SMI = """#!/bin/bash
used=$(cat "$(dirname "$0")/used" 2>/dev/null || echo 0)
if [ -f "$(dirname "$0")/broken" ]; then cat "$(dirname "$0")/broken"; exit 9; fi
case "$*" in
  *memory.used*uuid*) echo "0, $used, 0, 40, GPU-a";;
  *compute-apps*) [ "$used" = 0 ] || echo "GPU-a, 1, $used";;
  *) echo "0, Test GPU, 24564"; case "$HOME" in */remote) echo "1, Test GPU, 24564";; esac;;
esac
"""


class FirstSetupTests(ClusterCase):
    def setUp(self):
        super().setUp()
        (self.root / "bin" / "nvidia-smi").write_text(SMI)
        (self.root / "bin" / "nvidia-smi").chmod(0o755)
        self.config = self.state / "cluster.json"

    def cli(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            return cli.main(list(argv)), out.getvalue()

    def nodes(self) -> dict:
        return json.loads(self.config.read_text())["nodes"]

    def test_init_finds_the_hardware_and_does_not_overwrite_a_cluster(self):
        with socket.create_server(("127.0.0.1", 0)) as other:
            port = other.getsockname()[1]
            self.assertGreater(daemons.free_port(port), port)
            with mock.patch.object(daemons, "free_port", side_effect=lambda wanted: port if wanted == 18800 else wanted):
                rc, said = self.cli("init", str(self.state), "--host", "box", "--nodes", "gpu01,gpu99", "--work", str(self.root))
        self.assertEqual(rc, 0, said)
        self.assertEqual([len(n.get("gpus") or {}) for n in self.nodes().values()], [1, 2, 0])
        self.assertIn("  box: 1x Test GPU 24GB", said)
        self.assertIn("  gpu99: could not look at its hardware (ssh: Could not resolve hostname gpu99). When SSH works, run: x-sched node add gpu99", said)
        agent, near = json.loads((self.state / "agent-gpu01.json").read_text()), self.nodes()["gpu01"]["tunnel_port"]
        self.assertGreater(near, port, "the port of the Hub is taken on gpu01")
        self.assertEqual((agent["gpus"]["1"]["limit_gib"], agent["hub"]), (24.0, f"http://127.0.0.1:{near}"))

        before = self.config.read_text()
        rc, said = self.cli("init", str(self.state), "--host", "other")
        self.assertEqual((rc, self.config.read_text()), (1, before))
        self.assertIn("already exists", said)
        self.assertIn("already exists", json.loads(self.cli("init", str(self.state), "--json")[1])["error"])
        doc = json.loads(self.cli("init", str(self.root / "second"), "--nodes", "gpu99", "--json")[1])
        self.assertEqual((doc["ok"], doc["unreachable"]), (True, {"gpu99": "ssh: Could not resolve hostname gpu99"}))

    def test_a_driver_that_does_not_work_is_mentioned(self):
        (self.root / "bin" / "broken").write_text("Failed to initialize NVML: Driver/library version mismatch\n")
        rc, said = self.cli("init", str(self.state), "--host", "box", "--work", str(self.root))
        self.assertIn("Warning: box: nvidia-smi does not work there: Failed to initialize NVML: Driver/library version mismatch. So x-sched uses no GPU there. "
                      "When it works, run: x-sched node add box", said)
        (self.root / "bin" / "broken").unlink()
        policy = self.state / "policy.json"
        self.assertNotIn("base_cards", json.loads(policy.read_text())["machines"]["box"])
        rc, said = self.cli("node", "add", "box", "--no-deploy")
        self.assertEqual(json.loads(policy.read_text())["machines"]["box"]["base_cards"], 1)
        self.assertIn("Updated node box (1x Test GPU 24GB", said)
        self.assertIn("Note:   this is the machine you are on. To add another one that SSH calls box, choose a name: x-sched node add box --name NAME", said)
        node = self.nodes()["box"]
        self.assertEqual((node["ssh"], node["pool"], node["slot_mode"], node["work"], list(node["gpus"]), node["baseline_cards"]),
                         ("", "pool:local", "owned", str(self.root), ["0"], 1))

    def test_a_table_of_gpus_with_gaps(self):
        smi = self.root / "bin" / "nvidia-smi"
        def probe(*lines, rc=0):
            smi.write_text("#!/bin/bash\n" + "".join(f"echo {json.dumps(line)}\n" for line in lines) + f"exit {rc}\n")
            hw = hardware.probe_host_hardware("")
            return [g["index"] for g in hw["gpus"]], hw["no_size"], hw["gpu_error"]
        self.assertEqual(probe("0, A, 24564", "1, B, [N/A]", "2, C, 81559"), (["0", "2"], ["1"], ""))
        self.assertEqual(probe("0, A, [Insufficient Permissions]"), ([], ["0"], ""))
        self.assertEqual(probe("WARNING: infoROM is corrupted at gpu 0000:3B:00.0", "0, A, 24564"), (["0"], [], ""))
        self.assertEqual(probe("0, A, 24564", "Unable to determine the device handle for GPU 0000:3B:00.0: Unknown Error", rc=15),
                         ([], [], "Unable to determine the device handle for GPU 0000:3B:00.0: Unknown Error"))
        self.assertEqual(probe("No devices were found"), ([], [], "No devices were found"))
        self.assertEqual(probe(), ([], [], "it lists no GPU"))

    def test_adding_a_node_again_keeps_its_settings(self):
        self.cli("init", str(self.state), "--host", "box", "--work", str(self.root))
        self.cli("node", "add", "gpu01", "--no-deploy", "--work", "/data/ws", "--slot-mode", "owned")
        doc = json.loads(self.config.read_text())
        doc["nodes"]["gpu01"]["mem_floor_gib"] = 3
        doc["nodes"]["gpu01"]["gpus"]["1"]["limit_gib"] = 10
        self.config.write_text(json.dumps(doc))
        self.assertIn("Updated node gpu01", self.cli("node", "add", "gpu01", "--no-deploy")[1])
        self.assertEqual(self.nodes()["gpu01"], doc["nodes"]["gpu01"])
        self.cli("node", "add", "gpu01", "--no-deploy", "--slot-mode", "shared")
        self.assertEqual((self.nodes()["gpu01"]["slot_mode"], self.nodes()["gpu01"]["work"]), ("shared", "/data/ws"))

        doc["nodes"]["gpu01"].update(cpu=1, tunnel_port=29999)
        self.config.write_text(json.dumps(doc))
        said = self.cli("node", "add", "gpu01", "--no-deploy", "--no-probe")[1]
        self.assertIn("(2x Test GPU 24GB, 1 CPU", said)
        self.assertEqual(self.nodes()["gpu01"], doc["nodes"]["gpu01"])
        said = self.cli("node", "add", "gpu01", "--no-deploy")[1]
        self.assertRegex(said, r"Note:   x-sched still uses 1 of its \d+ CPU cores, as set in cluster.json \(cpu\)")
        self.assertEqual(self.nodes()["gpu01"]["cpu"], 1)
        self.assertEqual(self.nodes()["gpu01"]["tunnel_port"], 29999)
        with socket.create_server(("127.0.0.1", 0)) as other:             # a program there has the port now
            doc["nodes"]["gpu01"]["tunnel_port"] = taken = other.getsockname()[1]
            self.config.write_text(json.dumps(doc))
            self.cli("node", "add", "gpu01", "--no-deploy")
        self.assertGreater(self.nodes()["gpu01"]["tunnel_port"], taken)

    def test_a_node_can_have_another_name_than_its_ssh_host(self):
        self.cli("init", str(self.state), "--host", "box", "--nodes", "me@gpu01,you@gpu01", "--work", str(self.root))
        names = {name: (n["ssh"], n.get("pool")) for name, n in self.nodes().items()}
        self.assertEqual(names, {"box": ("", "pool:local"), "gpu01": ("me@gpu01", "pool:gpu01"), "you-gpu01": ("you@gpu01", "pool:you-gpu01")})
        for args in (["me@gpu01"], ["gpu01"], ["gpu01", "--slot-mode", "owned"], ["gpu01", "--no-probe"], ["you@gpu01"], ["you-gpu01"]):
            rc, said = self.cli("node", "add", *args, "--no-deploy")
            self.assertEqual((rc, said.split(" (")[0]), (0, "Updated node " + {"me@gpu01": "gpu01", "you@gpu01": "you-gpu01"}.get(args[0], args[0])))
            self.assertEqual({name: (n["ssh"], n.get("pool")) for name, n in self.nodes().items()}, names)
        self.assertEqual(self.nodes()["gpu01"]["slot_mode"], "owned")
        self.cli("node", "add", "gpu02", "--name", "my box", "--no-deploy", "--work", "/data/ws")
        self.cli("node", "add", "gpu03", "--name", "my box", "--no-deploy")
        self.assertEqual([(n["ssh"], n["work"]) for name, n in self.nodes().items() if name == "my-box"], [("gpu03", "/data/ws")], "the name is given, so the host changes")
        doc = json.loads(self.config.read_text())
        doc["nodes"]["box"] = {}                                          # written by hand: this machine
        self.config.write_text(json.dumps(doc))
        self.assertIn("this is the machine you are on", self.cli("node", "add", "box", "--no-deploy")[1])
        self.assertEqual((self.nodes()["box"]["ssh"], "tunnel" in self.nodes()["box"]), ("", False))

    def test_commands_that_are_suggested_work_for_a_cluster_elsewhere(self):
        place = self.root / "my lab"
        conf = f"--config '{place}/cluster.json'"
        rc, said = self.cli("init", str(place), "--host", "box", "--nodes", "gpu99", "--work", str(self.root))
        self.assertIn(f"When SSH works, run: x-sched node add gpu99 {conf}\n", said)
        self.assertIn(f"Next:\n  x-sched up '{place}/cluster.json'\n  source '{place}/env.sh'    # in every terminal where you use this cluster\n  x-sched run", said)
        self.assertIn(f"add a machine with `x-sched node add HOST {conf}`", self.cli("init", str(place))[1])
        self.assertIn(f"run `x-sched up '{place}/cluster.json'` to deploy", self.cli("node", "add", "gpu01", "--no-deploy", "--config", str(place))[1])
        self.cli("node", "add", "gpu01", "--no-deploy", "--config", str(place), "--slot-mode", "owned")
        self.assertIn("Mode: owned", self.cli("node", "add", "gpu01", "--no-deploy", "--config", str(place))[1], "a directory names the same cluster")
        (self.root / "bin" / "broken").write_text("No devices were found\n")
        self.assertIn(f"When it works, run: x-sched node add gpu02 {conf}", self.cli("node", "add", "gpu02", "--no-deploy", "--config", str(place))[1])
        self.assertIn(f"So x-sched uses no GPU there. When it works, run: x-sched node add box --config '{place} 2/cluster.json'\n",
                      self.cli("init", f"{place} 2", "--host", "box", "--work", str(self.root))[1])
        with mock.patch.dict(os.environ, XK_CLUSTER_CONFIG=str(place / "cluster.json")):
            self.assertIn("When it works, run: x-sched node add gpu02\n", self.cli("node", "add", "gpu02", "--no-deploy")[1])
        self.assertFalse(self.config.exists(), "no second cluster")

    def test_what_a_probe_changes(self):
        def after(node: dict, found: int, size: float = 24.0, **hw):
            cards = [{"index": str(i), "total_gib": size, "limit_gib": size, "tier": "24g"} for i in range(found)]
            return node, " / ".join(hardware._update_hardware(node, {"ok": True, "gpus": cards, "nvidia_smi": "/usr/bin/nvidia-smi", **hw}))
        def card(limit, total=24.0):
            return {"total_gib": total, "limit_gib": limit, "tier": "24g"}
        node, said = after({}, 2, cpus=8, ram_gib=62.7)
        self.assertEqual((node, said), ({"cpu": 8, "ram_gib": 62.7, "gpus": {"0": card(24.0), "1": card(24.0)}, "baseline_cards": 2}, ""))
        self.assertEqual(after({"baseline_cards": 2}, 0), ({"baseline_cards": 1}, ""))
        # limits of the user stay, also if the memory differs a little after an update of the system
        mine = {"gpus": {"0": card(10.0), "1": card(20.0, 23.5)}, "baseline_cards": 1, "cpu": 4, "ram_gib": 62.6}
        node, said = after(dict(mine), 2, cpus=8, ram_gib=62.7)
        self.assertEqual((node, said), ({**mine, "ram_gib": 62.7}, "x-sched still uses 4 of its 8 CPU cores, as set in cluster.json (cpu)"))
        self.assertEqual(after({"cpu": 99, "ram_gib": 999.0}, 0, cpus=8, ram_gib=62.7)[0], {"cpu": 8, "ram_gib": 62.7, "baseline_cards": 1}, "there is not that much")
        # GPUs that the user has left out are not taken
        node, said = after({"gpus": {"0": 10}}, 3)
        self.assertEqual(node, {"gpus": {"0": 10}})
        self.assertIn("x-sched does not use its GPU 1, 2, which cluster.json does not list. To use all GPUs, remove \"gpus\"", said)
        # a card was replaced, or taken out
        node, said = after({"gpus": {"0": card(10.0, 11.0), "1": card(20.0)}, "baseline_cards": 2}, 1)
        self.assertEqual((node, said), ({"gpus": {"0": card(24.0)}, "baseline_cards": 1}, "it has no GPU 1 any more"))
        # the driver does not answer, or cannot be found: this says nothing about the cards
        mine = {"gpus": {"0": card(20.0)}, "baseline_cards": 1}
        node, said = after(dict(mine), 0, gpu_error="No devices were found")
        self.assertEqual((node, said), (mine, "nvidia-smi does not work there: No devices were found. Its GPUs stay in the cluster. "
                                              "If they are gone for good, remove \"gpus\" from this node in cluster.json"))
        node, said = after(dict(mine), 0, nvidia_smi=None)
        self.assertEqual(node, mine)
        self.assertIn("nvidia-smi does not work there: it is not installed, or not in the PATH of SSH commands", said)
        # no GPU at all, on purpose
        node, said = after({"gpus": {}, "baseline_cards": 1}, 2)
        self.assertEqual(node, {"gpus": {}, "baseline_cards": 1})
        self.assertIn("x-sched does not use its GPU 0, 1, which cluster.json does not list", said)
        # another card has the place of one whose limit the user had lowered. Older versions wrote a limit 2 GiB below the size.
        node, said = after({"gpus": {"0": card(8.0, 11.0), "1": card(9.0, 11.0)}}, 2)
        self.assertEqual((node["gpus"], said), ({"0": card(24.0), "1": card(24.0)}, "its GPU 0 now has 24 GiB, so your limit of 8 GiB for the old one no longer applies"))
        # a GPU whose size nvidia-smi does not tell
        self.assertEqual(after({}, 1, no_size=["1"]), ({"gpus": {"0": card(24.0)}, "baseline_cards": 1},
                                                       "x-sched does not use its GPU 1, because nvidia-smi does not say how much memory it has"))
        mine = {"gpus": {"0": card(64.0, 128.0)}}
        self.assertEqual(after(dict(mine), 0, no_size=["0"]), (mine, ""))
        self.assertEqual(after({"gpus": {}}, 0, nvidia_smi=None)[1], "", "a machine without GPUs")

    def test_a_node_is_added_although_another_one_cannot_be_reached(self):
        self.addCleanup(self.stop, self.config)
        self.cli("init", str(self.state), "--host", "box", "--nodes", "gpu99", "--work", str(self.root), "--port", str(free_port()), "--panel-port", "0")
        rc, said = self.cli("node", "add", "gpu01")
        self.assertEqual(rc, 0, said)
        self.assertIn("Added node gpu01 (2x Test GPU 24GB", said)
        self.assertIn("Note:   gpu99 did not start: ssh: Could not resolve hostname gpu99", said)
        self.assertIn("Status: deployed & online", said)
        res = {"ok": False, "error": "no space left on device", "agents": []}
        with mock.patch.object(deploy, "deploy_cluster", return_value=res):
            rc, said = self.cli("node", "add", "gpu01")
        self.assertEqual(rc, 1)
        self.assertIn("Status: saved, but it did not start: no space left on device\n          When this is fixed, run: x-sched up", said)

    def test_a_card_that_others_use_is_not_too_small(self):
        (self.root / "bin" / "used").write_text("10240")
        self.cli("init", str(self.state), "--host", "box", "--work", str(self.root), "--port", str(free_port()), "--panel-port", "0")
        doc = json.loads(self.config.read_text())
        doc["nodes"]["box"].update(mem_floor_gib=0.1, disk_floor_gib=0.1, agent_extra=dict(sample_s=0.5))
        self.config.write_text(json.dumps(doc))
        self.addCleanup(self.stop, self.config)
        self.up(self.config)
        rc, said = self.cli("run", "-n", "whole", "--gpu", "24G", "--", "true")
        self.assertIn("Rejected whole: gpu_gib=24 is more than any GPU offers: 22 GiB in pool:local. A GPU offers its memory minus a margin", said)
        rc, said = self.cli("run", "-n", "fits", "--gpu", "16G", "--", "true")
        self.assertEqual(rc, 0, said)
        self.assertIn("other programs use this GPU: 12.0 of 22 GiB are free, the job asks for 16 GiB", self.cli("why", "fits")[1])
        (self.root / "bin" / "used").write_text("0")
        time.sleep(1)                                                     # the agent looks twice a second ...
        self.cli("run", "--cpu-only", "--", "true")                       # ... and reports when it gets a job, or every 25 seconds
        self.assertEqual(self.finish("fits")["task"]["state"], "done")

    def test_a_margin_that_the_user_has_chosen_counts(self):
        path = self.start(panel=False)
        (self.state / "policy.json").write_text(json.dumps({**json.loads((self.state / "policy.json").read_text()), "revision": 7, "machines": {
            "box": {"mode": "greedy"}}}))
        self.edit(path, lambda doc: doc["nodes"]["box"].update(gpu_source="nvidia-smi:", gpus={"0": dict(total_gib=24.0, limit_gib=24.0, tier="24g")}))
        for _ in range(100):                                              # the agent learns its margin with the answer to its first report
            if (hub_api.get("/v1/snapshot")["slots"].get("box/0") or {}).get("vram") == 23:
                break
            self.cli("run", "--cpu-only", "--", "true")
            time.sleep(0.1)
        rc, said = self.cli("run", "-n", "big", "--gpu", "23G", "--", "true")
        self.assertEqual(rc, 0, said)
        self.assertEqual(self.finish("big")["task"]["state"], "done")
        self.assertIn("23 GiB in pool:local", self.cli("run", "--gpu", "24G", "--", "true")[1])

    def test_why_names_what_keeps_a_shared_gpu_or_a_node_busy(self):
        path = self.start(panel=False)
        (self.root / "bin" / "used").write_text("3072")
        deploy.add_node_to_cluster("gpu01", deploy=False)
        self.edit(path, lambda doc: doc["nodes"]["gpu01"].update(mem_floor_gib=0.1, disk_floor_gib=0.1, agent_extra=dict(sample_s=0.5)))
        rc, said = self.cli("run", "-n", "shared", "--gpu", "4G", "--node", "gpu01", "--", "true")
        self.assertEqual(rc, 0, said)
        said = self.cli("why", "shared")[1]
        self.assertIn("others use 3.0 of its 24 GiB, and a shared node gives jobs a GPU only below 2 GiB (1 more GPU is not free either)", said)
        self.assertIn("x-sched node add gpu01 --slot-mode owned", said)
        self.cli("run", "-n", "large", "--gpu", "20G", "--node", "gpu01", "--", "true")
        self.assertNotIn("--slot-mode owned", self.cli("why", "large")[1], "it would not fit next to the other programs either")
        self.assertRegex(said, "box +the job may only run in pool:gpu01\n")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), mock.patch.object(cli.time, "sleep", side_effect=[*[None] * 6, KeyboardInterrupt]), \
                self.assertRaises(KeyboardInterrupt):
            cli._wait_for_jobs(["shared"], False)
        self.assertEqual(err.getvalue().count("[shared] waits: "), 1)
        self.assertIn("gpu01: others use 3.0 of its 24 GiB", err.getvalue())
        self.assertNotIn("box", err.getvalue(), "the user has chosen gpu01")
        (self.root / "bin" / "broken").write_text("NVIDIA-SMI has failed\n")
        time.sleep(1)
        self.cli("run", "--cpu-only", "--node", "gpu01", "--wait", "--", "true")
        self.assertIn("nvidia-smi does not work there", self.cli("why", "shared")[1])

        # Without the cards in cluster.json, the Hub forgets them too. Otherwise a job could wait for them.
        self.assertEqual(self.edit(path, lambda doc: doc["nodes"]["gpu01"].pop("gpus"))["nodes_online"], ["box", "gpu01"])
        self.assertEqual([s for s in hub_api.get("/v1/snapshot")["slots"] if s.startswith("gpu01/")], ["gpu01/cpu"])
        self.assertIn("No node with a GPU is online", self.cli("run", "--gpu", "4G", "--node", "gpu01", "--", "true")[1])

    def test_up_gives_a_tunnel_another_port_or_says_why_it_cannot(self):
        path = self.start(panel=False)
        deploy.add_node_to_cluster("gpu01", deploy=False)
        other = socket.create_server(("127.0.0.1", 0))                    # the server still holds the port of a tunnel that broke off
        self.addCleanup(other.close)
        taken = other.getsockname()[1]
        doc = json.loads(path.read_text())
        doc["nodes"]["gpu01"].update(tunnel_port=taken, mem_floor_gib=0.1, disk_floor_gib=0.1)
        path.write_text(json.dumps(doc))
        rc, said = self.cli("up", str(path), "--no-guard")
        self.assertRegex(said, r"Hub: .* \(restarted\)")
        self.assertIn("Online:    box, gpu01", said)
        port = self.nodes()["gpu01"]["tunnel_port"]
        self.assertIn(f"Warning: gpu01: port {taken} is in use there, so its tunnel now uses port {port}", said)
        self.assertNotIn("keeps trying", said)
        self.assertNotIn("Warning", self.cli("up", str(path), "--no-guard")[1])

        connections.manage_tunnels(path, "stop")                              # whoever had the port leaves just now
        once = self.root / "once"
        (self.root / "bin" / "tunnel.py").write_text(
            f"import os, sys\nif not os.path.exists({str(once)!r}):\n    open({str(once)!r}, 'w').close()\n"
            f"    sys.exit('Error: remote port forwarding failed for listen port {port}')\n{TUNNEL}")
        rc, said = self.cli("up", str(path), "--no-guard")
        self.assertTrue(once.exists() and "Online:    box, gpu01\n" in said and "Warning" not in said, said)
        self.assertEqual(self.nodes()["gpu01"]["tunnel_port"], port)

        # The Hub knows the node by now. This must not hide that its tunnel is down.
        for error, delay, said_why in (
                ("Error: remote port forwarding failed for listen port 1", 0, "its SSH server does not let x-sched forward a port. Ask for AllowTcpForwarding"),
                ("Connection closed by remote host", 0.5, "the SSH tunnel is down: Connection closed by remote host")):
            connections.manage_tunnels(path, "stop")
            (self.root / "bin" / "tunnel.py").write_text(f"import sys, time; time.sleep({delay}); sys.exit({error!r})")
            rc, said = self.cli("up", str(path), "--no-guard")
            self.assertIn("Online:    box\n", said)
            self.assertIn(f"Offline:   gpu01: {said_why}", said)
            self.assertEqual(self.nodes()["gpu01"]["tunnel_port"], port)
        self.assertIn("Status: offline: the SSH tunnel is down: Connection closed", self.cli("node", "add", "gpu01")[1])

    def test_up_after_the_laptop_has_slept(self):
        path = self.start(panel=False)
        deploy.add_node_to_cluster("gpu01", deploy=False)
        def often(doc):
            doc["hub_extra"] = dict(stale_s=3, round_s=0.5)
            for node in doc["nodes"].values():
                node["agent_extra"] = dict(poll_wait_s=0.5)
        self.assertEqual(self.edit(path, often)["nodes_online"], ["box", "gpu01"])
        again = self.up(path)
        self.assertEqual(([t["status"] for t in again["tunnels"]], again["nodes_online"]), (["already_up"], ["box", "gpu01"]))

        def wait_for(node: str) -> None:
            for _ in range(100):
                if hub_api.get("/v1/snapshot")["hosts"][node]["stale"]:
                    return
                time.sleep(0.1)
            self.fail(f"{node} is still there")
        pid = again["tunnels"][0]["pid"]
        (self.root / "bin" / "dead").write_text(str(pid))                 # SSH has not noticed yet that its connection is gone
        wait_for("gpu01")
        res = self.up(path)
        self.assertEqual(([t["status"] for t in res["tunnels"]], res["nodes_online"]), (["started"], ["box", "gpu01"]))
        self.assertFalse(daemons._pid_alive(pid))

        agent_pid = daemons._read_pid(self.state / "pids" / "agent-box.pid")
        os.kill(agent_pid, signal.SIGSTOP)                                # an agent that hangs
        self.addCleanup(os.kill, agent_pid, signal.SIGCONT)
        wait_for("box")
        rc, said = self.cli("up", str(path), "--no-guard", "--wait", "1")
        self.assertIn("Online:    gpu01\n  Pending:   box (started, but not heard from yet", said)
        os.kill(agent_pid, signal.SIGCONT)

class GpuReportTests(unittest.TestCase):
    """What the agent and the Hub say about GPUs and nodes that take no jobs."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.hub, self.now = _make_hub(td.name), time.time()
        self.addCleanup(self.hub.db.con.close)

    def poll(self, host: str, *cards: dict, age: float = 0) -> None:
        card = dict(tier="24g", total_gib=24, limit_gib=22, cap_gib=22, state="up")
        self.hub.op_poll(dict(host=host, hb=dict(pool=f"pool:{host}", cpu=8, ram_gib=32, cards={str(i): {**card, **c} for i, c in enumerate(cards)})), self.now - age)

    def test_the_hub_forgets_gpus_that_a_node_no_longer_has(self):
        self.poll("a", {}, {})
        job = self.hub.attempts["t~1"] = schema.Attempt("t~1", "t", "a", "a/1", state="running")
        self.poll("a", {})
        self.assertEqual(self.hub.slots["a/1"].state, "down", "a job still runs there")
        job.state = "done"
        self.poll("a", {})
        self.assertEqual((sorted(self.hub.slots), sorted(self.hub.db.load()["slots"])), (["a/0", "a/cpu"],) * 2)
        for host, size in (("b", 78.0), ("gone", 99.0)):                  # from the database: `b` has not reported yet, `gone` was removed from the cluster
            self.hub.slots[f"{host}/0"] = schema.Slot(f"{host}/0", host, "0", "80g", size, f"pool:{host}")
        self.assertEqual((self.hub.slot_caps(), self.hub.host_gpu_counts()), ({"pool:a": 22, "pool:b": 78}, {"pool:a": 1, "pool:b": 1}))

    def test_what_a_gpu_offers_is_known_while_its_node_is_offline(self):
        self.poll("a", dict(limit_gib=9))                                 # others use 13 GiB at the moment
        self.hub.db.commit()
        self.hub.hosts.clear()                                            # the Hub starts again, and the node does not report
        self.hub.slots = self.hub.db.load()["slots"]
        self.assertEqual(self.hub.slot_caps(), {"pool:a": 22})

    def test_another_mode_is_suggested_only_if_it_helps(self):
        others = dict(state="absent", why="others use 9 of its 24 GiB, and a shared node gives jobs a GPU only below 2 GiB", external_gib=9)
        self.poll("a", others, dict(others, external_gib=3))
        self.poll("b", dict(others, why="nvidia-smi does not work there"))
        self.hub.op_submit([dict(name=f"t{gib}-{n}", script="true", header=dict(gpu_gib=gib, gpus=n)) for gib, n in ((12, 1), (12, 2), (18, 1), (18, 2), (20, 1))], self.now)
        self.hub.round(self.now)
        helps = {t: [r["host"] for r in hub_http.why(self.hub, t)["hosts"] if r.get("owned_helps")] for t in self.hub.tasks}
        self.assertEqual(helps, {"t12-1": ["a"], "t12-2": ["a"], "t18-1": ["a"], "t18-2": [], "t20-1": []})
        self.hub.policy = {"gpu_access": {"a": {"1": {"state": "off"}}}}
        self.hub.round(self.now)
        self.assertFalse(hub_http.why(self.hub, "t18-1")["hosts"][0]["owned_helps"])

    def test_why_says_what_is_wrong_with_each_gpu(self):
        self.poll("a", {}, dict(limit_gib=10, cap_gib=10), dict(state="absent", why="others use 9 of its 24 GiB"), dict(limit_gib=5))
        self.poll("b", {}, age=300)
        self.hub.policy = {"gpu_access": {"a": {"0": {"state": "off"}}}}
        self.hub.op_submit([dict(name="t", script="true", header=dict(gpu_gib=12))], self.now)
        self.hub.round(self.now)
        a, b = hub_http.why(self.hub, "t")["hosts"]
        self.assertEqual(a["slots"], ["a/0: switched off", "a/1: card limit 10.0 GiB < request 12.0 GiB", "a/2: others use 9 of its 24 GiB",
                                      "a/3: other programs use this GPU: 5.0 of 22 GiB are free, the job asks for 12 GiB"])
        self.assertIn("has not reported for 5 min", b["reason"])

    def test_the_agent_says_why_a_gpu_is_not_available(self):
        ag = agent.Agent.__new__(agent.Agent)
        ag.cfg, ag.jobs = dict(slot_mode="shared"), {}
        ag.gpus = {"0": dict(tier="24g", total_gib=24.0, limit_gib=24.0)}
        def card(gs):
            ag.gs, ag._ext_hist, ag._util_hist = gs, {}, {}
            c = ag.cards(now=1000.0)["0"]
            return c["state"], c.get("why")
        def used(gib, util):
            return {"0": dict(used=gib, util=util, temp=40.0, ext=gib)}
        self.assertEqual(card(used(1.0, 20.0)), ("up", None))
        self.assertEqual(card(used(3.0, 20.0)), ("absent", "others use 3.0 of its 24 GiB, and a shared node gives jobs a GPU only below 2 GiB"))
        self.assertEqual(card(used(1.0, 90.0)), ("absent", "others keep it 90% busy, and a shared node gives jobs a GPU only below 50%"))
        self.assertEqual(card({"1": {}}), ("down", "nvidia-smi does not list this GPU"))
        self.assertEqual(card(None), ("down", "nvidia-smi does not work there"))
        ag.nvml_mismatch = "Driver/library version mismatch"
        self.assertEqual(card(None)[1], "nvidia-smi does not work there: Driver/library version mismatch. A restart of the machine usually helps")
        ag.jobs = {"t~1": dict(gpu="0", gpus=None, vram_gib=1.0, gpu_gib=4.0)}
        self.assertEqual(card(used(3.0, 90.0)), ("up", None), "one of our jobs runs there already")

    def test_what_a_waiting_job_waits_for(self):
        busy, limited = dict(host="a", reason="", slots=["a/0: others use it"]), dict(host="b", reason="pool pool:b not in allowed ['pool:a']")
        self.assertEqual(job_report.waits(dict(hosts=[busy, limited])), "a: others use it")
        self.assertEqual(job_report.waits(dict(hosts=[limited])), "b: the job may only run in pool:a")
        self.assertEqual(job_report.waits(dict(hosts=[busy, dict(host="c", slots=["c/0: fits now"])])), "", "it is about to start")
        self.assertEqual(job_report.waits(dict(waiting_for=dict(prep="running"))), "for prep (running)")
        self.assertEqual(job_report.waits(dict(blocked_reason="on hold", waiting_for=dict(prep="running"))), "on hold")
        self.assertEqual(job_report.waits(dict(hosts=[dict(busy, host=h) for h in "abcdef"])).count("others use it"), 4)
        self.assertIn("; and 2 more nodes", job_report.waits(dict(hosts=[dict(busy, host=h) for h in "abcdef"])))
        two = dict(host="a", reason="gang needs 2 GPUs, only 1/2 fit now", slots=["a/0: fits now", "a/1: state down", "a/2: others use it"])
        self.assertEqual(job_report.waits(dict(hosts=[two])), "a: the job needs 2 GPUs at once, and 1 can take it now. About another one: others use it")
        self.assertEqual(job_report.waits(dict(hosts=[dict(two, slots=two["slots"][:2])])), "a: the job needs 2 GPUs at once, and 1 can take it now")

    def test_nvidia_smi_is_found_in_wsl(self):
        wsl = "/usr/lib/wsl/lib/nvidia-smi"
        with mock.patch.object(agent.shutil, "which", return_value=None), mock.patch.object(agent.os.path, "isfile", side_effect=lambda p: p == wsl):
            self.assertEqual([agent._nvidia_smi_exe(src) for src in ("nvidia-smi:", "nvidia-smi:/opt/smi")], [wsl, "/opt/smi"])
        self.assertIn(wsl, hardware._PROBE_PY)

    def test_why_a_node_takes_no_jobs(self):
        def why(age=0, **node):
            hub = mock.Mock(hosts={"gpu01": dict(dict(last=1000 - age, ram=8.0, hb={}), **node)}, base="/nowhere", cfg={})
            return hub_http._paused(hub, "gpu01", 1000, 60)
        self.assertEqual(why(age=70), "has not reported for 70 s. If the machine is on, `x-sched up` connects it again")
        self.assertIn("for 5 min", why(age=300))
        self.assertIn("for 3 h", why(age=10800))
        self.assertEqual(why(hb=dict(mem=dict(avail_gib=1.2, floor_gib=2.4))), "has 1.2 GiB of free memory. It starts jobs only above 2.4 GiB (mem_floor_gib in cluster.json)")
        self.assertEqual([why(pause_reason=r) for r in ("disk_low", "disk_low:/data", "pause_file", "hot")],
                         ["paused: its disk is nearly full", "paused: /data is nearly full", "paused by a PAUSE file", "paused: hot"])
        self.assertIn("storage", why(shared_io_pause=dict(path="/nas")))


if __name__ == "__main__":
    unittest.main()
