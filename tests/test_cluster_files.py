"""What the files say that x-sched makes of cluster.json."""
import json
import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from support.home import new_folder

from x_sched.cluster import cluster_json, remote_agent, render
from x_sched.cluster.nodes import add_node, remove_node

GPU = {"name": "NVIDIA GeForce RTX 4090", "total_gib": 23.99, "limit_gib": 22.0, "tier": "24g"}


class FileTests(unittest.TestCase):
    def setUp(self):
        self.state = Path(new_folder(self)).resolve() / "state"

    def render(self, **doc) -> dict:
        """Render and return {name of a file: what it says}."""
        render.render_cluster({"state_dir": str(self.state), **doc})
        return self.read()

    def read(self) -> dict:
        return {path.stem: json.loads(path.read_text()) for path in self.state.glob("*.json")}

    def test_an_agent_on_this_computer(self):
        with mock.patch.object(os, "cpu_count", return_value=12):
            files = self.render(hub=dict(host="box", listen="0.0.0.0:9000", work="/w"), nodes=dict(box={}))
        self.assertEqual(files["agent-box"], dict(
            host="box", id="box", hub="http://127.0.0.1:9000", key_file=f"{self.state}/keys/box.key", root=f"{self.state}/agent-box", work="/w", pool="pool:local",
            slot_mode="owned", gpu_source="nvidia-smi:", cpu=12, ram_gib=24, mem_floor_gib=2.4, disk_path="/w", disk_min_gb=1.0, auto_update=True))
        self.assertEqual(files["xctl"]["hub"], "http://127.0.0.1:9000")

    def test_an_agent_on_another_one(self):
        everything = dict(
            ssh="me@gpu01", pool="lab", work="/data/w", state_dir="/data/xk", tunnel_port="19000", slot_mode="shared", gpu_source="fake:1", cpu="16", ram_gib=500.7, mem_floor_gib=0,
            disk_floor_gib="7", auto_update=False, shared_pools=["nas", "pool:lab2"], quota_group=7, extra_path=["~/bin"], capabilities=["netns"], disk_floors_gib={"/x": "3", "/y": None},
            gpus={"0": GPU, "1": 20}, tier="a", gpu_total_gib=24, sample_s=5, job_machine="m", code_sync=False, env={"N": 1}, agent_extra=dict(poll_s=2, cpu=99))
        files = self.render(hub=dict(host="box", listen="192.0.2.1:7000"), defaults=dict(slot_mode="owned", auto_update=False),
                            nodes=dict(box={}, gpu01=everything, far=dict(ssh="far", tunnel=False), named=dict(ssh="named", hub_url="http://hub:1", auto_update=True)))
        self.assertEqual(files["agent-gpu01"], dict(
            host="gpu01", id="gpu01", hub="http://127.0.0.1:19000", key_file="/data/xk/keys/gpu01.key", root="/data/xk/agent-gpu01", work="/data/w", pool="pool:lab", slot_mode="shared",
            gpu_source="fake:1", cpu=99, ram_gib=500, mem_floor_gib=0.0, disk_path="/data/w", disk_min_gb=7.0, auto_update=False, shared_pools=["pool:nas", "pool:lab2"], quota_group="7",
            extra_path=["~/bin"], capabilities=["netns"], extra_disk_floors={"/x": 3.0, "/y": 0.0}, gpus={"0": GPU, "1": {"limit_gib": 20.0}}, tier="a", gpu_total_gib=24, sample_s=5,
            job_machine="m", code_sync=False, env={"N": "1"}, poll_s=2))
        far, named = files["agent-far"], files["agent-named"]
        self.assertEqual((far["hub"], far["work"], far["slot_mode"], far["ram_gib"], far["mem_floor_gib"], far["pool"], far["auto_update"]),
                         ("http://192.0.2.1:7000", "~/workspace", "owned", 64, 6.4, "pool:far", False))
        self.assertEqual((named["hub"], named["key_file"], named["auto_update"]), ("http://hub:1", "~/.xkernel/keys/named.key", True))
        self.assertEqual(files["xctl"]["hub"], "http://192.0.2.1:7000")

    def test_a_node_for_colab(self):
        node = dict(ssh="", pool="drive", slot_mode="reserve", cpu=8, ram_gib=50, capabilities=["colab"], gpus={"0": GPU})
        agent = self.render(hub=dict(host="box"), nodes=dict(box={}, colab=node, mine=dict(node, agent_extra=dict(release_idle_s=60, acquire_cmd="mine {index}")), far=dict(node, ssh="gpu09")))
        found = {key: agent["agent-colab"][key] for key in ("gpu_source", "gpus_file", "telemetry_statusfile", "release_idle_s", "acquire_cmd", "release_cmd", "exec_wrapper", "slot_mode")}
        command = [sys.executable, "-m", "x_sched.kernel.colab"]
        self.assertEqual(found, dict(
            gpu_source="", gpus_file=f"{self.state}/colab/up.json", telemetry_statusfile=f"{self.state}/colab/gpu-status.json", release_idle_s=600, slot_mode="reserve",
            acquire_cmd=f"{shlex.join(command)} acquire {{index}}", release_cmd=f"{shlex.join(command)} release {{index}}", exec_wrapper=[*command, "run"]))
        self.assertEqual([agent["agent-mine"][key] for key in ("release_idle_s", "acquire_cmd", "release_cmd")], [60, "mine {index}", found["release_cmd"]])
        for other in ("box", "far"):                           # the connection to Colab is on this computer
            self.assertNotIn("exec_wrapper", agent[f"agent-{other}"])

    def test_the_hub(self):
        nodes = dict(box=dict(prime=True, data="/d", baseline_cards=2, shared_pools=["nas"]), gpu01=dict(ssh="me@gpu01", pool="lab", baseline_cards=0), gpu02=dict(ssh="gpu02", pool="lab", work="/other"))
        doc = dict(hub=dict(host="box", work="/w"), nodes=nodes, line_home={"a": "pool:lab"}, host_aliases={"old": "box"}, policy_twins={"gpu01": ["gpu02"]}, home_alias={"pool:nas": "pool:local"},
                   relay=dict(slots=3), pin_soften=dict(enabled=False), solver=dict(cpu_control_hosts=["box"]), booking_quota_group=5, colab_deny_inputs=["x"], drive=dict(folder="lab"),
                   defaults=dict(strict_outputs=True), hub_extra=dict(max_retries=2, revive_after_s=9))
        hub, state = self.render(**doc)["hub"], str(self.state)
        again = f"{sys.executable} -m x_sched.cluster.reconnect --ssh-bin ssh {state} {{hosts}}"
        self.assertEqual(hub, dict(
            listen="127.0.0.1:18800", db=f"{state}/hub.db", archive_dir=f"{state}/archive", code_dir=f"{state}/code", drive=dict(folder="lab"), policy_path=f"{state}/policy.json", control_host="box", colab_relay_pool="pool:local",
            policy_profile="default", perf_gate_mode="off", pin_gate_mode="off", script_path_guard=False, strict_outputs=True, admins=["admin", "panel"],
            keys={who: f"{state}/keys/{who}.key" for who in ("admin", "panel", "box", "gpu01", "gpu02")}, pools_of_host=dict(box="pool:local", gpu01="pool:lab", gpu02="pool:lab"),
            pools={"pool:local": dict(ssh="", work="/w", data="/d"), "pool:nas": dict(ssh=""), "pool:lab": dict(ssh="me@gpu01", work="~/workspace")}, line_home={"a": "pool:lab"},
            host_aliases={"old": "box"}, policy_twins={"gpu01": ["gpu02"]}, relay=dict(local_pools=["pool:local"], home_alias={"pool:nas": "pool:local"}, slots=3),
            pin_soften=dict(enabled=False, debug_max_24h=2, debug_max_est_s=3600, vram_min_gib=22.0, hw_fairness_group=True),
            solver=dict(cpu_control_hosts=["box"], prime_hosts=["box"], host_baseline=dict(box=2)), revive=dict(gpu01=again, gpu02=again), revive_after_s=9, revive_backoff_s=[15, 300],
            ssh_of=dict(gpu01="me@gpu01", gpu02="gpu02"), booking_quota_group="5", colab_deny_inputs=["x"], max_retries=2))
        render.render_cluster(dict(doc, state_dir=state), local_only=True)
        self.assertNotIn("revive", self.read()["hub"], "the Hub then leaves the other nodes alone")
        render.render_cluster(dict(doc, state_dir=state), ssh_bin="/opt/my ssh")
        self.assertIn("--ssh-bin '/opt/my ssh'", self.read()["hub"]["revive"]["gpu01"])

    def test_a_hub_with_little_to_say(self):
        hub = self.render(hub=dict(host="box"))["hub"]
        self.assertEqual((hub["pools_of_host"], hub["solver"]["prime_hosts"], hub["relay"]["local_pools"]), (dict(box="pool:local"), ["box"], ["pool:local"]), "only this computer")
        for key in ("revive", "ssh_of", "booking_quota_group", "colab_deny_inputs", "drive"):
            self.assertNotIn(key, hub)
        self.assertEqual([self.render(hub=dict(host="box", panel_port=port))["xctl"]["panel_port"] for port in (None, 0, "9000")], [8791, 0, 9000])
        hub = self.render(hub=dict(host="elsewhere"), nodes=dict(gpu01=dict(ssh="gpu01")))["hub"]
        self.assertEqual((hub["colab_relay_pool"], hub["relay"]["local_pools"], hub["solver"]["prime_hosts"]), ("pool:gpu01", ["pool:gpu01"], []))

    def test_commands_on_this_computer(self):
        doc = dict(state_dir=str(self.state), hub=dict(host="box", listen="0.0.0.0:9000", work="~/w"), code_exclude=["^data/", 5], defaults=dict(policy_profile="warn", gates="mine:A, mine:B"))
        dry = render.render_cluster(doc, dry_run=True)
        self.assertEqual((dry["dry_run"], dry["written"], dry["warnings"], self.state.exists()), (True, [], [], False))
        made = render.render_cluster(doc)
        self.assertEqual([Path(name).name for name in made["written"]], ["cluster.json", "policy.json", "dashboard.config.json", "hub.json", "agent-box.json", "env.sh", "xctl.json"])
        self.assertEqual({**dry, "written": made["written"], "dry_run": False}, made)
        files = self.read()
        self.assertEqual(files["cluster"], doc)
        self.assertEqual(files["policy"], dict(revision=1, gpu_access={}, line_weights={"default": 1.0}, machines=dict(box=dict(label="box", mode="balanced", own_whole=True))))
        self.assertEqual(files["xctl"], dict(
            hub="http://127.0.0.1:9000", id="admin", key_file=f"{self.state}/keys/admin.key", state_dir=str(self.state), cluster_config=f"{self.state}/cluster.json", panel_port=8791,
            work=os.path.expanduser("~/w"), code_exclude=["^data/", "5"]))
        shell = subprocess.run(["sh", "-c", f'. "{self.state}/env.sh"; env'], capture_output=True, text=True, env={"PATH": os.environ["PATH"]}).stdout.splitlines()
        self.assertEqual({line for line in shell if line.startswith("XK_")}, {
            f"XK_STATE_DIR={self.state}", f"XK_CLUSTER_CONFIG={self.state}/cluster.json", "XK_HUB=http://127.0.0.1:9000", f"XK_KEY_FILE={self.state}/keys/admin.key", "XK_POLICY_PROFILE=warn",
            "XK_PERF_GATE_MODE=warn", "XK_PIN_GATE_MODE=warn"})

    def test_rules_and_dashboard(self):
        self.state.mkdir()
        (self.state / "policy.json").write_text(json.dumps(dict(
            revision=7, gpu_access=dict(gpu01={"0": {"state": "lent"}}), line_weights=dict(nlp=3), machines=dict(gpu01=dict(label="Mine", own_whole=True), gone=dict(label="Gone")))))
        nodes = dict(box=dict(cpu=8, ram_gib=31.6), gpu01=dict(ssh="gpu01", baseline_cards=2, gpus={"0": GPU, "1": GPU}), old=dict(ssh="old", retired=True, label="Old box", mode="manual", gpu_name="A100-SXM4-80GB",
                                                                                                                       gpus={"0": 20}, gpu_total_gib=80))
        files = self.render(hub=dict(host="box"), nodes=nodes, lines={"nlp": 1, "my-line": 2}, line_names={"nlp": "Language"}, line_prefixes={"bert-": "NLP"})
        self.assertEqual(files["policy"], dict(
            revision=7, gpu_access=dict(gpu01={"0": {"state": "lent"}}), line_weights={"nlp": 3, "my-line": 2},
            machines=dict(gpu01=dict(label="Mine", own_whole=True, mode="balanced", base_cards=2), gone=dict(label="Gone"), box=dict(label="box", mode="balanced", own_whole=True),
                          old=dict(label="Old box", mode="manual", own_whole=False))))
        shown = files["dashboard.config"]
        self.assertEqual((shown["order"], shown["roles"]), (["box", "gpu01"], {"local": "box"}))
        self.assertEqual([(line["id"], line["name"], line["prefixes"]) for line in shown["lines"]], [("nlp", "Language", ["bert-"]), ("my-line", "My Line", []), ("other", "Other", [])])
        self.assertEqual(shown["machines"], dict(
            box=dict(name="box", subtitle="CPU only \u00b7 8 cores \u00b7 32 GB RAM", own_whole=True), gpu01=dict(name="Mine", subtitle="2\u00d7 RTX 4090 24G", own_whole=True),
            old=dict(name="Old box", subtitle="1\u00d7 A100 80G", own_whole=False)))

    def test_rules_that_cannot_be_read_are_not_replaced(self):
        self.state.mkdir()
        policy = self.state / "policy.json"
        for text, why in (('{"gpu_access": {},}', "Expecting property name"), ("[]", "it has to begin with { and end with }")):
            policy.write_text(text)
            with self.assertRaisesRegex(cluster_json.ClusterConfigError, f"Cannot read {policy}: {why}.* It says which GPUs are lent, so x-sched does not replace it"):
                self.render(hub=dict(host="box"))
            self.assertEqual(([path.name for path in self.state.iterdir()], policy.read_text()), (["policy.json"], text))
        path = self.state / "cluster.json"
        cluster_json.replace_json(path, dict(state_dir=str(self.state), hub=dict(host="box"), nodes=dict(box={}, gpu01=dict(ssh="gpu01"))))
        before = path.read_text()
        for change in (lambda: add_node("gpu02", config_path=path, probe=False, ssh_bin="/bin/false"), lambda: remove_node("gpu01", config_path=path, ssh_bin="/bin/false")):
            with mock.patch.object(remote_agent, "stop_remote_agent", side_effect=AssertionError("too early")), self.assertRaisesRegex(cluster_json.ClusterConfigError, "Cannot read"):
                change()
            self.assertEqual(path.read_text(), before, "nothing has changed yet")

    def test_a_node_that_is_added_keeps_the_ssh_program(self):
        path = self.state / "cluster.json"
        cluster_json.replace_json(path, dict(state_dir=str(self.state), hub=dict(host="box"), nodes=dict(box={})))
        add_node("gpu01", config_path=path, probe=False, deploy=False, ssh_bin="/opt/ssh")
        self.assertIn("--ssh-bin /opt/ssh", self.read()["hub"]["revive"]["gpu01"])


if __name__ == "__main__":
    unittest.main()
