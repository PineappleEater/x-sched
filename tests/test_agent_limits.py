"""When a node takes no more jobs."""
import io
import json
import os
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from support.agents import bare_agent
from support.home import new_folder

from x_sched import cli
from x_sched.client import user_errors
from x_sched.cluster import cluster_json, render
from x_sched.kernel import agent as A, hub_why
from x_sched.kernel.agent import Agent


def make_agent(**cfg) -> Agent:
    a = bare_agent(
        cfg=dict(slot_mode="shared", **cfg), jobs={}, gs={}, root="/nowhere", nvml_mismatch=None, memrow=None, io_health=None,
        gpus={i: dict(tier="24g", total_gib=24.0, limit_gib=24.0) for i in ("0", "1")},
    )
    return a


class DiskTests(unittest.TestCase):
    def test_settings_reach_the_agent(self):
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / "state"
            nodes = dict(box=dict(work=f"{td}/work", disk_floor_gib=7, disk_floors_gib={"/data": "50"}), gpu01=dict(ssh="gpu01"))
            render.render_cluster(dict(state_dir=str(state), hub=dict(host="box", listen="127.0.0.1:1"), nodes=nodes))
            box, gpu01 = (json.loads((state / f"agent-{h}.json").read_text()) for h in ("box", "gpu01"))
        self.assertEqual((box["disk_path"], box["disk_min_gb"], box["extra_disk_floors"]), (f"{td}/work", 7.0, {"/data": 50}))
        self.assertEqual((gpu01["disk_path"], gpu01["disk_min_gb"]), ("~/workspace", 1.0))

    def test_a_node_that_is_hot_or_short_of_memory(self):
        a = make_agent(hot_c=83, mem_min_avail_gb=8)
        for gpus, free, expected in (({}, 8.0, ""), ({"0": 60.0, "1": 82.9}, 9.5, ""), ({"0": 60.0, "1": 83.0}, 9.5, "hot:a GPU has 83 \u00b0C, and the limit is 83 \u00b0C"),
                                     ({"0": 90.0}, 7.94, "mem_low:7.9 GiB of memory are free, and 8 GiB have to stay free")):
            a.gs, a.memrow = {i: dict(temp=t) for i, t in gpus.items()}, dict(avail_gib=free)
            self.assertEqual(a.pause_reason(), expected)
        a.memrow = None
        self.assertEqual(a.pause_reason()[:4], "hot:", "it has not measured the memory yet")

    def test_a_disk_that_is_nearly_full(self):
        free = {os.path.expanduser("~/work"): 9.0, "/data": 60.0}
        a = make_agent(disk_path="~/work", disk_min_gb=7.0, extra_disk_floors={"/data": 50})
        def usage(path):
            if path not in free:
                raise FileNotFoundError(2, "No such file or directory")
            return types.SimpleNamespace(free=free[path] * 2**30)
        def said():
            why = a.pause_reason()
            return why and early(why)
        early = lambda why: hub_why._paused(types.SimpleNamespace(hosts=dict(a=dict(last=1000, hb={}, pause_reason=why))), "a", 1000, 60)
        self.assertEqual([early(x) for x in ("disk_err", "disk_err:/data", "disk_low:/data")],
                         ["paused: its disk cannot be read", "paused: /data cannot be read", "paused: /data is nearly full"], "agents up to 3.4.1")
        with mock.patch.object(A.shutil, "disk_usage", side_effect=usage), mock.patch.object(A.os.path, "exists", side_effect=free.__contains__):
            self.assertFalse(said())
            free["/data"] = 49.94
            self.assertEqual(said(), "paused: /data has 49.9 GiB free, and 50 GiB have to stay free")
            free[os.path.expanduser("~/work")] = 6.5
            self.assertEqual(said(), "paused: ~/work has 6.5 GiB free, and 7 GiB have to stay free")
            free["/data"] = 60.0
            del free[os.path.expanduser("~/work")]
            self.assertEqual(said(), "paused: ~/work cannot be read: No such file or directory")
            a.work = os.path.expanduser("~/work")
            self.assertFalse(said(), "the workspace is made again when a job needs it")
            free.clear()
            self.assertEqual(said(), "paused: /data cannot be read: No such file or directory")


class MistakeTests(unittest.TestCase):
    """What people write into cluster.json by hand."""

    def setUp(self):
        td = new_folder(self)
        self.path = Path(td) / "cluster.json"

    def up(self, text: str, *command: str) -> str:
        self.path.write_text(text)
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = user_errors.run_guarded(cli.main, [*(command or ("up", "--dry-run")), str(self.path)], wants_json=lambda argv: False)
        return out.getvalue().strip() if code else ""

    def node(self, **settings) -> str:
        return json.dumps(dict(state_dir=str(self.path.parent / "state"), hub=dict(host="box", listen="127.0.0.1:1"), nodes=dict(box={}, gpu01=dict(ssh="gpu01", **settings))))

    def test_a_comma_too_many(self):
        for command in (("up", "--dry-run"), ("node", "add", "gpu01", "--no-deploy", "--config"), ("node", "rm", "gpu01", "--config"), ("down",)):
            self.assertIn(f"{self.path} is not valid JSON: ", self.up('{"nodes": {},}', *command), command)
        self.assertIn("has to begin with { and end with }", self.up("[]"))

    def test_settings_of_a_node(self):
        number = "In cluster.json, {} of node gpu01 has to be a number, not {}".format
        for settings, said in ((dict(mem_floor_gib="4GB"), number("mem_floor_gib", '"4GB"')), (dict(cpu=[8]), number("cpu", "[8]")),
                               (dict(disk_floors_gib={"/a": 5, "/data": "50GB"}), number('disk_floors_gib "/data"', '"50GB"')),
                               (dict(gpus={"0": dict(total_gib=24, limit_gib="20GB")}), number("limit_gib of GPU 0", '"20GB"')), (dict(gpus={"0": "x"}), number("GPU 0", '"x"')),
                               (dict(disk_floors_gib=50), 'In cluster.json, disk_floors_gib of node gpu01 has to be like {"/data": 50}, not 50'),
                               (dict(disk_floor_gib="7", cpu="", tunnel_port=None, disk_floors_gib={"/data": "50", "/b": None}, gpus={"0": 20, "1": dict(limit_gib=8)}), "")):
            self.assertEqual(self.up(self.node(**settings)), said)
        for settings, said in ((dict(shared_pools="nas"), 'shared_pools of node gpu01 has to be like ["nas"], not "nas"'), (dict(env=["A=1"]), 'env of node gpu01 has to be like {"HF_HOME": "/data/hf"}, not ["A=1"]'),
                               (dict(extra_path="~/bin"), 'extra_path of node gpu01 has to be like ["~/.local/bin"], not "~/bin"'), (dict(gpus=[20]), 'gpus of node gpu01 has to be like {"0": {"limit_gib": 22}}, not [20]')):
            self.assertEqual(self.up(self.node(**settings)), f"In cluster.json, {said}")
        self.assertEqual(self.up(self.node(cpu="3.5", mem_floor_gib=None, disk_floor_gib=None)), "")

    def test_settings_of_the_cluster(self):
        for doc, said in ((dict(nodes=dict(gpu01="me@gpu01")), 'node gpu01 has to be like {"ssh": "gpu01"}, not "me@gpu01"'), (dict(nodes=["gpu01"]), 'nodes has to be like {"gpu01": {"ssh": "gpu01"}}, not ["gpu01"]'),
                          (dict(gates=5), 'gates has to be like ["my_gate"], not 5'), (dict(defaults=dict(gates={"a": 1})), 'gates of defaults has to be like ["my_gate"], not {"a": 1}'),
                          (dict(relay=dict(local_pools="pool:nas")), 'local_pools of relay has to be like ["pool:local"], not "pool:nas"'),
                          (dict(ssh_aliases=["gpu01"]), 'ssh_aliases has to be like {"gpu01": "me@gpu01"}, not ["gpu01"]'), (dict(hub=dict(panel_port="auto")), 'hub.panel_port has to be a number, not "auto"'),
                          (dict(code_exclude=["^data/", "*.ckpt"]), 'code_exclude has to be a list of regular expressions (nothing to repeat at position 0), not "*.ckpt"')):
            for command in ((), ("node", "add", "gpu02", "--no-probe", "--no-deploy", "--config")):
                self.assertEqual(self.up(json.dumps(dict(state_dir=str(self.path.parent / "state"), **doc)), *command), f"In cluster.json, {said}")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path], "nothing was written")

    def test_ssh_names_that_are_no_table(self):
        with mock.patch.dict(os.environ, XK_SSH_ALIASES="5"):
            self.assertEqual(cluster_json.ssh_aliases(dict(nodes=dict(gpu01=dict(ssh="me@gpu01"), box=dict(ssh="")), ssh_aliases=["gpu01"])), dict(gpu01="me@gpu01", box=None))

    def test_an_agent_goes_on(self):
        for least in ("50GB", None):
            why = make_agent(extra_disk_floors={"/": least}).pause_reason()
            self.assertEqual(why, f"disk_err:the limit for / is not a number: {least!r}")
