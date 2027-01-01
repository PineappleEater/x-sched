"""What an agent reads from a machine before it starts jobs: free disk space, and GPUs that do not answer every question."""
from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from x_sched import cli
from x_sched.client import user_errors
from x_sched.cluster import render
from x_sched.kernel import agent, hub_http


def make_agent(**cfg) -> agent.Agent:
    a = agent.Agent.__new__(agent.Agent)
    a.cfg, a.jobs, a.gs, a.root, a.nvml_mismatch = dict(slot_mode="shared", **cfg), {}, {}, "/nowhere", None
    a.gpus = {i: dict(tier="24g", total_gib=24.0, limit_gib=24.0) for i in ("0", "1")}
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
        early = lambda why: hub_http._paused(types.SimpleNamespace(hosts=dict(a=dict(last=1000, hb={}, pause_reason=why))), "a", 1000, 60)
        self.assertEqual([early(x) for x in ("disk_err", "disk_err:/data", "disk_low:/data")],
                         ["paused: its disk cannot be read", "paused: /data cannot be read", "paused: /data is nearly full"], "agents up to 3.4.1")
        with mock.patch.object(agent.shutil, "disk_usage", side_effect=usage), mock.patch.object(agent.os.path, "exists", side_effect=free.__contains__):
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
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = Path(td.name) / "cluster.json"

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
        self.assertEqual(self.up(json.dumps(dict(nodes=dict(gpu01="me@gpu01")))), 'In cluster.json, node gpu01 has to be like {"ssh": "gpu01"}, not "me@gpu01"')

    def test_an_agent_goes_on(self):
        for least in ("50GB", None):
            why = make_agent(extra_disk_floors={"/": least}).pause_reason()
            self.assertEqual(why, f"disk_err:the limit for / is not a number: {least!r}")


class GpuTests(unittest.TestCase):
    def sample(self, gpus: str, apps: str = "", jobs: dict | None = None) -> dict:
        a = make_agent(gpu_source="nvidia-smi:/opt/smi")
        a.jobs = jobs or {}
        answer = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, apps if "compute-apps" in cmd[1] else gpus, "")
        with mock.patch.object(agent.subprocess, "run", side_effect=answer), mock.patch.object(a, "_resolve_job_pid", side_effect=lambda pid, own: pid):
            a.gs = a.gpu_state()
        a._ext_hist, a._util_hist = {}, {}
        self.state = a.gs
        return {i: (c["state"], c.get("why"), c.get("external_gib")) for i, c in a.cards(now=1000.0).items()}

    def test_one_gpu_has_failed(self):
        bad = "[Unknown Error]"
        cards = self.sample(f"Warning: infoROM is corrupted at gpu 0000:02:00.0\n0, 512, 5, 40, GPU-a\n1, {bad}, {bad}, {bad}, GPU-b\n")
        self.assertEqual(cards["0"], ("up", None, 0.0))
        self.assertEqual(cards["1"][0], "down")
        self.sample(f"0, {bad}, {bad}, {bad}, GPU-a\n")
        self.assertIsNone(self.state, "nothing is known about any of them")

    def test_a_gpu_without_utilization(self):
        cards = self.sample("0, 512, [N/A], [Not Supported], GPU-a\n1, 512, 90, 40, GPU-b\n")
        self.assertEqual((cards["0"][0], cards["1"][0]), ("up", "absent"))

    def test_memory_of_processes_is_not_known(self):
        """As in WSL. What the jobs of x-sched do not use counts as used by others."""
        gpus = "0, 3072, 5, 40, GPU-a\n1, 512, 5, 40, GPU-b\n"
        self.assertEqual(self.sample(gpus, "GPU-a, 7, [N/A]\nGPU-b, 8, 512\n"),
                         {"0": ("absent", "others use 3.0 of its 24 GiB, and a shared node gives jobs a GPU only below 2 GiB", 3.0), "1": ("up", None, 0.5)})
        job = dict(pid=7, gpu="0", gpus=None, vram_gib=2.5, gpu_gib=2.0)
        cards = self.sample(gpus, "GPU-a, 7, [N/A]\nGPU-a, 9, 100\n", {"t~1": job})
        self.assertEqual((cards["0"][0], cards["0"][2]), ("up", 0.5))
        self.assertEqual((self.state["0"]["own_procs"], "own" in self.state["0"], self.state["1"]["own"]), ({7: 1}, False, {}))


if __name__ == "__main__":
    unittest.main()
