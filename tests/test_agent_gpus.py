"""What a node says about its GPUs."""
import json
import os
import subprocess
import time
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import patch

from support.agents import bare_agent
from support.home import new_folder
from support.hubs import HubCase, new_hub
from support.proc import Machine

from x_sched.client import job_report
from x_sched.cluster import hardware
from x_sched.kernel import agent, agent as A, colab_sessions, hub_why, schema
from x_sched.kernel.agent import Agent


def make_agent(**cfg) -> Agent:
    a = bare_agent(
        cfg={"slot_mode": "shared", **cfg}, jobs={}, gs={}, root="/nowhere", nvml_mismatch=None,
        gpus={i: dict(tier="24g", total_gib=24.0, limit_gib=24.0) for i in ("0", "1")},
    )
    return a


class GpuTests(unittest.TestCase):
    def sample(self, gpus: str, apps: str = "", jobs: dict | None = None) -> dict:
        a = make_agent(gpu_source="nvidia-smi:/opt/smi")
        a.jobs = jobs or {}
        answer = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, apps if "compute-apps" in cmd[1] else gpus, "")
        with mock.patch.object(A.subprocess, "run", side_effect=answer), mock.patch.object(a, "_resolve_job_pid", side_effect=lambda pid, own: pid):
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


    def test_who_uses_a_gpu(self):
        """This user, a job, somebody else, and a process that has ended. Linux cuts a long name, also in the middle of a letter."""
        machine, me = Machine(new_folder(self)), os.getuid()
        for pid in (10, 11, 12):
            machine.process(pid)
        Path(machine.proc, "12", "comm").write_bytes("x\u8bad\u7ec3\u8bad\u7ec3\u8bad".encode()[:15] + b"\n")
        a = bare_agent(cfg=dict(gpu_source="nvidia-smi:/opt/smi"), proc=machine.proc, root="/nowhere", jobs={"t~1": dict(pid=11, name="t~1")})
        apps = "GPU-a, 10, 100\nGPU-a, 11, 200\nGPU-a, 12, 300\nGPU-a, 13, 400\nGPU-b, 10, [N/A]\nGPU-c, 10, 5\n"
        with mock.patch.object(A.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, apps)), \
                mock.patch.object(A, "_proc_uid", lambda pid, proc: {10: me, 11: me, 12: 0}.get(pid)):
            found = a._gproc({"GPU-a": "0", "GPU-b": "1"})
        others = [dict(user="root", pid=12, mib=300.0, comm="x\u8bad\u7ec3\u8bad\u7ec3\ufffd"), dict(user="?", pid=13, mib=400.0, comm="?")]
        self.assertEqual(found, {"0": dict(own_mib=300.0, other_mib=700.0, own_n=2, other_n=2, exact=True, other_procs=others, jobs_mib={"t~1": 200.0}),
                                 "1": dict(own_mib=0.0, other_mib=0.0, own_n=0, other_n=0, exact=True, other_procs=[], jobs_mib={})})


class StatusFileTests(unittest.TestCase):
    """GPUs whose readings another program writes to a file."""

    def setUp(self):
        self.file = Path(new_folder(self)) / "gpus.json"

    def read(self, doc, **cfg):
        self.file.write_text(json.dumps(doc))
        a = make_agent(**(cfg or dict(gpu_source=f"statusfile:{self.file}")))
        a.sample(time.time())
        return a

    def test_readings(self):
        gpu = {"mem_used_mib": 2048, "util_pct": 35}
        a = self.read({"ts": time.time(), "gpus": {"0": dict(gpu, external_mib=512), "1": gpu}})
        self.assertEqual(a.gs, {"0": dict(used=2.0, util=35.0, temp=0.0, ext=0.5), "1": dict(used=2.0, util=35.0, temp=0.0, ext=None)})
        self.assertIsNone(self.read({"ts": time.time() - 200, "gpus": {"0": gpu}}).gs, "too old")
        self.assertIsNone(self.read({"ts": time.time(), "ok": False, "gpus": {"0": gpu}}).gs)

    def test_something_else_in_the_file(self):
        """The node goes on without the readings. An exception would also keep it from watching the memory."""
        no_readings = ([1], {"0": 5}, {"0": {"mem_used_mib": "x", "util_pct": 1}})
        for doc in ([1], "x", 5, {"ts": "now"}, *({"ts": time.time(), "gpus": gpus} for gpus in no_readings)):
            with self.subTest(doc):
                self.assertIsNone(self.read(doc).gs)
                self.assertEqual(self.read(doc, telemetry_statusfile=str(self.file)).gs, {})

    def test_gpus_that_are_started_for_a_job(self):
        """On a node in the mode `reserve`, `gpus_file` has those that are up."""
        (self.file.parent / "up.json").write_text('{"1": 20}')
        readings = {"ts": time.time(), "gpus": {"1": {"mem_used_mib": 1024, "mem_total_mib": 23040, "util_pct": 7}}}
        with mock.patch.dict(os.environ, HOME=str(self.file.parent)):
            a = self.read(readings, slot_mode="reserve", gpu_source="", gpus_file="~/up.json", telemetry_statusfile="~/gpus.json")
            self.assertEqual({i: (card["state"], card["limit_gib"]) for i, card in a.cards().items()}, {"0": ("acquirable", 24), "1": ("up", 20)})
            self.assertEqual(a._gpu_basic()[0], [dict(i="1", used=1024, total=23040, util=7, temp=0, name="GPU", stale=False)])


class GpuReportTests(unittest.TestCase):
    """What the agent and the Hub say about GPUs and nodes that take no jobs."""

    def setUp(self):
        td = new_folder(self)
        self.hub, self.now = new_hub(td), time.time()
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
        helps = {t: [r["host"] for r in hub_why.why(self.hub, t)["hosts"] if r.get("owned_helps")] for t in self.hub.tasks}
        self.assertEqual(helps, {"t12-1": ["a"], "t12-2": ["a"], "t18-1": ["a"], "t18-2": [], "t20-1": []})
        self.hub.policy = {"gpu_access": {"a": {"1": {"state": "off"}}}}
        self.hub.round(self.now)
        self.assertFalse(hub_why.why(self.hub, "t18-1")["hosts"][0]["owned_helps"])

    def test_why_says_what_is_wrong_with_each_gpu(self):
        self.poll("a", {}, dict(limit_gib=10, cap_gib=10), dict(state="absent", why="others use 9 of its 24 GiB"), dict(limit_gib=5))
        self.poll("b", {}, age=300)
        self.hub.policy = {"gpu_access": {"a": {"0": {"state": "off"}}}}
        self.hub.op_submit([dict(name="t", script="true", header=dict(gpu_gib=12))], self.now)
        self.hub.round(self.now)
        a, b = hub_why.why(self.hub, "t")["hosts"]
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
            return hub_why._paused(hub, "gpu01", 1000, 60)
        self.assertEqual(why(age=70), "has not reported for 70 s. If the machine is on, `x-sched up` connects it again")
        self.assertIn("for 5 min", why(age=300))
        self.assertIn("for 3 h", why(age=10800))
        self.assertEqual(why(hb=dict(mem=dict(avail_gib=1.2, floor_gib=2.4))), "has 1.2 GiB of free memory. It starts jobs only above 2.4 GiB (mem_floor_gib in cluster.json)")
        self.assertEqual([why(pause_reason=r) for r in ("disk_low", "disk_low:/data", "pause_file", "hot", "slow_storage:/nas is too slow")],
                         ["paused: its disk is nearly full", "paused: /data is nearly full", "paused by a PAUSE file", "paused: hot", "paused: /nas is too slow"])
        self.assertIn("storage", why(shared_io_pause=dict(path="/nas")))


def _stub_agent(*, allow_fallback=False):
    a = bare_agent(host='h200-node')
    cfg = {'host': 'h200-node', 'pool': 'pool:h200', 'gpu_source': 'nvidia-smi:/usr/bin/nvidia-smi', 'slot_mode': 'reserve'}
    if allow_fallback:
        cfg['allow_nvml_mismatch_fallback'] = True
    a.cfg = cfg
    a.gpus = {
        '0': {'limit_gib': 136.0, 'total_gib': 141.0, 'tier': '141g'},
        '1': {'limit_gib': 136.0, 'total_gib': 141.0, 'tier': '141g'},
    }
    a.jobs = {}
    a.waiting = {}
    a.seq = 0
    a.caps = []
    a.sha = 'test-sha'
    a.work = '/tmp'
    a.gs = None
    a.host_load1m = 1.0
    a.cpu_view = (10.0, 64.0)
    a.d_zombies = []
    a._disk_write_err = None
    a.io_health = None
    a.memrow = None
    a.pause_reason = lambda: ''
    a.paused = lambda: False
    a._pol = lambda k, d=None: d
    a.cu_gate = lambda idx: True
    return a


class DriverTests(unittest.TestCase):
    def test_nvml_mismatch_defaults_to_fail_closed_down_with_heartbeat_flag(self):
        """By default, NVML mismatch must mark GPUs down (prevents vLLM pynvml crashes) and surface nvml_mismatch."""
        a = _stub_agent(allow_fallback=False)
        bad = subprocess.CompletedProcess(
            ['nvidia-smi'], 18,
            stdout='Failed to initialize NVML: Driver/library version mismatch\nNVML library version: 580.196\n',
            stderr='',
        )
        with patch.object(subprocess, 'run', return_value=bad), patch.object(A, '_probe_gpus_via_libcuda') as mocked:
            self.assertIsNone(a.gpu_state())
            mocked.assert_not_called()
            self.assertIn('Driver/library version mismatch', a.nvml_mismatch)
            a.gs = None
            cards = a.cards()
            self.assertEqual(cards['0']['state'], 'down')
            self.assertEqual(cards['1']['state'], 'down')
            hb = a.heartbeat()
            self.assertIn('nvml_mismatch', hb)

    def test_nvml_mismatch_opt_in_fallback_uses_libcuda_and_marks_cards_up(self):
        a = _stub_agent(allow_fallback=True)
        bad = subprocess.CompletedProcess(
            ['nvidia-smi'], 18,
            stdout='Failed to initialize NVML: Driver/library version mismatch\nNVML library version: 580.196\n',
            stderr='',
        )
        fake_raw = {
            '0': {'total_mib': 143155.2, 'used_mib': 64184.3, 'free_mib': 78970.9, 'name': 'NVIDIA H200'},
            '1': {'total_mib': 143155.2, 'used_mib': 43560.9, 'free_mib': 99594.3, 'name': 'NVIDIA H200'},
        }
        with patch.object(subprocess, 'run', return_value=bad), patch.object(A, '_probe_gpus_via_libcuda', return_value=fake_raw):
            gs = a.gpu_state()
            self.assertIsNotNone(gs)
            self.assertEqual(set(gs.keys()), {'0', '1'})
            self.assertAlmostEqual(gs['0']['free'], 78970.9 / 1024.0, places=2)
            self.assertEqual(gs['0']['nvml_fallback'], 'libcuda')
            a.gs = gs
            cards = a.cards()
            self.assertEqual(cards['0']['state'], 'up')
            self.assertEqual(cards['1']['state'], 'up')
            rows, uu = a._gpu_basic()
            self.assertEqual(len(rows), 2)
            self.assertEqual(uu, {})

    def test_non_mismatch_nvidia_smi_error_stays_fail_closed(self):
        a = _stub_agent(allow_fallback=True)
        err = subprocess.CompletedProcess(['nvidia-smi'], 9, stdout='', stderr='Unable to determine the device handle: GPU is lost')
        with patch.object(subprocess, 'run', return_value=err), patch.object(A, '_probe_gpus_via_libcuda') as mocked:
            self.assertIsNone(a.gpu_state())
            mocked.assert_not_called()
            self.assertIsNone(getattr(a, 'nvml_mismatch', None))

    def test_nvml_mismatch_when_libcuda_also_fails_stays_fail_closed(self):
        a = _stub_agent(allow_fallback=True)
        bad = subprocess.CompletedProcess(['nvidia-smi'], 18, stdout='Failed to initialize NVML: Driver/library version mismatch', stderr='')
        with patch.object(subprocess, 'run', return_value=bad), patch.object(A, '_probe_gpus_via_libcuda', return_value=None):
            self.assertIsNone(a.gpu_state())


class ColabTests(HubCase):
    def test_the_gpu_of_a_colab_session_is_shown(self):
        with mock.patch.object(colab_sessions, 'STATE', Path(self.td)):
            colab_sessions.write_gpu_status({'0': dict(stage='up', gpu='L4')}, hb_idx='0', hb=dict(util_pct=74.0, memory_used_gib=6.0, total_memory_gib=22.5))
        agent = bare_agent(cfg=dict(telemetry_statusfile=os.path.join(self.td, 'gpu-status.json'), gpu_source=''))
        gpu, = agent._gpu_basic()[0]
        self.assertEqual((gpu['i'], gpu['name'], gpu['util'], gpu['used']), ('0', 'Colab-L4', 74.0, 6144.0))
