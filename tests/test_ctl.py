"""`x-sched ctl`, for those who look after a cluster."""
import hashlib
import json

from support.cluster import StateCase, run_cli
from support.hubs import add_host, run_att
from support.wait import wait_until

from x_sched.client import hub_api


class CtlTests(StateCase):
    def setUp(self):
        super().setUp()
        self.init()
        self.hub = self.start_hub(pools_of_host={"devbox": "pool:local", "gpu01": "pool:lab"})
        for name, pool in self.hub.pool_of.items():
            self.hub.call(add_host, self.hub, name, pool, self.now(), {"0": 24.0, "1": 24.0})

    def now(self):
        return hub_api.get("/v1/attempts?since=inf")["now"]

    def ctl(self, *args):
        """What a command prints."""
        code, out, err = run_cli(["ctl", *args])
        self.assertFalse(code, err)
        return out

    def refused(self, *args):
        """What a command says that cannot be carried out."""
        with self.assertRaises(SystemExit) as caught:
            run_cli(["ctl", *args])
        return str(caught.exception)

    def submit(self, *names, **header):
        job = dict(script="#!/bin/bash\ntrue\n", header=dict(line="vision", gpu_gib=8, pools=["pool:lab"], pin_reason="sealed_data: a test", **header))
        self.assertEqual(hub_api.post("/v1/submit", dict(tasks=[dict(job, name=name) for name in names]))["accepted"], list(names))

    def test_the_queue(self):
        self.submit("train-s0", "train-s1", priority=5, est_h=2)
        self.submit("evaluate", after=["train-s0"], priority=7)
        wait_until(lambda: hub_api.get("/v1/snapshot")["tasks"]["train-s1"]["state"] == "running")
        self.assertEqual([line.split()[0:2] + line.split()[-1:] for line in self.ctl("list", "--line", "vision").splitlines()],
                         [[state, priority, name] for state, priority, name in (("running", "p5", "train-s0"), ("running", "p5", "train-s1"), ("pending", "p7", "evaluate"))])
        self.assertEqual(self.ctl("list", "--state", "done"), "")
        self.assertEqual(json.loads(self.ctl("set-priority", "evaluate", "1"))["priority"], 1)
        self.assertEqual(json.loads(self.ctl("list", "--json"))["evaluate"]["priority"], 1)
        self.assertEqual(json.loads(self.ctl("migrate", "evaluate", "nobody", "--to", "devbox")),
                         {"evaluate": ["pool:lab", "pool:local"], "nobody": "error: No job named nobody. List jobs with: x-sched ps --all"})
        self.assertRegex(self.ctl("eta", "train"), r"(?m)^train +vision +pend +\d run +\d +par +\d x \d waves x 2\.00h \(unmeasured \(est_s\)\)")

    def test_jobs_that_depend_on_a_failed_one_run_again_with_it(self):
        self.submit("train")
        self.submit("evaluate", after=["train"])
        self.submit("compare", after=["evaluate"])
        self.hub.call(self.hub.finish_task, self.hub.tasks["train"], "failed", self.now())
        wait_until(lambda: {task["state"] for task in hub_api.get("/v1/snapshot")["tasks"].values()} == {"failed"})
        self.assertEqual([(answer["task"], answer["state"]) for answer in json.loads(self.ctl("retry", "train", "--cascade"))],
                         [("train", "pending"), ("evaluate", "pending"), ("compare", "pending")])

    def test_who_may_use_a_gpu(self):
        self.ctl("gpu-access", "gpu01", "1", "lent", "--note", "for a colleague")
        self.assertIn("A limit needs --owner, --reason and --expires", self.refused("max-cards", "gpu01", "1", "--reason", "others need it, too"))
        self.ctl("max-cards", "gpu01", "1", "--owner", "me", "--reason", "others need it, too", "--expires", "2099-01-01T00:00:00+00:00")
        policy = hub_api.get("/v1/policy")
        access = policy["gpu_access"]["gpu01"]["1"]
        self.assertEqual((access["state"], access["note"]), ("lent", "for a colleague"))
        self.assertEqual(policy["machines"]["gpu01"]["max_cards"], 1)
        self.ctl("max-cards", "gpu01", "none")
        self.assertIsNone(hub_api.get("/v1/policy")["machines"]["gpu01"].get("max_cards"))

    def test_a_file_with_jobs(self):
        plan = self.tmp / "plan.json"
        plan.write_text(json.dumps(dict(line="vision", defaults=dict(gpu_gib=8), jobs=[dict(name_tpl="fold-{fold}", expand_folds=[0, 1], cmd="true")])))
        self.assertEqual(json.loads(self.ctl("plan", "validate", str(plan)))["jobs"], ["fold-0", "fold-1"])
        self.assertEqual(self.hub.tasks, {})
        self.ctl("plan", str(plan))
        self.assertEqual(sorted(self.hub.tasks), ["fold-0", "fold-1"])
        self.assertEqual(len(self.ctl("plan").splitlines()), 2, "without a file it shows what waits")
        plan.write_text("{")
        self.assertRegex(self.refused("plan", str(plan)), "^plan: Expecting property name")

    def test_where_data_is(self):
        folder = self.tmp / "images"
        folder.mkdir()
        (folder / "a.png").write_bytes(b"1234")
        known = json.loads(self.ctl("stage", "register", "images", str(folder), "--pool", "pool:lab"))
        self.assertEqual((known["id"], known["bytes"], len(known["sha256"])), ("images", 4, len(hashlib.sha256().hexdigest())))
        for to in ("devbox", "pool:local"):
            self.assertEqual(json.loads(self.ctl("stage", "copy", "images", "--to", to))["to_pool"], "pool:local")
        for name, pool, cards, ago in (("gpu02", "pool:big", {"0": 24.0}, 0), ("cpu01", "pool:cpu", {}, 0), ("gone", "pool:gone", {"0": 24.0}, 3600)):
            self.hub.call(add_host, self.hub, name, pool, self.now() - ago, cards)
        wait_until(lambda: "gone" in hub_api.get("/v1/snapshot")["hosts"])
        self.assertEqual(json.loads(self.ctl("stage", "copy", "images", "--to", "all"))["targets"], ["pool:big", "pool:cpu", "pool:local"], "where it is not yet")
        code, _, said = run_cli(["ctl", "stage", "copy", "nothing", "--to", "all"])
        self.assertEqual((code, "artifact 'nothing' is not registered" in said), (1, True), said)
        for gpu in ("devbox/0", "devbox/1"):
            self.hub.call(self.hub.slots.pop, gpu)
        wait_until(lambda: "devbox/0" not in hub_api.get("/v1/snapshot")["slots"])
        self.assertEqual(json.loads(self.ctl("stage", "copy", "images", "--to", "all"))["targets"], ["pool:big", "pool:cpu"], "the machine of the Hub has no GPU")
        self.assertEqual(json.loads(self.ctl("stage", "unregister", "images")), dict(unregistered="images", pools=["pool:lab"], remaining=[]))

    def test_a_receipt_from_a_job_that_was_measured(self):
        self.submit("probe")
        self.hub.call(run_att, self.hub, self.hub.tasks["probe"], "gpu01/0", self.now(), None, dict(gpu_busy_ratio=0.91, window_s=120, vram_peak_gib=9.5))
        said = self.ctl("receipt", "probe", "--out", str(self.tmp / "receipts" / "probe.txt"))
        self.assertRegex(said, r"^wrote .*probe\.txt \(recommended --gpu-gib \d+")
        self.assertIn("0.91", (self.tmp / "receipts" / "probe.txt").read_text())
