"""The gates are asked before a job is sent, whoever sends it: `x-sched run`, an agent, `xctl submit` or a plan."""
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from support.cluster import run_cli
from support.home import (
    new_folder,
    setUpModule,  # noqa: F401
)

from x_sched import cli, mcp_server
from x_sched.client import checks, hub_api, job_spec
from x_sched.cluster import cluster_json
from x_sched.gates import registry
from x_sched.gates.registry import GateResult
from x_sched.kernel import schema, xctl

NO_KIND = "missing `# kind=`"
KIND = {"kind": "cpu", "workers": "auto"}                # what the performance gate wants to know about a job without a GPU
AS_OPTIONS = ["--header", "kind=cpu", "--header", "workers=auto"]


class SendCase(unittest.TestCase):
    profile = "strict-lab"

    def setUp(self):
        self.here, self.sent, self.actors, self.asked = Path(new_folder(self)).resolve(), [], [], []
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.here)
        patches = (mock.patch.dict(os.environ, XK_CLUSTER_CONFIG="none", XK_POLICY_PROFILE=self.profile, XK_STATE_DIR=str(self.here / "state"), XK_GATES=""),
                   mock.patch.object(hub_api, "post", side_effect=self.post), mock.patch.object(hub_api, "get", return_value={}),
                   mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(mock.Mock(call=lambda _, path, body: self.post(path, body)), "")))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        for clean in (registry.reset, cluster_json.reset_profile_cache):
            clean()
            self.addCleanup(clean)

    def post(self, path, body, actor=None):
        if path == "/v1/code":
            return {}
        self.sent += body["tasks"]
        self.actors.append(actor)
        return dict(accepted=[task["name"] for task in body["tasks"]], rejected={})

    def write(self, name, text):
        (self.here / name).write_text(text)
        return name

    def gate(self, name, check):
        """One more gate, for this test. `check` gets the jobs and the context, and returns the errors."""
        def ask(specs, ctx):
            self.asked.append((name, ctx["dry"], ctx["actor"], ctx["root"]))
            errors = check(specs, ctx)
            return errors if isinstance(errors, GateResult) else GateResult(ok=not errors, errors=errors)
        registry.register(SimpleNamespace(name=name, check=ask))

    def run_job(self, **args):
        answer = mcp_server.handle_request({"id": 1, "method": "tools/call", "params": {"name": "run_job", "arguments": args}})["result"]
        return json.loads(answer["content"][0]["text"])

    def headers(self):
        """What the Hub reads of each job that was sent."""
        return [{**schema.header(task["script"]), **task["header"]} for task in self.sent]


class EveryWayTests(SendCase):
    def test_a_rule_counts_for_all_of_them(self):
        """A job has to say its kind here. Without it nothing is sent, and with it the Hub gets it too."""
        self.write("bare.sh", "# gpu_gib=0\necho hi\n")
        self.write("job.sh", "# gpu_gib=0\n# kind=cpu\n# workers=auto\necho hi\n")
        for name, job in (("bare.json", {}), ("plan.json", KIND)):
            self.write(name, json.dumps(dict(jobs=[dict(job, name="a", cmd="true")])))
        for without, with_it in ((["run", "--cpu-only", "--", "true"], ["run", "--cpu-only", *AS_OPTIONS, "--", "true"]), (["run", "./bare.sh"], ["run", "./job.sh"]),
                                 (["run", "--", "bash", "bare.sh", "3"], ["run", "--", "bash", "job.sh", "3"])):
            rc, out, err = run_cli(without)
            self.assertEqual((rc, out, self.sent), (1, "", []))
            self.assertRegex(err, f"(?s)Rejected by perf_gate:\n  .*{NO_KIND}.*use --header name=value")
            self.assertEqual(run_cli(with_it)[0], 0)
            self.assertEqual([h["kind"] for h in self.headers()], ["cpu"])
            self.sent.clear()
        for without, with_it in ((dict(cmd="true", cpu_only=True), dict(cmd="true", cpu_only=True, headers=KIND)), (dict(script_path="bare.sh"), dict(script_path="job.sh")),
                                 (dict(cmd="bash bare.sh 3"), dict(cmd="bash job.sh 3"))):
            answer = self.run_job(**without)
            self.assertEqual((answer["ok"], self.sent), (False, []))
            self.assertIn(NO_KIND, answer["rejected"][0])
            self.assertIn("`headers`", answer["hint"])
            self.assertTrue(self.run_job(**with_it)["ok"])
            self.assertEqual([h["kind"] for h in self.headers()], ["cpu"])
            self.sent.clear()
        for without, with_it in ((["submit", "--name", "a", "--cmd", "true"], ["submit", "--name", "a", "--cmd", "true", "--kind", "cpu", "--workers", "auto"]), (["plan", "bare.json"], ["plan", "plan.json"])):
            with self.assertRaisesRegex(SystemExit, NO_KIND):
                run_cli(without, xctl.main)
            self.assertEqual(self.sent, [])
            run_cli(with_it, xctl.main)
            self.assertEqual([h["kind"] for h in self.headers()], ["cpu"])
            self.sent.clear()

    def test_who_sends_it(self):
        """The gates and the Hub hear it from every command, also if there is a reason."""
        self.gate("names", lambda specs, ctx: None)
        me = "codex:12345678-0000-4000-8000-000000000001"
        self.write("plan.json", json.dumps(dict(issuer=me, jobs=[dict(KIND, name="a", cmd="true")])))
        for entry, argv in ((cli.main, ["run", "--cpu-only", *AS_OPTIONS, "--issuer", me, "--", "true"]), (xctl.main, ["plan", "plan.json"]),
                            (xctl.main, ["submit", "--name", "a", "--cmd", "true", "--kind", "cpu", "--workers", "auto", "--issuer", me]),
                            (xctl.main, ["submit", "--name", "a", "--cmd", "true", "--kind", "cpu", "--workers", "auto", "--issuer", me, "--why", "a second look"])):
            run_cli(argv, entry)
            self.assertEqual(self.sent[-1]["header"]["issuer_session"], me)
            self.assertEqual(self.asked[-1][2:], (self.actors[-1], str(self.here)))
        with mock.patch.dict(os.environ, XK_CODE_ROOT="/code"):
            run_cli(["plan", "validate", "plan.json"], xctl.main)
        self.assertEqual((self.asked[-1][1], self.asked[-1][3], len(self.sent)), (True, "/code", 4))
        self.assertEqual(["Codex" in actor for actor in self.actors], [True, True, True, False])
        self.assertEqual(self.actors[-1], "a second look")

    def test_a_dry_run_is_refused_too(self):
        rc, out, err = run_cli(["run", "--cpu-only", "--dry-run", "--", "true"])
        self.assertEqual((rc, out), (1, ""))
        self.assertIn(NO_KIND, err)
        self.gate("budget", lambda specs, ctx: None)
        self.assertEqual(run_cli(["run", "--cpu-only", "--dry-run", *AS_OPTIONS, "--", "true"])[0], 0)
        self.assertEqual((self.sent, [dry for _, dry, _, _ in self.asked]), ([], [True]))

    def test_as_json(self):
        for path in ("a.yaml", "b.yaml"):
            self.write(path, "")
        rc, out, err = run_cli(["run", "--cpu-only", "--json", "-n", "job", "--", "true"])
        answer = json.loads(out)
        self.assertEqual((rc, err, answer["ok"], answer["name"], len(answer["rejected"])), (1, "", False, "job", 1))
        rc, out, _ = run_cli(["run", "--cpu-only", "--json", "--sweep", "*.yaml", "--", "true"])
        answer = json.loads(out)
        self.assertEqual((rc, answer["ok"], answer["count"], [(task["ok"], task["config"]) for task in answer["tasks"]]), (1, False, 2, [(False, "a.yaml"), (False, "b.yaml")]))
        self.assertEqual((len(answer["rejected"]), self.sent, "warnings" in answer), (2, [], False))
        self.write("job.sh", "# output=x\n# gpu_gib=0\necho hi\n")
        rc, out, _ = run_cli(["run", "--json", "./job.sh"])
        self.assertIn("Did you mean `# outputs=`?", json.loads(out)["warnings"][0])
        self.assertIn("Did you mean `# outputs=`?", self.run_job(script_path="job.sh")["warnings"][0])
        self.assertRegex(run_cli(["run", "./job.sh"])[2], "(?s)^Warning: `# output=` in job.sh .*\nRejected by perf_gate:")

    def test_all_reasons_at_once(self):
        """Nobody has to send a job three times to learn what is wrong with it. And a job that is not sent used no exception."""
        self.gate("budget", lambda specs, ctx: [f"{job['name']}: over budget" for job in specs])
        rc, _, err = run_cli(["run", "--cpu-only", "-n", "job", "--pool", "a", "--", "true"])
        self.assertEqual((rc, self.sent), (1, []))
        for reason in ("Rejected by pin_policy:\n  job: PIN_REASON_REQUIRED", f"Rejected by perf_gate:\n  job: {NO_KIND}", "Rejected by budget:\n  job: over budget"):
            self.assertIn(reason, err)
        run_cli(["run", "--cpu-only", "-C", "..", "-n", "job", *AS_OPTIONS, "--issuer", "codex:12345678-0000-4000-8000-000000000001", "--", "true"])
        self.assertEqual([(name, dry, root) for name, dry, _, root in self.asked], [("budget", True, str(self.here)), ("budget", False, str(self.here.parent))])
        self.assertIn("Codex", self.asked[-1][2])

    def test_what_a_gate_of_your_own_can_answer(self):
        """Only errors, only that it is not all right, or neither. Without a header that would help, nobody is told about `--header`."""
        answers = iter([GateResult(errors=["over budget"]), GateResult(ok=False), GateResult(warnings=["nearly over budget"])])
        self.gate("budget", lambda specs, ctx: next(answers))
        said = [run_cli(["run", "--cpu-only", *AS_OPTIONS, "-n", "job", "--", "true"]) for _ in range(3)]
        self.assertEqual([(rc, err) for rc, _, err in said], [(1, "Rejected by budget:\n  over budget\n"), (1, "Rejected by budget:\n  rejected\n"), (0, "Warning: budget: nearly over budget\n")])
        self.assertEqual(len(self.sent), 1)

    def test_what_a_gate_learns_about_the_queue(self):
        """The jobs, how many GPUs are free, and how much the other small jobs of the same card need."""
        seen = []
        self.gate("curious", lambda specs, ctx: seen.append({key: ctx.get(key) for key in ("tasks", "free_cards", "prior_gpu_h")}))
        slots = dict(zip("abcdef", (dict(state="up", vram=24), dict(state="up", vram=24), dict(state="up", vram=8), dict(state="up", vram=7.9), dict(state="down", vram=24), dict(state="up"))))
        tasks = {name: dict(state=state, card=card, gpu_gib=8.0, est_s=7200.0) for name, state, card in (("a", "pending", "C1"), ("b", "done", "C1"), ("c", "running", "C2"))}
        job = ["run", "--dry-run", "--gpu", "8", "--header", "kind=eval", "--header", "ckpts=5", "--header", "perf_exempt=a look at the data", "--header", "card=C1"]
        hub_api.get.return_value = dict(tasks=tasks, slots=slots, attempts=dict(x=dict(slot="a", state="running"), y=dict(slot="b", state="done"), z=dict(slot="c", state="lost")))
        run_cli([*job, "--header", "est_h=1", "--", "true"])
        run_cli([*job, "--header", "est_h=15", "--", "true"])
        hub_api.get.side_effect = SystemExit("the Hub does not answer")
        run_cli([*job, "--header", "est_h=1", "--", "true"])
        nothing = dict(tasks=None, free_cards=None, prior_gpu_h=None)
        self.assertEqual(seen, [dict(tasks=tasks, free_cards=2, prior_gpu_h=2.0), dict(tasks=tasks, free_cards=2, prior_gpu_h=0.0), nothing])
        hub_api.get.reset_mock()
        run_cli(["run", "--dry-run", "--cpu-only", *AS_OPTIONS, "--", "true"])
        hub_api.get.assert_not_called()

    def test_a_large_plan_with_the_same_mistake_in_each_job(self):
        self.write("plan.json", json.dumps(dict(jobs=[dict(name=f"j{i}", cmd="true") for i in range(50)])))
        with self.assertRaises(checks.Rejected) as refused:
            run_cli(["plan", "plan.json"], xctl.main)
        self.assertEqual((len(refused.exception.reasons), str(refused.exception).count("\n")), (50, 21))
        self.assertTrue(str(refused.exception).endswith("\n  ... and 30 more"))

    def test_a_gate_that_prints(self):
        """Its words must not get into the JSON that a program reads."""
        self.gate("chatty", lambda specs, ctx: print("let me see"))
        rc, out, err = run_cli(["run", "--cpu-only", "--json", *AS_OPTIONS, "--", "true"])
        self.assertEqual((rc, json.loads(out)["ok"], err), (0, True, "let me see\n"))

    def test_gates_in_cluster_json(self):
        """A list, or one text as in XK_GATES. They are asked with every profile."""
        mine = SimpleNamespace(**{name: lambda specs, ctx, name=name: GateResult(ok=False, errors=[f"not for {name}"]) for name in ("alice", "bob")})
        for gates in (["mine:alice", "mine:bob"], "mine:alice, mine:bob"):
            self.write("cluster.json", json.dumps(dict(defaults=dict(policy_profile="default", gates=gates))))
            registry.reset()
            cluster_json.reset_profile_cache()
            with mock.patch.dict(sys.modules, mine=mine), mock.patch.dict(os.environ, XK_CLUSTER_CONFIG="cluster.json"):
                del os.environ["XK_POLICY_PROFILE"]
                self.assertEqual(self.run_job(cmd="true")["rejected"], ["not for alice", "not for bob"])

    def test_a_gate_that_cannot_be_loaded(self):
        os.environ["XK_GATES"] = "no_such_module_here:check"
        with self.assertRaisesRegex(SystemExit, r"^A gate cannot be loaded \(ModuleNotFoundError: No module named 'no_such_module_here'\)\. Look at `gates` in cluster\.json and at XK_GATES\.$"):
            run_cli(["run", "--", "true"])
        self.assertIn("A gate cannot be loaded", self.run_job(cmd="true")["error"])
        self.assertEqual(self.sent, [])


class WarnTests(SendCase):
    profile = "warn"

    def test_it_is_sent_with_a_warning(self):
        rc, out, err = run_cli(["run", "--cpu-only", "-n", "job", "--", "true"])
        self.assertEqual((rc, len(self.sent)), (0, 1))
        self.assertIn(f"Warning: perf_gate: job: {NO_KIND}", err)
        rc, out, err = run_cli(["run", "--cpu-only", "--json", "-n", "job", "--", "true"])
        self.assertEqual((rc, err), (0, ""))
        self.assertIn(f"perf_gate: job: {NO_KIND}", json.loads(out)["warnings"][0])
        self.assertIn(f"perf_gate: job: {NO_KIND}", self.run_job(cmd="true", cpu_only=True, name="job")["warnings"][0])


class OpenTests(SendCase):
    """Without a policy, nobody has to say anything."""
    profile = "default"

    def test_nothing_is_said(self):
        rc, out, err = run_cli(["run", "-n", "job", "--pool", "a", "--", "true"])
        self.assertEqual((rc, err, len(self.sent)), (0, "", 1))
        self.assertNotIn("warnings", self.run_job(cmd="true"))

    def test_line_and_priority_of_the_script(self):
        """The defaults of the command line hid them."""
        self.write("job.sh", "# line=vision\n# priority=2\necho hi\n")
        self.write("bare.sh", "echo hi\n")
        for options, args, expected in (([], {}, ("vision", 2)), (["--line", "nlp", "-p", "7"], dict(line="nlp", priority=7), ("nlp", 7)),
                                        (["--header", "line=x", "--header", "priority=1"], dict(headers={"line": "x", "priority": 1}), ("x", 1)),
                                        (["--header", "line=x", "--line", "y", "-p", "0"], dict(headers={"line": "x"}, line="y", priority=0), ("y", 0))):
            run_cli(["run", *options, "./job.sh"])
            self.run_job(script_path="job.sh", **args)
            self.assertEqual([(h["line"], h["priority"]) for h in self.headers()], [expected, expected])
            self.sent.clear()
        run_cli(["run", "./bare.sh"])
        self.run_job(script_path="bare.sh")
        self.assertEqual([(h["line"], h["priority"]) for h in self.headers()], [("default", 5)] * 2)

    def test_what_a_header_can_change(self):
        """All that a line in a script can. An option for the same thing counts more."""
        self.write("job.sh", "# gpu_gib=8\n# gpus=2\n# cpu=3\necho hi\n")
        for options, args, expected in ((["--header", "gpu_gib=12"], dict(headers={"gpu_gib": 12}), (12, 2, 4)), (["--header", "gpus=1"], dict(headers={"gpus": "1"}), (8, 1, 4)),
                                        (["--header", "gpu_gib=12", "-g", "6"], dict(headers={"gpu_gib": 12}, gpu_gib=6), (6, 2, 4)), (["--header", "cpu=5"], dict(headers={"cpu": 5}), (8, 2, 5)),
                                        (["--header", "gpu_gib=0", "--header", "gpus=0"], dict(headers={"gpu_gib": 0, "gpus": 0}), (0, 1, 3))):
            run_cli(["run", *options, "./job.sh"])
            self.run_job(script_path="job.sh", **args)
            self.assertEqual([(h["gpu_gib"], h["gpus"], h["cpu"]) for h in self.headers()], [expected, expected], options)
            self.sent.clear()
        run_cli(["run", "--header", "gpu_gib=12", "--", "true"])
        self.assertEqual([(h["gpu_gib"], h["gpus"], h["cpu"]) for h in self.headers()], [(12, 1, 4)])
        self.sent.clear()
        run_cli(["run", "--header", "needs_files=data/a.txt, b.txt", "--header", "needs_files=c.txt", "--header", "resumable=yes", "--header", "# why=because of this", "--", "true"])
        header = self.sent[0]["header"]
        self.assertEqual((header["needs_files"], header["resumable"], header["why"]), (["data/a.txt", "b.txt", "c.txt"], "1", "because of this"))

    def test_the_directives_of_a_script_that_a_command_calls(self):
        self.write("job.sh", "# ckpts=5\n# perf_exempt=short, and only once\n# elastic_yield=1\n# a=b\necho $1\n")
        run_cli(["run", "--", "bash", "job.sh", "3"])
        self.assertEqual(self.sent[0]["script"].splitlines()[1:5], ["# ckpts=5", "# perf_exempt=short, and only once", "# elastic_yield=1", "set -euo pipefail"])

    def test_a_header_with_a_mistake(self):
        for said, why in (("kind", "a header looks like name=value, not kind"), ("output=x", "there is no header `# output=`. Did you mean `# outputs=`?"), ("colour=x", "there is no header `# colour=`."),
                          ("gpu_gib=8G", "header field gpu_gib='8G' is not a number"), ("dir_id=x", "there is no header `# dir_id=`.")):
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as end:
                cli.main(["run", "--header", said, "--", "true"])
            self.assertEqual(end.exception.code, 2)
            self.assertIn(f"error: --header: {why}\n", err.getvalue())
        for said, why in ({"output": "x"}, "Did you mean `# outputs=`?"), ({"gpu_gib": "8G"}, "is not a number"), ("kind=cpu and more", ""), (3, "headers takes an object"), ([{"a": 1}], "headers takes an object"):
            answer = self.run_job(cmd="true", headers=said)
            self.assertEqual((answer["ok"], answer.get("error", "")), (not why, mock.ANY))
            self.assertIn(why, answer.get("error", ""))
        self.assertEqual([task["header"]["kind"] for task in self.sent], ["cpu and more"])
        self.assertEqual(job_spec.headers_by_name({"kind": None, "anywhere": False, "resumable": True, "pools": ["b", "a"]}), dict(anywhere="", resumable="1", pools=["pool:a", "pool:b"]))


if __name__ == "__main__":
    unittest.main()
