"""Arguments, headers and files with a mistake in them."""
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from support.home import new_folder
from support.hubs import HubCase, round_

from x_sched import cli, mcp_server
from x_sched.client import hub_api, job_command, job_report, job_spec
from x_sched.cluster import cluster_json
from x_sched.gates import audit
from x_sched.kernel import agent as A, hub_why, schema, xctl


def call(tool: str, **args) -> dict:
    res = mcp_server.handle_request({"id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}})["result"]
    return dict(json.loads(res["content"][0]["text"]), isError=res["isError"])


class ArgumentTests(unittest.TestCase):
    def test_an_unknown_argument_is_an_error(self):
        for tool, name, said in (("run_job", "gpu_mem", "run_job has no argument gpu_mem. Did you mean gpu_gib? It takes: cmd, script_path"),
                                 ("run_job", "seed", "run_job has no argument seed. It takes: "), ("cluster_status", "host", "cluster_status has no argument host. It takes: none"),
                                 ("cancel_job", "name", "Did you mean names?")):
            res = call(tool, **{name: 1})
            self.assertEqual((res["ok"], res["isError"]), (False, True))
            self.assertIn(said, res["error"])
        like = dict(string="x", array=["x", 1], object={"x": 1}, boolean=False, integer=1, number="12G")
        for tool in mcp_server.TOOLS:
            args = {name: like[about["type"]] for name, about in tool["inputSchema"]["properties"].items()}
            self.assertEqual(mcp_server._arguments(tool["name"], args), args)

    def test_an_argument_of_another_type(self):
        for name, value, expected in (("env", {"LR": 0.1, "ON": True, "HF_TOKEN": None, "S": "a b"}, ["LR=0.1", "ON=true", "HF_TOKEN", "S=a b"]), ("env", "HF_TOKEN", ["HF_TOKEN"]), ("env", "LR=1", ["LR=1"]),
                                      ("after", "e4", ["e4"]), ("after", "e4, e5", ["e4", "e5"]), ("code", ".", ["."]), ("code", ["a", 1], ["a", 1]), ("cpu_only", "False", False), ("cpu_only", "true", True), ("cpu_only", 1, True),
                                      ("exclusive", 0, False), ("gpus", "2", "2"), ("name", 7, 7), *((name, empty, None) for name in ("env", "after", "cpu_only", "gpus", "name") for empty in ("", None, {}))):
            self.assertEqual(mcp_server._arguments("run_job", {name: value}), {} if expected is None else {name: expected}, (name, value))
        for tool, name, value, said in (("run_job", "env", "A=1 B=2", 'env takes a list of strings, such as ["LR=0.1", "WANDB_API_KEY"]'), ("run_job", "env", [{"name": "LR"}], "env takes a list of strings"),
                                        ("run_job", "after", {"a": 1}, "after takes a list of strings"), ("run_job", "cpu_only", "maybe", 'cpu_only takes true or false, not "maybe"'),
                                        ("run_job", "cmd", ["python3", "a.py"], 'cmd takes one text, not ["python3", "a.py"]'), ("run_job", "gpus", [2], "gpus takes one number, not [2]"),
                                        ("cancel_job", "names", [], "non-empty"), ("run_job", "pool", "p", "node and pool both say where the job runs")):
            with mock.patch.object(mcp_server, "_hub_client_or_hint", side_effect=AssertionError("nothing may happen")):
                res = call(tool, **{name: value}, **({"node": "n", "cmd": "true"} if name == "pool" else {}))
            self.assertEqual((res["ok"], res["isError"]), (False, True))
            self.assertIn(said, res["error"])

    def test_bytes_that_are_not_text(self):
        ask = lambda i, method, **params: json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
        out = io.BytesIO()
        said = json.dumps({"ok": False, "error": "no job a\udcff"}, ensure_ascii=False)
        with mock.patch.object(mcp_server, "_hub_client_or_hint", side_effect=ValueError("no job a\udcff")):
            mcp_server.serve_stdio(io.BytesIO((ask(1, "tools/call", name="why_job", arguments={"name": "a\udcff"}) + "\n" + ask(2, "ping") + "\n").encode()), out)
        first, second = map(json.loads, out.getvalue().splitlines())
        self.assertEqual((json.loads(first["result"]["content"][0]["text"]), second["id"]), (json.loads(said), 2), "the next question is answered as well")
        client = A.Client("http://hub.example", "me", b"k")
        with mock.patch.object(client.opener, "open", side_effect=OSError("no such job")) as asked, self.assertRaisesRegex(OSError, "no such job"):
            client.call("GET", "/v1/why/a\udcff\u00e9")
        self.assertEqual(asked.call_args[0][0].full_url, "http://hub.example/v1/why/a%FF%C3%A9")

    def test_cancel_tells_ended_jobs_apart(self):
        state = {"runs": "cancelled", "over": "done"}
        with mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(mock.Mock(call=lambda _m, _p, body: dict(task=body["task"], state=state[body["task"]])), "")):
            res = call("cancel_job", names=["runs", "over"])
        self.assertEqual(([r["name"] for r in res["cancelled"]], [r["name"] for r in res["had_already_ended"]], res["ok"]), (["runs"], ["over"], True))
        out = io.StringIO()
        with mock.patch.object(hub_api, "post", side_effect=lambda _p, body: dict(task=body["task"], state=state[body["task"]])), redirect_stdout(out):
            self.assertEqual(cli.main(["cancel", "runs", "over", "--json"]), 0)
        doc = json.loads(out.getvalue())
        self.assertEqual(([r["name"] for r in doc["cancelled"]], [r["name"] for r in doc["had_already_ended"]]), (["runs"], ["over"]))


class HeaderTests(unittest.TestCase):
    def test_misspelled(self):
        text = "#!/bin/bash\n# output=results/x\n#gpu-gib = 12\n# GPU=2\n# lr=0.1\n# workers=3\n# mem=8G\n# This = that\n\n# needs_file=\n# outpus=x\n# gpus=2\n# worker=3\nset -e\n# hom=later\n"
        self.assertEqual(schema.misspelled(text), {"output": "outputs", "gpu-gib": "gpu_gib", "GPU": "gpu_gib", "mem": "host_mem_gib", "outpus": "outputs", "worker": "workers"})
        for name in {*schema._OFTEN_MEANT.values()}:
            self.assertIn(name, schema.HEADER_DEFAULTS)
        self.assertFalse(set(schema._OFTEN_MEANT) & set(schema.HEADER_DEFAULTS))

    def test_the_user_is_told(self):
        td = new_folder(self)
        here = Path(td).resolve()
        (here / "job.sh").write_text("#!/bin/bash\n# output=results\n# gpu_gib=6\necho hi\n")
        sent = []
        post = lambda _p, body, actor=None: sent.extend(body["tasks"]) or dict(accepted=[t["name"] for t in body["tasks"]], rejected={})
        client = mock.Mock(call=lambda _m, path, body: post(path, body))
        with mock.patch.object(hub_api, "post", side_effect=post), mock.patch.object(job_spec, "stamp_provenance", return_value="me"), \
                mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(client, "")):
            for args in (["./job.sh"], ["--", "bash", "job.sh", "3"]):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    self.assertEqual(cli.cmd_run(["-C", str(here), *args]), 0)
                self.assertIn("Warning: `# output=` in job.sh is not a header of x-sched, so it has no effect. Did you mean `# outputs=`?", err.getvalue())
            for args in ({"script_path": "job.sh"}, {"cmd": "bash job.sh 3"}):
                res = mcp_server._tool_run_job({**args, "workdir": str(here)})
                self.assertIn("Did you mean `# outputs=`?", res["warnings"][0])
                self.assertEqual((res["gpu_gib"], sent[-1]["header"]["gpu_gib"]), (6.0, 6.0), "an agent's `bash job.sh` follows the headers of the script too")
            (here / "a.py").write_text("print(1)\n")
            with self.assertRaisesRegex(ValueError, "script_path takes a shell script. For a.py, pass cmd, such as: python a.py"):
                mcp_server._tool_run_job({"script_path": "a.py", "workdir": str(here)})
            (here / "job.sh").write_text("# gpu_gib=8G\n")
            with self.assertRaisesRegex(ValueError, "job.sh: header field gpu_gib='8G' is not a number"):
                mcp_server._tool_run_job({"cmd": "bash job.sh", "workdir": str(here)})
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit):
                cli.cmd_run(["-C", str(here), "--", "# gpu_gib=8G\necho hi"])
            self.assertIn("error: header field gpu_gib='8G' is not a number", err.getvalue())
            mcp_server._tool_run_job({"cmd": "true", "workdir": str(here), "pool": "a, pool:b"})
            self.assertEqual(sent[-1]["header"]["pools"], ["a", "pool:b"])

    def test_how_many_gpus(self):
        here = Path(new_folder(self)).resolve()
        sent = []
        post = lambda _p, body, actor=None: sent.extend(body["tasks"]) or dict(accepted=[t["name"] for t in body["tasks"]], rejected={})
        client = mock.Mock(call=lambda _m, path, body: post(path, body))
        # what the script says, what the user asks for, then GiB and GPUs as the Hub reads them, and the number that the user sees. None: refused
        for lines, options, want in (
                ("", "", (4.0, 1, 1)), ("", "--gpus 2", (4.0, 2, 2)), ("", "--gpus 0", (0.0, 1, 0)), ("", "--gpu 0", (0.0, 1, 0)), ("", "--gpu 9", (9.0, 1, 1)),
                ("", "--gpu 9 --gpus 0", None), ("", "--gpu 0 --gpus 1", (0.0, 1, 0)), ("", "--gpu 0 --gpus 2", None), ("", "--gpus -1", None),
                ("# gpus=2", "", (4.0, 2, 2)), ("# gpus=0", "", (0.0, 1, 0)), ("# gpu_gib=0\n# gpus=1", "", (0.0, 1, 0)), ("# gpu_gib=0", "--gpus 2", None),
                ("# gpu_gib=8\n# gpus=2", "", (8.0, 2, 2)), ("# gpu_gib=8\n# gpus=2", "--gpus 1", (8.0, 1, 1)), ("# gpu_gib=8\n# gpus=2", "--gpu 9", (9.0, 2, 2)),
                ("# gpu_gib=8\n# gpus=2", "--gpus 0", (0.0, 1, 0)), ("# gpu_gib=8\n# gpus=2", "--cpu-only", (0.0, 1, 0)), ("# gpu_gib=8\n# gpus=0", "", None)):
            (here / "job.sh").write_text(f"{lines}\necho hi\n")
            words = iter(options.split())
            args = {"cpu_only": True} if options == "--cpu-only" else {{"--gpu": "gpu_gib", "--gpus": "gpus"}[key]: int(value) for key, value in zip(words, words)}
            with self.subTest(lines=lines, options=options), mock.patch.object(hub_api, "post", side_effect=post), \
                    mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(client, "")), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                for run in (lambda: cli.cmd_run(["-C", str(here), "--json", *options.split(), "--", "./job.sh"]),
                            lambda: cli.cmd_run(["-C", str(here), "--json", *options.split(), "--", f"{lines}\necho hi"]),
                            lambda: print(json.dumps(mcp_server._tool_run_job({"cmd": "bash job.sh", "workdir": str(here), **args})))):
                    sent.clear(), out.seek(0), out.truncate()
                    if want is None:
                        with self.assertRaises((SystemExit, ValueError)) as refused:
                            run()
                        self.assertIn("each are not possible", f"{refused.exception} {err.getvalue()}")
                        self.assertEqual(sent, [])
                        continue
                    run()
                    asked = {**schema.header(sent[0]["script"]), **sent[0]["header"]}
                    self.assertEqual((asked["gpu_gib"], asked["gpus"], json.loads(out.getvalue())["gpus"]), want)

    def test_headers_in_a_python_script(self):
        td = new_folder(self)
        here = Path(td).resolve()
        (here / "train.py").write_text("#!/usr/bin/env python3\n\n# outputs=results\n#  home=box\n# lr=3\nimport os\n# gpu_gib=3\n")
        (here / "other.py").write_text("x = 1\n# outputs=results\n")
        (here / "job.sh").write_text("# gpu_gib=6\necho $1\n")
        said = ["x-sched reads headers only from .sh scripts, so `# outputs=results`, `# home=box` in train.py have no effect. "
                    "Write them into a .sh script that runs train.py, and submit that"]
        (here / "sub").mkdir()
        (here / "sub" / "deep.py").write_text("# gpu_gib=3\n")
        for cmd in (["./train.py"], ["python", "-u", "train.py", "--data", "other.py"], ["python train.py | tee log.txt"], ["torchrun", "--nproc_per_node=2", "train.py"], ["python3 train.py>log"],
                    ["A=1 B=2 python train.py;echo"], ["python3.11", str(here / "train.py")], ["cp other.py x.py && uv run train.py"], ['$PYTHON "train.py"'], ["taskset -c 0 python train.py"],
                    ["pipenv", "run", "python", "train.py"], ["(python train.py)"], ["set -e\npython train.py"]):
            self.assertEqual(job_command.unread_headers(cmd, td), said, cmd)
        for cmd in ("cd sub && python deep.py", "cd sub\npython deep.py"):
            self.assertEqual(job_command.unread_headers([cmd], td), ["x-sched reads headers only from .sh scripts, so `# gpu_gib=3` in deep.py has no effect. Write it into a .sh script that runs deep.py, and submit that"])
        (here / "my run.py").write_text("# gpu_gib=3\n")
        self.assertIn("in my run.py has", job_command.unread_headers(["python", "my run.py"], td)[0])
        for cmd in (["python", "other.py"], ["python", "-m", "train"], ["python", "none.py"], ["bash", "job.sh"], ["true"], ["echo 'open"], ["cp", "train.py", "x.py"], ["A=1 cat train.py | wc -l"], ["git", "add", "train.py"]):
            self.assertEqual(job_command.unread_headers(cmd, td), [], cmd)
        for cmd in (["bash", "job.sh", "3"], ["bash job.sh 3 | tee log.txt"], ["./job.sh 3"]):
            path, lines = job_command.called_script(cmd, td)
            self.assertEqual((os.path.realpath(path), lines), (str(here / "job.sh"), ["# gpu_gib=6"]), cmd)
        self.assertEqual(job_command.called_script(["echo 'bash job.sh"], td), ("", []))
        err, sent = io.StringIO(), []
        post = lambda _p, body, actor=None: sent.extend(body["tasks"]) or dict(accepted=[t["name"] for t in body["tasks"]], rejected={})
        with mock.patch.object(hub_api, "post", side_effect=post), mock.patch.object(job_spec, "stamp_provenance", return_value="me"), redirect_stdout(io.StringIO()), redirect_stderr(err), \
                mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(mock.Mock(call=lambda _m, path, body: post(path, body)), "")):
            self.assertEqual(cli.cmd_run(["-C", td, "--", "bash job.sh 3 | cat"]), 0)
            self.assertEqual(sent[-1]["header"]["gpu_gib"], 6.0)
            self.assertEqual(cli.cmd_run(["-C", td, "--", "python", "train.py"]), 0)
            self.assertIn(said[0], mcp_server._tool_run_job({"cmd": "cd . && python train.py", "workdir": td})["warnings"])
        self.assertIn(f"Warning: {said[0]}\n", err.getvalue())


class ArrayTests(unittest.TestCase):
    def test_which_items_failed(self):
        row = lambda state, rc=None: dict(state=state, rc=rc)
        for rows, said in (([row("done", 0)] * 3, "3 of 3 items done"), ([], ""),
                           ([row("done", 0), row("leased"), row("todo"), row("todo"), row("failed", 1)], "1 of 5 items done; 1 running; 2 waiting; item 4 failed with exit code 1"),
                           ([row("failed", 1), row("failed", 137), row("failed", 1), row("failed"), row("failed", -1), row("cancelled")],
                            "0 of 6 items done; 1 cancelled; items 0, 2 failed with exit code 1; item 1 failed with exit code 137; items 3, 4 failed because its worker stopped"),
                           ([row("failed", 1)] * 12, "0 of 12 items done; items 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and 2 more failed with exit code 1")):
            self.assertEqual(job_report.item_progress(dict(items=rows)), said)
        self.assertEqual(job_report.item_progress({"items": None}), "")

    def test_why(self):
        worker = lambda host, state, reason="": dict(id=host, host=host, slot=f"{host}/cpu", state=state, reason=reason, started_ts=1.0, rc=0 if state == "done" else 1)
        good, bad = worker("a", "done"), worker("b", "lost", "lost: agent no longer reports it")
        for state, items, attempts, shown, hidden in (
                ("done", [dict(state="done", rc=0)] * 2, [good, worker("c", "done")], ["items: 2 of 2 items done"], ["before", "stopped"]),
                ("running", [dict(state="done", rc=0), dict(state="leased")], [good, bad], ["items: 1 of 2 items done; 1 running", "before: b: the node does not know this job"], ["stopped"]),
                ("failed", [dict(state="done", rc=0), dict(state="failed", rc=3)], [good, worker("c", "done")],
                 ["1 of 2 items done; item 1 failed with exit code 3", "x-sched ctl retry j for the failed items"], ["before", "stopped", "items: 1"])):
            answers = {"/v1/why/j": dict(state=state), "/v1/task/j": dict(task=dict(id="j", state=state, hdr={}), items=items, attempts=attempts), "/v1/snapshot": {}, "/v1/telemetry": {}}
            out = io.StringIO()
            with mock.patch.object(hub_api, "get", side_effect=answers.get), redirect_stdout(out):
                self.assertEqual(cli.main(["why", "j"]), 0)
            for text in shown:
                self.assertIn(text, out.getvalue())
            for text in hidden:
                self.assertNotIn(text, out.getvalue())
            client = mock.Mock(call=lambda _method, path: answers[path])
            with mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(client, "")):
                found = mcp_server._tool_why_job({"name": "j"})
            self.assertEqual((found["items"], [p for p in found["problems"] if "items" in p]), (said := job_report.item_progress(dict(items=items)), [said] if state == "failed" else []))


class HubAnswerTests(HubCase):
    def test_no_header_stops_the_hub(self):
        """Jobs of others start, whatever somebody writes into the header of a job."""
        odd = ("", 0, -1, 0.5, 10**30, True, False, "x", "nan", "a b", "\0", [], ["a"], [None], [["a"]], {"a": 1})
        jobs = [dict(name=f"{name}-{i}", script="true\n", header={"gpu_gib": 1, name: value})
                for name in sorted(schema.header_names() | {"env_vars", "receipt_gpu_busy"}) for i, value in enumerate(odd)]
        answer = self.hub.op_submit(jobs, self.now)
        self.assertEqual({*answer["accepted"], *answer["rejected"]}, {job["name"] for job in jobs})
        self.assertEqual(self.hub.op_submit([dict(name="good", script="true\n", header={"priority": -5})], self.now)["accepted"], ["good"])
        self.hub.round(self.now)
        self.assertIn("good", {a.task for a in self.hub.attempts.values()})
        for name, value, why in (("priority", "high", "header field priority='high' is not a number"), ("items", 10**7, "out of range"), ("env", {"A": "1"}, "takes one value"),
                                 ("code_sha", "../x", "checksums")):
            self.assertIn(why, self.hub.op_submit([dict(name="j", script="true\n", header={name: value})], self.now)["rejected"]["j"][0])

    def test_names_of_jobs(self):
        for name in ("a b", "", ".", "..", "x/y", "x" * 161):
            self.assertIn("cannot be the name of a job. Use up to 160 letters, digits and . _ - + @", self.hub.op_submit([dict(name=name, script="true\n")], self.now)["rejected"][name][0])
        self.assertEqual(self.hub.op_submit([dict(name=".a", script="true\n")], self.now)["accepted"], [".a"])

    def test_a_reason_is_not_cut_short(self):
        reason = "lost: code snapshot would replace " + "results/a-rather-long-name/" * 10 + "m.json, which x-sched did not write"
        self.hub.op_submit([dict(name="j", script="true\n", header={"gpu_gib": 0})], self.now)
        self.assertTrue(self.hub.exclude_host(self.hub.tasks["j"], "a", reason, self.now))
        for slot in self.hub.slots.values():
            slot.state = "down"                                           # so that it waits
        round_(self.hub, self.now)
        rows = {r["host"]: str(r.get("reason")) for r in hub_why.why(self.hub, "j")["hosts"]}
        self.assertIn("which x-sched did not write", rows["a"])

    def test_who_has_a_gpu(self):
        self.hub.policy = {"gpu_access": {"a": {"0": {"state": "lent", "note": "deadline"}}}}
        round_(self.hub, self.now)
        slot = self.hub.view["slots"]["a/0"]
        self.assertEqual((slot["state"], slot["access"], slot["note"]), ("down", "lent", "deadline"))
        self.assertNotIn("access", self.hub.view["slots"]["a/cpu"])
        out = io.StringIO()
        with mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(mock.Mock(call=lambda *_: self.hub.view), "")), redirect_stdout(out), \
                mock.patch.object(hub_api, "get", side_effect=lambda _p: self.hub.view):
            slots = {s["slot"]: s for n in call("cluster_status")["nodes"].values() for s in n["slots"]}
            self.assertEqual(xctl.main(["status"]) or 0, 0)
        self.assertEqual((slots["a/0"]["access"], slots["a/0"]["note"]), ("lent", "deadline"))
        self.assertNotIn("access", slots["a/cpu"])
        self.assertIn("lent to others (deadline)", out.getvalue())

    def test_why_names_the_gpu_that_is_lent(self):
        doc = dict(state="pending", hosts=[dict(host="a", reason="gang needs 2 GPUs, only 1/2 fit now", slots=["a/0: fits now", "a/1: lent to others (deadline)"])])
        answers = {"/v1/why/j": doc, "/v1/task/j": dict(task={}, attempts=[]), "/v1/snapshot": {}}
        out = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=answers.get), redirect_stdout(out):
            self.assertEqual(cli.main(["why", "j"]), 0)
        self.assertIn("the job needs 2 GPUs at once, and 1 can take it now. About another one: lent to others (deadline)", out.getvalue())


class FilesOfTheUserTests(unittest.TestCase):
    def setUp(self):
        td = new_folder(self)
        self.home = Path(td).resolve()
        for patch in (mock.patch.dict(os.environ, {"HOME": str(self.home)}), mock.patch("sys.stdout", io.StringIO())):
            patch.start()
            self.addCleanup(patch.stop)

    def test_install_agent_keeps_permissions_and_links(self):
        old = os.umask(0o022)
        self.addCleanup(os.umask, old)
        (self.home / "dot").mkdir()
        private = [self.home / "dot" / "claude.json", self.home / ".codex" / "config.toml", self.home / ".config" / "opencode" / "opencode.json"]
        for path, text in zip(private, ('{"token": "s3cret"}', 'model = "x"\n', "{}")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            path.chmod(0o600)
        (self.home / ".claude.json").symlink_to("dot/claude.json")
        self.assertEqual(cli.main(["install-agent", "--claude", "--codex", "--cursor", "--opencode"]), 0)
        self.assertEqual([path.stat().st_mode & 0o777 for path in private], [0o600] * 3)
        self.assertTrue((self.home / ".claude.json").is_symlink())
        doc = json.loads(private[0].read_text())
        self.assertEqual((doc["token"], "x-sched" in doc["mcpServers"]), ("s3cret", True))
        self.assertIn("[mcp_servers.x_sched]", private[1].read_text())
        private[1].chmod(0o644)
        cluster_json.replace_file(private[1], "a\n")
        self.assertEqual((private[1].read_text(), private[1].stat().st_mode & 0o777), ("a\n", 0o644))
        self.assertEqual([p.name for p in self.home.rglob("*.tmp")], [])

    def test_records_go_to_the_state_directory(self):
        for env, where in (({}, self.home / ".xkernel"), ({"XK_STATE_DIR": str(self.home / "other")}, self.home / "other")):
            with mock.patch.dict(os.environ, env), mock.patch.object(audit, "audit_db", return_value=dict(date="d", tot_gpu_h=0, tot_eff_pct=0, tot_waste_pct=0, tot_recoverable_gpu_h=0)), \
                    mock.patch.object(audit, "write_outputs", return_value=("", "")) as write:
                os.environ.pop("XK_STATE_DIR", None) if not env else None
                self.assertEqual(audit.main([]), 0)
                self.assertEqual(write.call_args[0][1], str(where / "efficiency"))

    def test_removing_a_node_says_what_stays(self):
        said = dict(ok=True, removed="gpu01", hosts=["box"], warnings=[], kept_there=["~/.xkernel", "~/work"])
        with mock.patch("x_sched.cluster.cli.remove_node", return_value=said):
            self.assertEqual(cli.main(["node", "rm", "gpu01"]), 0)
        self.assertIn("x-sched deletes none there. ~/.xkernel has logs and code, ~/work the projects and their results", sys.stdout.getvalue())

    def test_why_without_the_pin_as_json(self):
        with mock.patch.object(hub_api, "get", side_effect=lambda path: {"asked": path}):
            self.assertEqual(cli.main(["why", "j", "--unpin", "--json"]), 0)
        self.assertEqual(json.loads(sys.stdout.getvalue()), {"asked": "/v1/why/j?unpin=1"})
