"""A job runs in the directory it was submitted from, and x-sched does not overwrite files it did not write."""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from own_home import setUpModule  # noqa: F401
from test_nas_io_stall_guard import _make_hub
from test_providers import _make_hub as make_cloud_hub
from test_remote_node import ClusterCase

from x_sched import cli, mcp_server
from x_sched.client import code_files, hub_api, job_command, job_report, job_spec, send_code
from x_sched.kernel import agent as A
from x_sched.kernel import hub_http, schema, workdir, xctl
from x_sched.kernel.secret_names import SOURCE_EXT

SHOW = "import os; print('{}', os.getcwd() == os.environ['XP_WORK'] == os.environ['PWD'], os.environ['XP_WORK'])\n"


class SubmitDirectoryTests(ClusterCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(os.chdir, os.getcwd())
        self.start(panel=False)
        self.a, self.b = self.root / "work", self.home / "b"              # the cluster was started in A
        self.b.mkdir()
        for d, name in ((self.a, "A"), (self.b, "B")):
            (d / "show.py").write_text(SHOW.format(name))
        self.cd(self.b)

    def cd(self, path: Path) -> None:
        os.chdir(path)
        os.environ["PWD"] = str(path)

    def cli(self, *argv: str, code: int = 0) -> str:
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            self.assertEqual(cli.main(list(argv)), code, out.getvalue())
        return out.getvalue()

    def submit(self, name: str, *argv: str) -> None:
        with redirect_stdout(io.StringIO()):
            xctl.main(["submit", "--name", name, "--gpu-gib", "0", "--cpu", "1", *argv])

    def log(self, name: str) -> str:
        doc = self.finish(name)
        self.assertEqual(doc["task"]["state"], "done", doc["attempts"])
        return (self.state / "agent-box" / "logs" / f"{name}.log").read_text()

    def test_run_uses_the_current_directory_and_environment(self):
        said = self.cli("run", "--cpu-only", "-n", "plain", "--", "python3", "show.py")
        self.assertIn("  Runs in: ~/b\n", said)
        self.assertEqual(self.log("plain"), f"B True {self.b}\n")

        python = self.b / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text('#!/bin/sh\necho "venv $VIRTUAL_ENV"\n')
        python.chmod(0o755)
        os.environ["VIRTUAL_ENV"] = str(self.b / ".venv")
        (self.b / "job.sh").write_text("python show.py\n")
        self.assertIn("  Runs in: ~/b  (environment: ~/b/.venv)\n", self.cli("run", "--cpu-only", "-n", "script", "job.sh"))
        self.assertEqual(self.log("script"), f"venv {self.b / '.venv'}\n")
        (self.b / "job.sh").write_text("# outputs=out.txt\npython -c pass > out.txt\n")
        self.assertIn("  Runs in: ~/b on this machine, or a copy on another node. The project goes along because of # outputs=  (environment: ~/b/.venv)\n",
                      self.cli("run", "--cpu-only", "-n", "tied", "job.sh"))
        self.assertEqual((self.finish("tied")["task"]["state"], (self.b / "out.txt").read_text()), ("done", f"venv {self.b / '.venv'}\n"))
        self.assertEqual((self.a / "b").resolve(), self.b, "the Hub finds the outputs through the workspace, here A")
        (self.a / "b").unlink()
        del os.environ["VIRTUAL_ENV"]

        self.cd(self.a)
        (self.b / "x.yaml").touch()
        b = os.path.relpath(self.b)
        rows = json.loads(self.cli("run", "--cpu-only", "--json", "-n", "s", "-C", b, "--sweep", b + "/*.yaml", "--", "python3", "show.py"))
        self.assertEqual((rows["runs_in"], rows["tasks"][0]["config"]), ("~/b", "x.yaml"), "config paths start at the job's directory")
        self.assertEqual(self.log(rows["tasks"][0]["name"]), f"B True {self.b}\n")
        (self.a / "job.sh").write_text(f"# workdir={self.b}\ntrue\n")
        (self.a / "x.yaml").touch()
        rows = json.loads(self.cli("run", "--cpu-only", "--json", "--dry-run", "-n", "s", "--sweep", "x.yaml", "--", "job.sh"))
        self.assertEqual(rows["tasks"][0]["config"], os.path.relpath(self.a / "x.yaml", self.b), "the file that was matched, not its namesake")
        self.assertEqual(sorted(p.name for p in self.a.iterdir()), ["job.sh", "show.py", "x.yaml"], "nothing is written to the other project")

    def test_a_job_that_cannot_start_says_why(self):
        said = self.cli("run", "--cpu-only", "--wait", "-n", "lost", "-C", "/no/such/dir", "--", "true", code=1)
        self.assertIn("box: has no directory /no/such/dir", said)
        self.assertIn("repeat your x-sched run command with --code .", said)
        self.assertIn("box: has no directory /no/such/dir", self.cli("logs", "lost", code=1))
        self.assertIn("box: has no directory /no/such/dir", self.cli("why", "lost"))
        self.assertIn("box: has no directory /no/such/dir", mcp_server._tool_job_logs({"name": "lost"})["problems"])

        self.assertIn("box: exit code 127: no-such-command: com", self.cli("run", "--cpu-only", "--wait", "-n", "typo", "--", "no-such-command", code=127))
        self.assertEqual(len(self.finish("typo")["attempts"]), 1, "a missing command is not retried on the same node")
        lost, ran = dict(host="a", state="lost", reason="lost: workdir missing on host: /p"), dict(host="b", state="failed", reason="rc=1")
        self.assertEqual(["--code" in " ".join(job_report.failure_notes(dict(attempts=x))) for x in ([lost], [lost, ran])], [True, False])

    def test_run_sends_the_code_if_asked(self):
        (self.b / "show.py").rename(self.b / "m.py")
        (self.b / "m.py").write_text("print('sent', open('prompt.txt').read())\n")
        (self.b / "prompt.txt").write_text("new")
        run = ["run", "--cpu-only", "--code", ".", "--", "python3", "m.py"]
        said = self.cli(*run[:2], "-n", "here", *run[2:])
        self.assertIn("  Runs in: ~/b on this machine, or a copy on another node\n", said)
        self.assertEqual(self.log("here"), "sent new\n")
        # The directory of the submission is gone when the job starts: it uses the code that came along.
        self.cli("run", "--cpu-only", "-n", "hold", "--", "sleep", "1")
        self.cli(*run[:2], "-n", "copy", "--after", "hold", *run[2:])
        res = mcp_server._tool_run_job({"cmd": "python3 m.py", "code": ["."], "cpu_only": True, "name": "agent", "after": ["hold"], "workdir": str(self.b)})
        self.assertIn("a copy on another node", res["runs_in"])
        while hub_api.get("/v1/task/hold")["task"]["state"] not in ("running", "done"):
            time.sleep(0.05)
        self.b.rename(self.home / "moved")
        self.cd(self.home)
        for name in ("copy", "agent"):
            self.assertEqual(self.log(name), "sent new\n")
        self.assertEqual(sorted(p.name for p in self.a.iterdir()), [".x-sched", "b", "show.py"])
        self.assertEqual(sorted(p.name for p in (self.a / "b").iterdir()), ["m.py", "prompt.txt"])

    def test_a_job_that_reads_outputs_runs_where_they_are(self):
        (self.b / "sub").mkdir()
        (self.b / "sub" / "read.py").write_text("print(open('out.txt').read())\n")
        self.submit("writer", "--outputs", "out.txt", "--cmd", "echo result > out.txt")
        said = self.cli("run", "--cpu-only", "-n", "reader", "--after", "writer", "--", "python3", "sub/read.py")
        self.assertIn("goes along because writer declares # outputs=", said)
        self.assertEqual(self.log("reader"), "result\n\n")
        # The command names no file. All of the project goes along nevertheless, for a node that does not have it.
        self.cli("run", "--cpu-only", "-n", "hold", "--", "sleep", "1")
        self.cli("run", "--cpu-only", "-n", "elsewhere", "--after", "writer,hold", "--", "python3 -c 'import show; print(open(\"out.txt\").read())'")
        (self.a / "b").unlink()
        self.b.rename(self.home / "moved")
        self.cd(self.home)
        (self.a / "b").mkdir()
        (self.a / "b" / "out.txt").write_text("result")
        self.assertEqual(self.log("elsewhere"), f"B True {self.a / 'b'}\nresult\n")

    def test_ctl_submit_leaves_other_projects_and_later_edits_alone(self):
        self.submit("in-b", "--cmd", "python3 show.py")
        self.assertEqual(self.log("in-b"), f"B True {self.b}\n")

        # The project the cluster was started in: an edit made while the job waits must survive, and is what runs.
        self.cd(self.a)
        self.cli("run", "--cpu-only", "-n", "first", "--", "sleep", "1")
        self.submit("in-a", "--after", "first", "--cmd", "python3 show.py")
        (self.a / "show.py").write_text(SHOW.format("A2"))
        self.assertEqual(self.log("in-a"), f"A2 True {self.a}\n")
        self.submit("in-a-tied", "--outputs", "out.txt", "--cmd", "python3 show.py > out.txt")
        self.finish("in-a-tied")
        self.assertEqual((self.a / "out.txt").read_text(), f"A2 True {self.a}\n")

        # The workspace is A. Another project gets a directory in it, and does not replace the show.py of A.
        self.cd(self.b)
        self.cli("run", "--cpu-only", "-n", "second", "--", "sleep", "1")
        self.submit("tied", "--after", "second", "--outputs", "out.txt", "--cmd", "python3 show.py > out.txt")
        (self.a / "b").unlink()                                           # a node without ~/b, and with an older copy in its workspace
        self.b.rename(self.home / "moved")
        (self.a / "b").mkdir()
        (self.a / "b" / "show.py").write_text("print('mine')")
        doc = self.finish("tied")
        self.assertEqual(doc["task"]["state"], "failed")
        self.assertIn(f"box: code snapshot would replace show.py in {self.a / 'b'}, which x-sched did not write", job_report.failure_notes(doc))
        (self.a / "b" / "show.py").unlink()
        with redirect_stdout(io.StringIO()):
            xctl.main(["retry", "tied"])
        self.assertEqual(self.finish("tied")["task"]["state"], "done")
        self.assertEqual((self.a / "b" / "out.txt").read_text(), f"B True {self.a / 'b'}\n")
        self.assertEqual((self.a / "show.py").read_text(), SHOW.format("A2"))

    def test_mcp_needs_to_know_the_project(self):
        res = mcp_server._tool_run_job({"cmd": "python3 show.py", "cpu_only": True, "name": "agent"})
        self.assertEqual(res["runs_in"], "~/b")
        self.assertEqual(self.log("agent"), f"B True {self.b}\n")
        os.environ["CLAUDE_PROJECT_DIR"] = str(self.a)
        self.assertEqual(mcp_server._tool_run_job({"cmd": "true", "cpu_only": True})["runs_in"], str(self.a))
        sent = mcp_server._tool_run_job({"cmd": "python3 show.py", "cpu_only": True, "name": "sent", "code": ["show.py"]})
        self.assertEqual(sent["runs_in"], f"{self.a} on this machine, or a copy on another node")
        self.assertEqual(self.log("sent"), f"A True {self.a}\n")
        for path in ("/", str(self.home)):
            os.environ["CLAUDE_PROJECT_DIR"] = path
            with self.assertRaisesRegex(ValueError, "workdir"):
                mcp_server._tool_run_job({"cmd": "true"})
        self.assertEqual(mcp_server._tool_run_job({"cmd": "true", "cpu_only": True, "workdir": str(self.b)})["runs_in"], "~/b")


class SettleDirTests(unittest.TestCase):
    """What an agent decides, without a Hub."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name).resolve()
        self.home, self.work, self.src = (self.root / d for d in ("home", "work", "src"))
        for d in (self.home, self.work, self.src):
            d.mkdir()
        env = mock.patch.dict(os.environ, HOME=str(self.home))
        env.start()
        self.addCleanup(env.stop)
        self.agent = self.start()

    def start(self, **cfg):
        path = self.root / "agent.json"
        (self.root / "key").write_text("k")
        path.write_text(json.dumps({**dict(host="n1", hub="http://127.0.0.1:1", key_file=str(self.root / "key"),
                                           root=str(self.root / "state"), work=str(self.work)), **cfg}))
        return A.Agent(str(path))

    def wait_until_ended(self, attempt: str) -> None:
        for _ in range(1500):
            with self.agent.lock:                                         # or it could be between `waiting` and `jobs`
                if (self.agent.jobs.get(attempt) or {"ended": attempt not in self.agent.waiting}).get("ended"):
                    return
            time.sleep(0.02)
        self.fail(f"{attempt} did not end")

    def snapshot(self, _code: list | None = None, _place: str = "", **files: str) -> dict:
        """Pack files the way a client does, and put them where the agent has already downloaded them."""
        pack = Path(tempfile.mkdtemp(dir=self.root))
        for name, text in files.items():
            (pack / name).parent.mkdir(parents=True, exist_ok=True)
            (pack / name).write_text(text)
        sha, data = code_files.pack_code(list(files), str(pack))
        cache = Path(self.agent.path("code", sha + ".tgz"))
        cache.parent.mkdir(exist_ok=True)
        cache.write_bytes(data)
        return dict(code_sha=sha, code=_code or list(files), code_dir="/submitted/elsewhere", dir_id="x", place=_place)

    def test_directory_is_found_under_the_names_other_nodes_use(self):
        with mock.patch.dict(os.environ, HOME="/laptop/me", PWD="/laptop/me/ws/proj"):
            with mock.patch.object(workdir, "here", return_value="/laptop/me/ws/proj"):
                places = workdir.submission(work_root="/laptop/me/ws")["workdir"]
        self.assertEqual(places, ["/laptop/me/ws/proj", "~/ws/proj", "proj"])
        (self.root / "link").symlink_to(self.src)
        self.assertEqual(workdir.submission(str(self.root / "link" / "p"), str(self.src))["workdir"],
                         [str(self.root / "link" / "p"), "p", str(self.src / "p")])
        cmd = dict(workdir=places)
        self.assertEqual(self.agent._settle_dir(cmd), (None, "workdir missing on host: /laptop/me/ws/proj"))
        (self.work / "proj").mkdir()
        self.assertEqual(self.agent._settle_dir(cmd), (str(self.work / "proj"), None))
        (self.home / "ws" / "proj").mkdir(parents=True)
        self.assertEqual(self.agent._settle_dir(cmd), (str(self.home / "ws" / "proj"), None), "as shown by `Runs in: ~/ws/proj`")

    def test_a_directory_counts_only_with_the_scripts_of_the_job(self):
        # The cluster was started in ~/p, so ~/p is the workspace there. Every node has a workspace: that is no evidence.
        places = ["/laptop/me/p", "~/p", "."]
        self.assertEqual(self.agent._settle_dir(dict(workdir=places)), (None, "workdir missing on host: /laptop/me/p"))
        sha = {n: hashlib.sha256(n.encode()).hexdigest()[:16] for n in ("train.py", "model.py", "a.yaml")}
        cmd = dict(workdir=places, dir_id="x", dir_needs=["train.py"], dir_files=sha)
        self.assertEqual(self.agent._settle_dir(cmd), (None, f"workdir missing on host: {self.work} has no train.py"))
        self.assertEqual(job_report._humanize_reason("lost: workdir missing on host: /w has no train.py"), "/w has no train.py")
        for name in sha:
            (self.work / name).write_text("of another project")
        self.assertEqual(self.agent._settle_dir(cmd), (None, f"workdir missing on host: {self.work} has a different train.py, which is an old copy or belongs to another project"))
        for name in sha:
            (self.work / name).write_text(name)
        self.assertEqual(self.agent._settle_dir(cmd), (str(self.work), None))
        self.assertNotIn("_notes", cmd)

        mine = self.home / "p"
        mine.mkdir()
        self.assertEqual(self.agent._settle_dir(cmd)[0], str(self.work), "an empty ~/p is not the project")
        (mine / "train.py").write_text("train.py")
        (mine / "a.yaml").write_text("lr: 1")
        self.assertEqual(self.agent._settle_dir(cmd), (str(mine), None))
        self.assertEqual(cmd["_notes"], [f"n1 has no model.py in {mine}. Your copy had it at submission.",
                                         f"a.yaml in {mine} differs from your copy at submission. The job uses the version on n1."])
        same = dict(cmd, _notes=[], dir_id=A.dir_id(str(mine)), dir_needs=["gone.py"])
        self.assertEqual((self.agent._settle_dir(same), same["_notes"]), ((str(mine), None), []), "edits on the submitting machine are meant")

    def test_code_runs_in_place_only_where_it_is_the_same(self):
        cmd = dict(self.snapshot(train="new"), code_dir=str(self.src))
        (self.src / "train").write_text("old copy of another machine")
        self.assertEqual(self.agent._settle_dir(cmd), (str(self.work), None))
        self.assertEqual((self.work / "train").read_text(), "new")
        (self.src / "train").write_text("new")                            # a shared filesystem
        self.assertEqual(self.agent._settle_dir(cmd), (str(self.src), None))
        (self.src / "train").write_text("edited since")                   # the machine that submitted the job
        self.assertEqual(self.agent._settle_dir(dict(cmd, dir_id=A.dir_id(str(self.src)))), (str(self.src), None))
        self.assertEqual(self.agent._settle_dir(dict(cmd, dir_id=A.dir_id(str(self.src)), in_workspace=True)), (str(self.work), None))
        self.assertEqual((self.src / "train").read_text(), "edited since")
        self.agent = self.start(code_sync=True, work=str(self.src))       # even a workspace that belongs to x-sched
        self.assertEqual(self.agent._settle_dir(dict(cmd, dir_id=A.dir_id(str(self.src)))), (str(self.src), None))
        self.assertEqual((self.src / "train").read_text(), "edited since")

    def test_the_results_of_an_earlier_job_stay(self):
        first = dict(self.snapshot(_place="p", **{"a.py": "1"}), outputs=["results/run1", "models"])
        self.assertEqual(self.agent._settle_dir(first), (str(self.work / "p"), None))
        code = [f"models/net{ext}" for ext in SOURCE_EXT if ext not in (".md", ".rst", ".ipynb", ".js", ".ts", ".tsx")]
        for name in ("results/run1/m.json", "results/run2/m.json", *code):
            (self.work / "p" / name).parent.mkdir(parents=True, exist_ok=True)
            (self.work / "p" / name).write_text("written by a job on this node")
        old = {"a.py": "2", "results/run1/m.json": "older copy from the laptop"}
        for agent in (self.agent, self.start(host="n2")):                 # also if another agent shares the workspace
            self.agent = agent
            later = dict(self.snapshot(["."], "p", **old), attempt="u~1")
            self.assertEqual(self.agent._settle_dir(later), (str(self.work / "p"), None), "it does not stop a job that has nothing to do with it")
            self.assertEqual((self.work / "p/results/run1/m.json").read_text(), "written by a job on this node")
            self.assertIn("Kept the version of results/run1/m.json", later["_notes"][0])
        for code, files, said in ((["."], {"results/run2/m.json": "x"}, "results/run2/m.json"), *((["."], {name: "x"}, name) for name in code),
                                  ([".", "results/run1/m.json"], old, "results/run1/m.json")):
            self.assertEqual(self.agent._settle_dir(self.snapshot(code, "p", **files)),
                             (str(self.work / "p"), f"code snapshot would replace {said} in {self.work}/p, which x-sched did not write"),
                             "nobody declared it, it is code, or the command names it")
        for place, out in (("q", "out"), ("q", "more"), ("r", "out")):
            self.agent._settle_dir(dict(self.snapshot(_place=place, **{"a.py": "1"}), outputs=[out]))
        self.assertEqual([self.agent._on_record("outputs", place) for place in "pqr"], [{"results/run1", "models"}, {"out", "more"}, {"out"}])

    def test_the_agent_learns_what_the_job_writes(self):
        header = dict(code_dir="/p", place="p", outputs=["./results/", "none"])
        self.assertEqual(workdir.run_fields(header, True), dict(code_dir="/p", place="p", in_workspace=True, outputs=["results"]))
        self.assertEqual(workdir.run_fields(header), dict(code_dir="/p", place="p"))

    def test_snapshots_do_not_pile_up(self):
        old, used, legacy, new = (self.snapshot(**{"a.py": str(i)})["code_sha"] for i in range(4))
        cache = lambda sha: Path(self.agent.path("code", sha + ".tgz"))
        cache(legacy).with_suffix(".applied").touch()
        data = cache(new).read_bytes()
        cache(new).unlink()
        for sha in (old, used, legacy):
            os.utime(cache(sha), (time.time() - 4 * 86400,) * 2)
        self.assertIsNone(self.agent._fetch_code(used)[1])
        with mock.patch.object(self.agent.client, "call", return_value=data):
            self.assertEqual(self.agent._fetch_code(new), (data, None))
        self.assertEqual([cache(sha).exists() for sha in (old, used, legacy, new)], [False, True, True, True], "only what nothing has used for days goes")

    def test_a_job_without_code_runs_and_says_so(self):
        for place, where in (("/submitted/elsewhere", self.work), (str(self.src), self.src)):
            cmd = dict(code_dir=place, dir_id="x", git_commit="a" * 40)
            self.assertEqual(self.agent._settle_dir(cmd), (str(where), None))
            self.assertIn("No code came with this job", cmd["_notes"][0])
        self.assertIn("were not compared with yours", cmd["_notes"][0])

    def test_only_files_written_by_x_sched_are_replaced(self):
        first, second = self.snapshot(train="1", lib="1"), self.snapshot(train="2", extra="2")
        mine = self.work / "notes"
        mine.write_text("mine")
        for cmd in (first, second, first):                                # the older snapshot again: a retry has to run its own code
            self.assertEqual(self.agent._settle_dir(cmd), (str(self.work), None))
        self.assertEqual([(self.work / n).read_text() for n in ("train", "lib", "extra")], ["1", "1", "2"])

        (self.work / "train").write_text("edited here")
        third = self.snapshot(train="3", lib="3", fresh="3")
        refused = (str(self.work), f"code snapshot would replace train in {self.work}, which x-sched did not write")
        self.assertEqual(self.agent._settle_dir(third), refused)
        self.assertEqual([(self.work / n).read_text() for n in ("train", "lib")], ["edited here", "1"])
        self.assertFalse((self.work / "fresh").exists(), "a refused snapshot changes nothing")
        self.agent = self.start(code_sync=True)                           # the workspace belongs to x-sched
        self.assertEqual(self.agent._settle_dir(third), (str(self.work), None))
        self.assertEqual((self.work / "train").read_text(), "3")
        self.assertEqual(mine.read_text(), "mine")

    def test_a_file_with_the_same_content_is_not_taken_over(self):
        first = self.snapshot(utils="1", train="1")
        (self.work / "utils").write_text("1")                             # project A, where the cluster was started
        self.assertEqual(self.agent._settle_dir(first), (str(self.work), None))
        self.assertEqual(self.agent._settle_dir(self.snapshot(utils="2", train="1"))[1],       # B, a copy of A, has moved on
                         f"code snapshot would replace utils in {self.work}, which x-sched did not write")
        self.assertEqual((self.work / "utils").read_text(), "1")

    def test_results_stay_and_links_are_not_replaced(self):
        first = self.snapshot(**{"train.py": "1", "results.csv": "run\n"})
        self.assertEqual(self.agent._settle_dir(first), (str(self.work), None))
        (self.work / "results.csv").write_text("run\n1\n")               # a job has added a line
        for cmd in (first, self.snapshot(**{"train.py": "2", "results.csv": "run\n"})):
            self.assertEqual(self.agent._settle_dir(cmd), (str(self.work), None))
            self.assertEqual((self.work / "results.csv").read_text(), "run\n1\n")
            self.assertIn("Kept the version of results.csv", cmd["_notes"][0])
        self.assertEqual((self.work / "train.py").read_text(), "2")
        for name in ("made-by-a-job.csv", "metrics.json", "all_results.json", "log-3.json"):
            (self.work / name).write_text("2")
            self.assertEqual(self.agent._settle_dir(self.snapshot(**{name: "1"})), (str(self.work), None))
        for name in ("logging.json", "config.json"):
            (self.work / name).write_text("2")
            self.assertIn(f"would replace {name}", self.agent._settle_dir(self.snapshot(**{name: "1"}))[1])

        prompt = self.work / "prompt.txt"                                # it was here before x-sched: an input, in another version
        prompt.write_text("old")
        os.utime(prompt, (1, 1))
        self.assertEqual(self.agent._settle_dir(self.snapshot(**{"prompt.txt": "new"}))[1],
                         f"code snapshot would replace prompt.txt in {self.work}, which x-sched did not write")

        disk = self.work / "disk"
        disk.symlink_to(self.root / "not-mounted")
        (self.work / "latest").symlink_to(self.root / "gone")
        for files, blocked in (({"disk/a.py": "1"}, "disk"), ({"latest": "1"}, "latest")):
            self.assertEqual(self.agent._settle_dir(self.snapshot(**files))[1],
                             f"code snapshot would replace {blocked} in {self.work}, which x-sched did not write")
        self.assertTrue(disk.is_symlink())

    def test_a_job_may_change_the_files_it_came_with(self):
        self.assertEqual(self.agent._settle_dir(self.snapshot(**{"train.py": "0"})), (str(self.work), None))
        other = self.start(host="n2", root=str(self.root / "state-2"))                              # another agent wrote the last version
        cmd = self.snapshot(**{"state.json": "0", "train.py": "1"})
        shutil.copytree(self.agent.path("code"), other.path("code"), dirs_exist_ok=True)
        self.assertEqual(other._settle_dir(cmd), (str(self.work), None))
        (self.work / "state.json").write_text("1")
        self.assertEqual(self.agent._settle_dir(dict(cmd)), (str(self.work), f"code snapshot would replace state.json in {self.work}, which x-sched did not write"),
                         "a job that has not run here did not write it")
        (self.work / "train.py").write_text("edited")
        retry = dict(cmd, rerun=True)
        self.assertEqual(other._settle_dir(retry), (str(self.work), None), "a retry goes on with what the first attempt left")
        self.assertEqual([(self.work / name).read_text() for name in ("state.json", "train.py")], ["1", "edited"])
        self.assertEqual(retry["_notes"], [f"Kept the version of state.json, train.py that is in {self.work} on n2. It differs from the one you submitted."])

    def test_a_file_that_is_only_spelled_in_another_way(self):
        # macOS and Windows have one file for both names. Removing the old name would remove the new one.
        one_file = (self.root / "HOME").exists()
        old = self.snapshot(["."], "p", **{"Conf/a.cfg": "1", "Utils/__init__.py": "1", "Utils/x.py": "1", "u\u0308.txt": "1", "Main.py": "1"})
        self.agent._settle_dir(old)
        home = self.work / "p"
        (home / "Utils" / "made.log").write_text("by a job")
        new = self.snapshot(["conf", "utils", "main.py", "\u00fc.txt"], "p", **{"conf/a.cfg": "1", "utils/__init__.py": "1", "utils/x.py": "2", "\u00fc.txt": "1", "main.py": "1"})
        for _ in range(2):
            self.assertEqual(self.agent._settle_dir(new), (str(home), None))
            for name, text in {"conf/a.cfg": "1", "utils/__init__.py": "1", "utils/x.py": "2", "\u00fc.txt": "1", "main.py": "1"}.items():
                self.assertEqual((home / name).read_text(), text, name)
        both = self.snapshot(["."], "q", **{"Net/a.py": "1", "net/a.py": "1", "main": "1"})         # a Mac sends both if the code imports `net.a`
        for cmd in (both, self.snapshot(["."], "q", main="1")):
            self.assertEqual(self.agent._settle_dir(cmd), (str(self.work / "q"), None))
        self.assertEqual([p.name for p in (self.work / "q").iterdir()], ["main"])
        if one_file:
            self.assertEqual(sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file()),
                             ["conf/a.cfg", "main.py", "utils/__init__.py", "utils/made.log", "utils/x.py", "\u00fc.txt"], "imports look at the exact name")
            (home / "conf" / "a.cfg").write_text("edited here")
            self.assertIn("would replace CONF/a.cfg", self.agent._settle_dir(self.snapshot(["."], "p", **{"CONF/a.cfg": "1"}))[1])
            self.assertEqual((home / "conf" / "a.cfg").read_text(), "edited here")

    def test_agents_that_share_a_workspace_update_each_others_files(self):
        self.agent._settle_dir(self.snapshot(train="1"))
        other = self.start(host="n2")
        self.assertEqual(other._settle_dir(self.snapshot(train="2")), (str(self.work), None))
        self.assertEqual(self.agent._settle_dir(self.snapshot(train="3")), (str(self.work), None))
        self.assertEqual((self.work / "train").read_text(), "3")

    def test_a_job_starts_with_its_own_version_of_the_code(self):
        first, second = (dict(self.snapshot(train=v), attempt=f"{v}~1") for v in "12")
        seen, now = [], [1000.0]
        def start(cmd):
            self.agent._with_code(cmd, lambda cwd, err: seen.append((now[0], err or (self.work / "train").read_text())))
        me, clock, pause = threading.get_ident(), time.time, time.sleep
        def pass_time(seconds):
            if threading.get_ident() != me:                               # an agent of an earlier test
                return pause(seconds)
            now[0] += seconds
        with (mock.patch.object(A.time, "time", side_effect=lambda: now[0] if threading.get_ident() == me else clock()),
              mock.patch.object(A.time, "sleep", side_effect=pass_time)):
            start(first)
            self.agent.jobs["1~1"] = dict(name="one", cwd=str(self.work), code=first["code_sha"], t0=990.0)      # may still be reading its modules
            start(first)
            self.assertEqual(seen, [(1000.0, "1")] * 2, "the same version need not wait")
            start(second)
            self.assertEqual(seen[2:], [(1050.0, "2")])
            self.agent.jobs["1~1"].update(t0=1050.0, ended=True)
            start(first)
            self.assertEqual(seen[3:], [(1050.0, "1")], "a job that has ended is not waited for")
            for n in range(5):
                self.agent.jobs[f"{n}"] = dict(name="many", cwd=str(self.work), code="x", t0=1050.0 + 50 * n)
            start(second)
            self.assertEqual(seen[4:], [(1170.0, "2")], "a stream of starts does not hold up other versions forever")
            self.agent.jobs.clear()
            other, third = self.snapshot(tool="1"), dict(self.snapshot(train="3"), attempt="3~1")
            self.agent._settle_dir(other)
            self.agent.jobs["o~1"] = dict(name="other", cwd=str(self.work), code=other["code_sha"], t0=now[0])
            start(third)
            self.assertEqual(seen[5:], [(1170.0, "3")], "nor does a job of the same project that uses other files")
            self.assertFalse(os.path.exists(self.agent.path("logs", "other.log")), "it need not know")
        self.agent.jobs.clear()

    def test_code_is_checked_again_after_waiting_for_inputs(self):
        first, second = (dict(self.snapshot(train=v), cmd="run", name=v, task=v, attempt=f"{v}~1", script="cat train", gpu_gib=0, cpu=1) for v in "12")
        self.agent.handle(dict(first, wait_stage=["big"]))
        while "_dir" not in self.agent.waiting["1~1"]:
            time.sleep(0.01)
        self.assertEqual(self.agent._settle_dir(second), (str(self.work), None))
        self.agent.stages["big"] = "ok"
        for _ in range(300):
            with self.agent.lock:                                         # or it could be looking at a job that is just being started
                self.agent.reap()
            if (log := Path(self.agent.path("logs", "1.log"))).exists() and log.read_text():
                break
            time.sleep(0.02)
        self.assertEqual(log.read_text(), "1")

    def test_every_item_of_an_array_runs_the_same_code(self):
        first, second = self.snapshot(train="1"), self.snapshot(train="2")
        cmd, items = dict(first, cmd="run", name="a", task="a", attempt="a~1", script="cat train", gpu_gib=0, cpu=1, array=True, item_proto="env"), iter([0, 1, None])
        def lease(job):
            self.agent._settle_dir(second)                               # another job has started in the meantime
            return next(items)
        with mock.patch.object(self.agent, "lease", side_effect=lease), mock.patch.object(self.agent, "report_item"):
            self.agent.handle(cmd)
            self.wait_until_ended("a~1")
        self.assertEqual(Path(self.agent.path("logs", "a.log")).read_text().replace("\n", ""), "11")

    def test_an_interrupted_update_is_finished_and_running_jobs_are_told(self):
        self.agent._settle_dir(self.snapshot(a="1", b="1"))
        second, real = self.snapshot(a="2", b="2"), os.replace
        with mock.patch.object(os, "replace", side_effect=lambda s, d: (_ for _ in ()).throw(OSError("disk full")) if d.endswith("/b") else real(s, d)):
            self.assertIn("disk full", self.agent._settle_dir(second)[1])
        self.assertEqual(sorted(p.name for p in self.work.iterdir()), [".x-sched", "a", "b"])
        self.assertEqual([(self.work / n).read_text() for n in "ab"], ["2", "1"])
        self.assertEqual(self.agent._settle_dir(self.snapshot(a="3", b="1")), (str(self.work), None), "the half-written version is ours as well")
        self.agent.jobs["old"] = dict(name="old-job", cwd=str(self.work))
        self.agent.jobs["own"] = dict(name="own-dir", cwd=str(self.src))
        self.addCleanup(self.agent.jobs.clear)
        self.assertEqual(self.agent._settle_dir(second), (str(self.work), None))
        self.assertEqual([(self.work / n).read_text() for n in "ab"], ["2", "2"])
        self.assertIn(f"has replaced or removed a, b in {self.work}", Path(self.agent.path("logs", "old-job.log")).read_text())
        self.assertFalse(os.path.exists(self.agent.path("logs", "own-dir.log")))

    def test_files_from_earlier_versions_are_recognized(self):
        def before(**files):                                              # 3.4.1 kept the archive but no record of what it wrote
            tgz = Path(self.agent.path("code", self.snapshot(**files)["code_sha"] + ".tgz"))
            tgz.with_suffix(".applied").write_text("1")
            return tgz.stat().st_mtime

        t = before(train="old", mine="same", other="x")
        for name, text, age in (("train", "old", 0), ("mine", "same", -60), ("other", "x", 0)):
            (self.work / name).write_text(text)
            os.utime(self.work / name, (t + age, t + age))                # `mine` was there first, so 3.4.1 skipped it
        self.assertEqual(self.agent._settle_dir(self.snapshot(train="new")), (str(self.work), None))
        self.assertEqual((self.work / "train").read_text(), "new")
        self.assertEqual(self.agent._settle_dir(self.snapshot(other="y")), (str(self.work), None), "also files of later snapshots")
        self.assertIn("would replace mine", self.agent._settle_dir(self.snapshot(mine="changed"))[1])

        later = time.time() + 60                                          # 3.4.1 again for a while, then this version
        tgz = Path(self.agent.path("code", self.snapshot(train="back")["code_sha"] + ".tgz"))
        tgz.with_suffix(".applied").write_text("1")
        (self.work / "train").write_text("back")
        for path in (tgz, tgz.with_suffix(".applied"), self.work / "train"):
            os.utime(path, (later, later))
        self.assertEqual(self.agent._settle_dir(self.snapshot(train="again")), (str(self.work), None))

    def test_a_job_that_cannot_be_started_is_given_back(self):
        gone, sent = self.root / "gone", []
        with mock.patch.object(self.agent, "emit", side_effect=lambda ev, **kw: sent.append((ev, kw.get("reason")))):
            for n, (d, why) in enumerate(((gone, f"lost: workdir missing on host: {gone}"), (self.src, "lost: cannot start the job: PermissionError: no"))):
                with mock.patch.object(A.subprocess, "Popen", side_effect=PermissionError("no")) if d == self.src else contextlib.nullcontext():
                    self.agent.launch(dict(name="j", task="j", attempt=f"j~{n}", script="true", _dir=str(d), gpu_gib=0, cpu=1))
                self.assertEqual((sent.pop(), sent, self.agent.jobs), (("exit", why), [], {}))

    def test_modules_of_another_project_are_not_importable(self):
        (self.work / "sub").mkdir()
        env = self.agent.job_environment(dict(name="j", attempt="j~1", _dir=str(self.work / "sub"), gpu_gib=0, cpu=1))
        self.assertEqual([p for p in env["PYTHONPATH"].split(":") if p.startswith(str(self.work))], [str(self.work / "sub")])

    # ---- one directory for each project
    def test_projects_do_not_share_a_directory(self):
        home = {place: self.work / place for place in ("proj/a", "proj/b")}
        for place in (*home, "proj/a"):
            self.assertEqual(self.agent._settle_dir(self.snapshot(["."], place, **{"train.py": place, "conf/x.yaml": place})), (str(home[place]), None))
        self.assertEqual([(d / "train.py").read_text() for d in home.values()], list(home))
        (home["proj/a"] / "last.pt").write_text("weights of a")
        self.agent._settle_dir(self.snapshot(["."], "proj/b", **{"other.py": "b"}))
        self.assertEqual(sorted(p.name for p in home["proj/a"].iterdir()), ["conf", "last.pt", "train.py"], "only files of b are replaced")
        self.assertEqual(self.agent._settle_dir(dict(code_dir="/submitted/elsewhere", dir_id="x", place="proj/new")), (str(self.work / "proj" / "new"), None))

        # `x-sched run` without --code wants a copy that somebody looks after, not what an earlier job brought.
        cmd = dict(workdir=["/laptop/proj/b", "proj/b"], dir_id="x")
        self.assertEqual(self.agent._settle_dir(cmd), (None, f"workdir missing on host: {home['proj/b']} is only a copy that an earlier job with --code brought"))
        self.assertEqual(job_report._humanize_reason(f"lost: {self.agent._settle_dir(cmd)[1]}"), f"{home['proj/b']} is only a copy that an earlier job with --code brought")

    def test_the_hub_finds_a_project_that_runs_in_place(self):
        here = dict(self.snapshot(["."], "p/a", train="1"), code_dir=str(self.src), dir_id=A.dir_id(str(self.src)), in_workspace=True)
        self.assertEqual(self.agent._settle_dir(here), (str(self.src), None))
        self.assertEqual((self.work / "p" / "a").resolve(), self.src)
        self.assertEqual(self.agent._settle_dir(here), (str(self.src), None))
        # The same directory name on another machine: its code must not get into the project behind the link.
        (self.src / "train").write_text("1")
        self.assertEqual(self.agent._settle_dir(self.snapshot(["."], "p/a", train="1")), (str(self.work / "p" / "a"), None))
        for files in (dict(train="2"), dict(train="1", new="2")):
            self.assertIn("would replace", self.agent._settle_dir(self.snapshot(["."], "p/a", **files))[1])
        self.assertEqual([(p.name, p.read_text()) for p in self.src.iterdir()], [("train", "1")])
        # A copy that was here before the link: what it had is not removed from the project.
        self.agent = self.start(host="n3", work=str(self.root / "w3"))
        self.agent._settle_dir(self.snapshot(["."], "p/a", train="1", new="1"))
        shutil.rmtree(self.root / "w3" / "p")
        self.assertTrue(A.link_dir(str(self.src), str(self.root / "w3" / "p" / "a")))
        (self.src / "new").write_text("1")
        self.assertEqual(self.agent._settle_dir(self.snapshot(["."], "p/a", train="1"))[1], None)
        self.assertEqual(sorted(p.name for p in self.src.iterdir()), ["new", "train"])
        # `code_sync` gives the workspace to x-sched, but not a project that a link leads to.
        self.agent = self.start(host="n3", work=str(self.root / "w3"), code_sync=True)
        self.assertEqual(self.agent._settle_dir(self.snapshot(["."], "p/a", train="2")), (str(self.root / "w3" / "p" / "a"), None))
        self.assertEqual([(d / "train").read_text() for d in (self.src, self.root / "w3" / "p" / "a")], ["1", "2"])
        # The workspace is below the project: a link would lead in circles.
        self.agent = self.start(work=str(self.src / "ws"))
        inside = dict(here, place="p")
        self.assertEqual(self.agent._settle_dir(inside), (str(self.src / "ws" / "p"), None))
        self.assertFalse((self.src / "ws" / "p").is_symlink())
        self.assertRegex("".join(inside["_notes"]), f"runs in {self.src}/ws/p and not in {self.src}, because the workspace is inside the project")

    def test_a_job_that_does_not_run_in_the_project_says_so(self):
        for n, (left, runs, says) in enumerate(((None, self.src, ""), ("notes.txt", None, "because .* is another directory. To have jobs run in"))):
            for came in (True, False):
                with self.subTest(left, came=came):
                    home = self.work / f"p{n}{came}"
                    cmd = dict(self.snapshot(["."], home.name, train="1") if came else dict(place=home.name), code_dir=str(self.src), dir_id=A.dir_id(str(self.src)), in_workspace=True)
                    if left:
                        home.mkdir()
                        (home / left).touch()
                    self.assertEqual(self.agent._settle_dir(cmd), (str(runs or home), None))
                    self.assertRegex("".join(cmd.get("_notes", [""])[:1]), says or "^$")
                    if left == "notes.txt":
                        self.assertIn("notes.txt", [p.name for p in home.iterdir()])
                        self.assertEqual(len(cmd["_notes"]), 1 if came else 2)

    # ---- one version after another
    def test_files_that_a_version_does_not_have_are_removed(self):
        first = self.snapshot(["."], "p", **{"train.py": "1", "model/__init__.py": "1", "model/deep/net.py": "1", "conf/a.yaml": "1", "table.csv": "", "keep.py": "1"})
        self.agent._settle_dir(first)
        home = self.work / "p"
        (home / "model" / "__pycache__").mkdir()
        (home / "model" / "__pycache__" / "x.pyc").touch()
        (home / "table.csv").write_text("a job has added a line")
        (home / "keep.py").write_text("edited here")
        (home / "last.pt").write_text("weights")
        self.agent.jobs["old"] = dict(name="old-job", cwd=str(home), t0=0)
        second = self.snapshot(["."], "p", **{"train.py": "1", "model.py": "2"})
        self.assertEqual(self.agent._settle_dir(second), (str(home), None))
        self.agent.jobs.clear()
        self.assertEqual(sorted(str(p.relative_to(home)) for p in home.rglob("*")), ["keep.py", "last.pt", "model.py", "table.csv", "train.py"])
        self.assertEqual(second["_notes"], [
            f"Kept keep.py in {home} on n1. The version you submitted does not have it, but it has changed since x-sched wrote it.",
            f"Removed conf/a.yaml, model/__init__.py, model/deep/net.py from {home} on n1: left over from an older version of the code."])
        self.assertIn("has replaced or removed conf/a.yaml, model/__init__.py, model/deep/net.py in", Path(self.agent.path("logs", "old-job.log")).read_text())
        (home / "keep.py").unlink()
        self.assertEqual(self.agent._settle_dir(first), (str(home), None))
        self.assertEqual((home / "model" / "deep" / "net.py").read_text(), "1", "a retry of the older job gets them back")

        # With --code PATHS, only what is below these paths, and modules that Python would import instead of the new ones.
        self.agent._settle_dir(self.snapshot(["conf", "model.py"], "p", **{"conf/b.yaml": "3", "model.py": "3"}))
        self.assertEqual(sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file()), ["conf/b.yaml", "keep.py", "last.pt", "model.py", "table.csv", "train.py"])
        self.agent._settle_dir(self.snapshot(["model"], "p", **{"model/net.py": "4"}))
        self.assertFalse((home / "model.py").exists(), "it would hide the package")

    def test_inputs_that_only_the_node_has_stay(self):
        home = self.work / "p"
        self.agent._settle_dir(self.snapshot(["."], "p", **{"a.py": "1", "in.csv": "1", "raw/x.csv": "1", "rawer.csv": "1"}))
        cmd = dict(self.snapshot(["."], "p", **{"a.py": "1"}), keep_files=["./in.csv", "raw"])            # deleted here to save space, or made later
        self.assertEqual(self.agent._settle_dir(cmd), (str(home), None))
        self.assertEqual(sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file()), ["a.py", "in.csv", "raw/x.csv"])

    def test_data_that_another_job_has_sent_stays(self):
        home, there = self.work / "p", lambda: sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
        data = {"data/x.csv": "1", "data/y.csv": "1", "lib/net.so": "1"}
        first = dict(self.snapshot([".", "data", "lib/net.so"], "p", **{"a.py": "1", "old.py": "1"}, **data), extras=["data", "lib/net.so"])
        self.assertEqual(self.agent._settle_dir(first), (str(home), None))
        for agent in (self.agent, self.start(host="n2")):                 # also if another agent shares the workspace
            self.agent = agent
            later = self.snapshot([".", "a.py"], "p", **{"a.py": "1"})
            self.assertEqual(self.agent._settle_dir(later), (str(home), None))
            self.assertEqual(there(), ["a.py", "data/x.csv", "data/y.csv", "lib/net.so"], "the project still has them, but `--code .` leaves them behind")
        self.assertEqual(self.agent._settle_dir(dict(self.snapshot([".", "data/x.csv"], "p", **{"a.py": "1", "data/x.csv": "2"}), extras=["data/x.csv"])), (str(home), None))
        self.assertEqual((there(), (home / "data/x.csv").read_text()), (["a.py", "data/x.csv", "data/y.csv", "lib/net.so"], "2"), "a job that names one of them says nothing about the others")
        last = dict(self.snapshot([".", "./data/"], "p", **{"a.py": "1", "data/y.csv": "1"}), extras=["data"])
        self.assertEqual(self.agent._settle_dir(last), (str(home), None))
        self.assertEqual(there(), ["a.py", "data/y.csv", "lib/net.so"], "here, the project has one of them no more")
        self.assertIn("Removed data/x.csv from", last["_notes"][0])

    def test_code_that_git_ignores_no_longer(self):
        home, there = self.work / "p", lambda: sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
        gen = {"gen/a.py": "1", "gen/b.py": "1", "gen/t.csv": "1"}
        self.agent._settle_dir(dict(self.snapshot([".", "gen"], "p", main="1", **gen), extras=["gen"]))
        self.agent._settle_dir(self.snapshot(["."], "p", main="1"))
        self.assertEqual(there(), ["gen/t.csv", "main"], "the project may still have the table. Code comes with each job that needs it")
        self.agent._settle_dir(dict(self.snapshot([".", "gen"], "p", main="1", **gen), extras=["gen"]))
        self.agent._settle_dir(self.snapshot(["."], "p", main="1", **{"gen/a.py": "1"}))
        self.assertEqual(there(), ["gen/a.py", "main"], "now `--code .` brings gen, and that is all it has")
        self.agent._settle_dir(self.snapshot(["."], "p", main="1"))
        self.assertEqual(there(), ["main"], "and now it has no gen")
        for cmd in (dict(self.snapshot([".", "my.yaml"], "p", main="1", **{"my.yaml": "1"}), extras=["my.yaml"]), self.snapshot(["."], "p", main="1", **{"my.yaml": "1"}), self.snapshot(["."], "p", main="1")):
            self.assertEqual(self.agent._settle_dir(cmd), (str(home), None))
        self.assertEqual(there(), ["main"], "the same for a single file")

    def test_old_code_does_not_stay_because_git_ignores_its_directory(self):
        home, there = self.work / "p", lambda: sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
        self.agent._settle_dir(self.snapshot(["."], "p", main="1", **{"lib/helper.py": "1", "lib/conf.yaml": "1", "exp/old.py": "1"}))
        self.agent._settle_dir(dict(self.snapshot(["."], "p", main="2", **{"pkg/helper.py": "1"}), extras=["exp", "lib"]))
        self.assertEqual(there(), ["lib/conf.yaml", "main", "pkg/helper.py"], "`git mv` of the only file in lib that Git had, and exp is new in .gitignore")

    def test_what_a_version_would_not_bring_stays(self):
        home, there = self.work / "p", lambda: sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
        self.agent._settle_dir(dict(self.snapshot([".", "models/best.pt"], "p", main="1", **{"models/best.pt": "1", "models/legacy.py": "1", "models/legacy.yaml": "1"}), extras=["models/best.pt"]))
        self.agent._settle_dir(self.snapshot(["."], "p", main="1", **{"models/net.py": "1"}))
        self.assertEqual(there(), ["main", "models/best.pt", "models/net.py"], "the weights, but not the old code next to them")
        self.agent._settle_dir(self.snapshot([".", "models"], "p", main="1", **{"raw/x.csv": "1", "raw/old.csv": "1"}))
        self.assertEqual(there(), ["main", "models/best.pt", "raw/old.csv", "raw/x.csv"], "a directory in --code leaves data files behind")
        self.agent._settle_dir(dict(self.snapshot(["."], "p", main="1"), extras=["raw"]))
        self.assertEqual(there(), ["main", "models/best.pt", "raw/old.csv", "raw/x.csv"], "since this version, Git ignores it")
        self.agent._settle_dir(dict(self.snapshot([".", "raw"], "p", main="1", **{"raw/x.csv": "1"}), extras=["raw"]))
        self.assertEqual(there(), ["main", "models/best.pt", "raw/x.csv"], "this job names it, and has all of it")

    def test_what_stays_does_not_hide_the_new_code(self):
        home, there = self.work / "p", lambda: sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
        self.agent._settle_dir(dict(self.snapshot([".", "net"], "p", main="1", **{"net/__init__.py": "1", "net/w.pt": "1", "net/vocab.txt": "1"}), extras=["net"]))
        self.agent._settle_dir(self.snapshot(["."], "p", main="1", **{"net.py": "1"}))
        self.assertEqual(there(), ["main", "net.py", "net/vocab.txt", "net/w.pt"], "Python would import net/__init__.py")
        if (self.root / "HOME").exists():                                 # one file for both names
            self.agent._settle_dir(self.snapshot([".", "Net/W.pt"], "p", main="1", **{"Net/W.pt": "2"}))
            self.assertEqual((home / "net" / "w.pt").read_text(), "2")

    def test_a_copy_of_results_that_was_sent_stays(self):
        home, there = self.work / "p", lambda: sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
        sent = {"a.py": "1", "res/run1/conf.yaml": "1", "res/run1/net.py": "1", "res2/conf.yaml": "1"}
        self.agent._settle_dir(self.snapshot(["."], "p", **sent))
        self.assertEqual(self.agent._settle_dir(dict(self.snapshot(["."], "p", **{"a.py": "1"}), outputs=["res"])), (str(home), None))
        self.assertEqual(there(), ["a.py", "res/run1/conf.yaml"], "a job does not bring what is below its own outputs, except for code")
        self.agent._settle_dir(self.snapshot(["."], "p", **{"a.py": "1"}))
        self.assertEqual(there(), ["a.py", "res/run1/conf.yaml"])

    def test_a_file_can_become_a_directory_and_back(self):
        home = self.work / "p"
        versions = self.snapshot(["."], "p", settings="1"), self.snapshot(["."], "p", **{"settings/base": "2", "settings/more/x": "2"})
        for cmd in (*versions, *versions):
            self.assertEqual(self.agent._settle_dir(cmd), (str(home), None))
        self.assertEqual((home / "settings" / "base").read_text(), "2")
        (home / "settings" / "more" / "mine").write_text("mine")
        self.assertEqual(self.agent._settle_dir(versions[0])[1], f"code snapshot would replace settings in {home}, which x-sched did not write")
        self.assertEqual((home / "settings" / "base").read_text(), "2", "a refused version changes nothing")
        (home / "other").write_text("mine")
        self.assertEqual(self.agent._settle_dir(self.snapshot(["."], "p", **{"other/x": "1"}))[1], f"code snapshot would replace other in {home}, which x-sched did not write")
        (home / "settings" / "more" / "mine").unlink()
        (home / "settings" / "latest").symlink_to(self.src)               # a link to a directory is somebody's file as well
        self.assertEqual(self.agent._settle_dir(versions[0])[1], f"code snapshot would replace settings in {home}, which x-sched did not write")
        self.assertTrue((home / "settings" / "base").exists())

    def test_python_does_not_reuse_the_compiled_code_of_another_version(self):
        env = self.agent.job_environment(dict(name="j", attempt="j~1", _dir=str(self.work / "p"), gpu_gib=0, cpu=1))
        env["PYTHONPYCACHEPREFIX"] = str(self.root / "compiled")
        seen, stamps = [], []
        for version in "1213":                                            # the same size, within one second
            files = {"hp.py": f"LR = 0.{version}\n"} if version != "3" else {"train.py": ""}
            self.agent._settle_dir(self.snapshot(["."], "p", **files))
            if version != "3":
                stamps.append(int((self.work / "p" / "hp.py").stat().st_mtime))
                seen.append(subprocess.run([sys.executable, "-c", "import hp; print(hp.LR)"], cwd=self.work / "p", env=env, capture_output=True, text=True).stdout.strip())
        self.assertEqual(seen, ["0.1", "0.2", "0.1"])
        self.agent._settle_dir(self.snapshot(["."], "p", **{"hp.py": "LR = 0.4\n"}))          # written again after it was removed
        stamps.append(int((self.work / "p" / "hp.py").stat().st_mtime))
        self.assertEqual(stamps, sorted(set(stamps)), "each version has a second of its own")
        self.assertEqual(subprocess.run([sys.executable, "-c", "import hp; print(hp.LR)"], cwd=self.work / "p", env=env, capture_output=True, text=True).stdout, "0.4\n")

    def run_array(self, cmd: dict, between, items: int = 2, script: str = "cat train") -> str:
        """Run an array item by item, call `between(job, next item)` before each, and return its log."""
        numbers = iter([*range(items), None])
        def lease(job):
            i = next(numbers)
            if i is not None:
                between(job, i)
            return i
        with mock.patch.object(self.agent, "lease", side_effect=lease), mock.patch.object(self.agent, "report_item"):
            self.agent.handle(dict(cmd, cmd="run", name="a", task="a", attempt="a~1", script=script, gpu_gib=0, cpu=1, array=True, item_proto="env"))
            self.wait_until_ended("a~1")
        return Path(self.agent.path("logs", "a.log")).read_text()

    def test_the_log_of_an_array_names_the_items_that_failed(self):
        self.assertEqual(self.run_array(self.snapshot(["."], "p", train="1"), lambda *_: None, items=4, script="[ $XK_ITEM = 2 ] && kill -9 $$; exit $XK_ITEM"),
                         "[x-sched] Item 1 ended with exit code 1.\n[x-sched] Item 2 ended with exit code 137 (SIGKILL).\n[x-sched] Item 3 ended with exit code 3.\n")
        reports, script = [], 'while read -r i; do [ $i = 2 ] && exit 5; echo "$i $((i * 7))" >&"$XK_ACK_FD"; done'
        with mock.patch.object(self.agent, "lease", side_effect=[0, 1, 2]), mock.patch.object(self.agent, "report_item", side_effect=lambda _j, i, rc, _s: reports.append((i, rc))):
            self.agent.handle(dict(cmd="run", name="s", task="s", attempt="s~1", script=script, gpu_gib=0, cpu=1, array=True, item_proto="stdin"))
            self.wait_until_ended("s~1")
        self.assertEqual(reports, [(0, 0), (1, 7), (2, -1)])
        self.assertEqual(Path(self.agent.path("logs", "s.log")).read_text(), "[x-sched] Item 1 ended with exit code 7.\n[x-sched] Item 2 did not finish, because its worker stopped.\n")

    def test_items_run_the_code_of_their_array_whatever_happens_in_between(self):
        array, other = self.snapshot(["."], "p", train="1"), self.snapshot(["."], "p", train="2")
        peer = self.start(host="n2")                                      # another node with the same workspace, on a network filesystem
        self.assertEqual(self.run_array(array, lambda job, i: peer._settle_dir(other)), "11")
        def pull(job, i):                                                 # the node's own clone catches up: the array stays where it began
            self.agent._settle_dir(other)
            (self.src / "train").write_text("1" if i else "old")
        self.run_array(dict(array, code_dir=str(self.src)), pull, script='cat train; basename "$PWD"')
        self.assertEqual(Path(self.agent.path("logs", "a.log")).read_text().removeprefix("11"), "1p\n1p\n")

    def test_an_item_may_change_a_file_that_came_with_the_array(self):
        array = self.snapshot(["."], "p", **{"state.json": "0\n"})
        self.assertEqual(self.run_array(array, lambda job, i: None, items=3, script='cat state.json; echo "$XK_ITEM done" > state.json').splitlines()[0], "0")
        log = Path(self.agent.path("logs", "a.log")).read_text()
        self.assertEqual([line for line in log.splitlines() if not line.startswith("[x-sched]")], ["0", "0 done", "1 done"])
        self.assertNotIn("would replace", log)

    def test_an_array_that_is_cancelled_does_not_start_another_item(self):
        array, other = self.snapshot(["."], "p", train="1"), self.snapshot(["."], "p", train="2")
        def between(job, i):
            if i:                                                         # the item has to wait for a job that is loading its code
                self.agent._settle_dir(other)
                self.agent.jobs["b~1"] = dict(name="b", cwd=str(self.work / "p"), code=other["code_sha"], t0=time.time(), ended=False)
                threading.Timer(0.3, lambda: self.agent.handle(dict(cmd="kill", attempt="a~1"))).start()
        self.addCleanup(self.agent.jobs.clear)
        started = time.time()
        self.assertEqual(self.run_array(array, between), "1")
        self.assertLess(time.time() - started, 5, "it need not wait for its turn to notice")


class SubmissionTests(unittest.TestCase):
    def test_only_agents_that_know_about_directories_get_such_jobs(self):
        with tempfile.TemporaryDirectory() as td:
            hub, now = _make_hub(td), 1_800_000_000.0
            hub.op_submit([dict(name="j", script="#!/bin/bash\n# workdir=/data/p\ntrue\n")], now)
            for host, caps, used in (("old", [], []), ("new", ["workdir"], ["new"])):        # 3.4.1 would run the job in its workspace
                hub.op_poll(dict(host=host, hb=dict(seq=1, cpu=8, ram_gib=32, caps=caps, cards={}, running=[])), now)
                hub.round(now + 1)
                self.assertEqual([a.host for a in hub.attempts.values()], used)
            hub.op_submit([dict(name="c", script="#!/bin/bash\n# code_dir=/data/p\n# machines=old\ntrue\n")], now + 1)      # it would overwrite files
            hub.round(now + 1)
            self.assertNotIn("c~1", hub.attempts)
            hub.op_cancel("c", now + 1)
            hub.on_event("new", dict(ev="exit", attempt="j~1", rc=None, reason="lost: workdir missing on host: /data/p"), now + 2)
            self.assertEqual((list(hub.tasks["j"].hdr["excluded"]), hub.tasks["j"].tries), (["new"], 0))

    def test_a_cloud_machine_is_started_only_for_jobs_that_bring_their_code(self):
        cloud = dict(providers=dict(vm=dict(type="shell", pool="pool:vm", acquire_cmd="true", release_cmd="true")),
                     virtual_slots=[dict(host="vm", index="0", tier="a100", vram_gib=80, pool="pool:vm")])
        for place, state in (("code_dir", "booting"), ("workdir", "acquirable")):
            with tempfile.TemporaryDirectory() as td:
                hub, now = make_cloud_hub(td, cloud), 1_800_000_000.0
                hub.op_submit([dict(name="j", script=f"#!/bin/bash\n# gpu_gib=8\n# {place}=/data/p\ntrue\n")], now)
                hub.round(now + 1)
                self.assertEqual(hub.slots["vm/0"].state, state, place)

    def test_hub_checks_the_location(self):
        def fields(**h):
            return schema.task_from_header("j", "", dict(schema.HEADER_DEFAULTS, **h), 0.0).hdr

        self.assertEqual(fields(workdir="/data/p")["workdir"], ["/data/p"])
        self.assertEqual(fields(workdir=["~/p", "p"], venv="~/env")["venv"], ["~/env"])
        self.assertNotIn("workdir", fields())
        self.assertEqual(fields(code_dir="/a/b", place="a/b-1.x_y")["place"], "a/b-1.x_y")
        self.assertEqual(fields(workdir="/a", dir_id="i", dir_files={"t.py": "0f"}, dir_needs=["t.py"])["dir_needs"], ["t.py"])
        for fine in (["none"], ["out/"], ["./out", "logs/*.txt"], [""], []):
            fields(outputs=fine)
        for bad in (dict(workdir="p"), dict(workdir="/a\nb"), dict(workdir=["/a", 3]), dict(workdir="/a", outputs=["o"]), dict(venv=".venv"),
                    dict(workdir="/a", dir_files={"/x": "0f"}), dict(workdir="/a", dir_files={"x": "0f"}, dir_needs=["y"]),
                    dict(outputs=["ok", "/abs/o"]), dict(outputs=["../o"]), dict(outputs=["$XP_WORK/o"]), dict(outputs=["."]), dict(outputs=["a b"]),
                    dict(place="../x"), dict(place="/x"), dict(place="a/../../x"), dict(place="a b"), dict(place="a//b"), dict(place="a/"), dict(place="a;b")):
            with self.assertRaises(ValueError, msg=bad):
                fields(**bad)

    def test_the_hub_finds_files_by_the_place_of_the_project(self):
        with tempfile.TemporaryDirectory() as td:
            hub, now = _make_hub(td), 1_800_000_000.0
            head = "#!/bin/bash\n# code_dir=/x/p/a\n# place=p/a\n# code_sha=\n"
            hub.op_submit([dict(name="make", script=head + "# outputs=out,logs/*.txt\ntrue\n"),
                           dict(name="use", script=head + "# needs_files=in.npy\n# after=make\npython3 read.py $XP_WORK/ref.npy\n", header=dict(keep_files=["in.npy"]))], now)
            make, use = hub.tasks["make"], hub.tasks["use"]
            self.assertEqual(sorted(hub.task_outputs(make)), ["p/a/logs/*.txt", "p/a/out"])
            self.assertEqual(hub.declared_parent_outputs(make), ["p/a/out", "p/a/logs/*.txt"])
            self.assertEqual(hub.unbundled_needs_files(use), ["p/a/in.npy"])
            self.assertEqual({rel for _, _, rels, parent in hub.work_inputs(use) if not parent for rel in rels}, {"p/a/in.npy", "p/a/ref.npy"})
            hub.op_poll(dict(host="n", hb=dict(seq=1, cpu=8, ram_gib=32, caps=["workdir", "keeps_files"], cards={}, running=[])), now)
            hub.round(now + 1)
            sent, = hub.pending_cmds("n")
            self.assertEqual((sent["place"], sent["code_dir"], sent["in_workspace"]), ("p/a", "/x/p/a", True))
            make.state, use.after = "done", []
            hub.round(now + 2)
            sent = hub.pending_cmds("n")[-1]
            self.assertEqual((sent["name"], sent["needs_files"], sent["keep_files"]), ("use", ["in.npy"], ["in.npy"]), "the agent looks in the directory of the job")
            hub.on_event("n", dict(ev="exit", attempt=sent["attempt"], rc=None, reason="lost: needs_files missing on host: in.npy"), now + 3)
            self.assertIn(("n", "p/a/in.npy"), hub.host_missing_files, "the other projects may have a file of that name")
            hub.relay.enabled = True
            self.assertEqual(hub.resolve_needs_files(use, now), ((), None, ""), "nobody knows where in.npy is: the nodes look, instead of an hour of waiting")
            use.pools = ["pool:n"]
            self.assertEqual(hub.resolve_needs_files(use, now), ((), None, ""), "the first node did not have it: the last one says so too, and the job ends")
            use.status.clear_field("pools0")
            self.assertIn("p/a/in.npy", hub.resolve_needs_files(use, now)[2], "a job for one node waits there")
            hub.port_cool["work-static:unassigned:p/a/in.npy"] = now + 60
            hub.op_retry("use", now + 4)
            self.assertEqual((hub.host_missing_files, hub.port_cool), ({}, {}), "the file may be there by now")
            hub.host_missing_files[("n", "p/a/in.npy")] = hub.host_missing_files[("n", "p/b/in.npy")] = now + 300
            hub.op_submit([dict(name="more", script=head + "# needs_files=in.npy\npython3 read.py\n")], now + 5)
            self.assertEqual(list(hub.host_missing_files), [("n", "p/b/in.npy")])

    def test_the_hub_tells_a_node_that_a_job_has_run_there(self):
        with tempfile.TemporaryDirectory() as td:
            hub, now, ran = _make_hub(td), 1_800_000_000.0, []
            def start(host, *events):
                nonlocal now
                now += 1000                                                               # past every hold after a failure
                for h in ("n", "m"):
                    hub.op_poll(dict(host=h, hb=dict(seq=int(now), cpu=8, ram_gib=32, caps=["workdir", "keeps_files"], cards={}, running=[])), now)
                hub.tasks["j"].pools = [hub.pool_of.get(host, "pool:" + host)]
                hub.round(now := now + 1)
                sent = hub.pending_cmds(host)[-1]
                ran.append(sent["rerun"])
                for event in events:
                    hub.on_event(host, dict(event, attempt=sent["attempt"], ts=now), now := now + 1)
            submit = lambda: hub.op_submit([dict(name="j", script="# max_retries=9\ntrue\n")], now)
            started, failed = dict(ev="started"), dict(ev="exit", rc=1)
            submit()
            start("n", dict(ev="exit", rc=None, reason="lost: node went away"))        # it never started there
            start("n", started, failed)
            start("n", started, failed)
            start("m", started, dict(ev="exit", rc=0))
            self.assertEqual(ran, [False, False, True, False])
            self.assertEqual(hub.tasks["j"].state, "done")
            submit()
            start("n", started, failed)
            self.assertFalse(ran[-1], "a new job with the name of an old one")

    def test_an_input_that_the_hub_can_bring_does_not_rule_a_node_out(self):
        with tempfile.TemporaryDirectory() as td:
            hub, now, aid = _make_hub(td), 1_800_000_000.0, "work-static:unassigned:p/a/in.npy"
            hub.op_submit([dict(name="use", script="# code_dir=/x/p/a\n# place=p/a\n# needs_files=in.npy\npython3 read.py\n")], now)
            hub.op_poll(dict(host="a", hb=dict(seq=1, cpu=8, ram_gib=32, caps=["workdir", "keeps_files"], cards={}, running=[])), now)
            hub.relay.enabled, hub.tasks["use"].pools = True, ["pool:a"]
            hub.host_missing_files[("a", "p/a/in.npy")] = now + 300       # it was not there when a job looked for it
            hub.artifacts[aid] = schema.Artifact(aid, kind="work-static", rels=["p/a/in.npy"])
            hub.replicas[aid] = {"pool:b": "$XP_WORK"}
            with mock.patch.object(hub.relay, "reachable", return_value=True):
                hub.round(now + 1)
            self.assertEqual(hub_http.why(hub, "use")["pools"], ["pool:a"])

    def test_colab_gets_the_files_of_the_project(self):
        with tempfile.TemporaryDirectory() as td:
            hub = make_cloud_hub(td, dict(colab_work=td))
            home = Path(td, "p", "a")
            home.mkdir(parents=True)
            for f in ("in.npy", "train.py", "p.npy"):
                (home / f).write_text("x")
            sha, data = code_files.pack_code(["."], str(home))
            hub.put_code(sha, base64.b64encode(data).decode())
            script = "#!/bin/bash\npython3 train.py $XP_WORK/in.npy $XP_WORK/train.py $XP_WORK/gone.npy\n"
            hub.op_submit([dict(name="j", script=script, header=dict(code=["."], code_sha=sha, code_dir="/x", place="p/a", gpu_gib=4))], 1.0)
            job = hub.tasks["j"]
            self.assertEqual(hub.colab.work_dir(job), str(home))
            self.assertEqual(hub.colab.needs(job), ["in.npy"], "train.py comes with the code, gone.npy is not there")
            self.assertGreater(hub.colab.package_mib(job), -1)

    def test_the_place_of_a_project(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, HOME=td):
            home, work = td, os.path.join(td, "ws")
            os.makedirs(os.path.join(work, "exp"))
            os.symlink(work, os.path.join(td, "link"))
            for path, place in {"proj/a": "proj/a", "": "", "ws/exp": "exp", "ws": "", "link/exp": "exp", "my proj/a;b$(x)": "a_b__x_-8ab548", "my proj/a": "a-2327dc",
                                "-rf/x": "x-de642a", ".cfg/a": ".cfg/a", "\u9879\u76ee": "\u9879\u76ee", "u\u0308": "\u00fc"}.items():
                self.assertEqual(workdir.place(os.path.normpath(os.path.join(home, path)), work), place, path)
                workdir.task_fields(dict(code_dir="/x", place=place))                          # the Hub accepts it
            self.assertEqual(workdir.place("/data/a", work), "data/a")
            self.assertEqual(workdir.place(os.path.join(home, "ws/exp")), "ws/exp", "without a workspace on this machine")
            self.assertRegex(workdir.place(os.path.join(home, "x" * 200 + " y"), work), r"^x{64}-\w{6}$")

    def test_two_directories_do_not_get_the_same_place(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, HOME=os.path.join(td, "home")):
            home = os.path.join(os.path.realpath(td), "home")
            work, record = os.path.join(home, "ws"), os.path.join(home, "places.json")
            def place(path):
                path = os.path.join(home, path)
                os.makedirs(path, exist_ok=True)
                where = workdir.place(path, work, record)
                workdir.task_fields(dict(code_dir="/x", place=where))                          # the Hub accepts it
                return where
            outside = os.path.join(os.path.dirname(home), "data", "a")
            paths = ["my proj", "my_proj", "my-proj", "exp (1)", "exp__1_", "ws/dup", "dup", "ws/my proj", "late", "ws/late", outside, outside.lstrip("/"),
                     "top", "top/sub", "ws/top/sub", "deep/a/b", "ws/deep"]
            places = {path: place(path) for path in paths}
            self.assertEqual(len(set(places.values())), len(paths), places)
            self.assertEqual([places[p] for p in ("my_proj", "ws/dup", "late", outside, "top", "top/sub", "deep/a/b")],
                             ["my_proj", "dup", "late", outside.lstrip("/"), "top", "top/sub", "deep/a/b"], "the first one has the plain name")
            for path, where in {"dup": r"dup-\w{6}", "ws/late": r"late-\w{6}", outside.lstrip("/"): r"a-\w{6}", "ws/top/sub": r"sub-\w{6}", "ws/deep": r"deep-\w{6}"}.items():
                self.assertRegex(places[path], f"^{where}$", path)
            self.assertEqual({path: place(path) for path in reversed(paths)}, places, "none of them moves later")
            os.symlink(os.path.join(home, "top"), os.path.join(home, "alias"))
            self.assertEqual(place("alias"), "top")
            self.assertEqual(place("gone"), "gone")
            for d in ("gone", "late"):
                os.rmdir(os.path.join(home, d))
            self.assertRegex(place("ws/late"), r"^late-\w{6}$")
            self.assertEqual(place("ws/gone"), "gone", "nobody has it any more")
            versions, link = {}, os.path.join(os.environ["HOME"], "current")
            for v in ("v1", "v2", "v3", "v4", "v1", "v2", "v3"):          # `current` leads to one directory after another
                os.makedirs(os.path.join(home, v), exist_ok=True)
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(link)
                os.symlink(os.path.join(home, v), link)
                versions.setdefault(v, []).append(workdir.place(link, work, record))
            self.assertEqual([versions["v1"], versions["v4"][0][:8]], [["current"] * 2, "current-"])
            self.assertEqual((versions["v2"][0], versions["v3"][0], len({p for ps in versions.values() for p in ps})), (versions["v2"][1], versions["v3"][1], 4), versions)

            os.makedirs(os.path.join(home, "disk", "exp"))                # on a disk that is away while `x` gets its place
            os.makedirs(os.path.join(home, "x"))
            os.symlink(os.path.join(home, "disk", "exp"), os.path.join(os.environ["HOME"], "x", "data"))
            data = os.path.join(os.environ["HOME"], "x", "data")
            self.assertEqual(workdir.place(data, work, record), "x/data")
            os.rename(os.path.join(home, "disk"), os.path.join(home, "away"))
            self.assertEqual(place("x"), "x")
            os.rename(os.path.join(home, "away"), os.path.join(home, "disk"))
            moved = workdir.place(data, work, record)
            self.assertRegex(moved, r"^data-\w{6}$", "not inside the other project")
            self.assertEqual([place("x"), workdir.place(data, work, record), place("x")], ["x", moved, "x"])

    def test_files_of_the_user_in_the_workspace_are_not_a_place_for_another_project(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, HOME=td):
            home, work = os.path.realpath(td), os.path.join(os.path.realpath(td), "ws")
            for d in ("a", "b", "top/sub", "copied", "ws/a", "ws/b", "ws/copied", "ws/.x-sched"):
                os.makedirs(os.path.join(home, d))
            Path(work, "a", "mine.py").touch()
            Path(work, ".x-sched", "code-n.json").write_text(json.dumps({"copied": {"copied/t.py": ["0"]}}))
            Path(work, "copied", "t.py").touch()
            self.assertTrue(A.link_dir(os.path.join(home, "top/sub"), os.path.join(work, "top/sub")))
            self.assertRegex(workdir.place(os.path.join(home, "a"), work), r"^a-\w{6}$")
            self.assertEqual(workdir.place(os.path.join(work, "a"), work), "a")
            self.assertEqual([workdir.place(os.path.join(home, d), work) for d in ("copied", "top")], ["copied", "top"], "copies and links of x-sched")
            self.assertRegex(workdir.place(os.path.join(home, "b"), work), r"^b-\w{6}$", "a new project may still be empty")
            os.makedirs(os.path.join(home, "c"))
            Path(home, "c", "t.py").touch()
            os.symlink(os.path.join(home, "c"), os.path.join(work, "c"))
            self.assertEqual(workdir.place(os.path.join(home, "c"), work), "c", "the user linked the project")
            os.makedirs(os.path.join(home, "other"))
            for name, link in dict(d=os.symlink, e=A.link_dir).items():
                os.makedirs(os.path.join(home, name))
                link(os.path.join(home, "other"), os.path.join(work, name))
                self.assertRegex(workdir.place(os.path.join(home, name), work), name + r"-\w{6}$", "leads to another project")

    def test_the_link_to_a_project_replaces_those_to_its_parts(self):
        with tempfile.TemporaryDirectory() as td:
            top, work = Path(td, "top").resolve(), Path(td, "ws").resolve()
            (top / "x" / "sub").mkdir(parents=True)
            self.assertTrue(A.link_dir(str(top / "x" / "sub"), str(work / "top" / "x" / "sub")))
            self.assertTrue(A.link_dir(str(top), str(work / "top")))
            self.assertEqual((A.own_link(str(work / "top")), (work / "top" / "x" / "sub").resolve()), (str(top), top / "x" / "sub"))
            for keep in ("file", "other"):                                # not if there is anything else
                (work / keep).mkdir()
                self.assertTrue(A.link_dir(str(top / "x"), str(work / keep / ("x" if keep == "file" else "y"))))
                (work / "file" / "notes.txt").touch()
                self.assertFalse(A.link_dir(str(top), str(work / keep)), keep)
                self.assertEqual(len(A.links_in(str(work / keep))), 1 if keep == "other" else 0)
                self.assertTrue(any(p.is_symlink() for p in (work / keep).iterdir()))
            (work / "other" / "mine").symlink_to(top)
            self.assertEqual(A.links_in(str(work / "other")), [], "a link of the user")

    def test_leftovers_do_not_stop_the_link_to_a_project(self):
        with tempfile.TemporaryDirectory() as td:
            top, work = Path(td, "top").resolve(), Path(td, "ws").resolve()
            (top / "a" / "old").mkdir(parents=True)
            (top / "b").mkdir()
            self.assertTrue(A.link_dir(str(top / "a" / "old"), str(work / "a" / "x" / "old")))
            self.assertTrue(A.link_dir(str(top / "b"), str(work / "b")))
            (work / "a" / "x" / ".DS_Store").touch()
            (top / "a" / "old").rename(top / "a" / "new")
            (top / "b").rmdir()
            for name in "ab":
                self.assertTrue(A.link_dir(str(top / "a"), str(work / name)))
                self.assertEqual(A.own_link(str(work / name)), str(top / "a"))

    def test_making_a_link_removes_nothing_else(self):
        with tempfile.TemporaryDirectory() as td:
            top, work = Path(td, "top").resolve(), Path(td, "top", "ws").resolve()
            for d in ("top/a/out", "top/a/sub", "top/ws/empty", "top/ws/made/out", "top/ws/here"):
                (Path(td) / d).mkdir(parents=True)
            (top / "a" / ".DS_Store").touch()
            (top / "a" / "mine").symlink_to("out")
            a, sub = str(top / "a"), str(top / "a" / "sub")
            self.assertTrue(A.link_dir(sub, str(work / "p" / "sub")))
            before = sorted(str(p) for p in Path(td).rglob("*"))
            for src, dst in ((a, work / "empty"), (a, work / "made"), (str(top), work), (str(top), work / "p"), (str(work / "here"), work / "here")):
                self.assertEqual(A.link_dir(src, str(dst)), src == str(dst), dst)          # the workspace is inside `top`
            self.assertEqual(sorted(str(p) for p in Path(td).rglob("*")), before)

            def meanwhile(path, *, real=A.links_in):                      # another process comes first
                found = real(path)
                with mock.patch.object(A, "links_in", real):
                    A.link_dir(a, path)
                return found
            with mock.patch.object(A, "links_in", side_effect=meanwhile):
                self.assertTrue(A.link_dir(a, str(work / "p")))
            self.assertEqual(sorted(p.name for p in (top / "a").iterdir()), [".DS_Store", "mine", "out", "sub"])

            def writes(path, *, real=A.links_in):                         # a job does
                found = real(path)
                (work / "q" / "result.txt").touch()
                return found
            self.assertTrue(A.link_dir(sub, str(work / "q" / "sub")))
            with mock.patch.object(A, "links_in", side_effect=writes):
                self.assertFalse(A.link_dir(a, str(work / "q")))
            self.assertTrue((work / "q" / "result.txt").exists())

            busy = [work / "r" / "a", work / "r"]                         # another process is still removing the links there
            busy[0].mkdir(parents=True)
            with mock.patch.object(A.time, "sleep", side_effect=lambda s: s and [d.rmdir() for d in busy if d.exists()]):
                self.assertTrue(A.link_dir(a, str(work / "r")))

            (top / "other").mkdir()
            self.assertFalse(A.link_dir(str(top / "other"), str(work / "p" / "x")), "this would be a link in the project")
            self.assertFalse((top / "a" / "x").is_symlink())

    def test_scripts_with_workspace_headers_bring_their_code(self):
        for script, sends in (("# outputs=out\n", True), ("# code=a\n", True), ("# outputs=none\n", False)):
            fields, said = job_command.locate(schema.header(script), script, ask_hub=False)
            self.assertEqual("workdir" not in fields, sends, said)
        self.assertNotIn("workdir", job_command.locate(schema.header("# code=a\n"), "", "/data/p")[0], "code is sent from there")
        with self.assertRaisesRegex(ValueError, "outputs"):
            job_command.locate(schema.header("# outputs=out\n"), "", "/data/p")
        with self.assertRaisesRegex(ValueError, "code"):
            job_command.locate(schema.header("# workdir=/data/p\n# code=a\n"), "")
        self.assertEqual(send_code.run_location(schema.header("# workdir=sub\n# venv=env\n"))["venv"][0], os.path.join(workdir.here(), "sub", "env"))

        posted = []
        specs = [dict(name="moved", script="# workdir=~/p\n"), dict(name="packed", script="# code=README.md\n")]
        root = Path(__file__).resolve().parents[1]
        with mock.patch.object(hub_api, "post", side_effect=lambda path, doc, *a: posted.append(doc)):
            send_code.ship_code(specs, str(root))
        self.assertEqual(specs[0]["header"]["workdir"][0], os.path.expanduser("~/p"))
        self.assertNotIn("code_sha", specs[0]["header"])
        self.assertEqual((specs[1]["header"]["code_dir"], specs[1]["header"]["dir_id"]), (str(root), A.dir_id(str(root))))
        self.assertIn(specs[1]["header"]["code_sha"], [d["sha"] for d in posted])
        self.assertTrue(all(base64.b64decode(d["data"]) for d in posted))


class RunArgumentTests(unittest.TestCase):
    """What becomes of the arguments of `x-sched run`. A dry run needs no cluster."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        root = Path(td.name).resolve()
        self.here, self.there = root / "here", root / "there"
        for d in (self.here, self.there):
            d.mkdir()
        os.chdir(self.here)
        env = mock.patch.dict(os.environ, HOME=str(root), XK_STATE_DIR=str(root / "state"), PWD=str(self.here))
        env.start()
        self.addCleanup(env.stop)

    def tasks(self, *argv: str) -> list[dict]:
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["run", "--dry-run", "--json", *argv]), 0)
        return json.loads(out.getvalue())["tasks"]

    def test_options_for_several_values(self):
        options = (("--code", "code"), ("--after", "after"), ("--node", "machines"), ("--pool", "pools"))
        for option, field in options:
            for argv in ((option, "pool:a, pool:b"), (option, "pool:a", option, "pool:b")):
                self.assertEqual(self.tasks(*argv, "--", "true")[0]["header"][field], ["pool:a", "pool:b"], argv)
            ap = argparse.ArgumentParser()
            job_spec.submit_args(ap)
            option = {"--node": "--machines", "--pool": "--pools"}.get(option, option)
            self.assertEqual(job_spec.spec_from_args(ap.parse_args(["--name", "j", "--cmd", "true", option, "pool:a", option, "pool:b"]))["header"][field], ["pool:a", "pool:b"], option)
        for argv in (("--node", "a", "--pool", "b"), ("--pool", "b", "--node", "a")):
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit):
                self.tasks(*argv, "--", "true")
            self.assertRegex(err.getvalue(), "argument --(pool|node/--host): not allowed with argument --")

    def test_a_script_is_read_where_it_runs(self):
        (self.here / "job.sh").write_text("# gpu_gib=0\necho here\n")
        (self.there / "job.sh").write_text("# gpu_gib=30\n# gpus=2\necho there\n")
        task, = self.tasks("-C", "../there", "--", "job.sh")
        self.assertIn("echo there", task["script"])
        self.assertEqual([task["header"][k] for k in ("gpu_gib", "gpus", "workdir")], [30, 2, [str(self.there), "~/there"]])
        task, = self.tasks("--", "job.sh")
        self.assertEqual((task["header"]["gpu_gib"], task["header"]["cpu"], "gpus" in task["header"]), (0, 1, False), "the script asks for no GPU")
        hub = mock.Mock(**{"call.return_value": {}})
        with mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(hub, "")):
            job = mcp_server._tool_run_job({"script_path": "job.sh", "workdir": str(self.there)})
            self.assertEqual([job[k] for k in ("gpu_gib", "gpus", "runs_in")], [30, 2, "~/there"])
            job = mcp_server._tool_run_job({"script_path": "job.sh"})
            self.assertEqual([job[k] for k in ("gpu_gib", "gpus", "cpu", "runs_in")], [0, 0, 1, "~/here"])
        (self.there / "job.sh").unlink()
        with redirect_stderr(io.StringIO()) as said, self.assertRaises(SystemExit):
            self.tasks("-C", "../there", "--", "job.sh")
        self.assertIn("../there has no job.sh", said.getvalue())

    def test_a_script_that_is_called_by_a_command_sets_the_headers_too(self):
        (self.here / "job.sh").write_text("#!/bin/bash\n# A comment, and one = with a sign\n# gpu_gib=0\n# outputs=out\necho $1\n")
        for argv in (["bash", "job.sh"], ["bash", "job.sh", "3"], ["./job.sh", "3"]):
            task, = self.tasks("--", *argv)
            self.assertEqual(task["script"], "#!/usr/bin/env bash\n# gpu_gib=0\n# outputs=out\nset -euo pipefail\n" + " ".join(argv) + "\n")
            self.assertEqual((task["header"]["gpu_gib"], "workdir" in task["header"]), (0, False), "it brings its code, as a job with outputs does")
        for argv in ("bash -x job.sh", "bash -euo pipefail job.sh 3", "/bin/sh -- job.sh", "zsh +o nomatch job.sh"):
            self.assertEqual(self.tasks("--", *argv.split())[0]["header"]["gpu_gib"], 0, argv)
        for argv in (["python3", "t.py", "job.sh"], ["cat", "job.sh"], ["bash", "gone.sh"], ["bash", "-c", "job.sh"], ["bash", "-lc", "job.sh"], ["bash", "t", "job.sh"]):
            self.assertEqual(self.tasks("--", *argv)[0]["header"]["gpu_gib"], 4, argv)
        (self.here / "job.sh").write_text("# gpu_gib=8G\n")
        for argv in (["job.sh"], ["bash", "job.sh"]):
            with redirect_stderr(io.StringIO()) as said, self.assertRaises(SystemExit):
                self.tasks("--", *argv)
            self.assertIn(f"{self.here / 'job.sh'}: header field gpu_gib='8G' is not a number", said.getvalue())
        for script, said in (("job.sh", "submit: job.sh: header field gpu_gib='8G' is not a number"), ("gone.sh", "submit: .* No such file or directory: 'gone.sh'")):
            with self.assertRaisesRegex(SystemExit, said):
                xctl.main(["submit", "--name", "j", "--script", script])

    def test_a_sweep_names_its_files_as_the_jobs_will_find_them(self):
        (self.there / "conf").mkdir()
        for name in "ab":
            (self.there / "conf" / f"{name}.yaml").touch()
        (self.here / "job.sh").write_text("# workdir=../there\npython3 t.py $@\n")
        for argv in (("-C", "../there"), ("-C", "../there", "--code", ".")):
            jobs = self.tasks(*argv, "--sweep", "../there/conf/*.yaml", "--", "python3", "t.py")
            self.assertEqual([j["script"].splitlines()[-1] for j in jobs], ["python3 t.py --config conf/a.yaml", "python3 t.py --config conf/b.yaml"], argv)
        jobs = self.tasks("--sweep", "../there/conf/*.yaml", "--", "job.sh")
        self.assertEqual([j["script"].splitlines()[0] for j in jobs], ["set -- --config conf/a.yaml", "set -- --config conf/b.yaml"])


if __name__ == "__main__":
    unittest.main()
