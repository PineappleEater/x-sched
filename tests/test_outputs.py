"""Declared outputs: which files count as the result of a job, where its copy goes, and what the user is told if something is missing."""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from test_portable import Base, by_date

from x_sched import cli, mcp_server
from x_sched.client import hub_api, job_report
from x_sched.kernel import hub_http, relay, relay_commands, relay_runner, workdir
from x_sched.kernel.runstats import err_kind


WRITTEN = relay_commands.WRITTEN


def put(base: str | Path, age: float = 0, **files: str) -> None:
    for name, text in files.items():
        path = Path(base) / "results" / f"{name}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.utime(path, (time.time() - age,) * 2)


@by_date
class CheckTests(unittest.TestCase):
    """The script that looks for the files on a node."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.work = Path(td.name)
        put(self.work, age=600, old="1")
        put(self.work, new="2")
        for name, age in (("results-2/old.txt", 600), ("results-2b/new.txt", 0), ("only-old/x.txt", 600), ("only-new/x.txt", 0)):
            (self.work / name).parent.mkdir(exist_ok=True)
            (self.work / name).write_text(name)
            os.utime(self.work / name, (time.time() - age,) * 2)

    def check(self, *rels: str, every_file: bool = False, **env: str) -> dict:
        script = relay_commands.manifest_script([("k", str(self.work), list(rels), False, 0, time.time() - 60, every_file)])
        out = subprocess.run(["bash", "-s"], input=script, capture_output=True, text=True, timeout=30, env=dict(os.environ, **env))
        return relay_commands.parse_manifest(out.stdout)["k"]

    def test_a_new_file_next_to_earlier_ones(self):
        res = self.check("results", "only-new/x.txt")
        self.assertEqual((res["rc"], res["files"]), (0, 2), "earlier files are not counted")
        res = self.check("results", "results-2", "only-old")
        self.assertEqual((res["rc"], res["rels"]), (6, ["results-2", "only-old"]))
        self.assertEqual(self.check("results-2", "results-2b")["rels"], ["results-2"], "the other one has a new file")
        self.assertEqual(self.check("results/old.txt")["rc"], 6)
        self.assertEqual((self.check("nowhere")["rc"], self.check("nowhere")["rels"]), (3, ["nowhere"]))

    def test_every_file_has_to_be_new(self):
        res = self.check("results", "only-new", every_file=True)
        self.assertEqual((res["rc"], res["rels"]), (6, ["results"]))
        res = self.check("only-new", "results/new.txt", every_file=True)
        self.assertEqual((res["rc"], res["files"]), (0, 2))

    def test_macos_without_sha256sum(self):
        real = shutil.which("sha256sum")
        if not real:
            self.skipTest("this machine has no sha256sum to compare with")
        tools = self.work / "bin"
        tools.mkdir()
        for name in ("bash", "find", "sort", "xargs", "cut", "cat", "wc", "tr", "python3"):
            (tools / name).symlink_to(shutil.which(name))
        (tools / "shasum").write_text(f'#!/bin/bash\n[ "$1 $2" = "-a 256" ] && shift 2 && exec {real} "$@"\n')
        (tools / "shasum").chmod(0o755)
        res = self.check("results", PATH=str(tools))
        self.assertEqual((res["rc"], len(res["sha"]), res["sha"]), (0, 64, self.check("results")["sha"]))


@by_date
class CopyTests(Base):
    def copy(self, **kw) -> dict:
        sha = self.hub.relay.measure("pool:b", [("k", "work", ["results"])])["k"]["sha"]
        return self.hub.relay.do_copy(dict(kind="copy", key=1, aid="r", src="pool:b", dst="pool:a", root="work", rels=["results"], sha=sha, add_only=True, **kw))

    def setUp(self):
        super().setUp()
        self.a, self.b = (self.dirs[p]["work"] for p in ("pool:a", "pool:b"))

    def test_next_to_the_files_of_other_jobs(self):
        put(self.a, earlier="1", same="2")
        put(self.b, later="3", same="2")
        res = self.copy()
        self.assertEqual((res["ok"], err_kind(res["err"])), (False, "dst_conflict"), "strict_outputs: nothing else may be there, and another try does not help")
        self.assertTrue(self.copy(others_stay=True)["ok"])
        self.assertEqual(sorted(os.listdir(f"{self.a}/results")), ["earlier.txt", "later.txt", "same.txt"])

    def test_files_of_earlier_jobs_do_not_matter(self):
        put(self.a, changed_since="by the user", earlier="1")
        put(self.b, age=600, changed_since="old")
        put(self.b, new="2")
        self.assertIn("another version of results/changed_since.txt", self.copy(others_stay=True)["err"])
        self.assertIn("another version of results/changed_since.txt", self.copy(generation=time.time() - 60)["err"], "strict_outputs")
        self.assertTrue(self.copy(others_stay=True, generation=time.time() - 60)["ok"])
        self.assertEqual(Path(self.a, "results/changed_since.txt").read_text(), "by the user")
        put(self.b, earlier="3")
        self.assertIn("another version of results/earlier.txt", self.copy(others_stay=True, generation=time.time() - 60)["err"])

    def test_a_file_that_does_not_arrive(self):
        put(self.b, one="1", two="2")
        self.fake.corrupt = lambda: os.remove(f"{self.a}/results/two.txt")
        self.assertIn("sha256 mismatch on pool:a", self.copy(others_stay=True)["err"])

    def test_another_version_is_kept(self):
        names = ("a", "b", "c", "d", "e")
        put(self.a, **dict.fromkeys(names, "old"))
        put(self.b, **dict.fromkeys(names, "new"), fine="1")
        for kw in ({}, dict(others_stay=True)):
            res = self.copy(**kw)
            self.assertEqual((res["ok"], res["err"]), (False, "pool:a already has another version of results/a.txt, results/b.txt, results/c.txt and 2 more"))
            self.assertEqual(err_kind(res["err"]), "dst_conflict")
        self.assertEqual({Path(self.a, "results", f"{n}.txt").read_text() for n in names}, {"old"})

    def test_a_new_file_with_an_old_date(self):
        """As after `cp -p`, `rsync -a` or `tar x`."""
        put(self.a, model="old")
        put(self.b, age=86400, model="new")
        put(self.b, metrics="0.9")
        with mock.patch.object(relay_commands, "WRITTEN", WRITTEN):
            self.assertIn("another version of results/model.txt", self.copy(others_stay=True, generation=time.time() - 60)["err"])
            for started, rc in ((time.time() - 60, 0), (time.time() + 60, 6)):
                script = relay_commands.manifest_script([("k", self.b, ["results/model.txt"], False, 0, started)])
                out = subprocess.run(["bash", "-s"], input=script, capture_output=True, text=True, timeout=30).stdout
                self.assertEqual(relay_commands.parse_manifest(out)["k"]["rc"], rc)

    def test_a_letter_with_an_accent(self):
        """A Mac stores it as two characters."""
        put(self.a, earlier="1")
        put(self.b, **{"caf\u00e9": "2"})
        self.fake.corrupt = lambda: os.rename(f"{self.a}/results/caf\u00e9.txt", f"{self.a}/results/cafe\u0301.txt")
        self.assertTrue(self.copy(others_stay=True)["ok"])


@by_date
class JobTests(Base):
    """The line `rl` keeps its results in pool:a. The jobs run on b."""

    def setUp(self):
        super().setUp()
        self.a, self.b = (self.dirs[p]["work"] for p in ("pool:a", "pool:b"))

    def run_job(self, name: str, headers: str = "", **files: str):
        task = self.submit(name, f"#!/bin/bash\n# line=rl\n# outputs=results\n{headers}true\n")
        put(self.b, **files)
        self.finish_on(task, "b")
        return task

    def said(self, task) -> str:
        notes = job_report.failure_notes(hub_http.show(self.hub, task.id))
        self.assertEqual(len(notes), 1, notes)
        return notes[0]

    def test_jobs_that_share_a_directory(self):
        put(self.b, age=600, earlier="1")
        put(self.a, age=600, elsewhere="2")
        self.assertEqual(self.run_job("one", one="1").state, "done")
        os.utime(f"{self.b}/results/one.txt", (time.time() - 600,) * 2)
        put(self.a, one="notes of the user")
        self.assertEqual(self.run_job("two", two="2").state, "done")
        self.assertEqual(sorted(os.listdir(f"{self.a}/results")), ["earlier.txt", "elsewhere.txt", "one.txt", "two.txt"])
        self.assertEqual(Path(self.a, "results/one.txt").read_text(), "notes of the user")

    def test_strict(self):
        self.hub.cfg["strict_outputs"] = True
        self.assertEqual(self.run_job("one", one="1").state, "done")
        os.utime(f"{self.b}/results/one.txt", (time.time() - 600,) * 2)
        two = self.run_job("two", two="2")
        self.assertEqual((two.state, self.said(two)), ("outputs_missing", "# outputs=: pool:b has files from before this job in results"))
        shutil.rmtree(f"{self.b}/results")
        three = self.run_job("three", three="3")
        self.assertEqual(three.state, "outputs_missing")
        self.assertIn("pool:a also has other files there", self.said(three))

    def test_the_same_result_again(self):
        put(self.a, age=600, one="1")
        self.assertEqual(self.run_job("one", one="1").state, "done")

    def test_why_says_where_the_copy_is(self):
        project = Path(self.a).resolve().parent / "project"
        project.mkdir()
        os.symlink(project, f"{self.a}/proj")                             # the workspace on the machine of the user has a link to the project
        self.hub.relay.pools["pool:a"]["ssh"] = ""
        task = self.submit("one", "# line=rl\n# outputs=results\n# home=pool:a\ntrue\n", place="proj", code_dir=str(project))
        put(f"{self.b}/proj", one="1")
        self.finish_on(task, "b")
        doc = hub_http.show(self.hub, "one")
        self.assertEqual((task.state, (project / "results" / "one.txt").read_text()), ("done", "1"))
        self.assertEqual(job_report.copied_to(doc), f"copied to {workdir.tilde(str(project / 'results'))} on pool:a")
        self.assertEqual(doc["output_locations"]["paths"], [str(project / "results")])
        self.assertEqual(self.hub.output_paths_on("pool:a", ["a.txt"])[1], [f"{self.a}/a.txt"], "nothing leads out of the workspace")
        self.assertEqual(self.hub.output_paths_on("pool:b", ["a.txt"])[1], [f"{self.b}/a.txt"])
        doc["task"]["status"]["sync"]["paths"] *= 5
        self.assertIn(" and 2 more on pool:a", job_report.copied_to(doc))
        for state in ("home", "syncing"):
            doc["task"]["status"]["sync"]["state"] = state
            self.assertEqual(job_report.copied_to(doc), "")
        out = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=lambda path: self.hub.view if path == "/v1/snapshot" else (hub_http.show if "/task/" in path else hub_http.why)(self.hub, "one")):
            self.hub.publish(time.time(), 0.0, 0)
            with redirect_stdout(out):
                self.assertEqual(cli.main(["why", "one"]), 0)
            self.assertIn("results: copied to ", out.getvalue())
            with mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(mock.Mock(call=lambda _m, path: hub_api.get(path)), "")):
                self.assertIn("copied to ", mcp_server._tool_why_job({"name": "one"})["results"])

    def test_a_copy_that_somebody_changes_at_once(self):
        """It may be another job that writes there. What this one has written was compared when it arrived."""
        task = self.run_job("one", one="1")
        for strict, passed in ((False, True), (True, False)):
            self.hub.cfg["strict_outputs"], task.state = strict, "verifying_outputs"
            self.assertEqual(self.hub.output_measure_passed(task, dict(ok=True, rc=0, files=1, sha="b"), "pool:a", self.now, expected_sha="a"), passed)
        self.assertEqual(self.said(task), "# outputs=: the files on pool:a have changed since they were copied")

    def test_how_many_files(self):
        for strict, count, state in ((False, 2, "done"), (False, 3, "done"), (False, 4, "outputs_missing"), (True, 2, "outputs_missing"), (True, 3, "done")):
            self.hub.cfg["strict_outputs"] = strict
            name = f"job-{strict}-{count}".lower()
            task = self.run_job(name, f"# expect_files={count}\n", x="1", y="2", z="3")
            self.assertEqual(task.state, state, name)
            if state != "done":
                self.assertEqual(self.said(task), f"# outputs=: pool:b has 3 new files, and there should be {'' if strict else 'at least '}{count}")

    def test_nothing_new(self):
        put(self.b, age=600, earlier="1")
        task = self.run_job("idle")
        self.assertEqual((task.state, self.said(task)), ("outputs_missing", "# outputs=: pool:b has no new file in results"))
        shutil.rmtree(f"{self.b}/results")
        task = self.run_job("lazy")
        self.assertEqual((task.state, self.said(task)), ("outputs_missing", "# outputs=: pool:b does not have results"))

    def test_another_version_at_home(self):
        put(self.a, age=600, one="old")
        task = self.run_job("one", one="new")
        self.assertEqual(task.state, "outputs_missing")
        self.assertEqual(self.said(task), "# outputs=: pool:a already has another version of results/one.txt. x-sched does not replace results. Move the old ones away "
                                          "and run `x-sched ctl portable sync one`, or let each job write to a directory of its own")
        self.hub.publish(time.time(), 0.0, 0)
        ask = lambda path: self.hub.view if path == "/v1/snapshot" else (hub_http.show if "/task/" in path else hub_http.why)(self.hub, "one")
        out = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=ask), redirect_stdout(out), redirect_stderr(out):
            self.assertEqual(cli._wait_for_jobs(["one"], False)["one"]["why"], [self.said(task)])
            self.assertEqual(out.getvalue().count(self.said(task)), 1)
            self.assertEqual(cli.main(["why", "one"]), 0)
        self.assertEqual(out.getvalue().count(self.said(task)), 2)
        self.assertNotIn("ctl retry", out.getvalue(), "the job itself is fine")
        os.rename(f"{self.a}/results", f"{self.a}/old")
        self.hub.op_portable(dict(sync="one"), time.time())
        for _ in range(3):
            self.hub.relay.pump()
        self.assertEqual((task.state, Path(self.a, "results/one.txt").read_text()), ("done", "new"))


class LoginTests(unittest.TestCase):
    """The Hub logs in to a node to check its results and to copy them."""

    def runner(self, refused: str, shared: bool) -> relay_runner.Runner:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.calls = Path(td.name) / "calls"
        ssh = Path(td.name) / "ssh"
        ssh.write_text(f"""#!/bin/sh
case "$*" in
  -G*) echo "controlpath /tmp/c"; exit 0;;
  *"-O check"*) exit {0 if shared else 255};;
  *ControlPath=none*) printf "own %s\\n" "$*" >> {self.calls}; echo "{refused}" >&2; exit 255;;
esac
printf "shared %s\\n" "$*" >> {self.calls}
for command; do :; done
exec sh -c "$command"
""")
        ssh.chmod(0o755)
        for patch in (mock.patch.dict(os.environ, PATH=f"{td.name}{os.pathsep}{os.environ['PATH']}"), mock.patch.object(relay.time, "sleep"),
                      mock.patch.object(relay_runner.Runner, "use_shared", set())):
            patch.start()
            self.addCleanup(patch.stop)
        return relay_runner.Runner()

    def logins(self) -> list[str]:
        return [line.split()[0] for line in self.calls.read_text().splitlines()]

    def test_a_refused_login_is_not_repeated(self):
        runner = self.runner("me@gpu01: Permission denied (publickey).", shared=False)
        self.assertEqual(runner.run(runner.argv("gpu01", "echo hello")), (255, "", "me@gpu01: Permission denied (publickey).\n"))
        self.assertEqual(self.logins(), ["own"])

    def test_a_server_that_cannot_be_reached(self):
        runner = self.runner("ssh: connect to host gpu01 port 22: Connection refused", shared=True)
        self.assertEqual(runner.run(runner.argv("gpu01", "echo hello"))[0], 255)
        self.assertEqual(self.logins(), ["own"] * 3)

    def test_the_connection_that_the_user_has_opened(self):
        """For a server that wants more than a key."""
        runner = self.runner("me@gpu01: Permission denied (keyboard-interactive).", shared=True)
        self.assertEqual(runner.run(runner.argv("gpu01", "cat"), input="hello")[:2], (0, "hello"))
        runner.pipe(runner.argv("gpu01", "echo more"), runner.argv("", f"cat > {self.calls.parent}/copy"), 0, 20)
        self.assertEqual((self.calls.parent / "copy").read_text(), "more\n")
        runner._reap_remote("gpu01", "xkr-none")
        self.assertEqual(self.logins(), ["own"] + ["shared"] * 3)
        for option in ("LogLevel=ERROR", "ClearAllForwardings=yes"):      # what the user's configuration says about them is for terminals
            self.assertIn(option, self.calls.read_text().splitlines()[1])


class HomeTests(Base):
    def test_a_node_or_a_pool(self):
        self.hub.pool_of["laptop"] = "pool:a"
        self.hub.relay.pools["pool:disk"] = {}                            # shared storage without a workspace
        self.hub.cfg["relay"]["home_alias"] = {"pool:nas": "pool:b"}
        self.assertEqual([self.hub.home_pool(x) for x in ("laptop", "a", "pool:a", " b ", "nas", "disk", "nowhere", "", None)],
                         ["pool:a", "pool:a", "pool:a", "pool:b", "pool:b", None, None, None, None])

    def test_an_unknown_name_is_refused(self):
        self.hub.relay.pools["pool:disk"] = {}
        send = lambda home: self.hub.op_submit([dict(name=f"to-{home}", script=f"#!/bin/bash\n# home={home}\n# outputs=x\ntrue\n")], self.now)
        res = send("laptpo")
        self.assertEqual(res["accepted"], [])
        self.assertIn("UNKNOWN_POOL: no node or pool named laptpo", res["rejected"]["to-laptpo"][0])
        for home in ("a", "disk"):
            self.assertEqual(send(home)["accepted"], [f"to-{home}"])


if __name__ == "__main__":
    unittest.main()
