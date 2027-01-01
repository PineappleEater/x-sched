"""Declared outputs: which files count as the result of a job, where its copy goes, and what the user is told if something is missing."""
import errno
import io
import os
import shutil
import subprocess
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from support.agents import bare_agent, new_agent
from support.home import new_folder
from support.hubs import HubCase, submit
from support.relay import RelayCase, by_date, write

from x_sched import cli, mcp_server
from x_sched.client import hub_api, job_report, run
from x_sched.kernel import agent as A, hub_why, relay as R, relay_commands, relay_runner, script_paths, solver, workdir
from x_sched.kernel.runstats import err_kind
from x_sched.kernel.schema import Artifact, Attempt, Decision, Req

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
        td = new_folder(self)
        self.work = Path(td)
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
class CopyTests(RelayCase):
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
class JobTests(RelayCase):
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
        notes = job_report.failure_notes(hub_why.show(self.hub, task.id))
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
        doc = hub_why.show(self.hub, "one")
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
        with mock.patch.object(hub_api, "get", side_effect=lambda path: self.hub.view if path == "/v1/snapshot" else (hub_why.show if "/task/" in path else hub_why.why)(self.hub, "one")):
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

    def test_large_results(self):
        """They come home, unless the settings have a limit."""
        self.hub.relay.rc["max_sync_bytes"] = 1e6
        task = self.run_job("large", model="x" * 2_000_000)
        self.assertEqual((task.state, self.said(task)), ("outputs_missing", "# outputs=: its 0.002 GB stay on pool:b, because `relay.max_sync_bytes` in cluster.json "
                                                                            "allows copies of up to 0.001 GB"))
        del self.hub.relay.rc["max_sync_bytes"]
        results = self.hub.artifacts["work:large"]
        results.bytes = 30_000_000_000
        with mock.patch.object(self.hub.relay, "submit") as copy:
            self.hub.after_register(task, results, "pool:b", self.now)
        self.assertEqual((task.hdr["sync"]["state"], copy.call_args[0][0]["bytes"]), ("syncing", results.bytes))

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
        ask = lambda path: self.hub.view if path == "/v1/snapshot" else (hub_why.show if "/task/" in path else hub_why.why)(self.hub, "one")
        out = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=ask), redirect_stdout(out), redirect_stderr(out):
            self.assertEqual(run.wait_for_jobs(["one"], False)["one"]["why"], [self.said(task)])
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
        td = new_folder(self)
        self.calls = Path(td) / "calls"
        ssh = Path(td) / "ssh"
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
        for patch in (mock.patch.dict(os.environ, PATH=f"{td}{os.pathsep}{os.environ['PATH']}"), mock.patch.object(R.time, "sleep"),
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


class HomeTests(RelayCase):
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


class WhereTests(HubCase):
    nodes, config = {'a': [24.0], 'b': [80.0]}, dict(line_home={'line-a': 'pool:a'})

    def test_a_job_can_say_that_it_has_no_outputs(self):
        script = '#!/bin/bash\n# line=line-a\n# gpu_gib=8\n# outputs=none\npython3 run.py --out-dir "$XP_WORK/x"\n'
        self.assertEqual(self.hub.op_submit([{'name': 'job', 'script': script}], self.now)['accepted'], ['job'])
        header = self.hub.tasks['job'].hdr
        self.assertEqual((header['outputs'], header['outputs_none']), ([], True))
        self.assertEqual(script_paths.outputs_of('python3 run.py --out-dir "$XP_WORK/x"', ['none']), [])

    def test_lines_with_the_same_beginning_share_a_home(self):
        self.assertEqual(self.hub.line_home('line-a'), 'pool:a')
        self.hub.cfg['line_home'] = {'proj': 'pool:a'}
        self.assertEqual(self.hub.line_home('proj-sub'), 'pool:a')

    def test_show_says_where_the_results_are(self):
        job = submit(self.hub, 'd1', self.now, outputs=['runs/d1/m.json'])
        job.hdr['sync'] = dict(state='synced', pool='pool:a', work_dir='/work/a', paths=['/work/a/runs/d1/m.json'])
        self.assertEqual(hub_why.show(self.hub, 'd1')['output_locations']['paths'], ['/work/a/runs/d1/m.json'])


class PortableCase(RelayCase):
    config = dict(portable_legacy_env=[['rl-eval-', 'env-x']])
    relay = dict(env_auto_build=True, link_bps={'pool:a': 400000}, link_max={'pool:a': 1})

    def setUp(self):
        envs = new_folder(self)
        write(os.path.join(envs, 'build_env.sh'), '#!/bin/bash\nset -e\nmkdir -p "$2/$1/bin"\nprintf "#!/bin/sh\\n" > "$2/$1/bin/python"\n'
                                                       'chmod +x "$2/$1/bin/python"\necho "ENV_OK $1 0123456789abcdef"\n')
        write(os.path.join(envs, 'env-x', 'lock.txt'), 'torch==2.8\n')
        self.config = dict(self.config, envs_dir=envs)
        super().setUp()

    TRAIN = '#!/bin/bash\n# line=rl\n# outputs=ng/ck/m3-f0/train-v1/last_model.pth,ng/ck/m3-f0/train-v1/complete.json\ntrue\n'
    EVAL = ('#!/bin/bash\n# line=rl\n# code=ng\ncd "$XP_WORK"\nexec "$XP_PY" ng/export.py --output-dir "$XP_WORK/ng/exports/m3/mcd/f0" '
            '--checkpoint "$XP_WORK/ng/ck/m3-f0/train-v1/last_model.pth" --refs "$XP_WORK/frozen/score"\n')


@by_date
class GuardTests(PortableCase):
    def test_stale_leftovers_rejected_alerted_and_retryable(self):
        script = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-eval-s0\necho "$XP_JOB"\n'
        t = self.submit('rl-eval-s0-r1', script)
        Bw = self.dirs['pool:b']['work']
        stale_file = os.path.join(Bw, 'ng/runs/rl-eval-s0/engine.json')
        write(stale_file, '{"old":true}')
        old_ts = self.now - 600
        os.utime(stale_file, (old_ts, old_ts))

        alerts = []
        self.hub.alert_line = lambda line, msg, where='', dedup='': alerts.append((line, msg, where, dedup))
        self.finish_on(t, 'b')

        self.assertEqual(t.hdr['sync']['state'], 'outputs_missing', t.hdr['sync'])
        self.assertEqual(t.hdr['sync']['reason'], 'outputs_stale_only', t.hdr['sync'])
        self.assertEqual(t.hdr['sync']['stale'], ['ng/runs/rl-eval-s0'])
        self.assertNotIn('work:rl-eval-s0-r1', self.hub.artifacts)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0][0], 'rl')
        self.assertIn('rl-eval-s0-r1', alerts[0][1])

        res = self.hub.op_retry('rl-eval-s0-r1', self.now + 10)
        self.assertEqual(res['state'], 'pending')
        self.assertNotIn('sync', t.hdr)

    def test_resumed_attempt_outputs_from_earlier_attempt_not_stale(self):
        script = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-long-s0/part1.jsonl\ntrue\n'
        t = self.submit('rl-long-s0', script)
        Bw = self.dirs['pool:b']['work']
        f = os.path.join(Bw, 'ng/runs/rl-long-s0/part1.jsonl')
        write(f, '{"i":1}\n')
        t1 = self.now - 3600
        os.utime(f, (t1 + 60, t1 + 60))
        a1 = Attempt('rl-long-s0~0', t.id, 'b', 'b/0', '0', t.req, 'lost', t1, t1)
        self.hub.attempts[a1.id] = a1
        self.finish_on(t, 'b')
        self.assertEqual(t.hdr['sync']['state'], 'synced', t.hdr['sync'])

    def test_explicit_exemption_preserves_legacy_mixed_directory(self):
        script = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-resume-s0\ntrue\n'
        t = self.submit('rl-resume-s0', script, outputs_verify_exempt='third-party fixed checkpoint')
        Bw = self.dirs['pool:b']['work']
        old_ckpt = os.path.join(Bw, 'ng/runs/rl-resume-s0/ckpt.pt')
        fresh_pred = os.path.join(Bw, 'ng/runs/rl-resume-s0/predictions.jsonl')
        write(old_ckpt, 'old-ckpt')
        old_ts = self.now - 600
        os.utime(old_ckpt, (old_ts, old_ts))
        write(fresh_pred, '{"ok":1}\n')
        self.finish_on(t, 'b')
        self.assertEqual(t.hdr['sync']['state'], 'synced', t.hdr['sync'])
        self.assertIn('work:rl-resume-s0', self.hub.artifacts)
        # Normal done+synced task remains non-retryable
        with self.assertRaises(ValueError):
            self.hub.op_retry('rl-resume-s0', self.now + 10)

    def test_array_verifies_outputs_from_workers_with_successful_items(self):
        parent = self.submit('array-parent', '# line=rl\n# outputs=results\n# expect_files=2\ntrue', items=2)
        child = self.submit('array-child', '# line=rl\n# after=array-parent\ntrue')
        # The worker on b successfully reported both items before losing its terminal heartbeat.
        for host, state in (('a', 'done'), ('b', 'lost')):
            a = Attempt(f'array-parent-{host}', parent.id, host, f'{host}/cpu', None,
                        parent.req, state, self.now, self.now)
            self.hub.attempts[a.id] = a
        for row in self.hub.items[parent.id]:
            row.update(state='done', worker='array-parent-b', rc=0)
        b_work = self.dirs['pool:b']['work']
        write(os.path.join(b_work, 'results/one'), '1')
        self.hub.check_array(parent, self.now + 1)
        self.hub.relay.pump()
        self.assertEqual(parent.state, 'outputs_missing')
        self.assertEqual(parent.hdr['sync']['pool'], 'pool:b')
        self.assertNotIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 2).tasks})

        write(os.path.join(b_work, 'results/two'), '2')
        self.hub.op_portable({'sync': parent.id}, self.now + 2)
        for _ in range(3):
            self.hub.relay.pump()
        self.assertEqual(parent.state, 'done')
        self.assertEqual(parent.hdr['sync']['pool'], 'pool:a')
        self.assertTrue(os.path.exists(os.path.join(self.dirs['pool:a']['work'], 'results/two')))
        self.assertIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 3).tasks})

    def test_gate_checks_count_and_keeps_child_held_after_archival(self):
        parent = self.submit('count-parent', '# line=rl\n# outputs=results\n# expect_files=2\ntrue')
        child = self.submit('count-child', '# line=rl\n# after=count-parent\ntrue')
        write(os.path.join(self.dirs['pool:a']['work'], 'results/one'), '1')
        self.finish_on(parent, 'a')
        self.assertEqual(parent.state, 'outputs_missing')
        self.assertIn('there should be at least 2', parent.hdr['sync']['detail'])
        self.assertNotIn(parent.id, self.hub.db.archive(self.now + 100000))
        self.assertNotIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 3).tasks})
        self.assertEqual(child.hdr.get('sync_wait'), [parent.id])
        write(os.path.join(self.dirs['pool:a']['work'], 'results/two'), '2')
        self.hub.op_portable({'sync': parent.id}, self.now + 4)
        self.hub.relay.pump()
        self.assertEqual(parent.state, 'done')
        self.assertIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 5).tasks})

    def test_cross_pool_unchanged_content_with_stale_home_mtime_is_held(self):
        self.hub.cfg['strict_outputs'] = True
        parent = self.submit('stale-home', '# line=rl\n# outputs=results/one\n# expect_files=1\ntrue')
        child = self.submit('stale-child', '# line=rl\n# after=stale-home\ntrue')
        for pool in ('pool:a', 'pool:b'):
            write(os.path.join(self.dirs[pool]['work'], 'results/one'), 'identical')
        old = self.now - 600
        home_file = os.path.join(self.dirs['pool:a']['work'], 'results/one')
        os.utime(home_file, (old, old))
        self.finish_on(parent, 'b')
        self.assertEqual(parent.hdr['sync']['pool'], 'pool:a')
        self.assertEqual(parent.state, 'outputs_missing')
        self.assertNotIn(child.id, {t.id for t in self.hub.build_snapshot(self.now + 3).tasks})

    def test_submit_lint_and_xp_job_base(self):
        s_bad = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-eval-s0\nmkdir -p "$XP_WORK/ng/runs/$XP_JOB"\n'
        r1 = self.hub.op_submit([dict(name='rl-eval-s0-r1', script=s_bad, header={})], self.now)
        self.assertIn('LINT_OUTPUTS_JOB_MISMATCH', (r1.get('warnings') or {}).get('rl-eval-s0-r1', ''))

        s_ok = '#!/bin/bash\n# line=rl\n# outputs=ng/runs/rl-eval-s0\nmkdir -p "$XP_WORK/ng/runs/$XP_JOB_BASE"\n'
        r2 = self.hub.op_submit([dict(name='rl-eval-s0-r2', script=s_ok, header={})], self.now)
        self.assertNotIn('LINT_OUTPUTS_JOB_MISMATCH', (r2.get('warnings') or {}).get('rl-eval-s0-r2', ''))

        ag = bare_agent(
            host='b', work=self.dirs['pool:b']['work'], gpus={'0': {'total_gib': 24.0, 'tier': '24g'}},
            cfg=dict(job_machine='b', gpu_total_gib=24.0, exec_wrapper='echo'), cpu_grant=lambda c: 2, vram_grant=lambda c: 4.0,
            path=lambda *p: os.path.join(self.td, *p),
        )
        env1 = ag.job_environment(dict(name='rl-eval-s0-r1', task='rl-eval-s0-r1', gpu='0', gpu_gib=4.0, cpu=2, line='rl'))
        self.assertEqual(env1['XP_JOB_BASE'], 'rl-eval-s0')

    def test_agent_survives_edquot_on_outbox_and_state_writes(self):
        ag = new_agent(self.td)
        ag.client = mock.Mock()
        ag.client.call.return_value = dict(cmds=[])

        with mock.patch.object(A, '_write_json', side_effect=OSError(errno.EDQUOT, 'Disk quota exceeded')):
            ag.emit('exit', attempt='j~1', rc=0, reason='')
            ag.save_job(dict(attempt='j~1', name='j'))
            hb = ag.heartbeat()
            self.assertEqual((hb.get('disk_write_err') or {}).get('errno'), errno.EDQUOT)
            self.assertIn('since', hb.get('disk_write_err') or {})
            self.assertTrue(ag.sync(0))
            self.assertEqual(ag.outbox, [])
        self.assertTrue(ag.sync(0))
        self.assertIsNone(ag.heartbeat().get('disk_write_err'))

        # hub 5-min sustained disk_write_err alert
        alerts = []
        self.hub.alert_line = lambda line, msg, where='', dedup='': alerts.append((line, msg, where, dedup))
        self.hub.op_poll(dict(host='a', hb=dict(pool='pool:a', cpu=8, ram_gib=32,
                                                disk_write_err=dict(since=self.now - 100, ts=self.now, label='outbox', errno=122, err='EDQUOT'))), self.now)
        self.assertEqual(alerts, [])
        self.hub.op_poll(dict(host='a', hb=dict(pool='pool:a', cpu=8, ram_gib=32,
                                                disk_write_err=dict(since=self.now - 100, ts=self.now + 240, label='outbox', errno=122, err='EDQUOT'))), self.now + 240)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0][0], 'scheduler')


class ConflictTests(RelayCase):
    gib, relay = 48.0, dict(verify_timeout_s=60.0)

    def test_verifying_outputs_dst_conflict_and_timeout(self):
        alerts = []
        self.hub.alert_line = lambda line, msg, **kw: alerts.append((line, msg))
        rel = 'runs/ml-bench-phi4-r3/results.json'
        write(os.path.join(self.dirs['pool:a']['work'], rel), '{"old": 1}\n')
        write(os.path.join(self.dirs['pool:b']['work'], rel), '{"new": 2}\n')

        t = self.submit('ml-bench-phi4-r3', line='rl', gpu_gib=4.0, home='a', outputs=[rel])
        a = Attempt('ml-bench-phi4-r3~1', t.id, 'b', 'b/0', '0', Req(4, 0, 1, 0), 'done', self.now - 30, self.now - 2)
        self.hub.attempts[a.id] = a
        t.state = 'verifying_outputs'
        self.hub.on_task_done(t, 'b', self.now, started_ts=self.now - 30)
        self.hub.relay.pump()
        self.hub.relay.pump()
        self.hub.relay.pump()

        self.assertEqual(t.state, 'outputs_missing')
        self.assertIn(f'pool:a already has another version of {rel}. x-sched does not replace results.', t.hdr['sync']['detail'])
        self.assertNotIn('check base task id', alerts[-1][1])

        t_tmo = self.submit('ml-tmo-check', line='rl', gpu_gib=4.0, home='a', outputs=['runs/ml-tmo-check/out.json'])
        t_tmo.state = 'verifying_outputs'
        t_tmo.hdr['sync'] = dict(state='sync_failed', pool='pool:a', err='transient ssh drop', ts=round(self.now - 10), verify_since=round(self.now - 120))
        a_tmo = Attempt('ml-tmo-check~1', t_tmo.id, 'b', 'b/0', '0', Req(4, 0, 1, 0), 'done', self.now - 200, self.now - 120)
        self.hub.attempts[a_tmo.id] = a_tmo
        self.hub.sync_tick(self.now)
        self.assertEqual(t_tmo.state, 'outputs_missing')
        self.assertIn('timed out', t_tmo.hdr['sync']['detail'])


class ArtifactTests(PortableCase):
    def test_done_registers_and_syncs_home(self):
        t = self.submit('rl-train-m3-f0', self.TRAIN)
        Bw = self.dirs['pool:b']['work']
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/last_model.pth'), 'weights')
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/complete.json'), '{}')
        self.finish_on(t, 'b')
        art = self.hub.artifacts['work:rl-train-m3-f0']
        self.assertEqual(sorted(self.hub.replicas['work:rl-train-m3-f0']), ['pool:a', 'pool:b'])
        self.assertEqual(art.bytes, 9)
        self.assertEqual(t.hdr['sync']['state'], 'synced')
        self.assertEqual(t.hdr['sync']['sha'], art.sha256)
        self.assertEqual(open(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1/last_model.pth')).read(), 'weights')
        self.assertEqual(art.rep_sha, {'pool:b': art.sha256, 'pool:a': art.sha256})

    def test_names_of_outputs_keep_them_on_their_node_only_with_script_path_guard(self):
        for i, (guard, out) in enumerate(((False, 'results/test_acc.json'), (False, 'private/keys/map.json'), (False, 'holdout/a.json'), (True, 'holdout/b.json'))):
            self.hub.cfg['script_path_guard'] = guard
            t = self.submit(f'rl-{i}', f'#!/bin/bash\n# line=rl\n# outputs={out}\ntrue\n')
            write(os.path.join(self.dirs['pool:b']['work'], out), '{}')
            self.finish_on(t, 'b')
            self.assertEqual((t.state, self.hub.artifacts['work:' + t.id].privacy_tier), ('outputs_missing', 'restricted') if guard else ('done', 'normal'), out)
            self.assertEqual(os.path.exists(os.path.join(self.dirs['pool:a']['work'], out)), not guard, out)

    def test_home_run_no_sync_and_missing_outputs_flagged(self):
        t = self.submit('rl-train-home', self.TRAIN.replace('m3-f0', 'h'))
        write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/h/train-v1/last_model.pth'), 'w')
        write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/h/train-v1/complete.json'), '{}')
        self.finish_on(t, 'a')
        self.assertEqual(t.hdr['sync']['state'], 'home')
        t2 = self.submit('rl-train-miss', self.TRAIN.replace('m3-f0', 'miss'))
        self.finish_on(t2, 'b')
        self.assertEqual(t2.hdr['sync']['state'], 'outputs_missing')
        self.assertNotIn('work:rl-train-miss', self.hub.artifacts)

    def test_child_inputs_resolved_and_static_registered_lazily(self):
        p = self.submit('rl-train-m3-f0', self.TRAIN)
        Bw, Aw = self.dirs['pool:b']['work'], self.dirs['pool:a']['work']
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/last_model.pth'), 'weights')
        write(os.path.join(Bw, 'ng/ck/m3-f0/train-v1/complete.json'), '{}')
        write(os.path.join(Aw, 'frozen/score/ref.npy'), 'ref')
        self.finish_on(p, 'b')
        c = self.submit('rl-eval-m3-f0-mcd', self.EVAL, after=['rl-train-m3-f0'], env='env-x')
        self.hub.op_portable(dict(env_register=dict(tag='env-x', pool='pool:a', path='/opt/env-x')), self.now)
        ids = [x[0] for x in self.hub.work_inputs(c)]
        self.assertEqual(ids, ['work:rl-train-m3-f0', 'work-static:rl:frozen/score'])
        snap = self.hub.build_snapshot(self.now)                # Round 1: static input unregistered -> restricted to home
        tv = next(x for x in snap.tasks if x.id == c.id)
        self.assertEqual(tv.pools, frozenset({'pool:a'}))
        self.hub.relay.pump()
        self.assertIn('work-static:rl:frozen/score', self.hub.artifacts)
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == c.id)
        self.assertEqual(tv.pools, frozenset({'pool:a', 'pool:b'}), 'after registration: all relay-reachable pools eligible')
        self.assertEqual(set(tv.artifacts_in), {'env:env-x', 'work:rl-train-m3-f0', 'work-static:rl:frozen/score'})
        self.assertTrue(snap.artifacts['work-static:rl:frozen/score'][3], 'stageable')
        self.assertTrue(snap.artifacts['env:env-x'][3], 'env spec present: auto-buildable')

    def test_run_withheld_until_staged(self):
        p = self.submit('rl-train-m3-f0', self.TRAIN)
        write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1/last_model.pth'), 'w')
        write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1/complete.json'), '{}')
        self.finish_on(p, 'a')
        c = self.submit('rl-child', '#!/bin/bash\n# line=rl\ncat "$XP_WORK/ng/ck/m3-f0/train-v1/last_model.pth"\n', after=[p.id], env='')
        c.hdr['portable'] = '1'
        self.hub.relay.inline = False                         # Hold staging job in queue
        self.hub.relay._exec = lambda job: None
        self.hub.apply(Decision('stage', task=c.id, slot='b/0', artifact='work:' + p.id, src='pool:a', dst='pool:b'), self.now)
        self.hub.apply(Decision('run', c.id, 'b/0', deps=('work:' + p.id,)), self.now)
        self.assertFalse(any(a.task == c.id for a in self.hub.attempts.values()), 'do not dispatch before replica arrives')
        self.assertIn(('work:' + p.id, 'pool:b'), self.hub.staging)
        self.hub.replicas['work:' + p.id]['pool:b'] = '$XP_WORK'
        self.hub.apply(Decision('run', c.id, 'b/0', deps=('work:' + p.id,)), self.now)
        self.assertTrue(any(a.task == c.id for a in self.hub.attempts.values()))
        cmd = [x for x in self.hub.cmds['b'] if x['cmd'] == 'run'][-1]
        self.assertEqual(cmd['wait_stage'], [], 'relay mode does not make target host wait_stage')

    def test_solver_plans_stage_for_portable_child(self):
        p = self.submit('rl-train-m3-f0', self.TRAIN)
        for k in ('last_model.pth', 'complete.json'):
            write(os.path.join(self.dirs['pool:a']['work'], 'ng/ck/m3-f0/train-v1', k), 'w')
        self.finish_on(p, 'a')
        c = self.submit('rl-child', '#!/bin/bash\n# line=rl\n# gpu_gib=4\ncat "$XP_WORK/ng/ck/m3-f0/train-v1/last_model.pth"\n', after=[p.id])
        c.hdr['portable'] = '1'
        self.hub.slots['a/0'].state = 'down'                  # No GPU on home pool
        snap = self.hub.build_snapshot(self.now)
        ds = solver.solve(snap, self.now)
        kinds = [(d.kind, d.slot, d.artifact) for d in ds if d.task == c.id]
        self.assertEqual(kinds, [('stage', 'b/0', 'work:' + p.id), ('run', 'b/0', '')])


class NextJobTests(RelayCase):
    def test_after_child_inherits_declared_parent_outputs(self):
        parent = self.submit("parent-train", "#!/bin/bash\n# line=rl\n# outputs=ng/ck/m1/best.pt\ntrue\n")
        parent.state = "done"
        self.hub.done_host[parent.id] = "b"
        art = Artifact("work:" + parent.id, "deadbeef", 1024, "normal", "work", None, rels=["ng/ck/m1/best.pt"], root="work", ts=self.now)
        self.hub.artifacts[art.id] = art
        self.hub.replicas[art.id] = {"pool:b": "$XP_WORK"}

        child = self.submit("child-eval", "#!/bin/bash\n# line=rl\n# after=parent-train\necho eval\n")
        snap = self.hub.build_snapshot(self.now + 5)
        tv = next(x for x in snap.tasks if x.id == child.id)
        self.assertIn("work:parent-train", tv.artifacts_in)
        self.assertIn("pool:b", tv.prefer)

        exempt = self.submit("child-exempt", "#!/bin/bash\n# line=rl\n# after=parent-train\n# inherit_after_outputs=0\necho notify\n")
        snap2 = self.hub.build_snapshot(self.now + 6)
        tv2 = next(x for x in snap2.tasks if x.id == exempt.id)
        self.assertNotIn("work:parent-train", tv2.artifacts_in)
