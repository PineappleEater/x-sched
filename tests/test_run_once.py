"""A job runs once unless its user allows more, ends when no node is left for it, and a GPU that was lent can be taken back."""
from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from own_home import setUpModule  # noqa: F401
from test_calib_pin import Base, add_host, run_att, submit

from x_sched import cli, mcp_server
from x_sched.client import hub_api, job_command, job_report
from x_sched.kernel import agent as A, hub_attempts
from x_sched.kernel import elastic_yield, hub_http, machine_policy, schema
from x_sched.kernel.schema import Attempt, Req, Slot
from x_sched.panel.adapter import Adapter


class RunOnceTests(Base):
    def end(self, rc, reason, after=5.0, slot="a/0", name="j", state="", **hdr):
        """Submit a job, let it run for `after` seconds, end it, and return the task."""
        t = submit(self.hub, name, self.now - 9000, **{"gpu_gib": 8, **hdr})
        a = run_att(self.hub, t, slot, self.now - after)
        if state == "starting":
            a.started_ts, a.state = 0.0, "starting"
        a.stopping = state == "stopped"
        self.hub.end_attempt(a, rc, self.now, reason)
        return t

    def test_a_job_that_fails_is_not_run_again(self):
        t = self.end(1, "rc=1: crashed in the evaluation", 9000)
        self.assertEqual((t.state, t.status.last_transition_reason, t.max_retries), ("failed", "ran_once", 0))
        self.assertEqual(self.end(1, "rc=1: boom", 3, name="k").state, "failed", "nor on another node, if it is the job's own fault")

    def test_nor_one_that_was_killed_or_lost_with_its_node(self):
        for i, (rc, reason) in enumerate(((-1, "rc=-1"), (137, "rc=137 (SIGKILL)"), (None, "lost: agent no longer reports it"))):
            self.assertEqual(self.end(rc, reason, name=f"k{i}").state, "failed", reason)
            for kind in ("resumable", "filler"):
                for after in (5, 9000):
                    t = self.end(rc, reason, after, name=f"{kind}{i}{after}", **{kind: 1})
                    self.assertEqual((t.state, t.tries, t.pools), ("pending", 0, None), f"{kind} jobs are made to be stopped and started again, also there: {reason}")
            self.assertEqual(self.end(1, "rc=1: boom", name=f"own{i}", resumable="1").state, "failed", "it failed by itself")

    def test_one_that_never_started_still_gets_another_chance(self):
        for i, reason in enumerate(("lost: agent no longer reports it", "lost: vram preflight rejected (x)")):
            self.assertEqual(self.end(None, reason, name=f"s{i}", state="starting").state, "pending")

    def test_an_early_failure_because_the_node_lacks_something(self):
        for i, (rc, reason) in enumerate(((1, "IMPORT_ERR: ModuleNotFoundError: No module named 'x'"), (127, "rc=127: foo: command not found"),
                                          (1, "CODE_MISSING_FILE: d.csv | FileNotFoundError: d.csv"))):
            t = self.end(rc, reason, hub_attempts.EARLY_S - 1, name=f"early{i}")
            self.assertEqual((t.state, t.pools, list(t.status.excluded)), ("pending", ["pool:b"], ["a"]), "tried on the other node")
            self.assertEqual(self.end(rc, reason, hub_attempts.EARLY_S, name=f"late{i}").state, "failed")
            self.assertEqual(self.end(rc, reason, name=f"only{i}", pools=["pool:a"]).state, "failed", "there is no other node")

    def test_memory_problems_are_sorted_out_early_only(self):
        oom = "GPU_OOM: OOM_QUOTA(7.9G/8G) CUDA out of memory. 8.00 GiB allowed"
        t = self.end(1, oom, hub_attempts.EARLY_S - 1)
        self.assertEqual((t.state, t.req.vram), ("pending", 12.0))
        late = self.end(1, oom, hub_attempts.EARLY_S, name="late")
        self.assertEqual((late.state, late.req.vram), ("failed", 8.0))
        self.assertEqual(self.end(1, oom, hub_attempts.EARLY_S, name="goes-on", resumable="1").req.vram, 12.0)
        self.assertEqual(self.end(143, "HOST_OOM_PREVENTED", name="ram").state, "pending")
        self.assertEqual(self.end(143, "HOST_OOM_PREVENTED", hub_attempts.EARLY_S, name="ram-late").state, "failed")

    def test_a_job_that_x_sched_stopped_waits_for_its_turn(self):
        self.assertEqual(self.end(143, "killed", 9000, state="stopped").state, "pending")

    def test_retries_have_to_be_asked_for(self):
        t = self.end(1, "rc=1: boom", 9000, max_retries=1)
        self.assertEqual((t.state, t.tries), ("pending", 1))
        t = self.end(None, "lost: agent no longer reports it", 9000, name="lost", max_retries=1)
        self.assertEqual((t.state, t.tries), ("pending", 0))
        t = self.end(-1, "rc=-1", 9000, name="both", max_retries=1, resumable="1")
        self.assertEqual((t.state, t.tries), ("pending", 1), "the number that the user gives holds for resumable jobs as well")
        for script, hdr, cfg, n in (("", {}, {}, 0), ("", {}, {"max_retries": 2}, 2), ("# max_retries=0\n", {}, {"max_retries": 2}, 0),
                                    ("# max_retries=3\n", {}, {}, 3), ("# max_retries=3\n", {"max_retries": 1}, {}, 1)):
            self.hub.cfg.pop("max_retries", None)
            self.hub.cfg.update(cfg)
            self.hub.op_submit([dict(name=f"d{n}{len(script)}{len(cfg)}", script=f"{script}true\n", header=hdr)], self.now)
            self.assertEqual(self.hub.tasks[f"d{n}{len(script)}{len(cfg)}"].max_retries, n, (script, hdr, cfg))

    def test_each_run_of_an_api_job_counts_but_not_a_start_that_failed(self):
        for state, want in (("", ("failed", 0)), ("starting", ("pending", 0))):
            t = submit(self.hub, "api" + state, self.now - 9, kind="api")
            a = run_att(self.hub, t, "a/cpu", self.now - 5)
            t.status.api_dispatches = 1
            if state:
                a.started_ts, a.state = 0.0, state
            self.hub.end_attempt(a, None, self.now, "lost: agent no longer reports it")
            self.assertEqual((t.state, t.status.api_dispatches), (want[0], 0 if state else 1))

    def test_the_item_of_a_worker_that_died(self):
        lost, oom = "lost: agent no longer reports it", "HOST_OOM_PREVENTED"
        for i, (rc, reason, state, retries, want, tries) in enumerate(((-1, "rc=-1", "", 0, "failed", 1), (None, lost, "", 0, "failed", 1), (None, lost, "", 1, "todo", 0),
                                                                       (-1, "rc=-1", "", 1, "todo", 1), (143, "killed", "stopped", 0, "todo", 0), (143, oom, "", 1, "todo", 0))):
            t = submit(self.hub, f"arr{i}", self.now - 9, items=2, max_retries=retries)
            a = Attempt(f"arr{i}~1", t.id, "a", "a/cpu", None, t.req, "running", self.now - 9, self.now - 9, array=True)
            self.hub.attempts[a.id], t.state = a, "running"
            self.assertEqual(self.hub.op_lease(t.id, a.id, self.now), dict(item=0))
            a.stopping = state == "stopped"
            self.hub.end_attempt(a, rc, self.now, reason)
            self.assertEqual([(it["state"], it["tries"]) for it in self.hub.items[t.id]], [(want, tries), ("todo", 0)], (reason, retries))


class NoNodeLeftTests(Base):
    """A laptop without a GPU, and one GPU server: what most people start with."""

    def setUp(self):
        super().setUp()
        self.hub.slots.pop("b/0")

    def fail(self, name="j", reason="rc=1: boom", rc=1, **hdr):
        t = submit(self.hub, name, self.now - 9, **{"gpu_gib": 8, "max_retries": 2, **hdr})
        self.hub.end_attempt(run_att(self.hub, t, "a/0", self.now - 5), rc, self.now, reason)
        return t

    def test_a_node_without_a_fitting_gpu_is_no_way_out(self):
        for _ in range(2):                                                # both retries go to the only node that can run it
            t = self.fail(name := f"j{_}")
            self.assertEqual((t.state, t.status.excluded), ("pending", None), name)
        self.assertEqual(self.fail("lacks", "rc=127: foo: not found", 127).state, "failed")
        self.hub.slots["b/0"] = Slot("b/0", "b", "0", "8g", 6.0, "pool:b")
        self.assertEqual(self.fail("small", "rc=127: foo: not found", 127).state, "failed", "its GPU is too small")
        self.hub.slots["b/0"].cap = 22.0
        self.assertEqual(self.fail("busy", "rc=127: foo: not found", 127).pools, ["pool:b"], "other programs will leave")
        self.hub.slots["a/1"] = Slot("a/1", "a", "1", "24g", 24.0, "pool:a")
        self.assertEqual(self.fail("two", "rc=127: foo: not found", 127, gpus=2, max_retries=0).state, "failed", "it has only one GPU")
        del self.hub.slots["b/0"]
        self.assertEqual(self.fail("cpu", "rc=127: foo: not found", 127, gpu_gib=0).pools, ["pool:b"])

    def test_a_missing_directory_ends_the_job_with_advice(self):
        t = submit(self.hub, "j", self.now - 9, gpu_gib=8)
        a = run_att(self.hub, t, "a/0", 0.0)
        a.state, a.dispatched_ts = "starting", self.now - 5
        self.hub.end_attempt(a, None, self.now, "lost: workdir missing on host: ~/p")
        self.assertEqual(t.state, "failed")
        self.assertIn("No node that can run this job has the project. Copy it to one, then: x-sched ctl retry j. Or send it", "\n".join(job_report.failure_notes(hub_http.show(self.hub, "j"))))

    def test_a_node_that_has_not_reported_yet_may_be_the_one(self):
        self.hub.pool_of["c"], self.hub.pools_of["c"] = "pool:c", ["pool:c"]
        t = self.fail(reason="rc=127: foo: not found", rc=127)
        self.assertEqual((t.state, t.pools), ("pending", ["pool:b", "pool:c"]))
        with self.assertRaisesRegex(ValueError, "task free is pending"):
            submit(self.hub, "free", self.now, gpu_gib=8)
            self.hub.op_retry("free", self.now)
        self.assertEqual(self.hub.op_retry("j", self.now), dict(task="j", state="pending"))     # the user has fixed node a
        self.assertEqual((t.pools, t.status.excluded), (None, None))

        t = self.fail("k", "rc=127: foo: not found", 127)
        self.hub.round(self.now)
        self.assertEqual(t.state, "pending")
        self.hub.hosts["c"] = dict(self.hub.hosts["b"], pool="pool:c")    # it reports, and has no GPU
        self.hub.round(self.now + 1)
        self.assertEqual((t.state, t.status.last_transition_reason), ("failed", "no_viable_pool"))

    def test_out_of_memory_on_the_largest_gpu(self):
        for name, peak, said in (("small", 3.0, "no GPU has more than 24G"), ("large", 23.5, "need 28.2G > pool max 24G")):
            t = submit(self.hub, name, self.now - 9, gpu_gib=4)
            a = run_att(self.hub, t, "a/0", self.now - 5, receipt=dict(vram_peak_gib=peak))
            self.hub.end_attempt(a, 1, self.now, "GPU_OOM: OOM_PHYSICAL(phys=24G) CUDA out of memory")
            self.assertEqual(t.state, "failed")
            self.assertIn(said, a.reason)
            self.assertIn("out of GPU memory: the card has 24 GiB, and no GPU offers more than 24 GiB to a job", job_report._humanize_reason(a.reason))


class SameNameTests(Base):
    def test_runs_of_an_earlier_job_with_this_name_do_not_count(self):
        old = submit(self.hub, "j", self.now - 90)
        self.hub.end_attempt(run_att(self.hub, old, "a/cpu", self.now - 80), 1, self.now - 70, "rc=1: of the old one")
        submit(self.hub, "j", self.now)
        self.assertEqual(hub_http.show(self.hub, "j")["attempts"], [])
        self.hub.publish(self.now, 0.0, 0)
        self.assertEqual(job_report.latest_attempts(self.hub.view), {})
        new = Attempt("j~2", "j", "b", "b/cpu", None, Req(), "running", self.now + 1, self.now + 1)
        self.hub.attempts[new.id] = new
        self.hub.publish(self.now + 2, 0.0, 0)
        self.assertEqual([a["id"] for a in hub_http.show(self.hub, "j")["attempts"]], ["j~2"])
        self.assertEqual(job_report.latest_attempts(self.hub.view)["j"]["host"], "b")


class LogOfThisRunTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name).resolve()
        (root / "key").write_text("k")
        (root / "work").mkdir()
        (root / "agent.json").write_text(json.dumps(dict(host="n1", hub="http://127.0.0.1:1", key_file=str(root / "key"), root=str(root / "state"), work=str(root / "work"))))
        self.agent = A.Agent(str(root / "agent.json"))
        self.log = Path(self.agent.path("logs", "j.log"))

    def run_script(self, n, script, **c):
        sent = []
        with mock.patch.object(self.agent, "emit", side_effect=lambda ev, **kw: sent.append((ev, kw.get("reason")))):
            self.agent.launch(dict(name="j", task="j", attempt=f"j~{n}", script=script, gpu_gib=0, cpu=1, **c))
            self.agent.procs[f"j~{n}"].wait()
            self.agent.reap()
        return [reason for ev, reason in sent if ev == "exit"]

    def test_runs_are_told_apart(self):
        self.assertEqual(self.run_script(1, "echo one; echo 'CUDA out of memory'; exit 1"), ["GPU_OOM: OOM_PHYSICAL CUDA out of memory"])
        self.assertEqual(self.run_script(2, "echo \"ModuleNotFoundError: No module named 'x'\"; exit 1"), ["IMPORT_ERR: ModuleNotFoundError: No module named 'x'"])
        self.assertEqual(self.run_script(3, "exit 3", _notes=["a note"]), ["rc=3 [log: " + self.agent.path("failed_logs", "j~3.txt") + "]"], "what earlier runs wrote is not why this one failed")
        lines = self.log.read_text().splitlines()
        self.assertEqual((lines[0], lines[3], lines[5]), ("one", "ModuleNotFoundError: No module named 'x'", "[x-sched] a note"))
        for i in (2, 4):
            self.assertRegex(lines[i], r"^\[x-sched\] j starts again at \d{4}-\d\d-\d\d \d\d:\d\d:\d\d\. The lines above are from an earlier run\.$")

    def test_a_log_that_somebody_emptied(self):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.log.write_text("x" * 5000)
        j = dict(name="j", log_at=4000)
        self.assertEqual(self.agent.job_log_tail(j), "x" * 1000 + "\n")
        self.log.write_text("new")
        self.assertEqual(self.agent.job_log_tail(j), "new\n")


class WhatTheUserSeesTests(unittest.TestCase):
    def test_retries_option(self):
        def header(*argv):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli.main(["run", "--dry-run", "--json", *argv]), 0)
            return json.loads(out.getvalue())["tasks"][0]["header"]
        self.assertNotIn("max_retries", header("--", "true"), "# max_retries= in the script, or the setting of the Hub, decides")
        self.assertEqual(header("--retries", "2", "--", "true")["max_retries"], 2)
        self.assertEqual(header("--retries", "0", "--", "true")["max_retries"], 0)
        self.assertEqual(schema.header("true")["max_retries"], 0)
        self.assertIn("retries", next(t for t in mcp_server.TOOLS if t["name"] == "run_job")["inputSchema"]["properties"])

    def test_run_job_takes_retries(self):
        sent, client = [], mock.Mock()
        client.call = lambda method, path, doc: sent.append(doc["tasks"][0]["header"]) or dict(accepted=["x"])
        with mock.patch.object(mcp_server, "_hub_client_or_hint", return_value=(client, "")), \
                mock.patch.object(job_command, "locate", return_value=(dict(workdir=["/p"]), "/p")):
            for args in ({}, dict(retries=2), dict(retries=0), dict(node="a, b")):
                self.assertTrue(mcp_server._tool_run_job(dict(args, cmd="true", workdir="/p"))["ok"])
        self.assertEqual([h.get("max_retries") for h in sent], [None, 2, 0, None])
        self.assertEqual(sent[-1]["machines"], ["a", "b"])

    def test_reasons_in_plain_words(self):
        for raw, said in {
            "GPU_OOM: OOM_PHYSICAL(23.1G/24G) torch.OutOfMemoryError: CUDA out of memory": "out of GPU memory after using 23.1 GiB: the card has 24 GiB",
            "GPU_OOM: OOM_QUOTA(5.9G/6G) CUDA out of memory": "out of GPU memory after using 5.9 GiB: it may use 6 GiB, which is what it asked for",
            "GPU_OOM: OOM_QUOTA CUDA out of memory": "out of GPU memory: it used all that it asked for",
            "GPU_OOM: OOM_QUOTA(cap=6G,weights_exceed_cap) No available memory for the cache blocks.":
                "out of GPU memory: it may use 6 GiB, which is what it asked for (No available memory for the cache blocks.)",
            "CO_LOCATION_OOM (used 3G/4G, peer_on_slot=x; GPU_OOM: OOM_PHYSICAL(3.0G/24G) CUDA out of memory)":
                "out of GPU memory after using 3 GiB: other jobs or programs on this GPU used the rest",
            "GPU_OOM: CO_LOCATION_OOM(0.0G/4G) CUDA out of memory": "out of GPU memory: other jobs or programs on this GPU used the rest",
            "OOM_EXCEEDS_POOL_MAX (need 28G > pool max 22G; GPU_OOM: OOM_PHYSICAL(23.0G/24G) CUDA out of memory)":
                "out of GPU memory after using 23 GiB: the card has 24 GiB, and no GPU offers more than 22 GiB to a job",
            "HOST_OOM_PREVENTED": "x-sched stopped it, because the machine was almost out of memory",
            "rc=-1: step 3": "it ended without an exit code: the machine was restarted, or something killed all processes of the job (last output: step 3)",
            "rc=-1 [log: /s/a.txt]": "it ended without an exit code: the machine was restarted, or something killed all processes of the job",
            "rc=-15: x": "exit code -15: x",
            "lost: agent no longer reports it": "the node does not know this job any more. Maybe it was set up again",
            "quick fail IMPORT_ERR: ModuleNotFoundError: No module named 'x'": "ModuleNotFoundError: No module named 'x'",
            "CODE_MISSING_FILE: a.csv | FileNotFoundError: a.csv": "FileNotFoundError: a.csv",
        }.items():
            self.assertEqual(job_report._humanize_reason(raw), said)

    RUNS = [dict(id="x~1", host="n1", slot="n1/0", state="lost", reason="lost: workdir missing on host: ~/p", dispatched_ts=1.0),
            dict(id="x~2", host="n2", slot="n2/0", state="failed", reason="rc=1: boom", dispatched_ts=2.0, started_ts=2.0, finished_ts=5.0, rc=1),
            dict(id="x~3", host="n2", slot="n2/0", state="failed", reason="rc=1: boom", dispatched_ts=6.0, started_ts=6.0, finished_ts=9.0, rc=1),
            dict(id="x~4", host="n2", slot="n2/0", state="done", reason="", dispatched_ts=10.0, started_ts=10.0, finished_ts=12.0, rc=0)]

    def test_wait_says_that_a_job_runs_again(self):
        for as_json in (False, True):
            docs = iter([dict(task=dict(state=s), attempts=self.RUNS[:n]) for s, n in (("running", 1), ("running", 2), ("running", 2), ("pending", 3), ("done", 4))])
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(hub_api, "get", side_effect=lambda path: {} if "/why/" in path else next(docs)), mock.patch.object(cli.time, "sleep"), \
                    redirect_stdout(out), redirect_stderr(err):
                result = cli._wait_for_jobs(["x"], as_json)["x"]
            self.assertEqual(result, dict(ok=True, name="x", state="done", rc=0, runs=3))
            self.assertEqual(err.getvalue(), "" if as_json else "[x] n2: exit code 1: boom. It runs again\n" * 2)

    def test_wait_shows_where_a_job_really_runs(self):
        a, b = (dict(id=f"j~{i}", host=h, slot=f"{h}/cpu", state="starting", dispatched_ts=1.0) for i, h in enumerate("ab"))
        docs = [dict(task=dict(state=st), attempts=atts) for st, atts in (("running", [a]), ("pending", [dict(a, state="lost")]), ("running", [a, b]), (
            "running", [a, dict(b, state="running", started_ts=2.0)]), ("done", [a, dict(b, state="done", started_ts=2.0, rc=0)]))]
        out = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=docs), mock.patch.object(time, "sleep"), redirect_stdout(out), redirect_stderr(io.StringIO()):
            cli._wait_for_jobs(["j"], False)
        self.assertEqual(out.getvalue().splitlines(), ["[j] starting on a/cpu", "[j] pending", "[j] starting on b/cpu", "[j] running on b/cpu", "[j] done on b/cpu"])

    def test_the_last_failure_is_not_followed_by_another_run(self):
        docs = iter([dict(task=dict(id="x", state="failed"), attempts=self.RUNS[:3])])
        err = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=lambda path: next(docs)), redirect_stdout(io.StringIO()), redirect_stderr(err):
            cli._wait_for_jobs(["x"], False)
        self.assertEqual(err.getvalue().count("It runs again"), 1)

    def why(self, state, attempts, hdr=None, **doc):
        pages = {"/v1/why/x": dict(state=state, **doc), "/v1/snapshot": dict(tasks={"x": dict(state=state, gpu_gib=4, cpu=1, finished_ts=12.0)}),
                 "/v1/task/x": dict(task=dict(id="x", state=state, hdr=hdr or {}), attempts=attempts)}
        out = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=lambda path: pages[path]), mock.patch.dict(os.environ, NO_COLOR="1"), redirect_stdout(out):
            self.assertEqual(cli.main(["why", "x"]), 0)
        return out.getvalue()

    def test_why_lists_the_runs_before(self):
        said = self.why("done", self.RUNS)
        self.assertIn("before, 2 times: n2: exit code 1: boom\n", said)
        self.assertEqual(said.count("before"), 1, "neither the last run nor one that never started")
        self.assertNotIn("before", self.why("failed", self.RUNS[:2]))
        other = [dict(self.RUNS[1], id="x~5", host="n3", reason="rc=1: bang"), dict(self.RUNS[1], id="x~6", reason="rc=1: late")]
        for state in ("failed", "outputs_missing"):
            said = self.why(state, [*self.RUNS[:3], *other])
            self.assertIn("before, 2 times: n2: exit code 1: boom\n", said)
            self.assertEqual([said.count(text) for text in ("before", "boom", "bang", "late")], [1] * 4, "below, each node has one line")
        self.assertIn("before: n3: exit code 1: bang\n", self.why("outputs_missing", [dict(other[0], state="cancelled"), self.RUNS[3]]))
        self.assertIn("before: n2: exit code 1: boom\n", self.why("starting", [self.RUNS[1], self.RUNS[0]]), "the next one has not started yet")
        said = self.why("pending", self.RUNS[:2], auto_excluded={"n2": "x"}, hosts=[dict(host="n3", reason="has not reported")])
        self.assertIn("before: n2: exit code 1: boom\n", said)
        self.assertTrue(said.endswith("next: when you have fixed n2: x-sched ctl retry x\n"), said)

    def test_why_says_that_a_retry_runs_the_code_as_it_was_sent(self):
        failed = self.RUNS[:2]
        self.assertTrue(self.why("failed", failed).endswith("x-sched ctl retry x\n"))
        self.assertTrue(self.why("failed", failed, dict(code_sha="1")).endswith("x-sched ctl retry x, or after a change to the code, submit it again\n"))


class RetryOfSentCodeTests(Base):
    def test_the_answer_says_which_code_runs(self):
        for name, hdr, note in (("sent", dict(code_sha="ab"), True), ("there", {}, False)):
            t = submit(self.hub, name, self.now, **hdr)
            t.state = "failed"
            self.assertEqual("as it was sent" in self.hub.op_retry(name, self.now).get("note", ""), note)


class LentGpuTests(Base):
    def setUp(self):
        super().setUp()
        add_host(self.hub, "a", "pool:a", self.now, cards={"0": 24.0, "1": 24.0})
        self.hub.cfg["host_aliases"] = {"b": "bee"}

    def access(self, host, idx, **setting):
        self.hub.op_policy(dict(gpu_access={host: {idx: setting}}))
        self.hub.round(self.now)
        return self.hub.policy["gpu_access"]

    def test_lend_and_take_back(self):
        for word, state, usable in (("lent", "lent", False), ("on", "use", True), ("lend", "lent", False), ("use", "use", True), ("off", "off", False), ("ON", "use", True)):
            self.assertEqual(self.access("a", "1", state=word)["a"]["1"]["state"], state)
            self.assertEqual("a/1" in self.hub.switched_off, not usable, word)
        self.hub.policy["gpu_access"]["a"]["1"] = dict(state="on")        # as x-sched 3.4.1 wrote it
        self.hub.round(self.now)
        self.assertNotIn("a/1", self.hub.switched_off)
        self.assertFalse(elastic_yield.gpu_state(dict(state="on")) != "use")
        self.assertEqual([machine_policy.gpu_state(s) for s in (None, {}, dict(state=None), dict(state="lentt"))], ["use", "use", "use", "off"])

    def test_wrong_names_are_refused(self):
        for host, idx, state, said in (("A", "0", "lent", "no node named A; nodes: a, b"), ("a", "9", "lent", "a has no GPU 9; it has 0, 1"),
                                       ("a", "0", "lentt", "a GPU can be use .or on., lent or off, not lentt"), ("a", "0", None, "not None")):
            with self.assertRaisesRegex(ValueError, said):
                self.access(host, idx, state=state)
        self.assertNotIn("gpu_access", self.hub.policy)
        self.hub.pool_of["c"] = "pool:c"                                  # known, but it has not reported yet
        self.assertEqual(self.access("c", "5", state="lent")["c"]["5"]["state"], "lent")
        self.assertEqual(self.access("b", "0", state="lent")["bee"]["0"]["state"], "lent", "stored where it is looked up")

    def test_a_new_setting_replaces_the_old_one(self):
        self.access("a", "1", state="lent", evict="now", confirmed=True, note="urgent")
        self.assertEqual(self.access("a", "1", state="lent")["a"]["1"], dict(state="lent"), "this time, running jobs are left alone")

    def test_a_node_with_one_lent_gpu_is_still_in_use(self):
        policy = dict(gpu_access=dict(a={"1": dict(state="lent")}))
        self.assertTrue(machine_policy.gpus_all_off(policy, "a"))
        self.assertFalse(machine_policy.gpus_all_off(policy, "a", {"0": {}, "1": {}}))
        policy["gpu_access"]["a"]["0"] = dict(state="off")
        self.assertTrue(machine_policy.gpus_all_off(policy, "a", {"0": {}, "1": {}}))
        self.assertFalse(machine_policy.gpus_all_off({}, "a", ["0"]))
        self.access("a", "1", state="lent")
        self.assertFalse(self.hub.host_all_off("a"))
        self.access("a", "0", state="lent")
        self.assertTrue(self.hub.host_all_off("a"))

    def test_the_dashboard_shows_a_gpu_that_was_taken_back(self):
        shown = lambda **setting: Adapter({}, {}).access(dict(gpu_access={"a": {"1": setting}}), "a", "1")["access"]
        self.assertEqual([shown(state="lent"), shown(state="on"), shown()], ["lent", "use", "use"])


if __name__ == "__main__":
    unittest.main()
