"""What the dashboard makes of the Hub's answers: machines and GPUs, the queue, the history, the charts and the timeline."""
import json
import os
import sqlite3
import time
import unittest
from unittest import mock

from support.home import new_folder

from x_sched.panel import views
from x_sched.panel.adapter import Adapter, alert_rows, queue_rows
from x_sched.panel.history import History
from x_sched.panel.state import State, tiles

NOW = time.time()
LINES = [{"id": "nlp", "name": "NLP", "light": "#111111", "dark": "#222222"}, {"id": "bio", "name": "Bio", "light": "#333333", "dark": "#444444"}]


def gpu(i, used, total=80, util=0.0):
    return {"i": i, "name": "A800", "used": used * 1024, "total": total * 1024, "util": util}


def snapshot(jobs=(), slots=2, tasks=(), host=None, **slot):
    """Machine `a` with some GPUs. A job is (name, line, slots, GiB); the other tasks are given as the Hub has them."""
    return {
        "hosts": {"a": dict({"pool": "pool:a", "last": NOW}, **(host or {}))},
        "slots": {f"a/{i}": dict({"host": "a", "index": str(i), "tier": "80g", "vram": 78.0, "state": "up"}, **slot) for i in range(slots)},
        "tasks": {**{name: {"state": "running", "line": line, "gpu_gib": gib, "cpu": 4} for name, line, _, gib in jobs}, **dict(tasks)},
        "attempts": {f"{name}~1": {"task": name, "host": "a", "slot": on[0], "slots": on, "state": "running", "started_ts": NOW - 60, "booked": {"vram": gib, "cpu": 4}}
                     for name, _, on, gib in jobs},
    }


def machine(snap, facts=None, policy=None, cfg=None):
    return Adapter(cfg or {"lines": LINES}, {}).machines(snap, {"a": facts or {}}, policy or {}, NOW)["a"]


class GpuTests(unittest.TestCase):
    def test_used_memory_is_ours_or_that_of_others(self):
        jobs = [("train", "nlp", ["a/0"], 30), ("eval", "bio", ["a/0"], 10)]
        facts = {"gpus": [gpu("0", 60, util=90), gpu("1", 5)]}
        for more, own in (({"gproc": {"0": {"exact": True, "own_mib": 20 * 1024, "other_procs": [{"user": "chen", "comm": "python", "mib": 40960}]}}}, 20), ({"own_whole": True}, 60), ({}, 40)):
            row = machine(snapshot(jobs), {**facts, **more})["gpus"][0]
            self.assertEqual((row["used"], row["own"], row["other"], row["own_by_line"]), (60, own, 60 - own, {"nlp": own * 0.75, "bio": own * 0.25}), more)
            self.assertEqual(row["processes"], more.get("gproc", {}).get("0", {}).get("other_procs", []))
        self.assertEqual([j["line"] for j in machine(snapshot(jobs), facts)["jobs"]], ["nlp", "bio"])

    def test_a_job_on_two_gpus_is_on_both(self):
        row = machine(snapshot([("sft", "nlp", ["a/0", "a/1"], 70)]), {"gpus": [gpu("0", 70), gpu("1", 70)]})
        self.assertEqual(row["jobs"][0]["gpu"], "0,1")
        self.assertEqual([(g["own"], g["other"], g["own_by_line"]) for g in row["gpus"]], [(70, 0, {"nlp": 70})] * 2)
        history = History(":memory:")
        history.observe({"a": dict(row, ok=True)}, {}, NOW)
        self.assertEqual([(m, g) for m, g, *_ in history.jobs(NOW - 120, NOW)], [("a", "0"), ("a", "1")])

    def test_idle_means_that_a_job_could_start_on_it(self):
        def idle(snap=None, used=1, total=80, util=2.0, policy=None, **facts):
            return machine(snap or snapshot(slots=1), {"gpus": [gpu("0", used, total, util)], **facts}, policy)["gpus"][0]["idle"]

        self.assertTrue(idle())
        self.assertTrue(idle(total=12), "a small GPU has never 8 GiB more than half of its memory free")
        for why, no in {
            "lent": idle(policy={"gpu_access": {"a": {"0": {"state": "lent"}}}}),
            "busy": idle(util=40.0),
            "no utilization known": idle(util=None),
            "a job of ours": idle(snapshot([("j", "nlp", ["a/0"], 1)], slots=1)),
            "full": idle(used=75),
            "the scheduler does not use it": idle(snapshot(slots=1, state="down")),
            "no word from the machine": idle(snapshot(slots=1, host={"stale": True})),
        }.items():
            self.assertFalse(no, why)

    def test_a_cloud_pool_lists_what_is_rented_now(self):
        snap = snapshot([("sweep", "nlp", ["a/0"], 14)], slots=3, host={"caps": ["colab"]})
        snap["slots"]["a/0"].update(tier="l4", vram=22)
        snap["slots"]["a/1"].update(tier="a100", vram=38, state="booting")
        snap["slots"]["a/2"].update(tier="a100", vram=38, state="acquirable")
        for facts, first in (({"gpus": [gpu("0", 15, 22, util=80)]}, ("0", "L4", 15, 15, 80, True, False)), ({}, ("0", "L4", 14, 14, None, False, False))):
            row = machine(snap, facts, {"paid": {"balance_cu": 12.5}})
            self.assertEqual([(g["i"], g["name"], g["used"], g["own"], g["util"], g["exact"], g["booting"]) for g in row["gpus"]], [first, ("1", "A100", 0, 0, None, False, True)])
            self.assertEqual((row["cloud"], row["stopped"], row["balance_cu"]), (True, [{"i": "2", "name": "A100", "total": 38}], 12.5))

    def test_what_a_machine_reports_in_another_form_is_left_out(self):
        good = {"gpus": [gpu("0", 40, util=90)], "cpu_cores": 64, "load1": 3.5, "disks": [{"path": "/data", "total_gb": 100, "free_gb": 30}],
                "progress": {"j": {"done": 5, "total": 10, "stage": "epoch 1", "ts": NOW, "t0": NOW - 50}}}
        row = machine(snapshot([("j", "nlp", ["a/0"], 40)], slots=1), good)
        self.assertEqual((row["cpu_cores"], row["load1"], row["disks"], row["jobs"][0]["prog"]["eta_s"]), (64, 3.5, good["disks"], 50))
        odd = "<img src=x onerror=alert(1)>"
        odd_slots = {"a/cpu": {"host": "a", "index": None, "tier": "cpu"}, "a/x": {"host": "a", "index": odd, "tier": "80g", "vram": 78, "state": "up"}}
        for bad in ({"gpus": odd, "cpu_cores": odd, "disks": [odd, {"path": "/", "total_gb": odd}], "progress": {"j": {"done": odd, "total": odd}}, "gproc": {"0": {"own_mib": odd}}},
                    {"gpus": [odd, {"i": odd, "used": 1}, {"i": "0", "used": odd, "total": float("nan"), "util": float("inf"), "temp": odd}], "load1": [], "gproc": [], "recv": odd}, odd, [1]):
            snap = snapshot([("j", "nlp", ["a/0"], 40)], slots=1)
            row = machine({**snap, "slots": {**snap["slots"], **odd_slots}}, bad)
            (only,), text = row["gpus"], json.dumps(row, allow_nan=False)
            self.assertEqual((only["i"], only["total"], only["util"], only.get("temp"), row["cpu_cores"], row["load1"], row["disks"]), ("0", 78, None, None, None, None, []), bad)
            self.assertNotIn("<img", text)

    def test_old_processes(self):
        old = dict(pid=31, cmd="python3 probe.py", comm="python3", kind="orphan_py", age_s=90000, cpu_pct=64.0, d_duration_s=None)
        row = machine(snapshot(host={"d_zombies": [dict(old, wchan="0", job="", line="scheduler"), {"pid": "x"}, 5]}))
        self.assertEqual(row["old_processes"], [old])
        self.assertEqual(machine(snapshot())["old_processes"], [])

    def test_the_tiles_leave_out_machines_without_contact(self):
        row = machine(snapshot([("j", "nlp", ["a/0"], 40)]), {"gpus": [gpu("0", 40, util=90), gpu("1", 0, util=0.0)]})
        gone = machine(snapshot(host={"stale": True, "last": NOW - 500}), {"recv": NOW - 490})
        self.assertEqual((gone["ok"], gone["ts"]), (False, NOW - 490))
        self.assertEqual(tiles({"a": row, "b": dict(row, ok=False)}, 3), {"own_gib": 40, "pool_util": 45, "idle_cards": 1, "total_cards": 2, "running": 2, "alerts": 3})


class QueueTests(unittest.TestCase):
    def rows(self, tasks, **hosts):
        snap = {"tasks": tasks, "hosts": hosts}
        return queue_rows(snap, {}, Adapter({"lines": LINES}, {"a": "Lab A"}))

    def test_the_queue_has_only_jobs_that_have_not_started(self):
        states = ("pending", "running", "verifying_outputs", "outputs_missing", "done", "failed", "cancelled")
        self.assertEqual([r["name"] for r in self.rows({state: {"state": state} for state in states})], ["pending"])

    def test_a_job_waits_for_a_machine_or_for_another_job(self):
        first, second, third = self.rows(
            {"sft": {"state": "done"}, "dpo": {"state": "pending", "line": "nlp", "gpu_gib": 40, "after": ["sft"], "prefer": ["pool:big"], "why": "every GPU is in use"},
             "eval": {"state": "pending", "after": ["sft", "dpo"]}, "upload": {"state": "pending", "why": "Waiting for parent job"}},
            a={"pool": "pool:a", "pools": ["pool:a", "pool:big"]}, b={"pool": "pool:b"}, c={"pool": "pool:big"})
        self.assertEqual((first["name"], first["status"], first["after"], first["reason"], first["candidates"]), ("dpo", "resource", [], "every GPU is in use", ["Lab A", "c"]))
        self.assertEqual((second["name"], second["status"], second["after"], second["candidates"]), ("eval", "dependency", ["dpo"], []))
        self.assertEqual((third["name"], third["status"]), ("upload", "dependency"))

    def test_pages_and_numbers_follow_the_chosen_machine(self):
        tasks = {f"q{i:02d}": {"state": "pending", "card": "sweep", "prefer": ["pool:b"] if i == 0 else []} for i in range(60)}
        st = State(None, History(":memory:"), Adapter({"lines": LINES}, {}))
        st.set({"hosts": {"a": {"pool": "pool:a"}, "b": {"pool": "pool:b"}}, "tasks": {**tasks, "later": {"state": "pending", "after": ["q01", "q02"], "card": "sweep"}}})
        page = views.snapshot(st, "resource", "a", 50)
        self.assertEqual(([r["name"] for r in page["queue"]["rows"]][:2], len(page["queue"]["rows"]), page["queue"]["total"]), (["q51", "q52"], 9, 59))
        self.assertEqual((page["queue"]["counts"], page["waiting"]), ({"resource": 59, "dependency": 1}, {"resource": 60, "dependency": 1}))
        self.assertEqual(views.snapshot(st, "dependency", "all", 0)["queue"]["groups"], {"sweep|q01,q02": 1})
        st.set({**st.snap, "tasks": dict(list(tasks.items())[:50])})
        page = views.snapshot(st, "resource", "all", 50)["queue"]
        self.assertEqual((page["offset"], len(page["rows"]), page["total"]), (0, 50, 50), "the second page is gone")


class AlertTests(unittest.TestCase):
    def test_alerts_name_machines_as_the_dashboard_does(self):
        rows = alert_rows({"alerts": [{"id": "x", "ts": 5.0, "msg": "GPU busy 4%", "line": "nlp", "host": "a", "level": "crit"}, {"id": "y", "ts": 6.0, "msg": "slow"}]}, Adapter({}, {"a": "Lab A"}))
        self.assertEqual(rows, [{"key": "x", "text": "GPU busy 4%", "since": 5.0, "level": "crit", "line": "nlp", "machine": "Lab A"},
                                {"key": "y", "text": "slow", "since": 6.0, "level": "warn", "line": "", "machine": ""}])

    def test_a_hub_that_does_not_answer_is_an_alert_and_the_last_numbers_stay(self):
        st = State(type("Hub", (), {"url": "http://hub.example"}), History(":memory:"), Adapter({}, {}))
        st.set(snapshot([("j", "nlp", ["a/0"], 40)]), {})
        since = st.last_ok
        st.set(error="ConnectionRefusedError: no")
        view = st.view()
        self.assertEqual([(a["key"], a["level"], a["since"]) for a in view["alerts"]], [("hub", "crit", since)])
        self.assertIn("http://hub.example does not answer: ConnectionRefusedError", view["alerts"][0]["text"])
        self.assertEqual((len(view["machines"]["a"]["jobs"]), view["kpi"]["alerts"], views.live(st)["ts"]), (1, 1, since))

    def test_the_jobs_are_asked_for_every_few_seconds_and_the_machines_more_often(self):
        def asked(rounds, failing=0):
            """Let the dashboard ask a Hub whose first answers about the jobs fail: [(second, path)], and its alerts."""
            clock, log = [NOW], []
            st = State(mock.Mock(url="http://hub.example"), History(":memory:"), Adapter({}, {}))

            def get(path, **_):
                log.append((round(clock[0] - NOW), path))
                if path == "/v1/snapshot" and len(log) <= failing:
                    raise TimeoutError("timed out")
                return {"hosts": {}} if path == "/v1/telemetry" else {}

            def sleep(seconds):
                clock[0] += seconds
                if clock[0] >= NOW + 2 * rounds:
                    raise SystemExit
            st.hub.get = get
            with mock.patch("x_sched.panel.state.time", mock.Mock(time=lambda: clock[0], sleep=sleep)), self.assertRaises(SystemExit):
                st.poll(every=5.0)
            return [(at, path) for at, path in log if path != "/v1/policy"], [a["key"] for a in st.view()["alerts"]]

        jobs, machines = "/v1/snapshot", "/v1/telemetry"
        self.assertEqual(asked(5), ([(0, jobs), (0, machines), (2, machines), (4, machines), (6, jobs), (6, machines), (8, machines)], []))
        self.assertEqual(asked(2, failing=2), ([(0, jobs), (2, jobs)], ["hub"]), "old jobs do not look new because the machines answer")
        self.assertEqual(asked(3, failing=2), ([(0, jobs), (2, jobs), (4, jobs), (4, machines)], []))


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.st = State(None, History(":memory:"), Adapter({"lines": LINES}, {}))

    def write(self, name, minute, *gpus, **more):
        """One sample. A GPU is (total, own, other, utilization, idle)."""
        rows = [dict(zip(("total", "own", "other", "util", "idle"), g, strict=True), i=str(i)) for i, g in enumerate(gpus)]
        data = dict({"gpus": rows, "n": len(rows), "gib": sum(g[0] for g in gpus), "gpu": sum(g[3] for g in gpus) / len(rows), "own": sum(g[1] for g in gpus),
                     "idle": sum(g[4] for g in gpus)}, **more)
        self.st.hist.db.execute("INSERT INTO frame VALUES (?,?,?)", (name, minute, json.dumps(data)))

    def job(self, name, gpu, start, end, line="nlp", machine="a"):
        self.st.hist.db.execute("INSERT INTO job VALUES (?,?,?,?,?,?)", (name + "~1", machine, gpu, start, end, json.dumps({"name": name, "attempt": name + "~1", "line": line})))

    def test_a_sample_every_ten_seconds_and_one_for_each_minute_on_disk(self):
        row, hist = machine(snapshot([("j", "nlp", ["a/0"], 40)]), {"gpus": [gpu("0", 40, util=90), gpu("1", 0)]}), self.st.hist
        start = NOW // 60 * 60
        for t in range(0, 180, 2):
            hist.observe({"a": row, "gone": dict(row, ok=False)}, {"own_gib": 40}, start + t)
        self.assertEqual(([r["ts"] - start for r in hist.recent["a"]], list(hist.recent)), (list(range(0, 180, 10)), ["a"]))
        self.assertEqual([t - start for t, in hist.db.execute("SELECT t FROM frame")], [0, 60])
        (_, _, begin, end, job), = hist.jobs(start, start + 200)
        self.assertEqual((begin, end, job["name"]), (NOW - 60, start + 170, "j"))

    def test_what_is_older_than_thirty_days_is_forgotten(self):
        hour = int(NOW // 3600) * 3600
        self.write("a", hour - 31 * 86400, (80, 0, 0, 0, True))
        self.job("old", "0", hour - 32 * 86400, hour - 31 * 86400)
        self.job("recent", "0", hour - 32 * 86400, hour - 86400)
        self.st.hist.latest = hour, {}, {}
        self.st.hist.flush()
        self.assertEqual([self.st.hist.db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("frame", "job")], [0, 1])

    def test_databases_of_earlier_versions_can_be_read(self):
        minute = int(NOW // 60) * 60 - 600
        frame = {"ts": minute, "source": "xcluster", "resolution_s": 10, "gpus": [
            {"i": "0", "used": 18.2, "total": 31.8, "own": 18.2, "own_by_line": {"nlp": 18.2}, "other": 0.0, "util": 87.1, "idle": False, "attribution": "whole"}],
            "gpu": 87.1, "mem": 57.2, "own": 18.2, "other": 0.0, "own_cards": 1, "cpu": 27.1, "memory": 32.4, "running": 1, "idle": 0, "n": 1, "gib": 31.8, "reasons": {},
            "cores": 32, "cpu_own": 5.8, "job_reservations": {"0": 18.2}, "allowed_gpus": ["0"]}
        job = {"name": "old", "attempt": "old~1", "gpu": "0", "gib": 16.0, "gpu_gib": 16.0, "cpu": 6, "line": "nlp", "card": "sweep", "t0": minute - 60, "est_h": 3.5, "state": "done"}
        folder = new_folder(self)
        path = os.path.join(folder, "panel-history.sqlite")
        with sqlite3.connect(path) as db:
            db.executescript("""CREATE TABLE frame(host TEXT, t INTEGER, data TEXT, PRIMARY KEY(host, t)) WITHOUT ROWID;
                    CREATE TABLE kpi(t INTEGER PRIMARY KEY, data TEXT); CREATE TABLE job(id TEXT PRIMARY KEY, host TEXT, gpu TEXT, start REAL, end REAL, data TEXT);""")
            db.execute("INSERT INTO frame VALUES ('a', ?, ?)", (minute, json.dumps(frame)))
            db.execute("INSERT INTO kpi VALUES (?, ?)", (minute, json.dumps({"alerts": 1, "own_gib": 18.2, "pool_util": 87.1, "idle_cards": 0, "total_cards": 1, "running": 1, "queued": 2})))
            db.execute("INSERT INTO job VALUES ('old~1', 'a', '0', ?, ?, ?)", (minute - 60, minute + 30, json.dumps(job)))
        db.close()
        st = State(None, History(path), Adapter({"lines": LINES}, {}))
        self.addCleanup(st.hist.db.close)
        st.set(snapshot(slots=1), {"a": {"gpus": [gpu("0", 0)], "cpu_cores": 32}})
        self.assertEqual(views.kpi_history(st)["own_gib"], [18.2])
        self.assertEqual(len(views.gpu_history(st)["a"]), 7)             # the minute that was kept, and the sample of now
        values = views.trends(st, "gpu", minute - 7200, NOW, 60)["values"]["a"]
        self.assertEqual([v for v in values if v is not None], [87.1])
        lane = views.timeline(st, minute - 7200, NOW)["machines"][0]["lanes"][0]
        self.assertEqual(([(j["name"], j["gib"], j["line"], j["running"]) for j in lane["jobs"]], max(v or 0 for v in lane["ours"])), ([("old", 16.0, "nlp", False)], 1))

    def test_idle_hours_count_only_while_a_machine_was_watched(self):
        begin = int(NOW // 60) * 60 - 86400
        for minute in (0, 1, 2, 50):
            self.write("a", begin + 60 * minute, (80, 0, 0, 0, True), (80, 0, 0, 0, True), (80, 40, 0, 90, False))
        self.assertEqual(views.trends(self.st, "gpu", begin, begin + 3600, 60)["idle_h"], {"all": 0.13, "a": 0.13})

    def test_the_mean_of_all_machines_counts_each_gpu_once(self):
        begin = int(NOW // 600) * 600 - 86400
        for minute in range(10):
            self.write("big", begin + 60 * minute, *[(80, 40, 0, 90, False)] * 7, (80, 0, 0, 0, True), running=7, cpu=50, cores=128)
            if minute < 5:
                self.write("small", begin + 60 * minute, (24, 0, 0, 0, True), running=0, cpu=None, cores=None)

        def values(metric, step=300):
            return views.trends(self.st, metric, begin, begin + 899, step)["values"]

        self.assertEqual(values("gpu"), {"all": [70.0, 78.75, None], "big": [78.75, 78.75, None], "small": [0.0, None, None]})
        self.assertEqual(values("own")["all"], [280, 280, None])
        self.assertEqual(values("idle")["all"], [2, 1, None])
        self.assertEqual(values("cpu"), {"all": [50, 50, None], "big": [50, 50, None], "small": [None, None, None]})
        self.assertEqual(len(values("gpu", step=1)["big"]), 15, "no finer than what is kept")

    def test_jobs_that_ran_at_the_same_time_are_drawn_above_each_other(self):
        begin = int(NOW // 60) * 60 - 86400
        self.job("first", "0", begin, begin + 600)
        self.job("beside", "0", begin + 300, begin + 900)
        self.job("next", "0", begin + 580, begin + 1200)                       # started while the first one was still cleaning up
        self.job("packing", None, begin, begin + 600, line="gone")
        self.job("rented", "4", begin, begin + 600)
        self.write("a", begin + 60, (80, 40, 0, 90, False), (80, 0, 30, 90, False), cpu=75, cpu_own=32, cores=128)
        self.write("a", begin + 120, (80, 0.0, 0.4, 0, True), (80, 0, 0, 0, False))
        self.st.set(snapshot(), {"a": {"gpus": [gpu("0", 0), gpu("1", 0)], "cpu_cores": 128}})
        answer = views.timeline(self.st, begin, begin + 1500)
        lanes = {lane["gpu"]: lane for lane in answer["machines"][0]["lanes"]}
        self.assertEqual({i: [(j["name"], j["row"]) for j in lane["jobs"]] for i, lane in lanes.items()},
                         {"0": [("first", 0), ("beside", 1), ("next", 0)], "1": [], "4": [("rented", 0)], None: [("packing", 0)]})
        self.assertEqual(lanes[None]["jobs"][0]["line"], "other", "no color is given to a line that only the past knows")
        self.assertEqual([(lanes[i]["ours"][:4], lanes[i]["others"][:4]) for i in ("0", "1", None)],
                         [([None, 1, 0, None], [None, 0, 0, None]), ([None, 0, 0, None], [None, 1, 0, None]), ([None, 0.25, None, None], [None, 0.5, None, None])])
        self.assertEqual([lanes[i].get("idle", [])[:4] for i in ("0", "1", None)], [[None, 0, 1, None], [None, 0, 0, None], []], "GPU 1 is lent, and nobody uses it")
        self.assertEqual((answer["step"], [lanes[i]["total"] for i in ("0", "4", None)]), (60, [80, None, 128]))
