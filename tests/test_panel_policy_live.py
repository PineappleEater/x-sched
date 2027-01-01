"""The Rules page against the real Hub and solver, with invented heartbeats."""
import copy
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

from x_sched.kernel import solver
from x_sched.kernel.hub import Hub
from x_sched.kernel.schema import Req, RunV, TaskV
from x_sched.panel.adapter import Adapter
from x_sched.panel.history import History
from x_sched.panel.rules import rules, Writes
from x_sched.panel.state import State


class LivePolicyTests(unittest.TestCase):
    url = "test://hub"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.hub = Hub({"keys": {}}, tmp.name)
        self.addCleanup(self.hub.db.con.close)
        self.hub.policy_path = str(Path(tmp.name) / "policy.json")
        self.hub.policy = {"revision": 3, "line_weights": {"a": 1, "b": 1},
                           "machines": {"node": {"mode": "balanced", "label": "Lab"}}}
        card = dict(tier="24g", total_gib=24, limit_gib=20, state="up")
        self.hub.op_poll(dict(host="node", hb=dict(cpu=32, cards={"0": card})), time.time())
        hist = History(":memory:")
        self.addCleanup(hist.db.close)
        self.st = State(self, hist, Adapter({"order": ["lab"], "machines": {"lab": {"subtitle": "One 24 GB GPU"}}}, {"node": "lab"}))
        self.st.set(dict(hosts={"node": {}}, slots={"node/0": dict(host="node", index="0", vram=20, state="up")}))
        self.st.refresh_policy()

    def get(self, path, timeout):
        self.assertEqual(path, "/v1/policy")
        return copy.deepcopy(self.hub.get_policy())

    def post(self, path, body):
        self.assertEqual(path, "/v1/policy")
        try:
            return 200, self.hub.op_policy(body)
        except ValueError as error:
            return 400, {"error": str(error)}

    def apply(self, **changes):
        answer = Writes(self.st).apply(changes)
        self.assertEqual(json.loads(Path(self.hub.policy_path).read_text()), self.hub.policy)
        self.assertEqual(answer["revision"], self.st.policy["revision"], "the page shows what is in force")
        return rules(self.st)

    def runs(self, gib, occupied=0):
        now = time.time()
        task = TaskV("new", "a", 5, Req(gib, 0, 1, 0), now, kind="eval")
        running = (RunV("r", "old", "node/0", "node", "b", 5, Req(occupied, 0, 1, 0), now),) if occupied else ()
        snap = replace(self.hub.build_snapshot(now), tasks=(task,), running=running)
        return any(d.kind == "run" for d in solver.solve(snap, now))

    def test_modes_change_actual_packing_and_keep_separate_share_settings(self):
        for mode, share, margin, expected in [("gentle", 15, 4, (False, False)), ("greedy", 80, 1, (True, True)), ("balanced", 55, 2, (True, False))]:
            shown = self.apply(machines={"lab": {"mode": mode}}, mode_parameters={"lab": {mode: {"share_util_pct": share}}})
            self.assertEqual(shown["machines"]["lab"]["mode"], mode)
            self.assertEqual(shown["effective"]["lab"][mode], {"gpu_cap_gib": 20, "gpu_margin_gib": margin, "share_util_pct": share})
            ov = self.hub.agent_policy_overrides("node")
            self.assertEqual((ov["share_util_pct"], ov["gpu_margin_gib"]), (share, margin))
            self.assertEqual((self.runs(10, 8), self.runs(11, 8)), expected)
        self.assertEqual(self.hub.policy["mode_parameters"]["node"], {
            m: {"share_util_pct": v} for m, v in [("gentle", 15), ("greedy", 80), ("balanced", 55)]})

    def test_limits_weights_sharing_and_reset(self):
        before = rules(self.st)
        self.assertEqual(before["machines"]["lab"], {"mode": "balanced", "base_cards": None, "yield_mem_frac": None, "tune": {}, "note": "One 24 GB GPU"})
        shown = self.apply(machines={"lab": {"base_cards": 0, "yield_mem_frac": 0.7, "tune": {"balanced": {"gpu_cap_gib": 19, "gpu_margin_gib": 6}}}},
                           machine_limits={"lab": {"gpu_gib": 16}}, lines={"b": {"weight": 2.5}})
        row = self.hub.policy["machines"]["node"]
        self.assertEqual((row["base_cards"], row["yield_mem_frac"], row["label"]), (0, 0.7, "Lab"))
        snap = self.hub.build_snapshot(time.time())
        self.assertEqual((snap.line_weights["b"], snap.params["host_baseline"]["node"]), (2.5, 0))
        self.assertEqual((shown["effective"]["lab"]["balanced"]["gpu_cap_gib"], shown["effective"]["lab"]["greedy"]["gpu_cap_gib"]), (16, 16))
        self.assertEqual((shown["defaults"], shown["lines"]["b"], shown["machine_limits"]["lab"]), (before["defaults"], {"weight": 2.5}, {"gpu_gib": 16}))
        self.assertEqual((self.runs(16), self.runs(17), self.runs(8, 8)), (True, False, False))
        self.apply(machine_limits={"lab": {"gpu_gib": None}}, machines={"lab": {"yield_mem_frac": None}})
        self.assertEqual((self.runs(18), self.runs(19)), (True, False))
        self.apply(machines={"lab": {"tune": {"balanced": {"gpu_cap_gib": None, "gpu_margin_gib": None}}}})
        self.assertTrue(self.runs(20))
        self.assertNotIn("yield_mem_frac", self.hub.policy["machines"]["node"])

    def test_changes_that_make_no_sense_are_refused(self):
        for changes in (*({"machines": {"lab": edit}} for edit in (
                {"mode": "bad"}, {"base_cards": 2}, {"base_cards": True}, {"yield_mem_frac": -1}, {"yield_mem_frac": 1.01}, {"yield_mem_frac": float("nan")}, {"extra": 1},
                {"tune": {"gentle": {"gpu_margin_gib": 65}}}, {"tune": {"gentle": {"pack": 1}}}, {"tune": {"gentle": {"gpu_cap_gib": 0}}})),
                {"lines": {"a": {"weight": 0}}}, {"machine_limits": {"lab": {"gpu_gib": 1025}}}, {"mode_parameters": {"lab": {"gentle": {"share_util_pct": 101}}}},
                {"unknown": {"lab": {}}}, {"cards": {"lab/0": {"state": "gone"}}}, {"cards": {"lab/1": {"state": "off"}}}, {"machines": {"node": {"mode": "greedy"}}}):
            with self.subTest(changes), self.assertRaises(ValueError):
                self.apply(**changes)
        self.assertEqual(self.hub.policy["revision"], 3)

    def test_what_someone_else_changed_meanwhile_stays(self):
        self.hub.op_policy({"line_weights": {"b": 4}})
        self.hub.op_policy({"patch": {"machines": {"node": {"mode": "greedy"}}}})
        self.apply(lines={"a": {"weight": 2}}, machines={"lab": {"base_cards": 1}})
        self.assertEqual(self.hub.policy["line_weights"], {"a": 2, "b": 4})
        self.assertEqual(self.hub.policy["machines"]["node"], {"mode": "greedy", "label": "Lab", "base_cards": 1})

    def test_a_lent_gpu_gets_no_new_job_until_it_is_taken_back(self):
        for evict in (None, "now"):
            self.apply(cards={"lab/0": {"state": "lent", "note": "until 22:00", **({"evict": evict} if evict else {})}})
            self.assertEqual(self.hub.policy["gpu_access"]["node"]["0"]["note"], "until 22:00")
            self.assertFalse(self.runs(8))
            self.apply(cards={"lab/0": {"state": "use"}})
            self.assertTrue(self.runs(8))

    def test_a_write_token_works_once(self):
        writes = Writes(self.st)
        token = writes.mint()
        writes.check(token)
        for bad in (token, "", "guess"):
            with self.assertRaises(PermissionError):
                writes.check(bad)


if __name__ == "__main__":
    unittest.main()
