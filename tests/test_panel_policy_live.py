"""Live Rules editor contract, using synthetic heartbeats and the real Hub and solver."""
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
from x_sched.panel.policy_write import Writes
from x_sched.panel.state import State


class LivePolicyTests(unittest.TestCase):
    url = "test://hub"
    endpoint = "/api/policy/apply"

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
        dash = {"order": ["lab"], "machines": {"lab": {"gpu_count": 1}}}
        hist = History(":memory:")
        self.addCleanup(hist.db.close)
        self.st = State(self, hist, Adapter(dash, {"node": "lab"}), {})
        self.st.set(dict(hosts={"node": {}}, slots={"node/0": dict(host="node", index="0", vram=20, state="up")}))
        self.st.refresh_policy()
        self.writes = Writes(self.st)

    def get(self, path, timeout):
        self.assertEqual(path, "/v1/policy")
        return copy.deepcopy(self.hub.get_policy())

    def post(self, path, body):
        self.assertEqual(path, "/v1/policy")
        return 200, self.hub.op_policy(body)

    def draft(self):
        # Match _normApi and the two async requests sent by the browser.
        p = json.loads(json.dumps(self.st.policy_payload()["policy"]))
        labels = dict(gentle="\u6536\u655b", balanced="\u6b63\u5e38", greedy="\u6fc0\u8fdb")
        row = p["machines"]["lab"]
        row["mode"] = labels[row["mode"]]
        for profiles in (row.get("tune", {}), p["mode_parameters"]["lab"]):
            for key in list(profiles):
                profiles[labels[key]] = profiles.pop(key)
        return {"async": True, "combined": True, "rollback": False, "revision": p["revision"], "policy": p,
                "gpu_access_request": {"changes": [], "max_cards": []}}

    def send(self, body, **options):
        response = self.writes.handle(self.endpoint, {**body, **options})
        task = self.writes.tasks[response["task_id"]]
        self.assertEqual(task["status"], "done", task)
        return task["result"]

    def apply(self, body):
        before = copy.deepcopy(self.hub.policy)
        preview = self.send(body, dry_run=True)
        self.assertTrue(preview["policy_diff"])
        self.assertEqual(before, self.hub.policy)
        result = self.send(body, dry_run=False, preview_id=preview["preview_id"])
        self.assertEqual(result["policy"], self.st.policy_payload()["policy"])
        self.assertEqual(json.loads(Path(self.hub.policy_path).read_text()), self.hub.policy)
        return result["policy"]

    def runs(self, gib, occupied=0):
        now = time.time()
        task = TaskV("new", "a", 5, Req(gib, 0, 1, 0), now, kind="eval")
        running = (RunV("r", "old", "node/0", "node", "b", 5, Req(occupied, 0, 1, 0), now),) if occupied else ()
        snap = replace(self.hub.build_snapshot(now), tasks=(task,), running=running)
        return any(d.kind == "run" for d in solver.solve(snap, now))

    def test_localized_modes_change_actual_packing_and_keep_separate_share_settings(self):
        for label, mode, share, margin, expected in [
            ("\u6536\u655b", "gentle", 15, 4, (False, False)),
            ("\u6fc0\u8fdb", "greedy", 80, 1, (True, True)),
            ("\u6b63\u5e38", "balanced", 55, 2, (True, False)),
        ]:
            body = self.draft()
            body["policy"]["machines"]["lab"]["mode"] = label
            body["policy"]["mode_parameters"]["lab"][label]["share_util_pct"] = share
            self.assertEqual(self.apply(body)["machines"]["lab"]["mode"], mode)
            ov = self.hub.agent_policy_overrides("node")
            self.assertEqual((ov["share_util_pct"], ov["gpu_margin_gib"]), (share, margin))
            self.assertEqual((self.runs(10, 8), self.runs(11, 8)), expected)
        self.assertEqual(self.hub.policy["mode_parameters"]["node"], {
            m: {"share_util_pct": v} for m, v in [("gentle", 15), ("greedy", 80), ("balanced", 55)]})

    def test_combined_limits_weights_sharing_and_reset(self):
        body = self.draft()
        p = body["policy"]
        self.assertIsNone(p["machines"]["lab"]["yield_mem_frac"])
        p["machines"]["lab"].update(base_cards=0, yield_mem_frac=0.7,
                                     tune={"\u6b63\u5e38": {"gpu_cap_gib": 19, "gpu_margin_gib": 6}})
        p["machine_limits"]["lab"] = {"gpu_gib": 16}
        p["line_weights"]["b"] = 2.5
        self.apply(body)
        row = self.hub.policy["machines"]["node"]
        self.assertEqual((row["base_cards"], row["yield_mem_frac"], row["label"]), (0, 0.7, "Lab"))
        snap = self.hub.build_snapshot(time.time())
        self.assertEqual(snap.line_weights["b"], 2.5)
        self.assertEqual(snap.params["host_baseline"]["node"], 0)
        self.assertEqual(self.st.policy_payload()["parameters"]["lab"]["gpu_cap_gib"], 16)
        self.assertTrue(self.runs(16))
        self.assertFalse(self.runs(17))
        self.assertFalse(self.runs(8, 8))
        body = self.draft()
        body["policy"]["machine_limits"].clear()
        body["policy"]["machines"]["lab"]["yield_mem_frac"] = None
        self.apply(body)
        self.assertTrue(self.runs(18))
        self.assertFalse(self.runs(19))
        body = self.draft()
        del body["policy"]["machines"]["lab"]["tune"]
        self.apply(body)
        self.assertTrue(self.runs(20))
        self.assertNotIn("yield_mem_frac", self.hub.policy["machines"]["node"])

    def test_preview_and_hub_both_reject_unsafe_or_unknown_changes(self):
        for edit in ({"mode": "bad"}, {"base_cards": 2}, {"base_cards": True}, {"yield_mem_frac": -1},
                     {"yield_mem_frac": 1.01}, {"yield_mem_frac": float("nan")}, {"extra": 1},
                     {"tune": {"gentle": {"gpu_margin_gib": 65}}}, {"tune": {"gentle": {"pack": 1}}},
                     {"tune": {"gentle": {"gpu_cap_gib": 0}}}):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                body = self.draft()
                body["policy"]["machines"]["lab"].update(edit)
                self.writes.apply(self.endpoint, dict(body, dry_run=True))
            with self.assertRaises(ValueError):
                self.hub.op_policy({"patch": {"machines": {"node": edit}}})
        for patch in ({"lines": {"a": {"weight": 0}}}, {"machine_limits": {"node": {"gpu_gib": 1025}}},
                      {"mode_parameters": {"node": {"gentle": {"share_util_pct": 101}}}}, {"unknown": {}}):
            with self.assertRaises(ValueError):
                self.hub.op_policy({"patch": patch})
        self.assertEqual(self.hub.policy["revision"], 3)

    def test_changed_or_stale_preview_cannot_overwrite_another_writer(self):
        body = self.draft()
        body["policy"]["line_weights"]["a"] = 2
        token = self.send(body, dry_run=True)["preview_id"]
        body.update(preview_id=token, dry_run=False)
        body["policy"]["line_weights"]["a"] = 3
        with self.assertRaisesRegex(ValueError, "Preview"):
            self.writes.apply(self.endpoint, body)
        body["policy"]["line_weights"]["a"] = 2
        self.hub.op_policy({"line_weights": {"b": 4}})
        with self.assertRaisesRegex(ValueError, "revision"):
            self.writes.apply(self.endpoint, body)
        self.st.refresh_policy()
        with self.assertRaisesRegex(ValueError, "revision"):
            self.writes.apply(self.endpoint, body)
        self.assertEqual(self.hub.policy["line_weights"], {"a": 1, "b": 4})

    def test_force_apply_aligns_stale_revision_for_panel_user_wins(self):
        body = self.draft()
        body["policy"]["line_weights"]["a"] = 2
        body["force"] = True
        pre = self.send(body, dry_run=True)
        # Simulate another background writer bumping revision between preview and confirm.
        self.hub.op_policy({"line_weights": {"b": 4}})
        self.st.refresh_policy()
        # Partial patch preserves unrelated concurrent key while overwriting user's edit without 409.
        body = {"force": True, "revision": 1, "dry_run": False, "policy": {"revision": 1, "line_weights": {"a": 2}}}
        out = self.writes.apply(self.endpoint, body)
        self.assertFalse(out["dry_run"])
        self.assertEqual(self.hub.policy["line_weights"], {"a": 2, "b": 4})
        self.assertGreater(out["revision"], 4)
        # Full user draft with force=True also succeeds even when revision/updated drifted.
        full_body = self.draft()
        full_body["policy"]["line_weights"]["a"] = 3
        full_body["force"] = True
        pre2 = self.send(full_body, dry_run=True)
        self.hub.op_policy({"line_weights": {"b": 5}})
        self.st.refresh_policy()
        full_body.update(preview_id=pre2["preview_id"], dry_run=False, revision=1)
        full_body["policy"]["revision"] = 1
        out2 = self.writes.apply(self.endpoint, full_body)
        self.assertFalse(out2["dry_run"])
        self.assertEqual(self.hub.policy["line_weights"]["a"], 3)
        self.assertGreater(out2["revision"], out["revision"])
