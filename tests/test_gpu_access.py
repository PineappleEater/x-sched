"""GPUs that are lent to others, and limits for a node."""
import unittest

from support.home import new_folder
from support.hubs import HubCase, add_host, new_hub

from x_sched.kernel import elastic_yield, machine_policy
from x_sched.panel.adapter import Adapter


class LentGpuTests(HubCase):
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


class LimitTests(unittest.TestCase):
    def test_a_limit_notes_since_when_it_holds(self):
        td = new_folder(self)
        hub = new_hub(td)
        self.addCleanup(hub.db.con.close)
        meta = {"owner": "alpha", "drain": True, "reason": "maintenance", "expires": "2099-01-01T00:00:00+08:00"}
        hub.op_policy({"max_cards": {"a": 4}, "max_cards_meta": {"a": meta}})
        node = hub.policy["machines"]["a"]
        self.assertEqual(node["max_cards"], 4)
        self.assertIn("max_cards_since", node)
        self.assertTrue(node["max_cards_meta"]["drain"])
