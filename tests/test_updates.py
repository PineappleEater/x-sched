"""What the user changes while the Hub runs: jobs that wait, and where data is."""
from support.home import setUpModule  # noqa: F401
from support.hubs import HubCase, add_host, submit

SHA, OTHER_SHA = "ab" * 32, "cd" * 32


class JobTests(HubCase):
    def setUp(self):
        super().setUp()
        self.job = submit(self.hub, "job", self.now, gpu_gib=8)

    def test_memory_and_priority(self):
        self.hub.op_update("job", dict(vram=12, ram="30", priority="5", max_retries=0, filler=1))
        self.assertEqual((self.job.req.vram, self.job.req.ram, self.job.priority, self.job.max_retries, self.job.filler), (12.0, 30.0, 5, 0, True))
        for gib in (0, -1, 3000):
            with self.subTest(gib=gib), self.assertRaisesRegex(ValueError, "vram must be in"):
                self.hub.op_update("job", dict(vram=gib))
        self.assertEqual(self.job.req.vram, 12.0)

    def test_a_job_that_has_ended_stays_as_it_is(self):
        self.hub.op_cancel("job", self.now)
        self.assertEqual(self.hub.op_update("job", dict(priority=9)), dict(task="job", state="cancelled", updated=False))
        self.assertNotEqual(self.job.priority, 9)
        with self.assertRaisesRegex(KeyError, "no task other"):
            self.hub.op_update("other", dict(priority=9))

    def test_a_retry_runs_only_the_items_that_did_not_finish(self):
        array = submit(self.hub, "array", self.now, script="#!/bin/bash\n# items=4\npython run.py\n")
        items = self.hub.items["array"]
        for item, state in zip(items, ("done", "failed", "leased", "cancelled")):
            item.update(state=state, worker="a", tries=2)
        array.state = "failed"
        self.hub.op_retry("array", self.now)
        self.assertEqual([(i["state"], i["tries"]) for i in items], [("done", 2), ("todo", 0), ("todo", 0), ("todo", 0)])


class PlaceTests(HubCase):
    """pool:lab has two nodes, lab-1 and lab-2, and so has pool:big. The node a is alone in its pool."""
    nodes = {"a": [24.0]}
    config = dict(pools_of_host={"a": "pool:a", "lab-1": "pool:lab", "lab-2": "pool:lab", "big-1": "pool:big", "big-2": "pool:big"})

    def setUp(self):
        super().setUp()
        for name in ("lab-1", "lab-2", "big-1", "big-2"):
            add_host(self.hub, name, f"pool:{name[:3]}", self.now)

    def moved(self, pools, **fields):
        """(pools, nodes) of a job that could run in `pools`, after the change."""
        self.hub.tasks.pop("job", None)
        submit(self.hub, "job", self.now, pools=pools, pin_reason="sealed_data: a test")
        doc = self.hub.op_update("job", fields)
        return doc["pools"], doc["hdr"].get("target_hosts")

    def test_more_places(self):
        self.assertEqual(self.moved(["pool:a"], pools_add=["pool:lab"]), (["pool:a", "pool:lab"], None))
        self.assertEqual(self.moved(["pool:lab"], pools_add="a"), (["pool:a", "pool:lab"], None))
        self.assertEqual(self.moved(["pool:lab"], pools_add=["big-1"]), (["pool:big", "pool:lab"], ["big-1", "lab-1", "lab-2"]), "but not big-2")
        self.assertEqual(self.moved(["pool:a"], pools_add=["big-1", "pool:lab"]), (["pool:a", "pool:big", "pool:lab"], ["a", "big-1", "lab-1", "lab-2"]))

    def test_nodes(self):
        self.assertEqual(self.moved(["pool:lab"], hosts_set="lab-2"), (["pool:lab"], ["lab-2"]))
        self.assertEqual(self.moved(["pool:lab"], hosts_set=["lab-2"], hosts_add="host:a"), (["pool:a", "pool:lab"], ["a", "lab-2"]))
        self.assertEqual(self.moved(["pool:lab"], hosts_set=["lab-2"], pools_add=["pool:lab"]), (["pool:lab"], None), "the whole pool again")

    def test_places_that_do_not_exist(self):
        for fields, said in ((dict(pools_set=["host:moon"]), r"unknown host\(s\): \['moon'\]"), (dict(hosts_add="moon"), r"unknown host\(s\): \['moon'\]"),
                             (dict(pools_set=["pool:moon"]), r"unknown pool\(s\): \['pool:moon'\]"), (dict(pools_add=["moon"]), r"unknown pool\(s\): \['pool:moon'\]")):
            with self.subTest(fields), self.assertRaisesRegex(ValueError, said):
                self.moved(["pool:a"], **fields)
        self.assertEqual(self.hub.tasks["job"].pools, ["pool:a"])


class DataTests(HubCase):
    def register(self, pool="pool:a", sha=SHA, **more):
        return self.hub.op_stage(dict(register=dict(id="images", sha256=sha, bytes=100, pool=pool, path="/data/images", **more)), self.now)

    def test_another_version_replaces_data_only_if_the_user_says_so(self):
        self.register()
        with self.assertRaisesRegex(ValueError, "sha256 mismatch for 'images'.*--force"):
            self.register("pool:b", OTHER_SHA)
        self.assertEqual((self.hub.artifacts["images"].sha256, list(self.hub.replicas["images"])), (SHA, ["pool:a"]))
        self.assertEqual(self.register("pool:b", OTHER_SHA, force=True)["sha256"], OTHER_SHA)

    def test_data_in_use_keeps_one_replica(self):
        self.register()
        self.register("pool:b")
        submit(self.hub, "job", self.now, needs=["images"])
        forget = lambda pool="": self.hub.op_stage(dict(unregister=dict(id="images", pool=pool)), self.now)
        with self.assertRaisesRegex(ValueError, r"still used by 1 active task\(s\) \(e.g. job\)"):
            forget()
        self.assertEqual(forget("pool:a"), dict(unregistered="images", pools=["pool:a"], remaining=["pool:b"]))
        with self.assertRaisesRegex(ValueError, "still used"):
            forget("pool:b")
        self.hub.op_cancel("job", self.now)
        self.assertEqual(forget()["remaining"], [])
        with self.assertRaisesRegex(ValueError, "no such artifact replica"):
            forget()

    def test_a_copy_to_another_node(self):
        self.register()
        self.hub.cfg["pools"] = {"pool:a": {"ssh": "me@a"}}
        copy = lambda pool="pool:b": self.hub.op_stage(dict(artifact="images", to_pool=pool), self.now)
        self.assertEqual(copy(), dict(artifact="images", to_pool="pool:b", host="b"))
        command, = (c for c in self.hub.pending_cmds("b") if c["cmd"] == "stage")
        self.assertEqual((command["artifact"], command["src"], command["sha256"], command["bytes"]), ("images", "me@a:/data/images", SHA, 100))
        with self.assertRaisesRegex(ValueError, "no live agent in pool:c"):
            copy("pool:c")
        with self.assertRaisesRegex(ValueError, "requires 'artifact' and 'to_pool'"):
            copy("")

    def test_restricted_data_stays_where_it_may_be(self):
        self.register(privacy_tier="restricted", whitelist=["pool:a"])
        with self.assertRaisesRegex(ValueError, "images is restricted; pool:b is outside its whitelist"):
            self.hub.op_stage(dict(artifact="images", to_pool="pool:b"), self.now)
        self.assertEqual([c for c in self.hub.pending_cmds("b") if c["cmd"] == "stage"], [])
