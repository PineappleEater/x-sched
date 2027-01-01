"""Names of pools, and quotas that several nodes share."""
import argparse
import json
import os
import time
import unittest

from support.home import new_folder
from support.hubs import HubCase, new_hub

from x_sched.client import job_spec
from x_sched.kernel import schema, xctl
from x_sched.kernel.schema import Slot

NODES = dict(pools_of_host={"node-a": "pool:alpha", "node-b": ["pool:beta", "pool:beta-shared"], "host-big": "pool:a800"},
             pools={"pool:alpha": {"ssh": "node-a"}, "pool:beta": {"ssh": "node-b"}, "pool:a800": {"ssh": "host-big"}})


class NameTests(unittest.TestCase):
    def test_xctl_and_header_normalize_bare_pools_and_host_aliases(self) -> None:
        td = new_folder(self)
        sp = os.path.join(td, "smoke.sh")
        with open(sp, "w", encoding="utf-8") as fh:
            fh.write("#!/usr/bin/env bash\n# pools=pool:alpha,pool:beta\n# pin_reason=debug_single_host: smoke\necho ok\n")
        p = argparse.ArgumentParser()
        job_spec.submit_args(p)
        # Passing bare --pools alpha,beta must normalize to ['pool:alpha', 'pool:beta'], not overwrite with ['alpha', 'beta']
        args = p.parse_args(["--name", "smoke-1", "--script", sp, "--pools", "alpha, beta", "--gpu-gib", "8", "--est-h", "0.2"])
        spec = job_spec.spec_from_args(args)
        self.assertEqual(spec["header"]["pools"], ["pool:alpha", "pool:beta"])

        # Script header with bare # pools=alpha,beta also normalizes
        h_bare = schema.header("#!/bin/bash\n# pools=alpha, beta\necho hi\n")
        self.assertEqual(h_bare["pools"], ["pool:alpha", "pool:beta"])

        # Hub op_submit accepts bare --pools and maps host alias 'host-big' -> 'pool:a800'
        hub = new_hub(td, **NODES)
        res = hub.op_submit(
            [
                spec,
                {
                    "name": "smoke-alias",
                    "script": "#!/bin/bash\necho ok\n",
                    "header": {"pools": ["host-big"], "pin_reason": "debug_single_host: alias", "gpu_gib": 0},
                },
            ],
            now=1000.0,
        )
        self.assertEqual(res["rejected"], {})
        self.assertEqual(res["accepted"], ["smoke-1", "smoke-alias"])
        self.assertEqual(hub.tasks["smoke-1"].pools, ["pool:alpha", "pool:beta"])
        self.assertEqual(hub.tasks["smoke-alias"].pools, ["pool:a800"])

    def test_hub_submit_rejects_unknown_pool_with_hint(self) -> None:
        td = new_folder(self)
        hub = new_hub(td, **NODES)
        res = hub.op_submit(
            [
                {
                    "name": "bad-pool-job",
                    "script": "#!/bin/bash\necho ok\n",
                    "header": {"pools": ["alph"], "pin_reason": "debug_single_host: typo", "gpu_gib": 0},
                }
            ],
            now=1000.0,
        )
        self.assertEqual(res["accepted"], [])
        self.assertIn("bad-pool-job", res["rejected"])
        msg = res["rejected"]["bad-pool-job"][0]
        self.assertIn("UNKNOWN_POOL", msg)
        self.assertIn("pool:alpha", msg)
        with self.assertRaises(SystemExit) as ctx:
            xctl.show_submit(res, as_json=False)
        self.assertEqual(ctx.exception.code, 2)

    def test_hub_startup_self_heals_legacy_unprefixed_pending_pools(self) -> None:
        td = new_folder(self)
        hub1 = new_hub(td, **NODES)
        t = schema.Task(id="legacy-pending", line="sm", script="echo 1\n", pools=["alpha", "beta"])
        hub1.tasks[t.id] = t
        hub1.db.put_task(t)
        hub1.db.commit()
        hub1.db.con.close()

        hub2 = new_hub(td, **NODES)
        self.assertEqual(hub2.tasks["legacy-pending"].pools, ["pool:alpha", "pool:beta"])

    def test_plan_specs_normalizes_pools(self) -> None:
        td = new_folder(self)
        plan_p = os.path.join(td, "plan.json")
        with open(plan_p, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "version": 1,
                    "name": "p",
                    "line": "sm",
                    "card": "c1",
                    "jobs": [{"name": "j1", "cmd": "echo 1", "pools": "alpha,beta", "pin_reason": "debug_single_host: x"}],
                },
                fh,
            )
        specs = job_spec.plan_specs(plan_p)
        self.assertEqual(specs[0]["header"]["pools"], ["pool:alpha", "pool:beta"])


class QuotaTests(HubCase):
    def test_quota_group_cooldown_and_release_clears(self):
        self.hub.slots['gpu-cluster/0'] = Slot('gpu-cluster/0', 'gpu-cluster', '0', '32g', 32.0, 'pool:gpu-cluster', 'booting', quota_group='gpu-cluster')
        self.hub.slots['gpu-cluster/1'] = Slot('gpu-cluster/1', 'gpu-cluster', '1', '32g', 32.0, 'pool:gpu-cluster', 'acquirable', quota_group='gpu-cluster')
        self.hub.slots['gpu-node-c/1'] = Slot('gpu-node-c/1', 'gpu-node-c', '1', '141g', 141.0, 'pool:gpu-node-c', 'acquirable', quota_group='gpu-cluster')
        self.hub.slots['other/0'] = Slot('other/0', 'other', '0', '24g', 24.0, 'pool:other', 'acquirable', quota_group='other')
        self.hub.acquire_failed('gpu-cluster/0', 2, 'account quota full (gpu-cluster + gpu-node-c share 6 cards)')
        now = time.time()
        self.assertGreater(self.hub.cool.get('gpu-cluster/0', 0), now + 60)
        self.assertGreater(self.hub.cool.get('gpu-cluster/1', 0), now + 60)
        self.assertGreater(self.hub.cool.get('gpu-node-c/1', 0), now + 60)
        self.assertNotIn('other/0', self.hub.cool)
        # Releasing a card in the group clears cooldown immediately
        self.hub.quota_released('gpu-cluster')
        self.assertNotIn('gpu-cluster/0', self.hub.cool)
        self.assertNotIn('gpu-cluster/1', self.hub.cool)
        self.assertNotIn('gpu-node-c/1', self.hub.cool)
