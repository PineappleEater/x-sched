"""Pool name normalization regression tests:
1) xctl/schema/hub auto-normalize bare --pools / # pools= items to 'pool:<id>' (and map host aliases via pools_of_host).
2) hub.op_submit immediately rejects unknown pool names with UNKNOWN_POOL + typo hint instead of silently hanging pending.
3) hub startup self-heals any persisted non-terminal task with unprefixed pools.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import tempfile
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
XK_DIR = os.path.dirname(TESTS_DIR)
if not os.path.isfile(os.path.join(XK_DIR, "hub.py")):
    XK_DIR = os.path.join(XK_DIR, "x_sched", "kernel")

from x_sched.client import job_spec
from x_sched.kernel import hub as H  # noqa: E402
from x_sched.kernel import schema as SC  # noqa: E402
from x_sched.kernel import xctl  # noqa: E402


def _make_hub(td: str) -> H.Hub:
    kf = os.path.join(td, "admin.key")
    with open(kf, "w", encoding="utf-8") as fh:
        fh.write(secrets.token_hex(32))
    cfg = {
        "keys": {"admin": kf},
        "db": os.path.join(td, "hub.db"),
        "pools_of_host": {
            "node-a": "pool:alpha",
            "node-b": ["pool:beta", "pool:beta-shared"],
            "host-vol": "pool:vol",
        },
        "pools": {
            "pool:alpha": {"ssh": "node-a"},
            "pool:beta": {"ssh": "node-b"},
            "pool:vol": {"ssh": "host-vol"},
        },
    }
    return H.Hub(cfg)


class PoolNormalizationTests(unittest.TestCase):
    def test_xctl_and_header_normalize_bare_pools_and_host_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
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
            h_bare = SC.header("#!/bin/bash\n# pools=alpha, beta\necho hi\n")
            self.assertEqual(h_bare["pools"], ["pool:alpha", "pool:beta"])

            # Hub op_submit accepts bare --pools and maps host alias 'host-vol' -> 'pool:vol'
            hub = _make_hub(td)
            res = hub.op_submit(
                [
                    spec,
                    {
                        "name": "smoke-alias",
                        "script": "#!/bin/bash\necho ok\n",
                        "header": {"pools": ["host-vol"], "pin_reason": "debug_single_host: alias", "gpu_gib": 0},
                    },
                ],
                now=1000.0,
            )
            self.assertEqual(res["rejected"], {})
            self.assertEqual(res["accepted"], ["smoke-1", "smoke-alias"])
            self.assertEqual(hub.tasks["smoke-1"].pools, ["pool:alpha", "pool:beta"])
            self.assertEqual(hub.tasks["smoke-alias"].pools, ["pool:vol"])

    def test_hub_submit_rejects_unknown_pool_with_hint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = _make_hub(td)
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
        with tempfile.TemporaryDirectory() as td:
            hub1 = _make_hub(td)
            t = SC.Task(id="legacy-pending", line="sm", script="echo 1\n", pools=["alpha", "beta"])
            hub1.tasks[t.id] = t
            hub1.db.put_task(t)
            hub1.db.commit()
            hub1.db.con.close()

            hub2 = _make_hub(td)
            self.assertEqual(hub2.tasks["legacy-pending"].pools, ["pool:alpha", "pool:beta"])

    def test_plan_specs_normalizes_pools(self) -> None:
        with tempfile.TemporaryDirectory() as td:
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


if __name__ == "__main__":
    unittest.main()
