"""Tests for named policy profiles (default/open, warn, strict-lab) and the submission gate plugin registry."""
from __future__ import annotations

import io
import json
import os
import secrets
import socket
import tempfile
import time
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from own_home import setUpModule  # noqa: F401

from x_sched import cli as xcli
from x_sched.gates import perf_gate, profiles, registry
from x_sched.gates.registry import Gate, GateRegistry, GateResult
from x_sched.kernel import cluster, hub as hub_mod, xctl

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_hub(td: str, **cfg_extra) -> tuple[hub_mod.Hub, float]:
    key = os.path.join(td, "admin.key")
    Path(key).write_text(secrets.token_hex(16), encoding="utf-8")
    cfg = dict(
        keys=dict(admin=key),
        db=os.path.join(td, "hub.db"),
        stale_s=60,
        pools_of_host={"node-a": "pool:local"},
        **cfg_extra,
    )
    h = hub_mod.Hub(cfg, td)
    return h, 1_800_000_000.0


class PolicyProfileResolutionTests(unittest.TestCase):
    def setUp(self):
        self._saved_env = dict(os.environ)
        for k in ("XK_CLUSTER_CONFIG", "XK_STATE_DIR", "XK_POLICY_PROFILE", "XK_PERF_GATE_MODE", "XK_PIN_GATE_MODE", "XK_GATES"):
            os.environ.pop(k, None)
        os.environ["XK_CLUSTER_CONFIG"] = "none"
        cluster.reset_profile_cache()
        registry.reset()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved_env)
        cluster.reset_profile_cache()
        registry.reset()

    def test_named_profiles_and_alias(self):
        self.assertEqual(profiles.get_profile("default")["perf_gate_mode"], "off")
        self.assertEqual(profiles.get_profile("default")["pin_gate_mode"], "off")
        self.assertEqual(profiles.get_profile("open"), profiles.get_profile("default"))
        self.assertEqual(profiles.get_profile("warn")["perf_gate_mode"], "warn")
        self.assertEqual(profiles.get_profile("warn")["pin_gate_mode"], "warn")
        self.assertEqual(profiles.get_profile("strict-lab")["perf_gate_mode"], "enforce")
        self.assertEqual(profiles.get_profile("strict-lab")["pin_gate_mode"], "enforce")
        with self.assertRaises(ValueError):
            profiles.get_profile("nonexistent-profile")

    def test_switches_follow_the_profile_unless_the_cluster_sets_them(self):
        for key in ("script_path_guard", "strict_outputs"):
            with self.subTest(key):
                self.check_switch(key)

    def check_switch(self, key):
        def rendered(defaults, **extra):
            with tempfile.TemporaryDirectory() as td:
                doc = cluster.scaffold_cluster_doc(host="devbox", state_dir=td)
                doc["defaults"].update(defaults)
                doc["hub_extra"] = extra
                cluster.render_cluster(doc)
                return json.loads((Path(td) / "hub.json").read_text(encoding="utf-8"))[key]

        self.assertFalse(rendered({"policy_profile": "default"}))
        self.assertFalse(rendered({"policy_profile": "warn"}))
        self.assertTrue(rendered({"policy_profile": "strict-lab"}))
        self.assertFalse(rendered({"policy_profile": "strict-lab", key: False}))
        self.assertTrue(rendered({"policy_profile": "default", key: True}))
        self.assertTrue(rendered({}, policy_profile="strict-lab"))
        self.assertFalse(rendered({"policy_profile": "strict-lab"}, **{key: False}))

    def test_bare_cluster_defaults_are_permissive_and_consistent(self):
        self.assertEqual(cluster.policy_profile_name(), "default")
        self.assertEqual(cluster.perf_gate_mode(), "off")
        self.assertEqual(cluster.pin_gate_mode(), "off")

    def test_precedence_env_over_hub_over_cluster(self):
        cprof = {"defaults": {"policy_profile": "default"}}
        hcfg = {"policy_profile": "warn"}
        # cluster -> default (off/off)
        self.assertEqual(
            profiles.resolve_policy(cluster_profile=cprof, env={}),
            {"policy_profile": "default", "perf_gate_mode": "off", "pin_gate_mode": "off"},
        )
        # hub_cfg overrides cluster
        self.assertEqual(
            profiles.resolve_policy(cluster_profile=cprof, hub_cfg=hcfg, env={}),
            {"policy_profile": "warn", "perf_gate_mode": "warn", "pin_gate_mode": "warn"},
        )
        # env XK_POLICY_PROFILE overrides hub_cfg
        self.assertEqual(
            profiles.resolve_policy(cluster_profile=cprof, hub_cfg=hcfg, env={"XK_POLICY_PROFILE": "strict-lab"}),
            {"policy_profile": "strict-lab", "perf_gate_mode": "enforce", "pin_gate_mode": "enforce"},
        )
        # env individual gate mode overrides env policy_profile
        self.assertEqual(
            profiles.resolve_policy(
                cluster_profile=cprof,
                hub_cfg=hcfg,
                env={"XK_POLICY_PROFILE": "strict-lab", "XK_PERF_GATE_MODE": "warn"},
            ),
            {"policy_profile": "strict-lab", "perf_gate_mode": "warn", "pin_gate_mode": "enforce"},
        )

    def test_examples_show_default_profile_with_strict_lab_note(self):
        cex = json.loads((ROOT / "examples" / "cluster.example.json").read_text(encoding="utf-8"))
        self.assertEqual(cex["defaults"]["policy_profile"], "default")
        self.assertIn("strict-lab", cex["defaults"].get("_policy_profile_note", ""))
        self.assertEqual(cluster.perf_gate_mode(profile=cex), "off")
        self.assertEqual(cluster.pin_gate_mode(profile=cex), "off")

        hex_cfg = json.loads((ROOT / "examples" / "single-machine" / "hub.json").read_text(encoding="utf-8"))
        self.assertEqual(hex_cfg["policy_profile"], "default")
        self.assertIn("strict-lab", hex_cfg.get("_policy_profile_note", ""))


class OutOfBoxAndProfileSwitchTests(unittest.TestCase):
    def setUp(self):
        self._saved_env = dict(os.environ)
        for k in ("XK_CLUSTER_CONFIG", "XK_STATE_DIR", "XK_POLICY_PROFILE", "XK_PERF_GATE_MODE", "XK_PIN_GATE_MODE", "XK_GATES", "XK_HUB", "XK_KEY_FILE"):
            os.environ.pop(k, None)
        cluster.reset_profile_cache()
        registry.reset()
        self._old_grace = perf_gate.GRACE_DIGEST
        perf_gate.GRACE_DIGEST = False

    def tearDown(self):
        perf_gate.GRACE_DIGEST = self._old_grace
        os.environ.clear()
        os.environ.update(self._saved_env)
        cluster.reset_profile_cache()
        registry.reset()

    def test_init_defaults_and_backward_compatible_gate_mode_override(self):
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "state_default"
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc = xcli.main(["init", str(sdir), "--work", td, "--json"])
            self.assertEqual(rc, 0)
            info = json.loads(out_buf.getvalue())
            self.assertEqual(info["policy_profile"], "default")
            self.assertEqual(info["perf_gate_mode"], "off")
            self.assertEqual(info["pin_gate_mode"], "off")

            cdoc = json.loads((sdir / "cluster.json").read_text(encoding="utf-8"))
            self.assertEqual(cdoc["defaults"]["policy_profile"], "default")
            self.assertNotIn("perf_gate_mode", cdoc["defaults"])

            hdoc = json.loads((sdir / "hub.json").read_text(encoding="utf-8"))
            self.assertEqual(hdoc["policy_profile"], "default")
            self.assertEqual(hdoc["perf_gate_mode"], "off")
            self.assertEqual(hdoc["pin_gate_mode"], "off")

            env_sh = (sdir / "env.sh").read_text(encoding="utf-8")
            self.assertIn("XK_POLICY_PROFILE=default", env_sh)
            self.assertIn("XK_PERF_GATE_MODE=off", env_sh)
            self.assertIn("XK_PIN_GATE_MODE=off", env_sh)

            # Backward-compatible --gate-mode override still works alongside --policy-profile
            sdir2 = Path(td) / "state_override"
            out2 = io.StringIO()
            with redirect_stdout(out2):
                rc2 = xcli.main(["init", str(sdir2), "--work", td, "--gate-mode", "warn", "--json"])
            self.assertEqual(rc2, 0)
            info2 = json.loads(out2.getvalue())
            self.assertEqual(info2["policy_profile"], "default")
            self.assertEqual(info2["perf_gate_mode"], "warn")
            self.assertEqual(info2["pin_gate_mode"], "off")

            # --policy-profile strict-lab enables both gates
            sdir3 = Path(td) / "state_strict"
            out3 = io.StringIO()
            with redirect_stdout(out3):
                rc3 = xcli.main(["init", str(sdir3), "--work", td, "--policy-profile", "strict-lab", "--json"])
            self.assertEqual(rc3, 0)
            info3 = json.loads(out3.getvalue())
            self.assertEqual(info3["policy_profile"], "strict-lab")
            self.assertEqual(info3["perf_gate_mode"], "enforce")
            self.assertEqual(info3["pin_gate_mode"], "enforce")

    def test_out_of_box_init_then_gpu_submit_zero_warnings_and_optional_receipt_honored(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sdir = td_p / "xk"
            wdir = td_p / "work"
            wdir.mkdir()
            port = _free_port()

            with redirect_stdout(io.StringIO()):
                rc = xcli.main([
                    "init", str(sdir),
                    "--host", "local-node",
                    "--work", str(wdir),
                    "--port", str(port),
                    "--panel-port", "0",
                ])
            self.assertEqual(rc, 0)

            # Attach mock GPU to the scaffolded cluster.json and start local cluster
            cpath = sdir / "cluster.json"
            cdoc = json.loads(cpath.read_text(encoding="utf-8"))
            cdoc["nodes"]["local-node"]["gpu_source"] = "mock:0:24576:0"
            cdoc["nodes"]["local-node"]["gpus"] = {"0": {"total_gib": 24.0, "limit_gib": 22.0}}
            cdoc["nodes"]["local-node"]["mem_floor_gib"] = 0.5
            cdoc["nodes"]["local-node"]["disk_floor_gib"] = 0.5
            cpath.write_text(json.dumps(cdoc, indent=2), encoding="utf-8")

            try:
                up = cluster.deploy_cluster(cpath, start_panel=False, wait_s=6.0)
                self.assertTrue(up["ok"], msg=json.dumps(up))
                os.environ["XK_HUB"] = up["hub"]["url"]
                os.environ["XK_KEY_FILE"] = str(sdir / "keys" / "admin.key")
                os.environ["XK_CLUSTER_CONFIG"] = str(cpath)
                os.environ["XK_CODE_ROOT"] = str(wdir)
                cluster.reset_profile_cache()

                # 1. Exact out-of-the-box newcomer command: 0 perf_gate rejections and 0 warnings
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    xctl.main([
                        "submit",
                        "--name", "hello",
                        "--cmd", "echo ok",
                        "--gpu-gib", "4",
                        "--cpu", "2",
                    ])
                self.assertIn("submitted hello", out_buf.getvalue())
                self.assertEqual(err_buf.getvalue().strip(), "", f"unexpected stderr under default profile: {err_buf.getvalue()!r}")

                # 2. Hard pin without pin_reason succeeds under default profile (both CLI and Hub)
                out_pin, err_pin = io.StringIO(), io.StringIO()
                with redirect_stdout(out_pin), redirect_stderr(err_pin):
                    xctl.main([
                        "submit",
                        "--name", "hello-pinned",
                        "--cmd", "echo pinned",
                        "--gpu-gib", "4",
                        "--cpu", "2",
                        "--pools", "pool:local",
                    ])
                self.assertIn("submitted hello-pinned", out_pin.getvalue())
                self.assertEqual(err_pin.getvalue().strip(), "")

                # 3. Optional # kind= and # perf_receipt= are still honored (receipt_gpu_busy propagated)
                rec = wdir / "receipts" / "eval.txt"
                rec.parent.mkdir(parents=True, exist_ok=True)
                rec.write_text("gpu_busy: 0.88\nvram_peak: 8.0 GB\nstep_s: 0.25\n", encoding="utf-8")
                specs = [{
                    "name": "optional-receipt-job",
                    "script": (
                        "#!/usr/bin/env bash\n"
                        "# kind=eval\n"
                        "# gpu_gib=8\n"
                        "# perf_receipt=receipts/eval.txt\n"
                        "echo ok\n"
                    ),
                    "header": {},
                }]
                verdict = xctl.perf_check(specs)
                self.assertEqual(verdict, "off")
                self.assertEqual(specs[0]["kind"], "eval")
                self.assertAlmostEqual(specs[0]["header"]["receipt_gpu_busy"], 0.88, places=3)
            finally:
                cluster.stop_cluster(cpath)

    def test_strict_lab_enforces_kind_receipt_and_pin_reason(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cpath = td_p / "cluster.json"
            doc = cluster.scaffold_cluster_doc(state_dir=str(td_p / "state"), policy_profile="strict-lab")
            cpath.write_text(json.dumps(doc), encoding="utf-8")
            os.environ["XK_CLUSTER_CONFIG"] = str(cpath)
            os.environ["XK_CODE_ROOT"] = td
            cluster.reset_profile_cache()

            self.assertEqual(cluster.perf_gate_mode(), "enforce")
            self.assertEqual(cluster.pin_gate_mode(), "enforce")

            # Missing # kind= rejected
            with self.assertRaises(SystemExit) as cm_kind:
                xctl.perf_check([{
                    "name": "no-kind-job",
                    "script": "#!/usr/bin/env bash\npython3 -c 'print(1)'\n",
                    "header": {"gpu_gib": 4.0, "cpu": 2, "est_h": 0.5},
                }])
            self.assertIn("kind", str(cm_kind.exception.code).lower())

            # Large batch (>=15 GPU-h) missing # perf_receipt= rejected
            with self.assertRaises(SystemExit) as cm_rec:
                xctl.perf_check([{
                    "name": "big-no-receipt",
                    "script": "#!/usr/bin/env bash\n# kind=train-large\npython3 -c 'print(1)'\n",
                    "header": {"gpu_gib": 24.0, "cpu": 4, "est_h": 20.0},
                }])
            self.assertIn("perf_receipt", str(cm_rec.exception.code))

            # Hard pin missing pin_reason rejected on CLI
            with self.assertRaises(SystemExit) as cm_pin:
                xctl.pin_check([{
                    "name": "hard-pin-no-reason",
                    "script": "#!/usr/bin/env bash\n# pools=pool:local\necho hi\n",
                    "header": {},
                }])
            self.assertIn("PIN_REASON_REQUIRED", str(cm_pin.exception.code))

            # Hub with policy_profile='strict-lab' rejects missing pin_reason & retired tokens
            h, now = _make_hub(td, policy_profile="strict-lab")
            try:
                r1 = h.op_submit([{"name": "h-pin", "script": "#!/bin/bash\n# pools=pool:local\ntrue\n"}], now)
                self.assertIn("h-pin", r1["rejected"])
                self.assertIn("PIN_REASON_REQUIRED", r1["rejected"]["h-pin"][0])

                r2 = h.op_submit([{"name": "h-ret", "script": "#!/bin/bash\n# pin_reason=data_local_only\ntrue\n"}], now)
                self.assertIn("h-ret", r2["rejected"])
                self.assertIn("PIN_REASON_RETIRED", r2["rejected"]["h-ret"][0])
            finally:
                h.db.con.close()

    def test_warn_profile_warns_without_rejecting_missing_fields_and_hub_off_allows_retired(self):
        with tempfile.TemporaryDirectory() as td:
            os.environ["XK_CLUSTER_CONFIG"] = "none"
            os.environ["XK_CODE_ROOT"] = td
            os.environ["XK_POLICY_PROFILE"] = "warn"
            cluster.reset_profile_cache()

            # perf_gate warns without rejecting
            err_perf = io.StringIO()
            with redirect_stderr(err_perf):
                v = xctl.perf_check([{
                    "name": "warn-job",
                    "script": "#!/usr/bin/env bash\npython3 -c 'print(1)'\n",
                    "header": {"gpu_gib": 4.0, "cpu": 2, "est_h": 0.5},
                }])
            self.assertEqual(v, "warn")
            self.assertIn("[perf_gate warn]", err_perf.getvalue())

            # pin_policy warns on missing pin_reason without rejecting
            err_pin = io.StringIO()
            with redirect_stderr(err_pin):
                vp = xctl.pin_check([{
                    "name": "warn-pin",
                    "script": "#!/usr/bin/env bash\n# pools=pool:local\necho hi\n",
                    "header": {},
                }])
            self.assertEqual(vp, "warn")
            self.assertIn("[pin_policy warn]", err_pin.getvalue())
            self.assertIn("PIN_REASON_REQUIRED", err_pin.getvalue())

            # Retired tokens remain rejected when pin_gate_mode != 'off'
            with self.assertRaises(SystemExit) as cm_ret:
                xctl.pin_check([{
                    "name": "warn-retired",
                    "script": "#!/usr/bin/env bash\n# pin_reason=data_local_only\necho hi\n",
                    "header": {},
                }])
            self.assertIn("PIN_REASON_RETIRED", str(cm_ret.exception.code))

            # Hub in 'warn' mode accepts missing pin_reason with warning, rejects retired token
            h_warn, now = _make_hub(td, policy_profile="warn")
            try:
                rw = h_warn.op_submit([{"name": "hw-pin", "script": "#!/bin/bash\n# pools=pool:local\ntrue\n"}], now)
                self.assertEqual(rw["accepted"], ["hw-pin"])
                self.assertIn("PIN_REASON_REQUIRED", rw["warnings"]["hw-pin"])
                rr = h_warn.op_submit([{"name": "hw-ret", "script": "#!/bin/bash\n# pin_reason=data_local_only\ntrue\n"}], now)
                self.assertIn("PIN_REASON_RETIRED", rr["rejected"]["hw-ret"][0])
            finally:
                h_warn.db.con.close()

            # Hub in 'default' ('off') mode allows pins AND does not reject retired tokens
            os.environ.pop("XK_POLICY_PROFILE", None)
            td2 = tempfile.TemporaryDirectory()
            try:
                h_off, now2 = _make_hub(td2.name, policy_profile="default")
                try:
                    ro1 = h_off.op_submit([{"name": "ho-pin", "script": "#!/bin/bash\n# pools=pool:local\ntrue\n"}], now2)
                    self.assertEqual(ro1["accepted"], ["ho-pin"])
                    self.assertNotIn("warnings", ro1)
                    ro2 = h_off.op_submit([{"name": "ho-ret", "script": "#!/bin/bash\n# pin_reason=data_local_only\ntrue\n"}], now2)
                    self.assertEqual(ro2["accepted"], ["ho-ret"])
                finally:
                    h_off.db.con.close()
            finally:
                td2.cleanup()


class CustomGatePluginRegistryTests(unittest.TestCase):
    def setUp(self):
        self._saved_env = dict(os.environ)
        for k in ("XK_CLUSTER_CONFIG", "XK_POLICY_PROFILE", "XK_PERF_GATE_MODE", "XK_PIN_GATE_MODE", "XK_GATES"):
            os.environ.pop(k, None)
        os.environ["XK_CLUSTER_CONFIG"] = "none"
        cluster.reset_profile_cache()
        registry.reset()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved_env)
        cluster.reset_profile_cache()
        registry.reset()

    def test_builtin_gates_registered_and_conform_to_protocol(self):
        reg = GateRegistry()
        self.assertEqual(reg.names(), ("pin_policy", "perf_gate"))
        for g in reg.gates():
            self.assertIsInstance(g, Gate)

    def test_custom_gate_blocks_and_warns_via_registry_and_xctl(self):
        class BudgetAndTagGate:
            name = "budget_and_tag"

            def check(self, specs: list[dict], ctx: dict) -> GateResult:
                warnings: list[str] = []
                errors: list[str] = []
                for sp in specs:
                    hdr = sp.get("header") or {}
                    if float(hdr.get("gpu_gib") or 0) > 64.0:
                        errors.append(f"{sp['name']}: gpu_gib exceeds custom cap (64 GiB)")
                    if str(sp.get("name", "")).startswith("exp-"):
                        warnings.append(f"{sp['name']}: experimental prefix detected")
                return GateResult(ok=not errors, warnings=warnings, errors=errors)

        registry.register(BudgetAndTagGate())
        self.assertIn("budget_and_tag", registry.list_gates())

        # Warning spec passes with warning
        warn_specs = [{"name": "exp-smoke", "script": "#!/bin/bash\necho ok\n", "header": {"gpu_gib": 8.0}}]
        agg_warn = registry.default_registry().check_all(warn_specs, {"policy_profile": "default"})
        self.assertTrue(agg_warn.ok)
        self.assertTrue(any("experimental prefix" in w for w in agg_warn.warnings))

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            xctl.custom_gates_check(warn_specs)
        self.assertIn("[gate:budget_and_tag warn]", err_buf.getvalue())

        # Blocking spec is rejected by both registry and xctl.custom_gates_check
        bad_specs = [{"name": "huge-job", "script": "#!/bin/bash\necho ok\n", "header": {"gpu_gib": 96.0}}]
        agg_bad = registry.default_registry().check_all(bad_specs, {"policy_profile": "default"})
        self.assertFalse(agg_bad.ok)
        self.assertTrue(any("exceeds custom cap" in e for e in agg_bad.errors))

        with self.assertRaises(SystemExit) as cm:
            xctl.custom_gates_check(bad_specs)
        self.assertIn("budget_and_tag", str(cm.exception.code))
        self.assertIn("exceeds custom cap", str(cm.exception.code))

    def test_load_custom_gate_from_config_and_entry_point(self):
        # 1. Config-driven gate loading (via importlib.import_module)
        fake_mod = types.ModuleType("_fake_custom_gate_mod")

        def deny_forbidden(specs, ctx):
            errs = [f"{sp['name']}: forbidden command" for sp in specs if "rm -rf" in (sp.get("script") or "")]
            return GateResult(ok=not errs, warnings=[], errors=errs)

        fake_mod.deny_forbidden = deny_forbidden

        reg = GateRegistry()
        with mock.patch("importlib.import_module", return_value=fake_mod):
            loaded = reg.load_from_config({"gates": ["_fake_custom_gate_mod:deny_forbidden"]}, env={})
        self.assertEqual(loaded, ["deny_forbidden"])
        res = reg.check_all([{"name": "bad-cmd", "script": "rm -rf /tmp/x", "header": {}}], {"policy_profile": "default"})
        self.assertFalse(res.ok)
        self.assertTrue(any("forbidden command" in e for e in res.errors))

        # 2. Entry point discovery (`x_sched.gates`)
        class EntryPointGate:
            name = "ep_warn_gate"

            def check(self, specs, ctx):
                return GateResult(ok=True, warnings=["from entry point"], errors=[])

        fake_ep = mock.MagicMock()
        fake_ep.name = "ep_warn_gate"
        fake_ep.value = "pkg:EntryPointGate"
        fake_ep.load.return_value = EntryPointGate

        reg2 = GateRegistry()
        with mock.patch("importlib.metadata.entry_points", return_value=[fake_ep]):
            ep_loaded = reg2.load_entry_points()
        self.assertEqual(ep_loaded, ["ep_warn_gate"])
        res2 = reg2.check_all([{"name": "ok-job", "script": "echo hi", "header": {}}], {"policy_profile": "default"})
        self.assertTrue(res2.ok)
        self.assertIn("from entry point", res2.warnings)


if __name__ == "__main__":
    unittest.main()
