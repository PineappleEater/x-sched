"""Unit and perf_gate integration tests for machine-signed Kineto probe receipts."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent


def _load_modules():
    try:
        from x_sched.gates import perf_gate, probe_receipt_gate
        return probe_receipt_gate, perf_gate
    except ImportError:
        scripts_dir = _ROOT.parent / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        spec_prg = importlib.util.spec_from_file_location("probe_receipt_gate", scripts_dir / "probe_receipt_gate.py")
        prg = importlib.util.module_from_spec(spec_prg)
        sys.modules["probe_receipt_gate"] = prg
        spec_prg.loader.exec_module(prg)
        spec_pg = importlib.util.spec_from_file_location("perf_gate_local", scripts_dir / "perf_gate.py")
        pg = importlib.util.module_from_spec(spec_pg)
        spec_pg.loader.exec_module(pg)
        return prg, pg


PRG, PG = _load_modules()


def _make_receipt(script_path: str | None = None, **overrides) -> dict:
    script_sha = hashlib.sha256(Path(script_path).read_bytes()).hexdigest() if script_path else ("a" * 64)
    doc = {
        "schema": PRG.SCHEMA,
        "script_sha256": script_sha,
        "step_wall_ms": 100.0,
        "cuda_kernel_ms": 82.0,
        "cuda_over_wall": 0.82,
        "cpu_dispatch_gap": 0.18,
        "vram_peak_gib": 64.0,
        "slot_usable_gib": 78.0,
        "vram_frac": round(64.0 / 78.0, 4),
        "in_pack_dead_zone": False,
        "h2d_pin_alloc_count": 0,
        "zero_sync_mode": 2,
        "probe_version": 1,
        "verdict": "PASS",
    }
    doc.update(overrides)
    doc["receipt_sig"] = PRG.sign_receipt(doc)
    return doc


def _write_json(path: Path, doc: dict) -> str:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


class TestProbeReceiptGate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.script = self.dir / "train.py"
        self.script.write_text("print('train')\n", encoding="utf-8")

    def test_valid_signed_receipt_passes(self):
        rec = _write_json(self.dir / "ok.json", _make_receipt(str(self.script)))
        res = PRG.check_probe_receipt(rec, script_path=str(self.script), est_h=1.0, batch_count=4)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["codes"], [])

    def test_tampered_signature_rejected(self):
        doc = _make_receipt(str(self.script))
        doc["cuda_over_wall"] = 0.99
        rec = _write_json(self.dir / "tampered.json", doc)
        res = PRG.check_probe_receipt(rec, script_path=str(self.script), est_h=1.0)
        self.assertFalse(res["ok"])
        self.assertIn("RECEIPT_INVALID_SIG", res["codes"])

    def test_script_sha_mismatch_rejected(self):
        doc = _make_receipt(str(self.script), script_sha256="b" * 64)
        rec = _write_json(self.dir / "bad_sha.json", doc)
        res = PRG.check_probe_receipt(rec, script_path=str(self.script), est_h=1.0)
        self.assertFalse(res["ok"])
        self.assertIn("SCRIPT_SHA_MISMATCH", res["codes"])

    def test_numeric_inconsistency_rejected(self):
        doc = _make_receipt(str(self.script), cuda_over_wall=0.95)
        rec = _write_json(self.dir / "bad_math.json", doc)
        res = PRG.check_probe_receipt(rec, script_path=str(self.script), est_h=1.0)
        self.assertFalse(res["ok"])
        self.assertIn("RECEIPT_INCONSISTENT", res["codes"])

        doc2 = _make_receipt(str(self.script), vram_frac=0.99)
        rec2 = _write_json(self.dir / "bad_vram_math.json", doc2)
        res2 = PRG.check_probe_receipt(rec2, est_h=1.0)
        self.assertFalse(res2["ok"])
        self.assertIn("RECEIPT_INCONSISTENT", res2["codes"])

    def test_manual_plaintext_and_unsigned_json_rejected(self):
        txt = self.dir / "manual.txt"
        txt.write_text("gpu_busy: 0.90\nvram_peak: 60/78 GiB\n", encoding="utf-8")
        res = PRG.check_probe_receipt(str(txt), est_h=0.5)
        self.assertFalse(res["ok"])
        self.assertIn("RECEIPT_UNSIGNED_OR_MANUAL", res["codes"])

        unsigned = _make_receipt(str(self.script))
        unsigned.pop("receipt_sig")
        upath = _write_json(self.dir / "unsigned.json", unsigned)
        res2 = PRG.check_probe_receipt(upath, est_h=0.5)
        self.assertFalse(res2["ok"])
        self.assertIn("RECEIPT_UNSIGNED_OR_MANUAL", res2["codes"])

    def test_missing_receipt_rules_and_fast_probe_exemption(self):
        res_fast = PRG.check_probe_receipt(None, est_h=90.0 / 3600.0, batch_count=1, gpu_count=1)
        self.assertTrue(res_fast["ok"])
        self.assertEqual(res_fast["verdict"], "EXEMPT_FAST_PROBE")
        self.assertTrue(res_fast["warnings"])

        txt = self.dir / "fast.txt"
        txt.write_text("gpu_busy: 0.5\n", encoding="utf-8")
        res_fast_txt = PRG.check_probe_receipt(str(txt), est_h=0.05, batch_count=1, gpu_count=1)
        self.assertTrue(res_fast_txt["ok"])
        self.assertEqual(res_fast_txt["verdict"], "EXEMPT_FAST_PROBE")

        # Fast probe does NOT exempt a signed JSON receipt that fails checks.
        bad_json = _write_json(self.dir / "fast_bad.json", _make_receipt(cuda_kernel_ms=40.0, cuda_over_wall=0.40, cpu_dispatch_gap=0.60))
        res_fast_json = PRG.check_probe_receipt(bad_json, est_h=0.02, batch_count=1, gpu_count=1)
        self.assertFalse(res_fast_json["ok"])
        self.assertIn("CUDA_UTIL_LOW", res_fast_json["codes"])

        # est_h == 0.0 must NOT be exempted as a fast probe.
        res_zero = PRG.check_probe_receipt(None, est_h=0.0, batch_count=1, gpu_count=1)
        self.assertNotEqual(res_zero["verdict"], "EXEMPT_FAST_PROBE")

        # Exemption never applies to est_h >= 0.25 or batch_count >= 2.
        res_long = PRG.check_probe_receipt(None, est_h=0.25, batch_count=1, gpu_count=1)
        self.assertFalse(res_long["ok"])
        self.assertIn("RECEIPT_MISSING", res_long["codes"])
        self.assertIn("perf_receipt=", res_long["problems"][0])
        self.assertIn("perf_probe=1", res_long["problems"][0])
        res_batch = PRG.check_probe_receipt(None, est_h=0.02, batch_count=2, gpu_count=1)
        self.assertFalse(res_batch["ok"])
        self.assertIn("RECEIPT_MISSING", res_batch["codes"])

    def test_bypass_regressions_zero_sync_verdict_gap_and_negative_pin(self):
        for bad_zsm in (0, 1, True):
            res = PRG.check_probe_receipt(_write_json(self.dir / f"zsm_{bad_zsm}.json", _make_receipt(str(self.script), zero_sync_mode=bad_zsm)), est_h=1.0)
            self.assertFalse(res["ok"], bad_zsm)
            self.assertIn("ZERO_SYNC_DISABLED", res["codes"])

        res_fail = PRG.check_probe_receipt(_write_json(self.dir / "vfail.json", _make_receipt(str(self.script), verdict="FAIL")), est_h=1.0)
        self.assertFalse(res_fail["ok"])
        self.assertIn("RECEIPT_PROBE_FAILED", res_fail["codes"])

        res_gap = PRG.check_probe_receipt(_write_json(self.dir / "gap_neg.json", _make_receipt(str(self.script), cpu_dispatch_gap=-1.0)), est_h=1.0)
        self.assertFalse(res_gap["ok"])
        self.assertIn("RECEIPT_INCONSISTENT", res_gap["codes"])

        res_pin_neg = PRG.check_probe_receipt(_write_json(self.dir / "pin_neg.json", _make_receipt(str(self.script), h2d_pin_alloc_count=-1)), est_h=1.0)
        self.assertFalse(res_pin_neg["ok"])
        self.assertIn("RECEIPT_INCONSISTENT", res_pin_neg["codes"])

    def test_utilization_gap_and_pin_alloc_thresholds(self):
        doc = _make_receipt(
            cuda_kernel_ms=55.0,
            cuda_over_wall=0.55,
            cpu_dispatch_gap=0.45,
            h2d_pin_alloc_count=3,
        )
        rec = _write_json(self.dir / "low.json", doc)
        res = PRG.check_probe_receipt(rec, est_h=1.0)
        self.assertFalse(res["ok"])
        self.assertIn("CUDA_UTIL_LOW", res["codes"])
        self.assertIn("CPU_DISPATCH_GAP", res["codes"])
        self.assertIn("DYNAMIC_PIN_ALLOC", res["codes"])

    def test_two_slot_evidence_and_dead_zone_rules(self):
        self.assertFalse(PRG.is_valid_two_slot_evidence("oom")[0])
        self.assertFalse(PRG.is_valid_two_slot_evidence({})[0])
        self.assertFalse(PRG.is_valid_two_slot_evidence({"outcome": "oom"})[0])
        self.assertFalse(PRG.is_valid_two_slot_evidence({"outcome": "oom", "note": "short"})[0])
        self.assertTrue(PRG.is_valid_two_slot_evidence({"outcome": "oom", "oom_gib": 22.4})[0])
        self.assertTrue(PRG.is_valid_two_slot_evidence({"outcome": "oom", "attempt_id": "job~1"})[0])
        self.assertTrue(PRG.is_valid_two_slot_evidence({"outcome": "oom", "log_sha256": "deadbeef"})[0])
        self.assertTrue(PRG.is_valid_two_slot_evidence({"outcome": "oom", "note": "OOM on 2-slot attempt"})[0])
        self.assertFalse(PRG.is_valid_two_slot_evidence({"outcome": "throughput_degraded", "throughput_ratio": 1.05})[0])
        self.assertFalse(PRG.is_valid_two_slot_evidence({"outcome": "throughput_degraded", "throughput_ratio": 1.10, "single_step_ms": 100.0, "dual_step_ms": 181.8})[0])
        self.assertFalse(PRG.is_valid_two_slot_evidence({
            "outcome": "throughput_degraded",
            "throughput_ratio": 1.02,
            "single_step_ms": 100.0,
            "dual_step_ms": 190.5,
        })[0])
        self.assertTrue(PRG.is_valid_two_slot_evidence({
            "outcome": "throughput_degraded",
            "throughput_ratio": 1.05,
            "single_step_ms": 100.0,
            "dual_step_ms": 190.5,
        })[0])

        dz_unproven = _make_receipt(vram_peak_gib=45.0, slot_usable_gib=78.0, vram_frac=round(45.0 / 78.0, 4), in_pack_dead_zone=True)
        rec_dz = _write_json(self.dir / "dz_bad.json", dz_unproven)
        res = PRG.check_probe_receipt(rec_dz, est_h=1.0, pack_exempt="dynamic shapes")
        self.assertFalse(res["ok"])
        self.assertIn("PACK_DEAD_ZONE_UNPROVEN", res["codes"])
        self.assertIn("pack_exempt", res["problems"][0])

        dz_oom = _make_receipt(
            vram_peak_gib=45.0,
            slot_usable_gib=78.0,
            vram_frac=round(45.0 / 78.0, 4),
            in_pack_dead_zone=True,
            two_slot_evidence={"outcome": "oom", "oom_gib": 22.4},
        )
        res_ok = PRG.check_probe_receipt(_write_json(self.dir / "dz_oom.json", dz_oom), est_h=1.0)
        self.assertTrue(res_ok["ok"], res_ok)

        # External slot_gib pushes fraction into dead zone.
        dz_ext = _make_receipt(vram_peak_gib=45.0, slot_usable_gib=50.0, vram_frac=0.90, in_pack_dead_zone=False)
        res_ext = PRG.check_probe_receipt(_write_json(self.dir / "dz_ext.json", dz_ext), est_h=1.0, slot_gib=78.0)
        self.assertFalse(res_ext["ok"])
        self.assertIn("PACK_DEAD_ZONE_UNPROVEN", res_ext["codes"])

    def test_perf_gate_integration(self):
        rec_ok = _write_json(self.dir / "good.json", _make_receipt(str(self.script)))
        script = "#!/bin/bash\n# kind=train-large\n# gpu_gib=64\n# est_h=20\n# perf_receipt=good.json\npython3 train.py\n"
        spec = [{"name": "train-main", "script": script}]
        hdr_fn = lambda s: {"kind": "train-large", "gpu_gib": 64.0, "est_h": 20.0}
        out = PG.check(spec, hdr_fn, str(self.dir), ws=str(self.dir))
        self.assertEqual(out["problems"], [], out)

        # Signed JSON tampered receipt always fails even if legacy receipts are allowed.
        bad_doc = _make_receipt(str(self.script))
        bad_doc["cuda_over_wall"] = 0.99
        _write_json(self.dir / "bad.json", bad_doc)
        bad_spec = [{"name": "train-main", "script": script.replace("good.json", "bad.json")}]
        with mock.patch.dict(os.environ, {"XSCHED_ALLOW_LEGACY_RECEIPT": "1"}):
            out_bad = PG.check(bad_spec, hdr_fn, str(self.dir), ws=str(self.dir))
        self.assertTrue(any("RECEIPT_INVALID_SIG" in p for p in out_bad["problems"]), out_bad)

        # Default mode rejects manual plain-text receipt on est_h >= 0.25.
        txt = self.dir / "manual.txt"
        txt.write_text("gpu_busy: 0.90\nvram_peak: 45/78 GiB\nstep_s: 0.1\n", encoding="utf-8")
        txt_spec = [{"name": "train-small-job", "script": "#!/bin/bash\n# kind=train-small\n# pack_exempt=single run\n# gpu_gib=45\n# est_h=1.0\n# perf_receipt=manual.txt\necho ok\n"}]
        txt_hdr = lambda s: {"kind": "train-small", "gpu_gib": 45.0, "est_h": 1.0}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("XSCHED_ALLOW_LEGACY_RECEIPT", None)
            os.environ.pop("XSCHED_REQUIRE_SIGNED_PROBE", None)
            out_txt = PG.check(txt_spec, txt_hdr, str(self.dir), ws=str(self.dir))
        self.assertTrue(any("RECEIPT_UNSIGNED_OR_MANUAL" in p for p in out_txt["problems"]), out_txt)
        # Dead-zone free-text pack_exempt is rejected even when legacy receipts are enabled (all GPU kinds),
        # and bypass emits a visible stderr warning.
        for kind in ("train-small", "train-large", "eval", "llm-serve"):
            k_spec = [{"name": f"{kind}-job", "script": f"#!/bin/bash\n# kind={kind}\n# pack_exempt=single run\n# gpu_gib=45\n# est_h=1.0\n# perf_receipt=manual.txt\necho ok\n"}]
            k_hdr = lambda s, k=kind: {"kind": k, "gpu_gib": 45.0, "est_h": 1.0}
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"XSCHED_ALLOW_LEGACY_RECEIPT": "1"}), mock.patch("sys.stderr", buf):
                out_dz = PG.check(k_spec, k_hdr, str(self.dir), ws=str(self.dir))
            self.assertTrue(any("PACK_DEAD_ZONE_UNPROVEN" in p for p in out_dz["problems"]), (kind, out_dz))
            self.assertIn("bypassed", buf.getvalue())

        # XSCHED_REQUIRE_SIGNED_PROBE=0 also emits a stderr warning.
        buf_req = io.StringIO()
        with mock.patch.dict(os.environ, {"XSCHED_REQUIRE_SIGNED_PROBE": "0"}), mock.patch("sys.stderr", buf_req):
            PG.check(txt_spec, txt_hdr, str(self.dir), ws=str(self.dir))
        self.assertIn("XSCHED_REQUIRE_SIGNED_PROBE=0", buf_req.getvalue())

        # Batch receipt check forwards probe_script, slot_gib, and array items.
        (self.dir / "other.py").write_text("print('different')\n", encoding="utf-8")
        sha_doc = _make_receipt(str(self.script), vram_peak_gib=45.0, slot_usable_gib=50.0, vram_frac=0.90, in_pack_dead_zone=False)
        _write_json(self.dir / "batch_sha.json", sha_doc)
        b_spec = [{
            "name": "arr-main",
            "script": "#!/bin/bash\n# kind=train-large\n# gpu_gib=45\n# est_h=2\n# perf_receipt=batch_sha.json\n# probe_script=other.py\npython3 other.py\n",
        }]
        b_hdr = lambda s: {"kind": "train-large", "gpu_gib": 45.0, "est_h": 2.0, "items": 10, "slot_gib": 78.0}
        with mock.patch.object(PG._probe_gate, "check_probe_receipt", wraps=PRG.check_probe_receipt) as spy:
            out_b = PG.check(b_spec, b_hdr, str(self.dir), ws=str(self.dir))
        self.assertIn("script_sha256 mismatch", "\n".join(out_b["problems"]))
        self.assertTrue(any(c.kwargs.get("batch_count") == 10 and str(c.kwargs.get("script_path", "")).endswith("other.py") and c.kwargs.get("slot_gib") == 78.0 for c in spy.call_args_list), spy.call_args_list)

        # With matching script_sha256, forwarded slot_gib=78.0 triggers dead-zone rejection in batch check.
        dz_doc = _make_receipt(str(self.dir / "other.py"), vram_peak_gib=45.0, slot_usable_gib=50.0, vram_frac=0.90, in_pack_dead_zone=False)
        _write_json(self.dir / "batch_dz.json", dz_doc)
        b_spec[0]["script"] = b_spec[0]["script"].replace("batch_sha.json", "batch_dz.json")
        out_bdz = PG.check(b_spec, b_hdr, str(self.dir), ws=str(self.dir))
        self.assertIn("dead zone", "\n".join(out_bdz["problems"]))


if __name__ == "__main__":
    unittest.main()
