"""Machine-signed Kineto probe receipt verification gate (pure stdlib).

Validates SHA-256 signed JSON receipts (`schema == "xsched_probe_receipt_v1"`)
against CUDA utilization, CPU dispatch gap, dynamic pinned allocation, and
45%-70% VRAM packing dead-zone rules.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
from typing import Any

SCHEMA = "xsched_probe_receipt_v1"
FAST_PROBE_MAX_H = 5.0 / 60.0
GATE_MIN_EST_H = 0.25
MIN_CUDA_OVER_WALL = 0.70
MAX_CPU_DISPATCH_GAP = 0.30
DEAD_ZONE = (0.45, 0.70)
MAX_TWO_SLOT_RATIO = 1.10

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.I)
_NUMERIC_KEYS = (
    "step_wall_ms", "cuda_kernel_ms", "cuda_over_wall", "cpu_dispatch_gap",
    "vram_peak_gib", "slot_usable_gib", "vram_frac", "h2d_pin_alloc_count",
)
_REQUIRED_KEYS = _NUMERIC_KEYS + ("in_pack_dead_zone", "zero_sync_mode", "probe_version", "receipt_sig")
_NUMERIC_TOL = 0.02
_RATIO_TOL = 0.01


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def sign_receipt(doc: dict[str, Any]) -> str:
    """Return unkeyed canonical ``sha256:<hex>`` integrity digest excluding ``receipt_sig``.

    Detects accidental edits, hand-typed text receipts, and stale/mismatched files;
    this is NOT a cryptographic secret against deliberate forgery by the same local user.
    """
    payload = {k: v for k, v in doc.items() if k != "receipt_sig"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json_dict(path: str) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def is_signed_receipt_candidate(path: str) -> bool:
    """Return True when ``path`` looks like a JSON/signed probe receipt."""
    if not path:
        return False
    if str(path).lower().endswith(".json"):
        return True
    doc = _load_json_dict(path)
    return isinstance(doc, dict) and doc.get("schema") == SCHEMA


def verify_receipt_signature(doc: Any, *, script_path: str | None = None) -> tuple[bool, list[str]]:
    """Verify schema, required fields, SHA-256 signature, script hash, and numeric consistency."""
    problems: list[str] = []
    if not isinstance(doc, dict):
        return False, ["receipt payload must be a JSON object"]
    if doc.get("schema") != SCHEMA:
        problems.append(f"schema mismatch: expected {SCHEMA!r}, got {doc.get('schema')!r}")
    req = _REQUIRED_KEYS + (("script_sha256",) if script_path else ())
    missing = [k for k in req if k not in doc or doc.get(k) is None]
    if missing:
        problems.append(f"missing required receipt field(s): {', '.join(missing)}")
    bad_nums = [k for k in _NUMERIC_KEYS if k in doc and doc.get(k) is not None and not _is_num(doc[k])]
    if bad_nums:
        problems.append(f"inconsistent non-numeric field(s): {', '.join(bad_nums)}")
    if doc.get("in_pack_dead_zone") is not None and not isinstance(doc["in_pack_dead_zone"], bool):
        problems.append("inconsistent field in_pack_dead_zone: expected boolean")
    zsm = doc.get("zero_sync_mode")
    if zsm is not None and (isinstance(zsm, bool) or type(zsm) is not int or zsm != 2):
        problems.append(f"zero_sync_mode must be integer 2 (ZERO_SYNC_DISABLED), got {zsm!r}")

    sig = doc.get("receipt_sig")
    if not isinstance(sig, str) or not sig.strip():
        problems.append("receipt signature missing or empty")
    elif not sig.isascii():
        problems.append("receipt signature contains non-ASCII characters")
    elif not hmac.compare_digest(sig.strip(), sign_receipt(doc)):
        problems.append("receipt signature mismatch (tampered or unsigned payload)")

    if script_path:
        rec_sha = doc.get("script_sha256")
        if not isinstance(rec_sha, str) or not _HEX64_RE.match(rec_sha.strip()):
            problems.append("script_sha256 must be a 64-character hex digest")
        elif os.path.isfile(script_path):
            actual_sha = _sha256_file(script_path)
            if not hmac.compare_digest(rec_sha.strip().lower(), actual_sha.lower()):
                problems.append(f"script_sha256 mismatch: receipt={rec_sha[:12]}.. disk={actual_sha[:12]}..")

    if not bad_nums and not missing:
        step_ms, cuda_ms, cuda_ratio = float(doc["step_wall_ms"]), float(doc["cuda_kernel_ms"]), float(doc["cuda_over_wall"])
        cpu_gap = float(doc["cpu_dispatch_gap"])
        pin_raw = doc["h2d_pin_alloc_count"]
        vram_pk, slot_u, vram_fr = float(doc["vram_peak_gib"]), float(doc["slot_usable_gib"]), float(doc["vram_frac"])
        if step_ms <= 0.0 or cuda_ms < 0.0:
            problems.append(f"invalid timing values: step_wall_ms={step_ms}, cuda_kernel_ms={cuda_ms}")
        elif abs(cuda_ratio - (cuda_ms / step_ms)) > _NUMERIC_TOL:
            problems.append(f"inconsistent cuda_over_wall={cuda_ratio:.4f} vs {cuda_ms / step_ms:.4f}")
        exp_gap = max(0.0, 1.0 - min(1.0, cuda_ratio))
        if not (0.0 <= cpu_gap <= 1.0):
            problems.append(f"invalid cpu_dispatch_gap={cpu_gap:.4f}: must be in [0.0, 1.0]")
        elif abs(cpu_gap - exp_gap) > _NUMERIC_TOL:
            problems.append(f"inconsistent cpu_dispatch_gap={cpu_gap:.4f} vs {exp_gap:.4f}")
        if float(pin_raw) < 0.0 or float(pin_raw) != int(float(pin_raw)):
            problems.append(f"invalid h2d_pin_alloc_count={pin_raw!r}: must be a non-negative integer")
        if vram_pk < 0.0 or slot_u < 0.0:
            problems.append(f"invalid vram values: vram_peak_gib={vram_pk}, slot_usable_gib={slot_u}")
        elif slot_u > 0.0 and abs(vram_fr - (vram_pk / slot_u)) > _NUMERIC_TOL:
            problems.append(f"inconsistent vram_frac={vram_fr:.4f} vs {vram_pk / slot_u:.4f}")

    return not problems, problems


def is_valid_two_slot_evidence(ev: Any) -> tuple[bool, str]:
    """Validate structured two-slot packing failure evidence for the 45%-70% VRAM dead zone."""
    if not isinstance(ev, dict) or not ev:
        return False, "two_slot_evidence must be a non-empty JSON object"
    outcome = ev.get("outcome")
    if outcome == "oom":
        has_gib = _is_num(ev.get("oom_gib")) and float(ev["oom_gib"]) > 0.0
        has_att = isinstance(ev.get("attempt_id"), str) and bool(ev["attempt_id"].strip())
        has_sha = isinstance(ev.get("log_sha256"), str) and bool(ev["log_sha256"].strip())
        has_note = isinstance(ev.get("note"), str) and len(ev["note"].strip()) >= 8
        if not (has_gib or has_att or has_sha or has_note):
            return False, "oom evidence requires oom_gib > 0, non-empty attempt_id/log_sha256, or note >= 8 chars"
        return True, "oom"
    if outcome != "throughput_degraded":
        return False, f"invalid two_slot_evidence outcome={outcome!r} (expected 'oom' or 'throughput_degraded')"
    s_ms, d_ms = ev.get("single_step_ms"), ev.get("dual_step_ms")
    if not (_is_num(s_ms) and _is_num(d_ms)) or float(s_ms) <= 0.0 or float(d_ms) <= 0.0:
        return False, "throughput_degraded requires positive finite single_step_ms and dual_step_ms"
    exp_ratio = (2.0 * float(s_ms)) / float(d_ms)
    if exp_ratio >= MAX_TWO_SLOT_RATIO:
        return False, f"step-time throughput ratio {exp_ratio:.3f} >= {MAX_TWO_SLOT_RATIO:.2f}"
    ratio = ev.get("throughput_ratio")
    if ratio is not None:
        if not _is_num(ratio):
            return False, "throughput_ratio must be numeric when provided"
        r_val = float(ratio)
        if abs(r_val - exp_ratio) > _RATIO_TOL:
            return False, f"throughput_ratio={r_val:.3f} inconsistent with 2*single_step_ms/dual_step_ms={exp_ratio:.3f}"
    return True, f"throughput_degraded:{exp_ratio:.3f}"


def _result(ok: bool, verdict: str, problems=(), warnings=(), codes=(), metrics=None) -> dict[str, Any]:
    return {
        "ok": bool(ok), "verdict": verdict, "problems": list(problems),
        "warnings": list(warnings), "codes": list(dict.fromkeys(codes)), "metrics": dict(metrics or {}),
    }


def _classify_sig_codes(sig_problems: list[str]) -> list[str]:
    codes = []
    for msg in sig_problems:
        low = msg.lower()
        if "script_sha256" in low:
            codes.append("SCRIPT_SHA_MISMATCH")
        elif "zero_sync_disabled" in low:
            codes.append("ZERO_SYNC_DISABLED")
        elif "signature" in low:
            codes.append("RECEIPT_INVALID_SIG")
        else:
            codes.append("RECEIPT_INCONSISTENT")
    return codes or ["RECEIPT_INVALID_SIG"]


def check_probe_receipt(
    receipt_path: str | None, *, script_path: str | None = None, est_h: float | None = None,
    batch_count: int = 1, gpu_count: int = 1, pack_exempt: str | None = None,
    slot_gib: float | None = None, require_signed: bool = True,
) -> dict[str, Any]:
    """Evaluate a probe receipt against signature, utilization, pinning, and dead-zone gates."""
    try:
        est_val = float(est_h) if est_h is not None else None
        if est_val is not None and not math.isfinite(est_val):
            est_val = None
    except (TypeError, ValueError):
        est_val = None
    batch_n, gpu_n = max(1, int(batch_count or 1)), max(1, int(gpu_count or 1))
    path_s = str(receipt_path).strip() if receipt_path else ""
    loaded_doc = _load_json_dict(path_s) if (path_s and os.path.isfile(path_s)) else None
    is_signed_json = isinstance(loaded_doc, dict) and loaded_doc.get("schema") == SCHEMA

    if gpu_n == 1 and batch_n == 1 and est_val is not None and 0.0 < est_val < FAST_PROBE_MAX_H and not is_signed_json:
        return _result(
            True, "EXEMPT_FAST_PROBE",
            warnings=[f"fast probe exemption applied (est_h={est_val:.4f}h < {FAST_PROBE_MAX_H:.4f}h, single GPU, batch_count=1)"],
            metrics={"est_h": est_val, "batch_count": batch_n, "gpu_count": gpu_n},
        )

    must_have = bool(require_signed and ((est_val is not None and est_val >= GATE_MIN_EST_H) or batch_n >= 2))
    if not path_s:
        if must_have:
            return _result(
                False, "REJECT", codes=["RECEIPT_MISSING"],
                problems=[
                    f"signed Kineto probe receipt missing (est_h={est_val}, batch_count={batch_n}; "
                    f"required when est_h>={GATE_MIN_EST_H:g}h or batch_count>=2): "
                    f"attach `# perf_receipt=<path.json>` from train_runner.run_perf_probe(), "
                    f"or submit a short 90s probe with `# perf_probe=1`"
                ],
            )
        return _result(True, "NOT_REQUIRED", warnings=["no probe receipt supplied for short single-job run"],
                       metrics={"est_h": est_val, "batch_count": batch_n, "gpu_count": gpu_n})
    if not os.path.isfile(path_s):
        return _result(False, "REJECT", codes=["RECEIPT_MISSING"], problems=[f"probe receipt file does not exist: {path_s}"])

    sig_raw = loaded_doc.get("receipt_sig") if isinstance(loaded_doc, dict) else None
    if not is_signed_json or not isinstance(sig_raw, str) or not sig_raw.strip():
        return _result(
            False, "REJECT", codes=["RECEIPT_UNSIGNED_OR_MANUAL"],
            problems=[f"receipt {path_s} is manual/unsigned (expected JSON with schema={SCHEMA!r} and non-empty receipt_sig)"],
        )

    sig_ok, sig_probs = verify_receipt_signature(loaded_doc, script_path=script_path)
    if not sig_ok:
        return _result(False, "REJECT", problems=sig_probs, codes=_classify_sig_codes(sig_probs))

    problems, codes = [], []
    verdict_raw = loaded_doc.get("verdict")
    if verdict_raw is not None and str(verdict_raw).strip().upper() != "PASS":
        codes.append("RECEIPT_PROBE_FAILED")
        problems.append(f"probe receipt verdict={verdict_raw!r} != 'PASS'")
    cow, gap = float(loaded_doc["cuda_over_wall"]), float(loaded_doc["cpu_dispatch_gap"])
    pin_alloc, vram_pk = float(loaded_doc["h2d_pin_alloc_count"]), float(loaded_doc["vram_peak_gib"])
    eff_slot = float(slot_gib) if (_is_num(slot_gib) and float(slot_gib) > 0.0) else float(loaded_doc["slot_usable_gib"])
    frac = (vram_pk / eff_slot) if eff_slot > 0.0 else float(loaded_doc["vram_frac"])
    in_dz = (DEAD_ZONE[0] <= frac <= DEAD_ZONE[1]) or bool(loaded_doc.get("in_pack_dead_zone"))

    if cow < MIN_CUDA_OVER_WALL:
        codes.append("CUDA_UTIL_LOW")
        problems.append(f"cuda_over_wall={cow:.3f} < {MIN_CUDA_OVER_WALL:.2f}")
    if gap > MAX_CPU_DISPATCH_GAP:
        codes.append("CPU_DISPATCH_GAP")
        problems.append(f"cpu_dispatch_gap={gap:.3f} > {MAX_CPU_DISPATCH_GAP:.2f}")
    if pin_alloc != 0.0:
        codes.append("DYNAMIC_PIN_ALLOC")
        problems.append(f"h2d_pin_alloc_count={loaded_doc['h2d_pin_alloc_count']} != 0")

    ev_reason = ""
    if in_dz:
        ev_ok, ev_reason = is_valid_two_slot_evidence(loaded_doc.get("two_slot_evidence"))
        if not ev_ok:
            codes.append("PACK_DEAD_ZONE_UNPROVEN")
            ex_note = f"; free-text pack_exempt={pack_exempt!r} is rejected" if (pack_exempt and str(pack_exempt).strip()) else ""
            problems.append(
                f"vram_frac={frac:.3f} is in packing dead zone [{DEAD_ZONE[0]:.2f}, {DEAD_ZONE[1]:.2f}] "
                f"without valid two_slot_evidence ({ev_reason}){ex_note}"
            )

    metrics = {
        "cuda_over_wall": round(cow, 4), "cpu_dispatch_gap": round(gap, 4),
        "h2d_pin_alloc_count": loaded_doc["h2d_pin_alloc_count"], "vram_peak_gib": round(vram_pk, 4),
        "slot_usable_gib": round(eff_slot, 4), "vram_frac": round(frac, 4),
        "in_pack_dead_zone": in_dz, "two_slot_evidence_reason": ev_reason,
    }
    return _result(not problems, "PASS" if not problems else "REJECT", problems=problems, codes=codes, metrics=metrics)
