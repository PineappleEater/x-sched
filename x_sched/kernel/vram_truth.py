"""Single-source VRAM dispatch/preflight truth and hot data-bundle bloat audit (pure stdlib)."""
from __future__ import annotations

import fnmatch
import json
import os
from typing import Any

GIB = float(1024 ** 3)
DEFAULT_SUSPICIOUS_PATTERNS = ("*_s36_u8.npy", "*.log", "*.pt.bak")


def effective_vram_gib(
    declared_vram: float | None,
    calib_vram: float | None = None,
    slot_headroom_gib: float | None = None,
    *,
    safety_margin_gib: float = 1.0,
) -> float:
    """Compute agent dispatch gpu_gib without inflating past the target slot's headroom.

    Preserves up to a 25% buffer above calibrated VRAM (capped at declared_vram) when
    headroom permits, and clamps cleanly down to max(calib_vram, headroom - margin) on
    tight slots so dispatch never loops on stale declared requests.
    """
    decl = float(declared_vram or 0.0)
    cal = decl if calib_vram is None else float(calib_vram or 0.0)
    if cal <= 0.0 or decl <= 0.0 or cal >= decl:
        return round(max(0.0, cal), 3)
    target = min(decl, cal * 1.25)
    if slot_headroom_gib is None:
        return round(target, 3)
    room = float(slot_headroom_gib) - max(0.0, float(safety_margin_gib))
    return round(min(target, max(cal, room)), 3)


def preflight_vram_fits(
    dispatch_vram_gib: float | None,
    declared_vram_gib: float | None,
    slot_free_gib: float | None,
    *,
    safety_margin_gib: float = 1.0,
) -> tuple[bool, float, str]:
    """Canonical Hub/Agent preflight VRAM check.

    Always evaluates the clamped dispatch value when positive. Both ``None`` and
    ``<= 0.0`` indicate uncalibrated/unset dispatch VRAM (matching Hub/Agent wire
    convention, where ``gpu_gib=0.0`` omits a calibrated clamp) and fall back to
    ``declared_vram_gib``; note that ``effective_vram_gib(decl, 0.0)`` treats
    ``calib_vram=0.0`` as zero calibrated VRAM rather than unset.
    """
    disp_unset = dispatch_vram_gib is None or float(dispatch_vram_gib) <= 0.0
    decl = 0.0 if declared_vram_gib is None else float(declared_vram_gib)
    check_gib = round(max(0.0, decl) if disp_unset else float(dispatch_vram_gib), 3)
    if check_gib <= 0.0:
        return True, 0.0, "cpu_or_zero_vram"
    if slot_free_gib is None:
        return True, check_gib, "slot_free_unknown"
    free = float(slot_free_gib)
    if check_gib > free + 1e-6:
        return False, check_gib, f"insufficient_vram: need={check_gib:g}G > free={free:g}G"
    margin = max(0.0, float(safety_margin_gib))
    if check_gib > free - margin + 1e-6:
        return True, check_gib, f"ok_tight_margin: need={check_gib:g}G <= free={free:g}G (margin={margin:g}G)"
    return True, check_gib, f"ok: need={check_gib:g}G <= free={free:g}G"


def _collect_bundle_entries(path: str) -> list[tuple[str, int]]:
    if os.path.isdir(path):
        root = os.path.abspath(path)
        entries: list[tuple[str, int]] = []
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                full = os.path.join(dirpath, fname)
                if os.path.islink(full):
                    continue
                try:
                    size = os.path.getsize(full)
                except OSError:
                    continue
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                entries.append((rel, int(size)))
        return entries

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    raw_files = data.get("files") if isinstance(data, dict) else data
    if not isinstance(raw_files, list):
        raise ValueError("manifest JSON must be a list or an object with a 'files' list")
    entries = []
    for item in raw_files:
        if not isinstance(item, dict):
            continue
        rel = str(item.get("path") or "").replace("\\", "/")
        size = int(item.get("size_bytes") or 0)
        if rel:
            entries.append((rel, max(0, size)))
    return entries


def audit_data_bundle(
    path: str,
    *,
    max_hot_gib: float = 10.0,
    suspicious_patterns: tuple[str, ...] = DEFAULT_SUSPICIOUS_PATTERNS,
) -> dict[str, Any]:
    """Inspect a data directory or manifest JSON for oversized monoliths and staging bloat."""
    if not path or not os.path.exists(path):
        return {
            "ok": False,
            "total_gib": 0.0,
            "bloat_findings": [{"kind": "bundle_missing", "path": str(path or ""), "detail": "bundle path does not exist"}],
            "largest_files": [],
            "split_advice": "Verify bundle path or manifest location before staging.",
        }

    entries = _collect_bundle_entries(path)
    entries.sort(key=lambda pair: (-pair[1], pair[0]))
    total_bytes = sum(sz for _, sz in entries)
    total_gib = round(total_bytes / GIB, 4)

    bloat_findings: list[dict[str, Any]] = []
    if total_gib > float(max_hot_gib):
        bloat_findings.append({
            "kind": "monolith_bundle",
            "total_gib": total_gib,
            "max_hot_gib": float(max_hot_gib),
            "detail": f"bundle total {total_gib:.2f} GiB exceeds hot limit {float(max_hot_gib):.2f} GiB",
        })

    for rel, sz in entries:
        base = os.path.basename(rel)
        matched = [pat for pat in suspicious_patterns if fnmatch.fnmatch(base, pat) or fnmatch.fnmatch(rel, pat)]
        if matched:
            bloat_findings.append({
                "kind": "suspicious_file",
                "path": rel,
                "size_bytes": sz,
                "size_gib": round(sz / GIB, 4),
                "patterns": matched,
                "detail": f"matches bloat pattern(s): {', '.join(matched)}",
            })

    largest_files = [
        {"path": rel, "size_bytes": sz, "size_gib": round(sz / GIB, 4)}
        for rel, sz in entries[:10]
    ]

    if not bloat_findings:
        split_advice = ""
    else:
        tips: list[str] = []
        if total_gib > float(max_hot_gib):
            tips.append(
                f"Split monolith ({total_gib:.2f} GiB > {float(max_hot_gib):.2f} GiB) into cold archive "
                "plus <=2 GiB hot shards referenced by dataset tag."
            )
        if any(f["kind"] == "suspicious_file" for f in bloat_findings):
            tips.append("Exclude logs, backup checkpoints, and uncompressed raw arrays from hot staging bundles.")
        split_advice = " ".join(tips)

    return {
        "ok": not bloat_findings,
        "total_gib": total_gib,
        "bloat_findings": bloat_findings,
        "largest_files": largest_files,
        "split_advice": split_advice,
    }
