"""Cross-node artifact & fold/shard output completeness verification.

Prevents silent partial aggregation when a job is marked `done` but cross-node
sync missed shards, truncated files, or corrupted payloads. Pure stdlib.
"""
from __future__ import annotations

import datetime
import glob
import hashlib
import json
import os
from typing import Any, Iterable, Mapping


def _norm_rel(rel: str) -> str:
    return rel.replace("\\", "/").lstrip("./")


def sha256_file(path: str, *, chunk_bytes: int = 1 << 20) -> str:
    """Stream SHA-256 hex digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _discover_rels(root_dir: str, patterns: Iterable[str] | None = None, *, exclude_names: set[str] | None = None) -> list[str]:
    root = os.path.abspath(root_dir)
    excl = exclude_names or set()
    rels: set[str] = set()
    if patterns:
        for pat in patterns:
            for hit in glob.glob(os.path.join(root, pat), recursive=True):
                if os.path.isfile(hit):
                    rel = _norm_rel(os.path.relpath(hit, root))
                    if os.path.basename(rel) not in excl:
                        rels.add(rel)
    else:
        for cur, _dirs, files in os.walk(root):
            for fn in files:
                if fn in excl or ".tmp." in fn:
                    continue
                rel = _norm_rel(os.path.relpath(os.path.join(cur, fn), root))
                rels.add(rel)
    return sorted(rels)


def build_manifest(
    root_dir: str,
    rel_paths: Iterable[str] | None = None,
    *,
    patterns: Iterable[str] | None = None,
    compute_sha: bool = True,
    exclude_names: Iterable[str] = ("manifest.json",),
) -> dict[str, Any]:
    """Build a deterministic size (+ optional SHA-256) manifest for files under `root_dir`."""
    root = os.path.abspath(root_dir)
    if rel_paths is not None:
        rels = sorted({_norm_rel(r) for r in rel_paths})
    else:
        rels = _discover_rels(root, patterns=patterns, exclude_names=set(exclude_names))

    files: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for rel in rels:
        abs_p = os.path.join(root, rel)
        if not os.path.isfile(abs_p):
            raise FileNotFoundError(f"Cannot build manifest: missing file {rel!r} under {root}")
        sz = os.path.getsize(abs_p)
        total_bytes += sz
        meta: dict[str, Any] = {"bytes": int(sz)}
        if compute_sha:
            meta["sha256"] = sha256_file(abs_p)
        files[rel] = meta

    return {
        "version": 1,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_files": len(files),
        "total_bytes": int(total_bytes),
        "files": files,
    }


def write_manifest(
    root_dir: str,
    out_path: str,
    rel_paths: Iterable[str] | None = None,
    *,
    patterns: Iterable[str] | None = None,
    compute_sha: bool = True,
) -> dict[str, Any]:
    """Build and atomically write a JSON manifest to `out_path`."""
    excl = {"manifest.json", os.path.basename(out_path)}
    doc = build_manifest(root_dir, rel_paths=rel_paths, patterns=patterns, compute_sha=compute_sha, exclude_names=excl)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{out_path}.tmp.{os.getpid()}"
    raw = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(raw)
        os.replace(tmp, out_path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise
    return doc


def verify_manifest(
    root_dir: str,
    manifest_or_path: Mapping[str, Any] | str,
    *,
    check_sha: bool = True,
    min_bytes: int = 1,
    check_extra: bool = False,
) -> dict[str, Any]:
    """Verify files under `root_dir` against a manifest dict or JSON file path."""
    root = os.path.abspath(root_dir)
    if isinstance(manifest_or_path, str):
        with open(manifest_or_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        manifest_name = os.path.basename(manifest_or_path)
    else:
        manifest = dict(manifest_or_path)
        manifest_name = "manifest.json"

    expected_files = manifest.get("files") or {}
    missing: list[str] = []
    empty_or_small: list[str] = []
    size_mismatch: list[dict[str, Any]] = []
    sha_mismatch: list[dict[str, Any]] = []
    present = 0

    for raw_rel, spec in sorted(expected_files.items()):
        rel = _norm_rel(raw_rel)
        abs_p = os.path.join(root, rel)
        if not os.path.isfile(abs_p):
            missing.append(rel)
            continue
        present += 1
        actual_sz = os.path.getsize(abs_p)
        if actual_sz < int(min_bytes):
            empty_or_small.append(rel)
        exp_sz = spec.get("bytes")
        if exp_sz is not None and actual_sz != int(exp_sz):
            size_mismatch.append({"rel": rel, "expected": int(exp_sz), "actual": int(actual_sz)})
            continue
        if check_sha and spec.get("sha256"):
            actual_sha = sha256_file(abs_p)
            if actual_sha != spec["sha256"]:
                sha_mismatch.append({"rel": rel, "expected": spec["sha256"], "actual": actual_sha})

    extra: list[str] = []
    if check_extra:
        exp_set = {_norm_rel(k) for k in expected_files}
        on_disk = _discover_rels(root, exclude_names={manifest_name, "manifest.json"})
        extra = [r for r in on_disk if r not in exp_set]

    ok = not (missing or empty_or_small or size_mismatch or sha_mismatch or (check_extra and extra))
    return {
        "ok": ok,
        "expected": len(expected_files),
        "present": present,
        "missing": missing,
        "empty_or_small": empty_or_small,
        "size_mismatch": size_mismatch,
        "sha_mismatch": sha_mismatch,
        "extra": extra,
    }


def verify_expected_grid(
    root_dir: str,
    expected_rels: Iterable[str],
    *,
    min_bytes: int = 1,
    sha_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Quick pre-aggregation check that every expected fold/shard file exists and is non-empty."""
    root = os.path.abspath(root_dir)
    rels = sorted({_norm_rel(r) for r in expected_rels})
    missing: list[str] = []
    empty_or_small: list[str] = []
    sha_mismatch: list[dict[str, Any]] = []
    present = 0
    total_bytes = 0

    for rel in rels:
        abs_p = os.path.join(root, rel)
        if not os.path.isfile(abs_p):
            missing.append(rel)
            continue
        present += 1
        sz = os.path.getsize(abs_p)
        total_bytes += sz
        if sz < int(min_bytes):
            empty_or_small.append(rel)
            continue
        if sha_map and rel in sha_map:
            got = sha256_file(abs_p)
            if got != sha_map[rel]:
                sha_mismatch.append({"rel": rel, "expected": sha_map[rel], "actual": got})

    ok = not (missing or empty_or_small or sha_mismatch)
    return {
        "ok": ok,
        "expected": len(rels),
        "present": present,
        "total_bytes": int(total_bytes),
        "missing": missing,
        "empty_or_small": empty_or_small,
        "sha_mismatch": sha_mismatch,
    }


def assert_complete(report: Mapping[str, Any], *, context: str = "output verification") -> Mapping[str, Any]:
    """Raise a diagnostic RuntimeError if a manifest/grid verification report is incomplete."""
    if report.get("ok"):
        return report
    parts = [f"{context} FAILED (present={report.get('present', 0)}/{report.get('expected', 0)})"]
    for field in ("missing", "empty_or_small", "size_mismatch", "sha_mismatch", "extra"):
        vals = report.get(field) or []
        if vals:
            preview = ", ".join(str(v) for v in vals[:6])
            suffix = f" ... (+{len(vals) - 6} more)" if len(vals) > 6 else ""
            parts.append(f"{field}={len(vals)} [{preview}{suffix}]")
    raise RuntimeError("; ".join(parts))
