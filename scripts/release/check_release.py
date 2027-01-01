#!/usr/bin/env python3
"""Checks whether the repository can be released.

  1. `x_sched/__init__.py`, the top of CHANGELOG.md and the built files have the same version.
  2. The wheel has every file of the package `x_sched`, and neither archive has tests in the wheel, caches or private files.
  3. No secrets, private paths or private addresses (scripts/scan_hygiene.py, with an optional --denylist).
  4. Chinese, Japanese and Korean characters only in files that are translations.
  5. `x_sched/kernel/agent.py` is built from `x_sched/agent_src/`.

Building needs `python -m pip install build wheel setuptools`. Exit code 0 if all checks pass, else 1.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", "dist", "build", ".venv", "venv"}
BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".woff", ".woff2", ".pyc", ".pyo",
    ".ico", ".sqlite", ".db", ".gz", ".tar", ".zip", ".whl", ".pdf", ".ttf", ".otf",
}

ALLOWED_CJK_FILES = {
    "README.zh.md",
    "x_sched/panel/i18n.json",
    "x_sched/panel/static/i18n-runtime.js",
}

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]")

PRIVATE = (
    re.compile(r"(^|/)\.(private|repo|x_sched|git)/"),
    re.compile(r"(^|/)(HANDOFF|results)\.md$"),
    re.compile(r"(^|/)\.env($|\.)"),
    re.compile(r"\.(key|pem|db|sqlite|bundle)$", re.IGNORECASE),
    re.compile(r"denylist", re.IGNORECASE),
)
CACHE = re.compile(r"(^|/)__pycache__/|\.py[co]$", re.IGNORECASE)


def _read_init_version(root: Path) -> str:
    init_path = root / "x_sched" / "__init__.py"
    if not init_path.is_file():
        raise ValueError(f"Missing {init_path}")
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    raise ValueError(f"Could not find string __version__ in {init_path}")


def _base_release_version(version: str) -> tuple[str, bool]:
    """Return (base_version, is_prerelease_or_dev)."""
    m = re.match(r"^(\d+\.\d+\.\d+)(.*)$", version.strip())
    if not m:
        return version.strip(), True
    base, suffix = m.group(1), m.group(2)
    is_pre = bool(suffix and re.match(r"^(\.?dev|a|b|rc|\.post)", suffix))
    return base, is_pre


def check_version_consistency(root: Path) -> dict:
    errors: list[str] = []
    details: dict = {}

    try:
        init_ver = _read_init_version(root)
        details["init_version"] = init_ver
    except ValueError as exc:
        return {"ok": False, "errors": [str(exc)], "details": details}

    changelog_path = root / "CHANGELOG.md"
    if not changelog_path.is_file():
        errors.append("Missing CHANGELOG.md")
    else:
        top_heading = None
        for line in changelog_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                top_heading = line.strip()
                break
        details["changelog_top"] = top_heading
        if not top_heading:
            errors.append("CHANGELOG.md has no level-2 release heading (e.g. '## [3.0.0] - Unreleased')")
        else:
            base_ver, is_pre = _base_release_version(init_ver)
            has_ver = (init_ver in top_heading) or (base_ver in top_heading)
            if not has_ver:
                errors.append(
                    f"Top CHANGELOG.md heading {top_heading!r} does not reference "
                    f"version {init_ver!r} (or base {base_ver!r})"
                )
            if not is_pre and "unreleased" in top_heading.lower():
                errors.append(
                    f"Final release version {init_ver!r} cannot have an Unreleased top CHANGELOG heading: {top_heading!r}"
                )

    return {"ok": not errors, "errors": errors, "details": details}


def build_distributions(root: Path, dist_dir: Path) -> dict:
    """Build the wheel and the sdist. With setuptools at hand this needs no network."""
    if importlib.util.find_spec("build") is None:
        return {"ok": False, "method": "none", "errors": ["`build` is not installed: run `python -m pip install build wheel setuptools`"]}
    flags = ["--no-isolation"] if importlib.util.find_spec("setuptools") else []
    method = " ".join(["python -m build", *flags])
    proc = subprocess.run([sys.executable, "-m", "build", *flags, "--outdir", str(dist_dir)], cwd=str(root), capture_output=True, text=True)
    errors = [f"`{method}` failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}"] if proc.returncode else []
    return {"ok": not errors, "method": method, "errors": errors}


def _extract_metadata_version(metadata_text: str) -> str | None:
    for line in metadata_text.splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return None


def package_files(root: Path) -> set[str]:
    """Every file below x_sched/, apart from caches. All of them belong in the wheel: a file that is not meant for users belongs elsewhere."""
    return {rel for path in (root / "x_sched").rglob("*") if path.is_file() and path.name != ".DS_Store" and not CACHE.search(rel := path.relative_to(root).as_posix())}


def check_distributions(root: Path, dist_dir: Path, expected_version: str | None) -> dict:
    errors: list[str] = []
    wheels, sdists = sorted(dist_dir.glob("*.whl")), sorted(dist_dir.glob("*.tar.gz"))
    details: dict = {"wheels": [w.name for w in wheels], "sdists": [s.name for s in sdists]}
    if not wheels or not sdists:
        return {"ok": False, "errors": [f"{dist_dir} has no {'wheel' if not wheels else 'sdist'}"], "details": details}

    def check(name: str, members: list[str], metadata: str, forbidden) -> None:
        details[f"{name}_file_count"] = len(members)
        if (found := _extract_metadata_version(metadata)) != expected_version:
            errors.append(f"The {name} has version {found!r}, x_sched/__init__.py has {expected_version!r}")
        if wrong := [m for m in members if forbidden(m)]:
            errors.append(f"The {name} contains files that do not belong there: {wrong[:10]}")

    with zipfile.ZipFile(wheels[-1]) as zf:
        members = zf.namelist()
        meta = next((m for m in members if m.endswith(".dist-info/METADATA")), None)
        check("wheel", members, zf.read(meta).decode("utf-8", errors="replace") if meta else "",
              lambda m: not re.match(r"x_sched/|[^/]+\.dist-info/", m) or CACHE.search(m) or any(p.search(m) for p in PRIVATE))
        if missing := sorted(package_files(root) - set(members)):
            errors.append(f"The wheel lacks files of the package: {missing[:10]}. See package-data in pyproject.toml")
    with tarfile.open(sdists[-1], "r:gz") as tf:
        members = tf.getnames()
        meta = next((m for m in members if m.count("/") == 1 and m.endswith("/PKG-INFO")), None)
        text = tf.extractfile(meta).read().decode("utf-8", errors="replace") if meta else ""
        check("sdist", members, text, lambda m: any(p.search(m) for p in PRIVATE))
    return {"ok": not errors, "errors": errors, "details": details}


def check_agent_bundle(root: Path) -> dict:
    builder_path = root / "scripts" / "build_agent.py"
    if not builder_path.is_file():
        return {"ok": False, "errors": [f"Missing agent bundle builder: {builder_path}"]}
    spec = importlib.util.spec_from_file_location("build_agent", builder_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        ok, msg = mod.check_agent_bundle(root)
    except Exception as exc:
        return {"ok": False, "errors": [f"Agent bundle check failed: {exc!r}"]}
    return {"ok": ok, "errors": [] if ok else [msg], "details": {"message": msg}}


def check_hygiene(root: Path, denylist: Path | None) -> dict:
    scanner_path = root / "scripts" / "scan_hygiene.py"
    if not scanner_path.is_file():
        return {"ok": False, "errors": [f"Missing hygiene scanner: {scanner_path}"], "files": 0, "hits": []}
    spec = importlib.util.spec_from_file_location("scan_hygiene", scanner_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files, hits = mod.scan(root, denylist)
    errors = [f"Hygiene scan found {len(hits)} violation(s)"] if hits else []
    return {"ok": not hits, "errors": errors, "files": files, "hits": hits}


def check_cjk(root: Path, extra_allow: set[str] | None = None) -> dict:
    allowed = set(ALLOWED_CJK_FILES) | (extra_allow or set())
    violations: list[dict] = []
    scanned = 0

    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() in BINARY_EXTS:
            continue
        rel = path.relative_to(root).as_posix()
        scanned += 1
        if rel in allowed or rel.endswith(".zh.md"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hit_lines: list[int] = []
        char_count = 0
        for lineno, line in enumerate(text.splitlines(), 1):
            found = CJK_RE.findall(line)
            if found:
                hit_lines.append(lineno)
                char_count += len(found)
        if hit_lines:
            violations.append({
                "file": rel,
                "lines_with_cjk": len(hit_lines),
                "cjk_chars": char_count,
                "sample_lines": hit_lines[:8],
            })

    errors = [
        f"CJK characters found outside allowed i18n files in {len(violations)} file(s)"
    ] if violations else []
    return {
        "ok": not violations,
        "errors": errors,
        "scanned_files": scanned,
        "allowed_i18n": sorted(allowed),
        "violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Check whether the repository can be released")
    ap.add_argument("root", nargs="?", type=Path, default=default_root, help="Repository root to verify")
    ap.add_argument("--denylist", type=Path, default=None, help="Optional private regex denylist JSON path")
    ap.add_argument("--dist-dir", type=Path, default=None, help="Directory for built distributions (default: temp dir)")
    ap.add_argument("--skip-build", action="store_true", help="Inspect existing distributions in --dist-dir without building")
    ap.add_argument("--allow-cjk", action="append", default=[], help="Additional relative file path allowed to contain CJK")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary only")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    if args.skip_build and args.dist_dir is None:
        ap.error("--skip-build requires --dist-dir")

    version_res = check_version_consistency(root)
    expected_ver = version_res.get("details", {}).get("init_version")

    tmp_ctx = None
    if args.dist_dir is not None:
        dist_dir = args.dist_dir.resolve()
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="xsched-release-dist-")
        dist_dir = Path(tmp_ctx.name)

    try:
        if args.skip_build:
            build_res = {"ok": True, "method": "skipped", "errors": []}
        else:
            build_res = build_distributions(root, dist_dir)

        dist_res = (
            check_distributions(root, dist_dir, expected_ver)
            if build_res["ok"]
            else {"ok": False, "errors": ["The build failed, so there is nothing to look at"], "details": {}}
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    hygiene_res = check_hygiene(root, args.denylist)
    cjk_res = check_cjk(root, set(args.allow_cjk))
    agent_bundle_res = check_agent_bundle(root)

    checks = {
        "version_consistency": version_res,
        "agent_bundle": agent_bundle_res,
        "build_dist": build_res,
        "wheel_contents": dist_res,
        "hygiene_scan": hygiene_res,
        "cjk_scan": cjk_res,
    }
    overall_ok = all(c["ok"] for c in checks.values())
    report = {"ok": overall_ok, "root": str(root), "checks": checks}

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"x-sched release check: {'PASS' if overall_ok else 'FAIL'} ({root})")
        for name, res in checks.items():
            status = "PASS" if res["ok"] else "FAIL"
            print(f"  [{status}] {name}")
            for err in res.get("errors", []):
                print(f"         error: {err}")
            if name == "hygiene_scan" and res.get("hits"):
                for h in res["hits"][:15]:
                    print(f"         hit: {h['file']}:{h['line']} ({h['rule']})")
            if name == "cjk_scan" and res.get("violations"):
                for v in res["violations"]:
                    print(
                        f"         cjk: {v['file']} "
                        f"({v['lines_with_cjk']} lines, {v['cjk_chars']} chars, sample lines {v['sample_lines']})"
                    )
        print(json.dumps({
            "ok": overall_ok,
            "version": expected_ver,
            "build_method": build_res.get("method"),
            "hygiene_hits": len(hygiene_res.get("hits", [])),
            "cjk_violation_files": [v["file"] for v in cjk_res.get("violations", [])],
        }, indent=2))

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
