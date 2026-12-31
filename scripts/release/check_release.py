#!/usr/bin/env python3
"""Release readiness verifier for x-sched (offline, stdlib-only).

Checks performed:
  1. Version consistency across x_sched/__init__.py, pyproject.toml, CHANGELOG.md,
     and the built distribution metadata.
  2. Offline sdist + wheel build (uses `python -m build --no-isolation` when
     available, else `pip wheel . --no-deps --no-build-isolation`, with an offline
     setuptools `build_py` + `sdist` PEP 427 fallback when `wheel` is absent).
  3. Wheel & sdist content verification: panel static assets and bundled skills
     are included; tests, scripts, caches, and private files are excluded.
  4. Repository hygiene scan via scripts/scan_hygiene.py (with optional --denylist).
  5. CJK scan ensuring no CJK characters exist outside allowed i18n files.
  6. Standalone agent bundle parity via scripts/build_agent.py --check.

Exit 0 when all checks pass, 1 if any check fails.
"""
from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import warnings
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

REQUIRED_WHEEL_PATHS = [
    "x_sched/__init__.py",
    "x_sched/cli.py",
    "x_sched/kernel/agent.py",
    "x_sched/kernel/env_locks.py",
    "x_sched/kernel/hub.py",
    "x_sched/kernel/hub_breaker.py",
    "x_sched/kernel/hub_drive.py",
    "x_sched/kernel/solver.py",
    "x_sched/kernel/solver_plugins.py",
    "x_sched/providers/__init__.py",
    "x_sched/providers/base.py",
    "x_sched/providers/colab.py",
    "x_sched/providers/shell.py",
    "x_sched/sim/__init__.py",
    "x_sched/sim/engine.py",
    "x_sched/sim/cli.py",
    "x_sched/panel/i18n.json",
    "x_sched/panel/shapes.json",
    "x_sched/panel/static/index.html",
    "x_sched/panel/static/i18n-runtime.js",
    "x_sched/panel/static/core-page.css",
    "x_sched/panel/static/core-page.js",
    "x_sched/panel/static/favicon.svg",
    "x_sched/agent/SKILL.md",
    "x_sched/agent/AGENTS.md",
    "x_sched/agent/skills/x-sched/SKILL.md",
    "x_sched/agent/skills/x-sched-deploy/SKILL.md",
]

FORBIDDEN_WHEEL_PREFIXES = (
    "tests/",
    "scripts/",
    ".github/",
    ".private/",
    ".repo/",
    ".x_sched/",
    ".git/",
)

FORBIDDEN_ARCHIVE_PATTERNS = (
    re.compile(r"(^|/)tests/"),
    re.compile(r"(^|/)\.private/"),
    re.compile(r"(^|/)\.repo/"),
    re.compile(r"(^|/)\.x_sched/"),
    re.compile(r"(^|/)\.git/"),
    re.compile(r"(^|/)__pycache__/"),
    re.compile(r"(^|/)HANDOFF\.md$"),
    re.compile(r"(^|/)results\.md$"),
    re.compile(r"(^|/)\.env($|\.)"),
    re.compile(r"\.(?:key|pem|db|sqlite|bundle|pyc|pyo)$", re.IGNORECASE),
    re.compile(r"denylist", re.IGNORECASE),
)

FORBIDDEN_SDIST_PATTERNS = (
    re.compile(r"(^|/)\.private/"),
    re.compile(r"(^|/)\.repo/"),
    re.compile(r"(^|/)\.x_sched/"),
    re.compile(r"(^|/)\.git/"),
    re.compile(r"(^|/)HANDOFF\.md$"),
    re.compile(r"(^|/)results\.md$"),
    re.compile(r"(^|/)\.env($|\.)"),
    re.compile(r"\.(?:key|pem|db|sqlite|bundle)$", re.IGNORECASE),
    re.compile(r"denylist", re.IGNORECASE),
)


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


def _parse_pyproject(pyproject_path: Path) -> dict:
    raw = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+
        return tomllib.loads(raw)
    except ImportError:
        pass

    # Minimal fallback parser for Python 3.10 covering project.version, project.dynamic,
    # and [tool.setuptools.dynamic] version = {attr = "..."}.
    data: dict = {"project": {}, "tool": {"setuptools": {"dynamic": {}}}}
    section = ""
    for line in raw.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip()
            continue
        if section == "project":
            m_ver = re.match(r'^version\s*=\s*"([^"]+)"', stripped)
            if m_ver:
                data["project"]["version"] = m_ver.group(1)
            m_dyn = re.match(r"^dynamic\s*=\s*\[([^\]]*)\]", stripped)
            if m_dyn:
                data["project"]["dynamic"] = re.findall(r'"([^"]+)"', m_dyn.group(1))
        elif section == "tool.setuptools.dynamic":
            m_attr = re.match(r'^version\s*=\s*\{[^}]*attr\s*=\s*"([^"]+)"', stripped)
            if m_attr:
                data["tool"]["setuptools"]["dynamic"]["version"] = {"attr": m_attr.group(1)}
    return data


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

    pyproject_path = root / "pyproject.toml"
    if not pyproject_path.is_file():
        errors.append("Missing pyproject.toml")
    else:
        pp = _parse_pyproject(pyproject_path)
        proj = pp.get("project", {})
        static_ver = proj.get("version")
        dynamic = proj.get("dynamic", [])
        if static_ver is not None:
            details["pyproject_version"] = static_ver
            if static_ver != init_ver:
                errors.append(
                    f"Version mismatch: pyproject.toml has {static_ver!r}, "
                    f"x_sched/__init__.py has {init_ver!r}"
                )
        elif "version" in dynamic:
            attr = (
                pp.get("tool", {})
                .get("setuptools", {})
                .get("dynamic", {})
                .get("version", {})
                .get("attr")
            )
            details["pyproject_version"] = f"dynamic:{attr}"
            if attr != "x_sched.__version__":
                errors.append(
                    f"pyproject.toml declares dynamic version with unexpected attr {attr!r} "
                    f"(expected 'x_sched.__version__')"
                )
        else:
            errors.append("pyproject.toml defines neither static project.version nor dynamic=['version']")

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


def _setuptools_has_builtin_wheel() -> bool:
    try:
        import setuptools
        parts = tuple(int(p) for p in re.findall(r"\d+", setuptools.__version__)[:2])
        return parts >= (70, 1)
    except Exception:
        return False


def _wheel_build_available() -> bool:
    return (importlib.util.find_spec("wheel") is not None) or _setuptools_has_builtin_wheel()


def _record_entry(arcname: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(data)}"


def _build_offline_setuptools_fallback(root: Path, dist_dir: Path) -> tuple[list[Path], list[str]]:
    """Offline fallback when neither `build` nor `wheel` is installed on setuptools < 70.1.

    Uses setuptools' own pyproject.toml loader (`build_py`, `egg_info`, and `build_sdist`)
    so package discovery and package-data globs are evaluated identically to a standard build.
    """
    notes: list[str] = [
        "Packages `build` and `wheel` are not installed; used offline setuptools build_py + sdist fallback."
    ]
    artifacts: list[Path] = []
    orig_cwd = os.getcwd()
    egg_info_existed = (root / "x_sched.egg-info").exists()

    try:
        os.chdir(root)
        from setuptools import build_meta
        from setuptools.config import pyprojecttoml
        from setuptools.dist import Distribution

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sdist_name = build_meta.build_sdist(str(dist_dir))
            artifacts.append(dist_dir / sdist_name)

            with tempfile.TemporaryDirectory(prefix="xsched-whl-stage-") as stage_raw:
                stage = Path(stage_raw)
                build_lib = stage / "build_lib"
                egg_base = stage / "egg_base"
                build_lib.mkdir()
                egg_base.mkdir()

                dist = Distribution({"script_name": "setup.py"})
                pyprojecttoml.apply_configuration(dist, str(root / "pyproject.toml"))

                build_py = dist.get_command_obj("build_py")
                build_py.build_lib = str(build_lib)
                build_py.ensure_finalized()
                build_py.run()

                from setuptools.command.egg_info import egg_info as EggInfoCmd
                ei = EggInfoCmd(dist)
                ei.egg_base = str(egg_base)
                ei.ensure_finalized()
                ei.run()

                pkg_name = re.sub(r"[-_.]+", "_", dist.metadata.get_name())
                version = dist.metadata.get_version()
                dist_info_dir = f"{pkg_name}-{version}.dist-info"
                whl_path = dist_dir / f"{pkg_name}-{version}-py3-none-any.whl"

                egg_dir = Path(ei.egg_info).resolve()
                metadata_bytes = (egg_dir / "PKG-INFO").read_bytes()
                wheel_meta_bytes = (
                    "Wheel-Version: 1.0\n"
                    "Generator: x-sched check_release offline fallback\n"
                    "Root-Is-Purelib: true\n"
                    "Tag: py3-none-any\n"
                ).encode("utf-8")

                records: list[str] = []
                with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for src_file in sorted(build_lib.rglob("*")):
                        if not src_file.is_file():
                            continue
                        arcname = src_file.relative_to(build_lib).as_posix()
                        data = src_file.read_bytes()
                        zf.writestr(arcname, data)
                        records.append(_record_entry(arcname, data))

                    dist_files = [
                        (f"{dist_info_dir}/METADATA", metadata_bytes),
                        (f"{dist_info_dir}/WHEEL", wheel_meta_bytes),
                    ]
                    for extra in ("entry_points.txt", "top_level.txt"):
                        p = egg_dir / extra
                        if p.is_file():
                            dist_files.append((f"{dist_info_dir}/{extra}", p.read_bytes()))
                    license_file = root / "LICENSE"
                    if license_file.is_file():
                        dist_files.append((f"{dist_info_dir}/LICENSE", license_file.read_bytes()))

                    for arcname, data in dist_files:
                        zf.writestr(arcname, data)
                        records.append(_record_entry(arcname, data))

                    record_arc = f"{dist_info_dir}/RECORD"
                    records.append(f"{record_arc},,")
                    zf.writestr(record_arc, ("\n".join(records) + "\n").encode("utf-8"))

                artifacts.append(whl_path)
    finally:
        os.chdir(orig_cwd)
        if not egg_info_existed and (root / "x_sched.egg-info").exists():
            shutil.rmtree(root / "x_sched.egg-info", ignore_errors=True)

    return artifacts, notes


def build_distributions(root: Path, dist_dir: Path) -> dict:
    dist_dir.mkdir(parents=True, exist_ok=True)
    has_build = importlib.util.find_spec("build") is not None
    can_wheel = _wheel_build_available()
    notes: list[str] = []
    method = ""

    if has_build and can_wheel:
        method = "python -m build --no-isolation"
        proc = subprocess.run(
            [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(dist_dir)],
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return {
                "ok": False,
                "method": method,
                "errors": [f"`{method}` failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}"],
                "artifacts": [],
                "notes": notes,
            }
    elif can_wheel:
        method = "pip wheel --no-deps --no-build-isolation"
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "-w", str(dist_dir)],
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return {
                "ok": False,
                "method": method,
                "errors": [f"`{method}` failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}"],
                "artifacts": [],
                "notes": notes,
            }
        # Best-effort sdist alongside wheel when setuptools is present.
        if importlib.util.find_spec("setuptools") is not None:
            orig_cwd = os.getcwd()
            egg_existed = (root / "x_sched.egg-info").exists()
            try:
                os.chdir(root)
                from setuptools import build_meta
                build_meta.build_sdist(str(dist_dir))
            finally:
                os.chdir(orig_cwd)
                if not egg_existed and (root / "x_sched.egg-info").exists():
                    shutil.rmtree(root / "x_sched.egg-info", ignore_errors=True)
    elif importlib.util.find_spec("setuptools") is not None:
        method = "setuptools build_py + sdist (offline fallback)"
        try:
            _, notes = _build_offline_setuptools_fallback(root, dist_dir)
        except Exception as exc:
            return {
                "ok": False,
                "method": method,
                "errors": [f"Offline setuptools fallback failed: {exc!r}"],
                "artifacts": [],
                "notes": notes,
            }
    else:
        return {
            "ok": False,
            "method": "none",
            "errors": ["Neither `build`, `wheel`, nor `setuptools` is installed; cannot build distributions offline."],
            "artifacts": [],
            "notes": notes,
        }

    artifacts = sorted(p.name for p in dist_dir.iterdir() if p.is_file())
    wheels = [a for a in artifacts if a.endswith(".whl")]
    if not wheels:
        return {
            "ok": False,
            "method": method,
            "errors": ["Build succeeded but no .whl file was produced"],
            "artifacts": artifacts,
            "notes": notes,
        }

    return {"ok": True, "method": method, "errors": [], "artifacts": artifacts, "notes": notes}


def _extract_metadata_version(metadata_text: str) -> str | None:
    for line in metadata_text.splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return None


def check_distributions(dist_dir: Path, expected_version: str | None) -> dict:
    errors: list[str] = []
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    details: dict = {
        "wheels": [w.name for w in wheels],
        "sdists": [s.name for s in sdists],
    }

    if not wheels:
        return {"ok": False, "errors": [f"No .whl files found in {dist_dir}"], "details": details}

    whl = wheels[-1]
    with zipfile.ZipFile(whl, "r") as zf:
        members = zf.namelist()
        member_set = set(members)
        details["wheel_file_count"] = len(members)

        meta_names = [m for m in members if m.endswith(".dist-info/METADATA")]
        if not meta_names:
            errors.append(f"Wheel {whl.name} is missing .dist-info/METADATA")
        elif expected_version:
            whl_ver = _extract_metadata_version(zf.read(meta_names[0]).decode("utf-8", errors="replace"))
            details["wheel_version"] = whl_ver
            if whl_ver != expected_version:
                errors.append(
                    f"Wheel METADATA Version {whl_ver!r} does not match expected {expected_version!r}"
                )

        missing = [req for req in REQUIRED_WHEEL_PATHS if req not in member_set]
        if missing:
            errors.append(f"Wheel {whl.name} missing required files: {missing}")

        font_files = [m for m in members if m.startswith("x_sched/panel/static/fonts/") and m.endswith(".woff2")]
        if not font_files:
            errors.append(f"Wheel {whl.name} missing bundled panel font (.woff2) files")

        forbidden_hits: list[str] = []
        for m in members:
            if m.startswith(FORBIDDEN_WHEEL_PREFIXES) or any(p.search(m) for p in FORBIDDEN_ARCHIVE_PATTERNS):
                forbidden_hits.append(m)
        if forbidden_hits:
            errors.append(f"Wheel {whl.name} contains forbidden files: {forbidden_hits[:10]}")

    if sdists:
        sdist = sdists[-1]
        with tarfile.open(sdist, "r:gz") as tf:
            sdist_members = tf.getnames()
            details["sdist_file_count"] = len(sdist_members)
            pkg_infos = [m for m in sdist_members if m.count("/") == 1 and m.endswith("/PKG-INFO")]
            if pkg_infos and expected_version:
                fobj = tf.extractfile(pkg_infos[0])
                if fobj is not None:
                    sdist_ver = _extract_metadata_version(fobj.read().decode("utf-8", errors="replace"))
                    details["sdist_version"] = sdist_ver
                    if sdist_ver != expected_version:
                        errors.append(
                            f"sdist PKG-INFO Version {sdist_ver!r} does not match expected {expected_version!r}"
                        )
            sdist_forbidden = [
                m for m in sdist_members
                if any(p.search(m) for p in FORBIDDEN_SDIST_PATTERNS)
            ]
            if sdist_forbidden:
                errors.append(f"sdist {sdist.name} contains forbidden files: {sdist_forbidden[:10]}")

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
    ap = argparse.ArgumentParser(description="Verify x-sched release packaging, hygiene, version, and CJK gates")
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
            build_res = {"ok": True, "method": "skipped", "errors": [], "artifacts": [], "notes": []}
        else:
            build_res = build_distributions(root, dist_dir)

        dist_res = (
            check_distributions(dist_dir, expected_ver)
            if build_res["ok"]
            else {"ok": False, "errors": ["Skipped wheel/sdist inspection because build failed"], "details": {}}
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
            for note in res.get("notes", []):
                print(f"         note: {note}")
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
