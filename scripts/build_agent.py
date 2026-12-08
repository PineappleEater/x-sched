#!/usr/bin/env python3
"""Deterministic single-file bundler for the standalone xkernel node agent.

Reads the modular source files in ``x_sched/agent_src/`` in a fixed order and
emits the standalone, stdlib-only ``x_sched/kernel/agent.py`` artifact shipped
by the Hub to remote nodes over HTTP.

Usage:
    python3 scripts/build_agent.py          # regenerate x_sched/kernel/agent.py
    python3 scripts/build_agent.py --check  # exit 0 iff agent.py is byte-for-byte up to date
"""
from __future__ import annotations

import argparse
import ast
import difflib
import os
import sys
from pathlib import Path

MODULE_ORDER: tuple[str, ...] = (
    "_header.py",
    "telemetry.py",
    "protect.py",
    "code_sync.py",
    "runner.py",
    "core.py",
)

GENERATED_HEADER = (
    "#!/usr/bin/env python3\n"
    "# GENERATED FROM x_sched/agent_src/ — run scripts/build_agent.py\n"
    "# Do not edit x_sched/kernel/agent.py directly; edit modules under x_sched/agent_src/ and rebuild.\n"
)


def _top_level_imported_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module != "__future__":
            names.add(node.module)
    return names


def _strip_module_boilerplate(
    source: str,
    filename: str,
    header_imports: set[str],
) -> str:
    """Strip module docstring, __future__ imports, relative imports, and redundant header stdlib imports."""
    tree = ast.parse(source, filename=filename)
    lines = source.splitlines()
    drop_lines: set[int] = set()

    for idx, node in enumerate(tree.body):
        if (
            idx == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                drop_lines.add(ln)
            continue

        if isinstance(node, ast.ImportFrom):
            if node.module == "__future__" or node.level > 0:
                for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    drop_lines.add(ln)
                continue
            mod = node.module or ""
            if mod.startswith("x_sched"):
                raise ValueError(f"{filename}:{node.lineno}: internal x_sched import {mod!r} is forbidden")
            if mod in header_imports:
                for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    drop_lines.add(ln)
                continue
            raise ValueError(
                f"{filename}:{node.lineno}: top-level import from {mod!r} must be declared in _header.py"
            )

        if isinstance(node, ast.Import):
            imported = [alias.name for alias in node.names]
            for name in imported:
                if name.startswith("x_sched"):
                    raise ValueError(f"{filename}:{node.lineno}: internal x_sched import {name!r} is forbidden")
                if name not in header_imports:
                    raise ValueError(
                        f"{filename}:{node.lineno}: top-level import {name!r} must be declared in _header.py"
                    )
            for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                drop_lines.add(ln)
            continue

    kept = [line for lineno, line in enumerate(lines, 1) if lineno not in drop_lines]
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)


def validate_standalone_source(source: str, filename: str = "x_sched/kernel/agent.py") -> None:
    """Verify bundled source parses cleanly, uses stdlib only, and has zero x_sched or relative imports."""
    tree = ast.parse(source, filename=filename)
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top == "x_sched":
                    raise ValueError(f"{filename}:{node.lineno}: forbidden x_sched import {alias.name!r}")
                if stdlib and top not in stdlib:
                    raise ValueError(f"{filename}:{node.lineno}: non-stdlib import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                raise ValueError(f"{filename}:{node.lineno}: forbidden relative import (level={node.level})")
            mod = node.module or ""
            top = mod.split(".", 1)[0]
            if top == "x_sched":
                raise ValueError(f"{filename}:{node.lineno}: forbidden x_sched import from {mod!r}")
            if stdlib and top and top not in stdlib:
                raise ValueError(f"{filename}:{node.lineno}: non-stdlib import from {mod!r}")


def build_agent_source(root: Path) -> str:
    """Assemble x_sched/agent_src/*.py in MODULE_ORDER into a deterministic standalone script."""
    src_dir = root / "x_sched" / "agent_src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing agent source directory: {src_dir}")

    present = {p.name for p in src_dir.glob("*.py") if p.name != "__init__.py"}
    expected = set(MODULE_ORDER)
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing:
        raise FileNotFoundError(f"Missing required agent_src module(s): {missing}")
    if extra:
        raise ValueError(f"Unregistered agent_src module(s) not in MODULE_ORDER: {extra}")

    header_path = src_dir / MODULE_ORDER[0]
    header_src = header_path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")
    header_tree = ast.parse(header_src, filename=str(header_path))
    header_imports = _top_level_imported_names(header_tree)

    chunks: list[str] = [GENERATED_HEADER + header_src]
    for mod_name in MODULE_ORDER[1:]:
        mod_path = src_dir / mod_name
        mod_src = mod_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        body = _strip_module_boilerplate(mod_src, str(mod_path), header_imports)
        banner = (
            "# ==============================================================================\n"
            f"# Section: {mod_name} (from x_sched/agent_src/{mod_name})\n"
            "# =============================================================================="
        )
        chunks.append(f"\n\n{banner}\n\n{body}")

    bundled = "\n".join(chunks).rstrip("\n") + "\n"
    validate_standalone_source(bundled)
    return bundled


def check_agent_bundle(root: Path) -> tuple[bool, str]:
    """Return (ok, message) checking byte-for-byte equality with x_sched/kernel/agent.py."""
    target = root / "x_sched" / "kernel" / "agent.py"
    expected = build_agent_source(root).encode("utf-8")
    if not target.is_file():
        return False, f"Missing generated bundle: {target}"
    actual = target.read_bytes()
    if actual == expected:
        return True, f"OK: {target.relative_to(root).as_posix()} is up to date ({len(actual)} bytes)"
    diff = list(
        difflib.unified_diff(
            actual.decode("utf-8", errors="replace").splitlines(),
            expected.decode("utf-8", errors="replace").splitlines(),
            fromfile="x_sched/kernel/agent.py (actual)",
            tofile="x_sched/kernel/agent.py (expected)",
            lineterm="",
            n=2,
        )
    )
    preview = "\n".join(diff[:30])
    return (
        False,
        "OUT OF DATE: x_sched/kernel/agent.py differs from x_sched/agent_src/. "
        f"Run `python3 scripts/build_agent.py` to rebuild.\n{preview}",
    )


def write_agent_bundle(root: Path) -> Path:
    """Write the generated standalone bundle atomically to x_sched/kernel/agent.py."""
    target = root / "x_sched" / "kernel" / "agent.py"
    data = build_agent_source(root).encode("utf-8")
    tmp = target.with_suffix(".py.tmp")
    tmp.write_bytes(data)
    os.chmod(tmp, 0o755)
    os.replace(tmp, target)
    return target


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Build or verify standalone x_sched/kernel/agent.py from x_sched/agent_src/")
    ap.add_argument("--check", action="store_true", help="Exit 0 iff x_sched/kernel/agent.py matches generated output")
    ap.add_argument("--root", type=Path, default=default_root, help="Repository root path")
    args = ap.parse_args(argv)
    root = args.root.resolve()

    if args.check:
        ok, msg = check_agent_bundle(root)
        print(msg)
        return 0 if ok else 1

    out = write_agent_bundle(root)
    print(f"Built {out.relative_to(root).as_posix()} ({out.stat().st_size} bytes) from {len(MODULE_ORDER)} modules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
