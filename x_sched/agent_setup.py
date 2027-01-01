"""`x-sched install-agent` and `install-skill`: tells coding agents about x-sched."""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from .kernel import cluster as cluster_mod


def _install_skills_into(targets: list[Path]) -> list[str]:
    pkg_skills = Path(__file__).resolve().parent / "agent" / "skills"
    repo_skills = Path(__file__).resolve().parent.parent / "skills"
    src_root = pkg_skills if pkg_skills.is_dir() else repo_skills
    if not src_root.is_dir():
        raise SystemExit("bundled skills directory not found")

    installed: list[str] = []
    for dest_root in targets:
        dest_root.mkdir(parents=True, exist_ok=True)
        for skill_name in ("x-sched", "x-sched-perf", "x-sched-deploy"):
            src_md = src_root / skill_name / "SKILL.md"
            if not src_md.is_file():
                continue
            dst_dir = dest_root / skill_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_md = dst_dir / "SKILL.md"
            shutil.copy2(src_md, dst_md)
            installed.append(str(dst_md))
    return installed


def _merge_json_mcp_config(cfg_path: Path, entry: dict, *, dry_run: bool = False) -> dict:
    """Safely add or update mcpServers['x-sched'] in a JSON config file without touching other keys."""
    existing: dict = {}
    if cfg_path.is_file():
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                existing = parsed
        except (OSError, ValueError) as exc:
            return {"path": str(cfg_path), "ok": False, "error": f"invalid JSON in {cfg_path}: {exc}"}
    servers = dict(existing.get("mcpServers") or {})
    action = "updated" if "x-sched" in servers else "added"
    servers["x-sched"] = entry
    existing["mcpServers"] = servers
    if not dry_run:
        cluster_mod.replace_file(cfg_path, json.dumps(existing, ensure_ascii=False, indent=2) + "\n")
    return {"path": str(cfg_path), "ok": True, "action": action}


def _merge_codex_toml_mcp(cfg_path: Path, python_exe: str, *, dry_run: bool = False) -> dict:
    """Safely append [mcp_servers.x_sched] to ~/.codex/config.toml if not already configured."""
    text = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else ""
    if re.search(r"^\s*\[mcp_servers\.x[_-]sched\]\s*$", text, re.M):
        return {"path": str(cfg_path), "ok": True, "action": "already_configured"}
    block = (
        "\n[mcp_servers.x_sched]\n"
        f"command = {json.dumps(python_exe)}\n"
        'args = ["-m", "x_sched", "mcp"]\n'
        "\n[mcp_servers.x_sched.env]\n"
        'XSCHED_AGENT = "codex"\n'
    )
    if not dry_run:
        sep = "" if (not text or text.endswith("\n")) else "\n"
        cluster_mod.replace_file(cfg_path, text + sep + block.lstrip("\n"))
    return {"path": str(cfg_path), "ok": True, "action": "added"}


def _merge_opencode_json_mcp(cfg_path: Path, python_exe: str, *, dry_run: bool = False) -> dict:
    """Safely add or update mcp['x-sched'] in OpenCode's opencode.json config."""
    existing: dict = {}
    if cfg_path.is_file():
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                existing = parsed
        except (OSError, ValueError) as exc:
            return {"path": str(cfg_path), "ok": False, "error": f"invalid JSON in {cfg_path}: {exc}"}
    mcp_map = dict(existing.get("mcp") or {})
    action = "updated" if "x-sched" in mcp_map else "added"
    mcp_map["x-sched"] = {
        "type": "local",
        "command": [python_exe, "-m", "x_sched", "mcp"],
        "environment": {"XSCHED_AGENT": "opencode"},
        "enabled": True,
    }
    existing["mcp"] = mcp_map
    if not dry_run:
        cluster_mod.replace_file(cfg_path, json.dumps(existing, ensure_ascii=False, indent=2) + "\n")
    return {"path": str(cfg_path), "ok": True, "action": action}


def _cmd_install_agent(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="x-sched install-agent",
        description="Install bundled skills (x-sched, x-sched-perf, x-sched-deploy) + configure x-sched MCP server for coding agents",
    )
    ap.add_argument("--claude", action="store_true", help="Install skills (~/.claude/skills) + MCP (~/.claude.json)")
    ap.add_argument("--codex", action="store_true", help="Install skills (~/.codex/skills) + MCP (~/.codex/config.toml)")
    ap.add_argument("--cursor", action="store_true", help="Configure MCP (~/.cursor/mcp.json) + skills (~/.agents/skills)")
    ap.add_argument("--opencode", action="store_true", help="Configure MCP (~/.config/opencode/opencode.json) + skills (~/.config/opencode/skills)")
    ap.add_argument("--antigravity", action="store_true", help="Install skills (~/.agents/skills) + print Antigravity MCP snippet")
    ap.add_argument("--target", default=None, help="Additional custom skills directory")
    ap.add_argument("--no-mcp", action="store_true", help="Install skills only; skip writing MCP configuration")
    ap.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    skill_targets: list[Path] = []
    if args.target:
        skill_targets.append(Path(args.target).expanduser().resolve())
    if args.claude:
        skill_targets.append(Path("~/.claude/skills").expanduser().resolve())
    if args.codex:
        skill_targets.append(Path("~/.codex/skills").expanduser().resolve())
    if args.opencode:
        skill_targets.append(Path("~/.config/opencode/skills").expanduser().resolve())
    if args.cursor or args.antigravity or not skill_targets:
        p_def = Path("~/.agents/skills").expanduser().resolve()
        if p_def not in skill_targets:
            skill_targets.append(p_def)

    installed_skills = [] if args.dry_run else _install_skills_into(skill_targets)
    mcp_entry = {"command": sys.executable, "args": ["-m", "x_sched", "mcp"]}
    mcp_results: list[dict] = []
    if not args.no_mcp:
        if args.claude:
            mcp_results.append(_merge_json_mcp_config(
                Path("~/.claude.json").expanduser(),
                {**mcp_entry, "env": {"XSCHED_AGENT": "claude"}},
                dry_run=args.dry_run,
            ))
        if args.cursor:
            mcp_results.append(_merge_json_mcp_config(
                Path("~/.cursor/mcp.json").expanduser(),
                {**mcp_entry, "env": {"XSCHED_AGENT": "cursor"}},
                dry_run=args.dry_run,
            ))
        if args.codex:
            mcp_results.append(_merge_codex_toml_mcp(Path("~/.codex/config.toml").expanduser(), sys.executable, dry_run=args.dry_run))
        if args.opencode:
            mcp_results.append(_merge_opencode_json_mcp(Path("~/.config/opencode/opencode.json").expanduser(), sys.executable, dry_run=args.dry_run))

    ok = all(r.get("ok", True) for r in mcp_results)
    payload = {
        "ok": ok,
        "dry_run": args.dry_run,
        "skills": installed_skills,
        "skill_targets": [str(p) for p in skill_targets],
        "mcp_entry": mcp_entry,
        "mcp_configs": mcp_results,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        prefix = "[dry-run] " if args.dry_run else ""
        print(f"{prefix}x-sched agent integration ready")
        if installed_skills:
            print(f"  Skills ({len(installed_skills)} files):")
            for p in installed_skills:
                print(f"    {p}")
        elif args.dry_run:
            print(f"  Skills targets: {', '.join(str(p) for p in skill_targets)}")
        if mcp_results:
            print("  MCP server (`x-sched mcp`):")
            for r in mcp_results:
                status = r.get("action") if r.get("ok") else f"ERROR: {r.get('error')}"
                print(f"    {r['path']} ({status})")
        elif not args.no_mcp:
            print("  MCP snippet (or re-run with --claude / --codex / --cursor to configure automatically):")
            print(json.dumps({"mcpServers": {"x-sched": mcp_entry}}, indent=2))
        print('Next: tell your coding agent "add my SSH GPU servers to x-sched and run my training sweep".')
    return 0 if ok else 1


def _cmd_install_skill(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched install-skill", description="Install bundled x-sched & x-sched-deploy AI skills")
    ap.add_argument("--target", default=None, help="Target skills directory (default: ~/.agents/skills)")
    ap.add_argument("--claude", action="store_true", help="Also install into ~/.claude/skills")
    ap.add_argument("--codex", action="store_true", help="Also install into ~/.codex/skills")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    targets: list[Path] = []
    if args.target:
        targets.append(Path(args.target).expanduser().resolve())
    if args.claude:
        targets.append(Path("~/.claude/skills").expanduser().resolve())
    if args.codex:
        targets.append(Path("~/.codex/skills").expanduser().resolve())
    if not targets:
        targets.append(Path("~/.agents/skills").expanduser().resolve())

    installed = _install_skills_into(targets)
    if args.json:
        print(json.dumps({"ok": True, "installed": installed}, ensure_ascii=False, indent=2))
    else:
        print(f"Installed {len(installed)} skill file(s):")
        for p in installed:
            print(f"  {p}")
    return 0
