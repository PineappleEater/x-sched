"""Skills and MCP settings for coding agents."""
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from support.home import new_folder

from x_sched import cli

ROOT = Path(__file__).resolve().parent.parent


class InstallTests(unittest.TestCase):
    def test_bundled_skills_three_pack_and_mirror_parity(self):
        for name in ("x-sched", "x-sched-perf", "x-sched-deploy"):
            top = ROOT / "skills" / name / "SKILL.md"
            pkg = ROOT / "x_sched" / "agent" / "skills" / name / "SKILL.md"
            self.assertTrue(top.is_file(), f"missing {top}")
            self.assertTrue(pkg.is_file(), f"missing {pkg}")
            self.assertEqual(top.read_text(encoding="utf-8"), pkg.read_text(encoding="utf-8"), f"drift in {name}")

        core = (ROOT / "skills" / "x-sched" / "SKILL.md").read_text(encoding="utf-8")
        for kw in ("Antigravity", "Codex", "Claude Code", "OpenCode", "x-sched-perf", "--agent", "--session"):
            self.assertIn(kw, core)

        perf = (ROOT / "skills" / "x-sched-perf" / "SKILL.md").read_text(encoding="utf-8")
        for kw in ("kv_greedy_decode", "merge_eval_shards", "FrozenFeatureCache", "project_perf_gate", "set_sync_debug_mode"):
            self.assertIn(kw, perf)

    def test_install_agent_supports_opencode_antigravity_and_installs_perf_skill(self):
        td = new_folder(self)
        fake_home = Path(td)
        with mock.patch.dict(os.environ, {"HOME": str(fake_home)}):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["install-agent", "--opencode", "--antigravity", "--json"])
            self.assertEqual(rc, 0, buf.getvalue())
            info = json.loads(buf.getvalue())
            self.assertTrue(info["ok"])
            self.assertTrue((fake_home / ".config" / "opencode" / "skills" / "x-sched-perf" / "SKILL.md").is_file())
            self.assertTrue((fake_home / ".agents" / "skills" / "x-sched-perf" / "SKILL.md").is_file())
            oc_cfg = json.loads((fake_home / ".config" / "opencode" / "opencode.json").read_text(encoding="utf-8"))
            self.assertEqual(oc_cfg["mcp"]["x-sched"]["environment"]["XSCHED_AGENT"], "opencode")

    def test_install_agent_merges_claude_cursor_codex_safely_and_idempotently(self):
        td = new_folder(self)
        fake_home = Path(td)
        # Pre-seed existing Claude & Cursor MCP configs so we verify unrelated servers are preserved
        claude_cfg = fake_home / ".claude.json"
        claude_cfg.write_text(json.dumps({"mcpServers": {"other-tool": {"command": "other"}}, "theme": "dark"}), encoding="utf-8")
        cursor_cfg = fake_home / ".cursor" / "mcp.json"
        cursor_cfg.parent.mkdir(parents=True)
        cursor_cfg.write_text(json.dumps({"mcpServers": {"keep-me": {"command": "keep"}}}), encoding="utf-8")
        codex_cfg = fake_home / ".codex" / "config.toml"
        codex_cfg.parent.mkdir(parents=True)
        codex_cfg.write_text('model = "gpt-5"\n', encoding="utf-8")

        with mock.patch.dict(os.environ, {"HOME": str(fake_home)}):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["install-agent", "--claude", "--codex", "--cursor", "--json"])
            self.assertEqual(rc, 0, buf.getvalue())
            info = json.loads(buf.getvalue())
            self.assertTrue(info["ok"])

            # Skills installed in all 3 locations
            self.assertTrue((fake_home / ".claude" / "skills" / "x-sched" / "SKILL.md").is_file())
            self.assertTrue((fake_home / ".codex" / "skills" / "x-sched-deploy" / "SKILL.md").is_file())
            self.assertTrue((fake_home / ".agents" / "skills" / "x-sched" / "SKILL.md").is_file())

            # Claude JSON preserved unrelated keys & added x-sched
            cd = json.loads(claude_cfg.read_text(encoding="utf-8"))
            self.assertEqual(cd["theme"], "dark")
            self.assertIn("other-tool", cd["mcpServers"])
            self.assertEqual(cd["mcpServers"]["x-sched"]["args"], ["-m", "x_sched", "mcp"])

            # Cursor JSON preserved keep-me & added x-sched
            cu = json.loads(cursor_cfg.read_text(encoding="utf-8"))
            self.assertIn("keep-me", cu["mcpServers"])
            self.assertIn("x-sched", cu["mcpServers"])

            # Codex TOML appended once and is idempotent on re-run
            ct = codex_cfg.read_text(encoding="utf-8")
            self.assertIn("[mcp_servers.x_sched]", ct)
            self.assertIn('args = ["-m", "x_sched", "mcp"]', ct)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli.main(["install-agent", "--codex", "--json"])
            self.assertEqual(rc2, 0)
            info2 = json.loads(buf2.getvalue())
            self.assertEqual(info2["mcp_configs"][0]["action"], "already_configured")
            self.assertEqual(codex_cfg.read_text(encoding="utf-8").count("[mcp_servers.x_sched]"), 1)
