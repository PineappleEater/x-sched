"""Tests for v3.2 Agent-Native capabilities:
- Zero-dependency stdlib MCP server (`x_sched.mcp_server`) over stdio (newline & Content-Length framing)
- All 8 MCP tools end-to-end against a real local Hub
- `x-sched install-agent --claude --codex --cursor` skill + MCP config merging (idempotent & preserves existing servers)
"""
from __future__ import annotations

import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from x_sched import __version__
from x_sched import cli as xcli
from x_sched import mcp_server as mcp
from x_sched.kernel import cluster as cluster_mod
from x_sched.kernel import hub as hub_mod
from x_sched.kernel import hub_http
from x_sched.kernel import schema as schema_mod


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class McpAndAgentNativeTests(unittest.TestCase):
    def test_mcp_stdio_handshake_and_tools_list_both_framings(self):
        # 1) Newline-delimited JSON-RPC
        req_lines = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        ]) + "\n"
        out = io.BytesIO()
        rc = mcp.serve_stdio(io.BytesIO(req_lines.encode("utf-8")), out)
        self.assertEqual(rc, 0)
        resps = [json.loads(ln) for ln in out.getvalue().decode("utf-8").splitlines() if ln.strip()]
        self.assertEqual([r["id"] for r in resps], [1, 2, 3])
        self.assertEqual(resps[0]["result"]["serverInfo"]["version"], __version__)
        tool_names = {t["name"] for t in resps[2]["result"]["tools"]}
        self.assertEqual(
            tool_names,
            {"cluster_status", "run_job", "list_jobs", "job_logs", "why_job", "cancel_job", "add_node", "set_gpu_access"},
        )

        # 2) Content-Length framed JSON-RPC
        body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
        framed_in = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        framed_out = io.BytesIO()
        mcp.serve_stdio(io.BytesIO(framed_in), framed_out)
        raw = framed_out.getvalue().decode("utf-8")
        self.assertTrue(raw.startswith("Content-Length:"), raw)
        payload = json.loads(raw.split("\r\n\r\n", 1)[1])
        self.assertEqual(payload["id"], 7)

    def test_mcp_tools_end_to_end_with_live_hub(self):
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "xk"
            wdir = Path(td) / "work"
            wdir.mkdir()
            port = _free_port()
            with redirect_stdout(io.StringIO()):
                rc = xcli.main(["init", str(sdir), "--host", "devbox", "--work", str(wdir), "--port", str(port), "--panel-port", "0"])
            self.assertEqual(rc, 0)

            hcfg = json.loads((sdir / "hub.json").read_text(encoding="utf-8"))
            hcfg["round_s"] = 0.05
            h = hub_mod.Hub(hcfg)
            loop_th = threading.Thread(target=h.loop, daemon=True)
            loop_th.start()
            srv = ThreadingHTTPServer(("127.0.0.1", port), hub_http.make_handler(h))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                clean_env = {k: v for k, v in os.environ.items() if k not in ("XK_HUB", "XK_KEY_FILE", "XK_ID", "XK_CLUSTER_CONFIG")}
                clean_env["XK_STATE_DIR"] = str(sdir)
                with mock.patch.dict(os.environ, clean_env, clear=True):
                    def call_tool(name, arguments=None):
                        resp = mcp.handle_request({
                            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                            "params": {"name": name, "arguments": arguments or {}},
                        })
                        res = resp["result"]
                        return json.loads(res["content"][0]["text"]), bool(res.get("isError"))

                    # 1) cluster_status
                    st, is_err = call_tool("cluster_status")
                    self.assertFalse(is_err, st)
                    self.assertTrue(st["running"])

                    # 2) run_job (with explicit agent + session attribution)
                    rj, is_err = call_tool("run_job", {"cmd": "python train.py --epochs 5", "gpu_gib": 8, "agent": "codex", "session_id": "019c8e2a-7788-4990"})
                    self.assertFalse(is_err, rj)
                    self.assertTrue(rj["ok"])
                    self.assertEqual(rj["issuer_session"], "codex:019c8e2a-7788-4990")
                    self.assertEqual(rj["submitted_via"], "mcp")
                    jname = rj["name"]
                    self.assertTrue(jname.startswith("train-"))

                    # 3) list_jobs (immediate read-after-write consistency without sleep/retry)
                    lj, is_err = call_tool("list_jobs")
                    self.assertFalse(is_err, lj)
                    row = next((j for j in lj["jobs"] if j["name"] == jname), None)
                    self.assertIsNotNone(row, lj)
                    self.assertEqual(row["issuer_session"], "codex:019c8e2a-7788-4990")

                    # 4) why_job
                    wj, is_err = call_tool("why_job", {"name": jname})
                    self.assertFalse(is_err, wj)
                    self.assertEqual(wj["name"], jname)

                    # 5) job_logs (local log file)
                    acfg = json.loads((sdir / "agent-devbox.json").read_text(encoding="utf-8"))
                    log_dir = Path(os.path.expanduser(acfg["root"])) / "logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    (log_dir / f"{jname}.log").write_text("step 1\nstep 2 loss=0.11\n", encoding="utf-8")
                    h.attempts[f"{jname}~1"] = schema_mod.Attempt(
                        id=f"{jname}~1", task=jname, host="devbox", slot="devbox/0", state="running", dispatched_ts=time.time(), started_ts=time.time()
                    )
                    lg, is_err = call_tool("job_logs", {"name": jname, "lines": 10})
                    self.assertFalse(is_err, lg)
                    self.assertIn("step 2 loss=0.11", lg["lines"])

                    # 6) set_gpu_access (non-evicting lend)
                    ga, is_err = call_tool("set_gpu_access", {"host": "devbox", "gpu_index": "0", "state": "lent", "note": "teammate"})
                    self.assertFalse(is_err, ga)
                    self.assertTrue(ga["ok"])
                    self.assertEqual(h.policy["gpu_access"]["devbox"]["0"]["state"], "lent")

                    # 7) cancel_job
                    cj, is_err = call_tool("cancel_job", {"names": [jname]})
                    self.assertFalse(is_err, cj)
                    self.assertEqual(h.tasks[jname].state, "cancelled")

                    # 8) add_node (dry-run with mocked hardware probe)
                    fake_hw = {"ok": True, "hostname": "gpu02", "cpus": 32, "ram_gib": 128.0, "gpus": [], "work": "~/workspace"}
                    with mock.patch.object(cluster_mod, "probe_host_hardware", return_value=fake_hw):
                        an, is_err = call_tool("add_node", {"ssh_host": "gpu02", "dry_run": True})
                    self.assertFalse(is_err, an)
                    self.assertTrue(an["ok"])
                    self.assertEqual(an["node"], "gpu02")
            finally:
                srv.shutdown()
                srv.server_close()
                h.stop()
                loop_th.join(timeout=2.0)

    def test_install_agent_merges_claude_cursor_codex_safely_and_idempotently(self):
        with tempfile.TemporaryDirectory() as td:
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
                    rc = xcli.main(["install-agent", "--claude", "--codex", "--cursor", "--json"])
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
                    rc2 = xcli.main(["install-agent", "--codex", "--json"])
                self.assertEqual(rc2, 0)
                info2 = json.loads(buf2.getvalue())
                self.assertEqual(info2["mcp_configs"][0]["action"], "already_configured")
                self.assertEqual(codex_cfg.read_text(encoding="utf-8").count("[mcp_servers.x_sched]"), 1)


if __name__ == "__main__":
    unittest.main()
