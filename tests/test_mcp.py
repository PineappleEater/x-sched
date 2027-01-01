"""The tools for coding agents."""
import io
import json
import sys
import unittest
from unittest import mock

from support.cluster import StateCase

from x_sched import __version__, mcp_server
from x_sched.cluster import hardware
from x_sched.kernel import hooks


class ProtocolTests(unittest.TestCase):
    def test_mcp_stdio_handshake_and_tools_list_both_framings(self):
        # 1) Newline-delimited JSON-RPC
        req_lines = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        ]) + "\n"
        out = io.BytesIO()
        rc = mcp_server.serve_stdio(io.BytesIO(req_lines.encode("utf-8")), out)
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
        mcp_server.serve_stdio(io.BytesIO(framed_in), framed_out)
        raw = framed_out.getvalue().decode("utf-8")
        self.assertTrue(raw.startswith("Content-Length:"), raw)
        payload = json.loads(raw.split("\r\n\r\n", 1)[1])
        self.assertEqual(payload["id"], 7)


    def test_what_somebody_prints_is_not_an_answer(self):
        """hooks.py and the gates of the user run in the server."""
        def handle(message):
            print("from hooks.py")
            return {"jsonrpc": "2.0", "id": message["id"], "result": {}}
        self.addCleanup(hooks.reset)
        asked, answers, log = io.TextIOWrapper(io.BytesIO(b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n')), io.TextIOWrapper(io.BytesIO()), io.StringIO()
        with mock.patch.multiple(sys, stdin=asked, stdout=answers, stderr=log), mock.patch.object(mcp_server, "handle_request", handle):
            self.assertEqual(mcp_server.main([]), 0)
        self.assertEqual((json.loads(answers.buffer.getvalue())["id"], log.getvalue()), (1, "from hooks.py\n"))


class ToolsTests(StateCase):
    def call(self, tool, **arguments):
        answer = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})["result"]
        said = json.loads(answer["content"][0]["text"])
        self.assertFalse(answer.get("isError"), said)
        return said

    def test_the_tools_with_a_hub(self):
        self.init()
        hub = self.start_hub(round_s=0.05)
        self.assertTrue(self.call("cluster_status")["running"])

        job = self.call("run_job", cmd="python train.py --epochs 5", gpu_gib=8, agent="codex", session_id="019c8e2a-7788-4990")
        name = job["name"]
        self.assertTrue(job["ok"])
        self.assertTrue(name.startswith("train-"))
        self.assertEqual((job["issuer_session"], job["submitted_via"]), ("codex:019c8e2a-7788-4990", "mcp"))

        row, = [row for row in self.call("list_jobs")["jobs"] if row["name"] == name]       # at once, without a second attempt
        self.assertEqual(row["issuer_session"], "codex:019c8e2a-7788-4990")
        self.assertEqual(self.call("why_job", name=name)["name"], name)

        self.write_log(hub, name, "step 1\nstep 2 loss=0.11\n")
        self.assertIn("step 2 loss=0.11", self.call("job_logs", name=name, lines=10)["lines"])

        self.assertTrue(self.call("set_gpu_access", host="devbox", gpu_index="0", state="lent", note="teammate")["ok"])
        self.assertEqual(hub.policy["gpu_access"]["devbox"]["0"]["state"], "lent")

        self.call("cancel_job", names=[name])
        self.assertEqual(hub.tasks[name].state, "cancelled")

        found = {"ok": True, "hostname": "gpu02", "cpus": 32, "ram_gib": 128.0, "gpus": [], "work": "~/workspace"}
        with mock.patch.object(hardware, "probe_host_hardware", return_value=found):
            node = self.call("add_node", ssh_host="gpu02", dry_run=True)
        self.assertEqual((node["ok"], node["node"]), (True, "gpu02"))
