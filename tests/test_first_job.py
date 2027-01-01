"""Check first-job reservations at the CLI, MCP and agent boundaries."""
import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from x_sched import cli, mcp_server
from x_sched.client import hub_api
from x_sched.kernel import agent, schema


class FirstJob(unittest.TestCase):
    def test_overload_retains_capacity_for_implicit_cpu_only(self):
        node = agent.Agent.__new__(agent.Agent)
        node.cfg, node.jobs, node.cpu_view = {"cpu": 12}, {}, (98, 12)
        node.host_load1m = 30
        self.assertEqual(node.cpu_cap(), 1)
        for args, params, expected in [
            (["--cpu-only"], {"cpu_only": True}, node.cpu_cap()),
            (["--gpu", "0"], {"gpu_gib": 0}, 1),
            (["--cpu-only", "--cpu", "3"], {"cpu_only": True, "cpu": 3}, 3),
            ([], {}, 4),
        ]:
            with self.subTest(args=args), patch.object(hub_api, "post", return_value={}) as post:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(["run", *args, "--", "echo", "ok"]), 0)
                self.assertEqual(post.call_args.args[1]["tasks"][0]["header"]["cpu"], expected)
                client = Mock()
                client.call.return_value = {}
                with patch.object(mcp_server, "_hub_client_or_hint", return_value=(client, {})):
                    mcp_server._tool_run_job(dict(cmd="echo ok", **params))
                self.assertEqual(client.call.call_args.args[2]["tasks"][0]["header"]["cpu"], expected)

    def test_explicit_script_header_wins_over_implicit_cpu_floor(self):
        hdr = schema.header("# cpu=6\ntrue")
        self.assertEqual(schema.submission_cpu(None, 0, hdr), 6)
        self.assertEqual(schema.submission_cpu(3, 0, hdr), 3)
