"""Who submitted a job, and the colors of lines."""
import io
import json
import os
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from support.home import new_folder
from support.hubs import add_host, new_hub, round_, run_att, submit

from x_sched import cli
from x_sched.client import job_spec
from x_sched.kernel import provenance
from x_sched.panel import demo, line_palette
from x_sched.panel.adapter import Adapter, queue_rows

ROOT = Path(__file__).resolve().parent.parent


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)
        plans = os.path.join(self.td, 'experiments', 'plans')
        os.makedirs(plans, exist_ok=True)
        with open(os.path.join(plans, 'commanders.tsv'), 'w', encoding='utf-8') as f:
            f.write("alpha\tclaude:11111111-2222-3333-4444-555555555555\talpha\tboard.md\n")
        with open(os.path.join(plans, 'discussion_leads.tsv'), 'w', encoding='utf-8') as f:
            f.write("alpha\tantigravity:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\talpha\n")

    def test_detect_session_card_and_manual(self):
        d1 = provenance.detect_provenance(env={'XSCHED_SESSION_KEY': 'claude:11111111-2222-3333-4444-555555555555'}, ws=self.td)
        self.assertEqual(d1['issuer_label'], 'alpha·exec-Claude Code')
        self.assertEqual(d1['submitted_via'], 'direct')

        d2 = provenance.detect_provenance(
            env={'XK_CARD': 'card-1', 'XR_EXECUTOR': 'codex', 'XK_CARD_ISSUER': 'claude:11111111-2222-3333-4444-555555555555'},
            ws=self.td,
        )
        self.assertEqual(d2['issuer_session'], 'claude:11111111-2222-3333-4444-555555555555')
        self.assertEqual(d2['submitted_via'], 'card:card-1(codex)')

        d3 = provenance.detect_provenance(env={'USER': 'bob'}, ws=self.td)
        self.assertEqual(d3['submitted_via'], 'manual')
        self.assertTrue(d3['issuer_label'].startswith('bob@'))

    def test_detect_native_coding_agents_and_script_header_session(self):
        cases = [
            ({'ANTIGRAVITY_CONVERSATION_ID': '12345678-aaaa-bbbb-cccc-000000000099'}, 'antigravity:12345678-aaaa-bbbb-cccc-000000000099', 'Antigravity'),
            ({'CODEX_THREAD_ID': '019c8e2a-7788-4990-a112-000000000003'}, 'codex:019c8e2a-7788-4990-a112-000000000003', 'Codex'),
            ({'CLAUDE_CODE_SESSION_ID': 'c4d5e6f7-1122-4334-9556-000000000002'}, 'claude:c4d5e6f7-1122-4334-9556-000000000002', 'Claude Code'),
            ({'OPENCODE_SESSION_ID': 'ses_9f8e7d6c5b4a'}, 'opencode:ses_9f8e7d6c5b4a', 'OpenCode'),
            ({'CURSOR_TRACE_ID': 'cur_abcd1234ef56'}, 'cursor:cur_abcd1234ef56', 'Cursor'),
            ({'GEMINI_SESSION_ID': 'gem_12345678abcd'}, 'gemini:gem_12345678abcd', 'Gemini CLI'),
            ({'LC_XSCHED_SESSION': 'antigravity:99999999-aaaa-bbbb-cccc-000000000001'}, 'antigravity:99999999-aaaa-bbbb-cccc-000000000001', 'Antigravity'),
            ({'XSCHED_AGENT': 'open-code', 'XSCHED_SESSION': 'ses_11223344'}, 'opencode:ses_11223344', 'OpenCode'),
        ]
        for env, want_sk, want_name in cases:
            got = provenance.detect_provenance(env=env, ws=self.td)
            self.assertEqual(got['issuer_session'], want_sk)
            self.assertEqual(got['submitted_via'], 'direct')
            self.assertEqual(provenance.agent_display(got['issuer_session']), want_name)

        # Regression: script header `# issuer_session=...` submitted over stripped SSH env must NOT become manual/user@host
        specs = [dict(
            name='ssh-job',
            script='#!/bin/bash\n# issuer_session=antigravity:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\necho ok\n',
            header=dict(gpu_gib=4, line='alpha'),
        )]
        job_spec.stamp_provenance(specs, env={'USER': 'remoteuser'})
        self.assertEqual(specs[0]['header']['submitted_via'], 'direct')
        self.assertNotIn('remoteuser@', specs[0]['header']['issuer_label'])
        self.assertIn('Antigravity', specs[0]['header']['issuer_label'])

    def test_xctl_hub_view_propagation(self):
        hub = new_hub(self.td)
        try:
            now = time.time()
            add_host(hub, 'a', 'pool:a', now)
            specs = [dict(name='prov-1', script='#!/bin/bash\nsleep 1\n', header=dict(gpu_gib=4, line='alpha'))]
            actor = job_spec.stamp_provenance(
                specs,
                env={'XSCHED_SESSION_KEY': 'antigravity:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee', 'XSCHED_WS': self.td},
            )
            self.assertIn('aaaaaaaa', actor)
            t = submit(hub, 'prov-1', now, **specs[0]['header'])
            run_att(hub, t, 'a/0', now - 5)
            round_(hub, now)
            vt = hub.view['tasks']['prov-1']
            self.assertEqual(vt['issuer_session'], 'antigravity:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee')
            self.assertEqual(vt['submitted_via'], 'direct')
        finally:
            hub.db.con.close()


class AgentTests(unittest.TestCase):
    def test_cli_run_dry_run_attaches_agent_session(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main([
                "run", "--dry-run", "--json",
                "--agent", "opencode", "--session", "ses_9f8e7d6c",
                "--gpu", "12G", "--", "python", "train.py",
            ])
        self.assertEqual(rc, 0, buf.getvalue())
        doc = json.loads(buf.getvalue())
        hdr = doc["tasks"][0]["header"]
        self.assertEqual(hdr["issuer_session"], "opencode:ses_9f8e7d6c")
        self.assertEqual(hdr["submitted_via"], "direct")
        self.assertIn("OpenCode", hdr["issuer_label"])

    def test_the_dashboard_says_which_agent_submitted_a_job(self):
        hub = demo.DemoHub()
        snap = hub.get("/v1/snapshot")
        adapter = Adapter(demo.DASHBOARD, {})
        rows = queue_rows(snap, adapter.machines(snap, hub.get("/v1/telemetry")["hosts"], hub.policy, snap["ts"]), adapter)
        agents = {row["issuer_session"].partition(":")[0] for row in rows}
        self.assertEqual(agents, {"antigravity", "claude", "codex", "opencode"})
        names = (ROOT / "x_sched" / "panel" / "static" / "js" / "issuer.js").read_text(encoding="utf-8")
        for name in ("Antigravity", "Claude Code", "OpenCode", "Codex"):
            self.assertIn(name, names)


class ColorTests(unittest.TestCase):
    def test_64_colors_auto_register_and_fifo_eviction(self):
        self.assertEqual(len(line_palette.PALETTE_64), 64)
        for light, dark in line_palette.PALETTE_64:
            self.assertRegex(light, r"^#[0-9a-f]{6}$")
            self.assertRegex(dark, r"^#[0-9a-f]{6}$")

        td = new_folder(self)
        reg = line_palette.LinePaletteRegistry(Path(td) / "line-colors.json", seeds=[
            {"id": "vision", "name": "Vision", "light": "#2a78d6", "dark": "#3987e5", "prefixes": ["vis-"]},
        ])
        # Arbitrary new project name is auto-registered, never dropped to 'other'
        self.assertEqual(reg.resolve_and_register("MyLab-V2", name="run-1"), "mylab-v2")
        self.assertEqual(reg.resolve_and_register("2027-audio", name="run-2"), "l-2027-audio")
        self.assertEqual(reg.resolve_and_register("external", name="vis-1"), "other")
        self.assertEqual(reg.resolve_and_register("", name="vis-1"), "vision")

        # Fill to 64 slots, then verify 65th evicts oldest ('vision', color_idx=0) via strict FIFO
        for i in range(61):
            reg.register(f"proj-{i}", f"Proj-{i}", now=1000.0 + i)
        self.assertEqual(len(reg.export_lines()) - 1, 64)
        ent65 = reg.register("proj-65", "Proj-65", now=2000.0)
        self.assertEqual(ent65["color_idx"], 0)
        ids = [x["id"] for x in reg.export_lines()[:-1]]
        self.assertEqual(len(ids), 64)
        self.assertNotIn("vision", ids)
        self.assertEqual(ids[-1], "proj-65")

        # Reload from disk keeps exact FIFO order
        reg2 = line_palette.LinePaletteRegistry(Path(td) / "line-colors.json")
        self.assertEqual(
            [(x["id"], x["color_idx"]) for x in reg2.export_lines()[:-1]],
            [(x["id"], x["color_idx"]) for x in reg.export_lines()[:-1]],
        )
