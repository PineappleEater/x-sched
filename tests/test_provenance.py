"""Unit tests for immutable task/card provenance tracking."""
import os
import sys
import tempfile
import time
import unittest


from x_sched.kernel import provenance as P  # noqa: E402
from x_sched.kernel import xctl  # noqa: E402
from x_sched.kernel import view as V  # noqa: E402
from test_calib_pin import mk_hub, add_host, submit, run_att, round_  # noqa: E402


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        plans = os.path.join(self.td, 'experiments', 'plans')
        os.makedirs(plans, exist_ok=True)
        with open(os.path.join(plans, 'commanders.tsv'), 'w', encoding='utf-8') as f:
            f.write("alpha\tclaude:11111111-2222-3333-4444-555555555555\talpha\tboard.md\n")
        with open(os.path.join(plans, 'discussion_leads.tsv'), 'w', encoding='utf-8') as f:
            f.write("alpha\tantigravity:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\talpha\n")

    def tearDown(self):
        self._td.cleanup()

    def test_detect_session_card_and_manual(self):
        d1 = P.detect_provenance(env={'XSCHED_SESSION_KEY': 'claude:11111111-2222-3333-4444-555555555555'}, ws=self.td)
        self.assertEqual(d1['issuer_label'], 'alpha·exec-Claude Code')
        self.assertEqual(d1['submitted_via'], 'direct')

        d2 = P.detect_provenance(
            env={'XK_CARD': 'card-1', 'XR_EXECUTOR': 'codex', 'XK_CARD_ISSUER': 'claude:11111111-2222-3333-4444-555555555555'},
            ws=self.td,
        )
        self.assertEqual(d2['issuer_session'], 'claude:11111111-2222-3333-4444-555555555555')
        self.assertEqual(d2['submitted_via'], 'card:card-1(codex)')

        d3 = P.detect_provenance(env={'USER': 'bob'}, ws=self.td)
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
            got = P.detect_provenance(env=env, ws=self.td)
            self.assertEqual(got['issuer_session'], want_sk)
            self.assertEqual(got['submitted_via'], 'direct')
            self.assertEqual(P.agent_display(got['issuer_session']), want_name)

        # Regression: script header `# issuer_session=...` submitted over stripped SSH env must NOT become manual/user@host
        specs = [dict(
            name='ssh-job',
            script='#!/bin/bash\n# issuer_session=antigravity:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\necho ok\n',
            header=dict(gpu_gib=4, line='alpha'),
        )]
        xctl.stamp_provenance(specs, env={'USER': 'remoteuser'})
        self.assertEqual(specs[0]['header']['submitted_via'], 'direct')
        self.assertNotIn('remoteuser@', specs[0]['header']['issuer_label'])
        self.assertIn('Antigravity', specs[0]['header']['issuer_label'])

    def test_xctl_hub_view_propagation(self):
        hub = mk_hub(self.td)
        try:
            now = time.time()
            add_host(hub, 'a', 'pool:a', now)
            specs = [dict(name='prov-1', script='#!/bin/bash\nsleep 1\n', header=dict(gpu_gib=4, line='alpha'))]
            actor = xctl.stamp_provenance(
                specs,
                env={'XSCHED_SESSION_KEY': 'antigravity:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee', 'XSCHED_WS': self.td},
            )
            self.assertIn('aaaaaaaa', actor)
            t = submit(hub, 'prov-1', now, **specs[0]['header'])
            run_att(hub, t, 'a/0', now - 5)
            round_(hub, now)
            vt = hub.view['tasks']['prov-1']
            self.assertEqual(vt['issuer_session'], 'antigravity:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee')
            self.assertEqual(V._prov(vt)['submitted_via'], 'direct')
        finally:
            hub.db.con.close()


if __name__ == '__main__':
    unittest.main()
