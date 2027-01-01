"""Offline verification for opt-in Personal Panel & strict data isolation (default OFF in open-source)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from x_sched.panel import demo as _demo
from x_sched.panel import personal as _personal
from x_sched.panel import server as _server
from x_sched.panel.adapter import Adapter
from x_sched.panel.history import History
from x_sched.panel.policy_write import Writes
from x_sched.panel.state import State


def _start_test_server(personal_cfg=None, dash_extra=None):
    i18n = _server._default_i18n()
    dash = _demo.demo_dash_config(i18n)
    if dash_extra:
        dash.update(dash_extra)
    tmpl = _demo.demo_policy_template(dash)
    st = State(_demo.DemoHub(), History(':memory:'), Adapter(dash, {}), tmpl)
    srv = _server.FastThreadingHTTPServer(
        ('127.0.0.1', 0),
        _server.make_handler(st, Writes(st), dash, personal_cfg=personal_cfg, login=_server._auth.Login(None, required=False)),
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f'http://127.0.0.1:{srv.server_port}'


def _http_get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, dict(r.headers), r.read().decode('utf-8')
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode('utf-8')


class PersonalPanelIsolationTest(unittest.TestCase):
    def test_default_open_source_config_disables_ui_and_backend_route_and_blocks_static(self):
        """Open-source default must NOT expose personal UI, /api/personal (404), or static runtime files."""
        cfg = _personal.PersonalPanelConfig.from_sources({})
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.public_client_flags(), {'enabled': False})

        # Demo mode ALWAYS forces personal panel OFF even if CLI flag or dash_cfg asks for it.
        cfg_demo = _personal.PersonalPanelConfig.from_sources(
            {'personal_panel': {'enabled': True}}, cli_enabled=True, demo=True,
        )
        self.assertFalse(cfg_demo.enabled)

        srv, base = _start_test_server(personal_cfg=cfg)
        try:
            st_api, _, _ = _http_get(base + '/api/personal')
            self.assertEqual(st_api, 404)

            st_static, _, _ = _http_get(base + '/static/core-quota-stats.js')
            self.assertEqual(st_static, 404)

            st_cfg, _, body_cfg = _http_get(base + '/api/config.js')
            self.assertEqual(st_cfg, 200)
            self.assertIn('"personal_panel":{"enabled":false}', body_cfg)
            self.assertNotIn('snapshot_file', body_cfg)
            self.assertNotIn('gcp_config_file', body_cfg)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_opt_in_enabled_merges_sanitized_snapshot_and_redacted_gcp_summary(self):
        with tempfile.TemporaryDirectory() as td:
            snap_p = Path(td) / 'personal-quota.json'
            snap_p.write_text(
                ")]}',\n" + json.dumps({
                    'version': 1,
                    'ts': time.time() - 30,
                    'agents': [{'key': 'agent-a', 'plan': 'pro', 'windows': [{'pool': '5h', 'pct': 12}]}],
                    'google': [{'id': 'acct-2', 'credits': [{'period': '2026-12', 'remaining_usd': 100}]}],
                    'wallet': {'cycle': '2026-12', 'remaining_usd': 44.44},
                }),
                encoding='utf-8',
            )
            gcp_p = Path(td) / 'gcp-accounts.json'
            gcp_p.write_text(json.dumps({
                'defaults': {'prefer_large_vram': True, 'assume_credit_refresh': False},
                'catalog': [],
                'accounts': [{
                    'account_id': 'gcp-u2',
                    'project_id': 'secret-private-proj-id-should-not-leak',
                    'enabled': False,
                    'dry_run': True,
                    'auth_ready': True,
                    'compute_api_enabled': True,
                    'billing_linked': True,
                    'budget_alert_configured': True,
                    'global_gpu_quota_limit': 1,
                    'monthly_budget_usd': 100.0,
                    'shared_other_workload_reserve_usd': 10.0,
                    'lag_and_overage_buffer_usd': 10.0,
                    'hard_stop_usd': 80.0,
                    'preferred_gpu_models': ['nvidia-a100-80gb', 'nvidia-tesla-a100'],
                    'cloud_credits': [{'period': '2026-12', 'remaining_usd': 100.0, 'expires': '2027-12-05', 'applied': True, 'projected': False}],
                }],
            }), encoding='utf-8')

            cfg = _personal.PersonalPanelConfig(
                enabled=True,
                snapshot_file=str(snap_p),
                gcp_config_file=str(gcp_p),
                allow_remote=False,
            )
            srv, base = _start_test_server(
                personal_cfg=cfg,
                dash_extra={'personal_panel': {'enabled': True, 'snapshot_file': str(snap_p)}},
            )
            try:
                # /api/config.js must expose enabled=true WITHOUT leaking filesystem paths
                _, _, body_cfg = _http_get(base + '/api/config.js')
                self.assertIn('"personal_panel":{"enabled":true,"endpoint":"/api/personal","read_only":true}', body_cfg)
                self.assertNotIn(str(snap_p), body_cfg)

                # /api/personal returns 200 with no-store, private + merged GCP summary (without project_id!)
                code, hdrs, body = _http_get(base + '/api/personal')
                self.assertEqual(code, 200)
                self.assertIn('no-store', hdrs.get('Cache-Control', ''))
                self.assertIn('private', hdrs.get('Cache-Control', ''))
                self.assertEqual(hdrs.get('X-Content-Type-Options'), 'nosniff')
                self.assertNotIn('secret-private-proj-id-should-not-leak', body)
                doc = json.loads(body)
                self.assertFalse(doc['stale'])
                self.assertTrue(doc['read_only'])
                self.assertEqual(doc['gcp_gpu']['mode'], 'default_disabled_dry_run')
                self.assertEqual(doc['gcp_gpu']['accounts'][0]['effective_monthly_cap_usd'], 80.0)
                self.assertEqual(doc['gcp_gpu']['accounts'][0]['global_gpu_quota_limit'], 1)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_privacy_gate_fails_closed_on_emails_paths_billing_ids_or_tokens(self):
        """Hiding UI is not protection: any PII/token/path in snapshot must fail closed with HTTP 503."""
        home_sample = '/' + 'Users' + '/alice/secret'
        bad_payloads = [
            {'ts': time.time(), 'agents': [{'note': 'user@example.com'}]},
            {'ts': time.time(), 'agents': [{'note': home_sample}]},
            {'ts': time.time(), 'agents': [{'note': 'billing 012345-abcdef-678901'}]},
            {'ts': time.time(), 'agents': [{'note': 'sk-proj1234567890abcdef'}]},
            {'ts': time.time(), 'agents': [{'note': 'Bearer eyJhbGciOiJIUzI1NiJ9'}]},
        ]
        for bad in bad_payloads:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / 'bad.json'
                p.write_text(json.dumps(bad), encoding='utf-8')
                cfg = _personal.PersonalPanelConfig(enabled=True, snapshot_file=str(p))
                srv, base = _start_test_server(personal_cfg=cfg)
                try:
                    code, _, body = _http_get(base + '/api/personal')
                    self.assertEqual(code, 503)
                    self.assertIn('personal_payload_rejected_by_privacy_gate', body)
                    self.assertNotIn('example.com', body)
                    self.assertNotIn('sk-proj', body)
                finally:
                    srv.shutdown()
                    srv.server_close()

    def test_personal_endpoint_is_strictly_read_only(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'ok.json'
            p.write_text(json.dumps({'ts': time.time(), 'agents': []}), encoding='utf-8')
            cfg = _personal.PersonalPanelConfig(enabled=True, snapshot_file=str(p))
            srv, base = _start_test_server(personal_cfg=cfg)
            try:
                req = urllib.request.Request(
                    base + '/api/personal',
                    data=b'{"x":1}',
                    method='POST',
                    headers={'Content-Type': 'application/json', 'Origin': base},
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as r:
                        code = r.status
                except urllib.error.HTTPError as e:
                    code = e.code
                self.assertIn(code, (403, 405, 409))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_personal_snapshot_inside_public_repo_is_rejected(self):
        inside = Path(_server.STATIC) / 'personal-quota.json'
        cfg = _personal.PersonalPanelConfig(enabled=True, snapshot_file=str(inside))
        with self.assertRaises(_personal.PersonalPrivacyError):
            _personal.load_personal_payload(cfg, forbidden_roots=(_server.STATIC,))


if __name__ == '__main__':
    unittest.main()
