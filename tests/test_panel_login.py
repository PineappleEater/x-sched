#!/usr/bin/env python3
"""Only someone with the sign-in link can read or change anything through the panel."""
from __future__ import annotations

import http.client
import http.server
import io
import json
import re
import threading
import unittest
from contextlib import redirect_stdout

from x_sched.panel import auth, server

KEY = b"panel-key"
TOKEN = auth.login_token(KEY)


class PanelLoginTests(unittest.TestCase):
    def start(self, *argv: str, key: bytes | None = KEY) -> int:
        out = io.StringIO()
        real = auth.Login
        auth.Login = lambda _key, required=True: real(key, required)            # --demo has no key file
        try:
            with redirect_stdout(out):
                srv = server.make_server(["--demo", "--port", "0", *argv])
        finally:
            auth.Login = real
        self.printed = out.getvalue()
        threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        return srv.server_port

    def request(self, port: int, method: str, path: str, body: str | None = None, **headers: str):
        con = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            con.request(method, path, body=body, headers={k.replace("_", "-"): v for k, v in headers.items()})
            r = con.getresponse()
            return r.status, dict(r.getheaders()), r.read().decode("utf-8", "replace")
        finally:
            con.close()


class SignInTests(PanelLoginTests):
    def setUp(self):
        # The demo normally needs no sign-in. Require it here to test every route against synthetic data.
        real = auth.Login.__init__
        self.addCleanup(setattr, auth.Login, "__init__", real)
        auth.Login.__init__ = lambda login, key, required=True: real(login, key, True)
        self.port = self.start()

    def test_nothing_but_the_sign_in_page_is_served_without_the_link(self):
        for path in ("/", "/index.html", "/?token=wrong", "/?token="):
            status, headers, body = self.request(self.port, "GET", path)
            self.assertEqual(status, 401, path)
            self.assertIn('name="token"', body)
            self.assertNotIn("__DASH_CONFIG", body)
            self.assertNotIn("Set-Cookie", headers)
        paths = ("/api/live", "/api/live-gpu", "/api/policy", "/api/snapshot", "/api/config.js", "/api/write-token", "/api/history",
                 "/api/timeline?range=24h", "/api/dashboard-events", "/api/personal", "/api/core", "/api/trends?asset=trend-chart.js",
                 "/static/index.html", "/api/write-tasks/x", "/nothing-here")
        for path in paths:
            status, _, body = self.request(self.port, "GET", path)
            self.assertEqual((path, status, list(json.loads(body))), (path, 401, ["error"]))
        for path in ("/api/policy/apply", "/api/core/mute", "/api/demo/action"):
            status, _, body = self.request(self.port, "POST", path, "{}", Content_Type="application/json", Origin=f"http://127.0.0.1:{self.port}")
            self.assertEqual((path, status, list(json.loads(body))), (path, 401, ["error"]), "a rejected write must not hand out a write token")
        for path in ("/static/polish.css", "/favicon.svg"):
            self.assertEqual(self.request(self.port, "GET", path)[0], 200, path)

    def test_the_link_signs_in_and_leaves_the_address_bar(self):
        self.assertIn(f"/?token={TOKEN}", self.printed)
        status, headers, _ = self.request(self.port, "GET", f"/?lang=zh&token={TOKEN}")
        self.assertEqual((status, headers["Location"]), (303, "/?lang=zh"))
        self.assertRegex(headers["Set-Cookie"], r"^xsched_[0-9a-f]{8}=[0-9a-f]{64}; Path=/; Max-Age=\d+; HttpOnly; SameSite=Lax$")
        cookie = headers["Set-Cookie"].split(";")[0]
        self.assertNotIn(TOKEN, cookie)
        self.assertIn("__DASH_CONFIG", self.request(self.port, "GET", "/", Cookie=f"other=1; {cookie}")[2])
        self.assertEqual(self.request(self.port, "GET", "/api/live", Cookie=cookie)[0], 200)
        self.assertEqual(self.request(self.port, "GET", "/api/live", Cookie=cookie[:-1] + "x")[0], 401)
        self.assertEqual(self.request(self.port, "GET", "/?token=outdated", Cookie=cookie)[0], 303, "already signed in")
        self.assertEqual(self.request(self.port, "GET", "/api/live", Authorization=f"Bearer {TOKEN}")[0], 200)
        self.assertEqual(self.request(self.port, "GET", "/api/live", Authorization="Bearer x\xe9")[0], 401)

    def test_sign_in_page_follows_the_browser_language(self):
        for language, words in (("en-US,en;q=0.9", "Sign in to x-sched"), ("zh-CN,zh;q=0.9", "\u767b\u5f55 x-sched")):
            self.assertIn(words, self.request(self.port, "GET", "/", Accept_Language=language)[2])

    def test_only_the_real_panel_passes_the_check_before_the_link_is_printed(self):
        self.assertEqual(auth.probe(self.port, TOKEN, True), "ok")
        self.assertEqual(auth.probe(self.port, TOKEN, False), "foreign", "other login setting: must restart")
        self.assertEqual(auth.probe(self.port, auth.login_token(b"another cluster"), True), "foreign")
        first, second = (json.loads(self.request(self.port, "GET", f"/api/ping?nonce={n}")[2])["proof"] for n in "ab")
        self.assertNotEqual(first, second)

        class Other(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"proof": first, "login": True}).encode()      # a recorded proof
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.HTTPServer(("127.0.0.1", 0), Other)
        threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
        self.assertEqual(auth.probe(srv.server_port, TOKEN, True), "foreign")
        srv.shutdown()
        srv.server_close()
        self.assertEqual(auth.probe(srv.server_port, TOKEN, True), "down")


class WithoutSignInTests(PanelLoginTests):
    def test_demo_needs_no_sign_in(self):
        port = self.start()
        self.assertIsNone(re.search("token", self.printed))
        self.assertEqual(self.request(port, "GET", "/api/live")[0], 200)
        self.assertNotIn("location.reload()", self.request(port, "GET", "/")[2].split("</script>")[0])


if __name__ == "__main__":
    unittest.main()
