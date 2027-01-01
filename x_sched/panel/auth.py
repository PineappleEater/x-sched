"""Panel sign-in.

A loopback port is open to every account on a shared server, and the panel can lend GPUs and change policy. So
`x-sched up` prints a link with a token derived from the panel's Hub key, and opening it once sets a cookie.
"""
from __future__ import annotations

import hashlib
import hmac
import html
import http.client
import json
import re
import secrets

COOKIE_MAX_AGE_S = 30 * 86400
# A page left open past its cookie, or past a key change, goes back to the sign-in page instead of showing errors.
RELOAD_ON_401_JS = ("(()=>{const f=window.fetch;window.fetch=async(...a)=>{const r=await f(...a);"
                    "if(r.status===401)location.reload();return r}})();")
HINT = "Run `x-sched up` on the machine that runs the Hub and open the link it prints. You can also paste the token from that link here."
REJECTED = "This token is not valid for this dashboard. Run `x-sched up` again and use the link it prints."
_PAGE = """<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><title>x-sched</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="/favicon.svg">
<style>:root{{color-scheme:light dark}}body{{font:16px/1.6 system-ui,sans-serif;max-width:27rem;margin:16vh auto;padding:0 1.25rem}}
h1{{font-size:1.3rem;margin:0 0 .5rem}}p{{margin:0 0 1.25rem}}.bad{{color:light-dark(#b3261e,#f2b8b5)}}label{{display:block;margin-bottom:.35rem}}
code{{font:.9em ui-monospace,Menlo,Consolas,monospace;padding:.1em .3em;border-radius:4px;background:light-dark(#eef1f5,#2a2f37)}}
form div{{display:flex;gap:.5rem}}input{{flex:1;min-width:0}}input,button{{font:inherit;padding:.45rem .7rem}}</style></head>
<body><h1>{title}</h1><p{bad}>{hint}</p><form action="/"><label for="t">{field}</label>
<div><input id="t" name="token" type="password" autocomplete="current-password" autofocus required><button>{button}</button></div></form></body></html>"""


def _mac(secret: bytes, text: str) -> str:
    return hmac.new(secret, text.encode("utf-8", "replace"), hashlib.sha256).hexdigest()


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8", "replace"), b.encode())


def login_token(key: bytes) -> str:
    """The same key always gives the same token, so links and cookies survive a panel restart."""
    return _mac(key, "x-sched panel login")[:40]


class Login:
    def __init__(self, key: bytes | None, required: bool = True):
        self.token = login_token(key) if key else secrets.token_hex(20)
        self.required = required
        self._session = _mac(self.token.encode(), "session")
        # Browsers share cookies between ports of one host, so every cluster needs its own name.
        self._cookie = "xsched_" + hashlib.sha256(self.token.encode()).hexdigest()[:8]

    def allowed(self, headers) -> bool:
        if not self.required:
            return True
        scheme, _, given = (headers.get("Authorization") or "").partition(" ")
        if scheme.lower() == "bearer" and _same(given.strip(), self.token):
            return True
        for part in ";".join(headers.get_all("Cookie") or []).split(";"):
            name, _, value = part.strip().partition("=")
            if name == self._cookie and _same(value, self._session):
                return True
        return False

    def accepts(self, token: str) -> bool:
        return _same(token, self.token)

    def set_cookie(self) -> str:
        return f"{self._cookie}={self._session}; Path=/; Max-Age={COOKIE_MAX_AGE_S}; HttpOnly; SameSite=Lax"

    def ping(self, nonce: str) -> dict:
        return {"proof": _mac(self.token.encode(), "ping\n" + nonce), "login": self.required}

    def page(self, lang: str, texts: dict, rejected: bool) -> bytes:
        """`texts` has the translations of the English texts."""
        def t(text):
            return re.sub("`([^`]+)`", r"<code>\1</code>", html.escape(texts.get(text, text)))

        return _PAGE.format(lang=lang, title=t("Sign in to x-sched"), field=t("Token"), button=t("Open"), bad=' class="bad"' if rejected else "",
                            hint=t(REJECTED if rejected else HINT)).encode()


def probe(port: int, token: str, required: bool, timeout: float = 1.0) -> str:
    """`ok`: our panel with the wanted login setting. `down`: nothing listens. `foreign`: anything else.

    `up` must not print a link with the token before this check: another account could be listening on the port."""
    nonce = secrets.token_hex(16)
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        con.request("GET", f"/api/ping?nonce={nonce}")
        reply = json.loads(con.getresponse().read(4096))
        proven = _same(str(reply["proof"]), _mac(token.encode(), "ping\n" + nonce))
        return "ok" if proven and reply.get("login") is required else "foreign"
    except ConnectionRefusedError:
        return "down"
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return "foreign"
    finally:
        con.close()
