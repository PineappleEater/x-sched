"""Signed requests to the Hub. A reply counts only if it is signed too."""
from __future__ import annotations

import hashlib
import hmac
import json
import time
import urllib.request


def sign(key: bytes, method: str, path: str, body: bytes, ts: str) -> str:
    msg = f'{method}\n{path}\n{ts}\n{hashlib.sha256(body).hexdigest()}'.encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def sign_reply(key: bytes, req_sig: str, status: int, body: bytes) -> str:
    """Sign a Hub reply together with the request it answers, so a recorded reply cannot be reused for another request."""
    msg = f'reply\n{req_sig}\n{int(status)}\n{hashlib.sha256(body).hexdigest()}'.encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


class UnverifiedHub(OSError):
    """The reply was not signed with this cluster's key, so nothing in it (jobs, agent code) may be trusted."""


class Client:
    """HMAC-signed JSON HTTP client (bypasses system proxies; hub is on loopback or private network).

    Replies are verified too. On a shared server any local account can listen on the Hub's port while the Hub or its
    SSH tunnel is down, and the agent runs whatever its Hub tells it to."""

    proven = set()                                       # (address, key) of each Hub whose last reply to this process was verified

    def __init__(self, hub: str, who: str, key: bytes):
        self.hub, self.who, self.key = hub.rstrip('/'), who, key
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(self, method, path, obj=None, timeout=30.0, raw=False):
        me, path = (self.hub, self.key), urllib.parse.quote(path, safe="/?&=%~:,+@!$'()*;", errors='surrogateescape')      # names in any language
        if method == 'POST' and me not in self.proven:   # a Hub up to 3.4.1 would act on this request before its reply gives it away
            self.call('GET', '/v1/attempts?since=inf', timeout=timeout)
        body = json.dumps(obj).encode() if obj is not None else b''
        ts = repr(time.time())
        sig = sign(self.key, method, path, body, ts)
        req = urllib.request.Request(self.hub + path, data=body if method == 'POST' else None, method=method, headers={
            'Content-Type': 'application/json', 'X-XK-Id': self.who, 'X-XK-Ts': ts, 'X-XK-Sig': sig})
        with self.opener.open(req, timeout=timeout) as r:
            data, status, got = r.read(), r.status, r.headers.get('X-XK-Reply-Sig') or ''
        if not self.key or not hmac.compare_digest(got.encode('utf-8', 'replace'), sign_reply(self.key, sig, status, data).encode()):
            self.proven.discard(me)
            raise UnverifiedHub(f"the reply from {self.hub} is not signed with this cluster's key: "
                                'an older Hub is still running, or another program is using its port')
        self.proven.add(me)
        return data if raw else json.loads(data)
