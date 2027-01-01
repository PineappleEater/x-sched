"""Google Drive, which rclone on this computer reaches: the proxy on the way, and a key that lasts an hour, for a machine that must not have the
permanent one. The settings of rclone have both: a token for the hour, and the refresh token with which rclone gets the next one."""
from __future__ import annotations

import configparser
import io
import json
import os
import re
import socket
import tempfile
import time
from datetime import datetime
from typing import Callable, NamedTuple
from urllib.parse import urlsplit

_TRIED: dict[str, tuple[float, bool]] = {}           # proxy -> when, and whether it worked


def proxy_answers(proxy: str, timeout: float = 3.0) -> bool:
    """Whether a proxy connects to Google."""
    at = urlsplit(proxy if '://' in proxy else 'http://' + proxy)
    try:
        if not at.hostname or not at.port:
            return False
        with socket.create_connection((at.hostname, at.port), timeout=timeout) as s:
            s.settimeout(timeout)
            s.sendall(b'CONNECT www.googleapis.com:443 HTTP/1.1\r\nHost: www.googleapis.com:443\r\n\r\n')
            said = b''
            while b'\r\n' not in said and len(said) < 256 and (more := s.recv(128)):
                said += more
            return said.startswith((b'HTTP/1.1 200', b'HTTP/1.0 200'))
    except (OSError, ValueError):
        return False


def proxy_variables(proxy: str) -> dict[str, str]:
    """What tells rclone to use `proxy`. Nothing while it does not work, which is tried once a minute."""
    if not proxy:
        return {}
    tried, works = _TRIED.get(proxy, (None, False))
    if tried is None or time.monotonic() - tried >= 60:
        works = proxy_answers(proxy)
        _TRIED[proxy] = time.monotonic(), works
    return {'HTTPS_PROXY': proxy, 'HTTP_PROXY': proxy} if works else {}


def environment(proxy: str) -> dict[str, str]:
    """The environment of rclone on this computer. With `drive.proxy` in cluster.json, no other proxy is for Drive."""
    others = ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy') if proxy else ()
    return {**{k: v for k, v in os.environ.items() if k.lower() not in others}, **proxy_variables(proxy)}


class HourToken(NamedTuple):
    token: dict                # `access_token`, `expiry` and so on, as rclone writes them
    ends: float                # when it is over. 0 if that is not known
    client_id: str             # '' for the shared one of rclone


def _read(conf: str, remote: str) -> tuple[HourToken, configparser.SectionProxy]:
    settings = configparser.RawConfigParser()
    with open(conf, encoding='utf-8') as f:
        settings.read_file(f)
    section = settings[remote]
    token = json.loads(section['token'])
    try:                       # Python 3.10 reads neither `Z` nor a fraction with nine digits
        ends = datetime.fromisoformat(re.sub(r'\.\d+', '', str(token.get('expiry') or '')).replace('Z', '+00:00')).timestamp()
    except ValueError:
        ends = 0.0
    return HourToken(token, ends, str(section.get('client_id') or '').strip()), section


def lasting_token(conf: str, remote: str, spare_s: float, now: float, ask_drive: Callable[[str], object]) -> HourToken:
    """The token of `remote` in the settings file `conf`. If it has less than `spare_s` seconds left, rclone gets a new one: `ask_drive(file)` runs
    it with other settings, for any request to Drive. It only does so when the old token is over, so the file that it reads says that it is.
    Raises OSError, KeyError, ValueError or configparser.Error if the file has no such token."""
    found, section = _read(conf, remote)
    if found.ends - now >= spare_s:
        return found
    with tempfile.TemporaryDirectory(prefix='xk-drive-') as folder:               # only the user can look into it
        text, settings = io.StringIO(), configparser.RawConfigParser()
        settings[remote] = {**section, 'token': json.dumps({**found.token, 'expiry': '2000-01-01T00:00:00Z'})}
        settings.write(text)
        path = os.path.join(folder, 'rclone.conf')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text.getvalue())
        ask_drive(path)
        return max(found, _read(path, remote)[0], key=lambda token: token.ends)
