"""Where the Hub is, and requests to it."""
import functools
import http.client
import json
import os

from ..cluster import cluster_json
from ..kernel.agent import Client


@functools.lru_cache(maxsize=8)
def read_settings(path, _mtime_ns):
    with open(path, encoding='utf-8') as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError('it is not a JSON object')
    return data


def client_file():
    """What `x-sched up` has saved for the commands on this computer, in xctl.json."""
    path = os.path.join(cluster_json.state_dir(), 'xctl.json')
    try:
        return read_settings(path, os.stat(path).st_mtime_ns)
    except (OSError, ValueError):
        return {}


def resolve_client_config(env=os.environ):
    """The address of the Hub, who asks it, and the file with the key. `$XK_HUB`, `$XK_ID` and `$XK_KEY_FILE` go before what `x-sched up` has saved,
    and that before cluster.json, so that no shell has to source env.sh."""
    saved = client_file()
    said = lambda key: str(saved.get(key) or '').strip()
    host, port = cluster_json.parse_host_port(str((cluster_json.load_cluster_profile().get('hub') or {}).get('listen') or ''))
    hub_url = env.get('XK_HUB') or said('hub') or f"http://{'127.0.0.1' if host in ('0.0.0.0', 'localhost') else host}:{port}"
    key_file = env.get('XK_KEY_FILE') or said('key_file') or os.path.join(cluster_json.state_dir(), 'keys', 'admin.key')
    return hub_url, env.get('XK_ID') or said('id') or 'admin', os.path.expanduser(key_file)


class NotInitialized(SystemExit):
    """There is no key file yet. A SystemExit so that library callers see the same behaviour as before."""


class _HubClient(Client):
    key_file = ''

    def call(self, *args, **kwargs):
        try:
            return super().call(*args, **kwargs)
        except (OSError, http.client.HTTPException, ValueError) as e:
            e.hub_target = (self.hub, self.key_file)      # lets x_sched.user_errors name the Hub and key
            raise


def client():
    hub_url, who, key_file = resolve_client_config()
    if not os.path.isfile(key_file):
        raise NotInitialized(
            f"x-sched is not initialized yet (missing key file: {key_file}).\n"
            "Start a local cluster with:  x-sched up\n"
            "Or try the zero-setup demo:  x-sched demo"
        )
    with open(key_file, 'rb') as fh:
        key = fh.read().strip()
    hub = _HubClient(hub_url, who, key)
    hub.key_file = key_file
    return hub


def post(path, obj, actor=None):
    return client().call('POST', path, dict(obj, actor=actor or os.environ.get('XP_ACTOR')))


def get(path):
    return client().call('GET', path)
