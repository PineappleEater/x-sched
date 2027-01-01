"""Where the Hub is, and requests to it."""
import functools
import http.client
import json
import os

from ..kernel.agent import Client


def _state_dir():
    return os.path.expanduser(os.environ.get('XK_STATE_DIR', '~/.xkernel'))


@functools.lru_cache(maxsize=8)
def _settings(path, _mtime_ns):
    with open(path, encoding='utf-8') as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError('it is not a JSON object')
    return data


def client_file():
    """Settings that `x-sched up` saves for clients in ~/.xkernel/xctl.json."""
    path = os.path.join(_state_dir(), 'xctl.json')
    try:
        return _settings(path, os.stat(path).st_mtime_ns)
    except (OSError, ValueError):
        return {}


def resolve_client_config(env=os.environ):
    """Resolve (hub_url, principal_id, key_file) from env vars, ~/.xkernel/xctl.json, or cluster.json.
    Eliminates the need to `source ~/.xkernel/env.sh` in every new shell while keeping explicit env vars highest priority."""
    state_dir, d = _state_dir(), client_file()
    cfg_hub, cfg_id, cfg_key = (str(d.get(k) or '').strip() for k in ('hub', 'id', 'key_file'))
    if not cfg_hub or not cfg_key:
        cluster_json = os.environ.get('XK_CLUSTER_CONFIG') or os.path.join(state_dir, 'cluster.json')
        if cluster_json and os.path.isfile(os.path.expanduser(cluster_json)):
            try:
                with open(os.path.expanduser(cluster_json), encoding='utf-8') as fh:
                    cd = json.load(fh) or {}
                c_state = os.path.expanduser(str(cd.get('state_dir') or state_dir))
                listen = str((cd.get('hub') or {}).get('listen') or '127.0.0.1:18800').strip()
                host, _, port = listen.rpartition(':')
                if not cfg_hub and port.isdigit():
                    h = '127.0.0.1' if host in ('', '0.0.0.0', 'localhost', '127.0.0.1') else host
                    cfg_hub = f'http://{h}:{port}'
                if not cfg_key:
                    cfg_key = os.path.join(c_state, 'keys', 'admin.key')
            except (OSError, ValueError):
                pass
    hub_url = env.get('XK_HUB') or cfg_hub or 'http://127.0.0.1:18800'
    who = env.get('XK_ID') or cfg_id or 'admin'
    key_file = os.path.expanduser(env.get('XK_KEY_FILE') or cfg_key or os.path.join(state_dir, 'keys', 'admin.key'))
    return hub_url, who, key_file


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
