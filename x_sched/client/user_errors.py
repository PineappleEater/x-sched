"""Plain-language messages for failures the user can act on; anything else keeps its traceback."""
from __future__ import annotations

import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.parse

from ..cluster import cluster_json
from ..kernel import hooks
from ..kernel.agent import UnverifiedHub
from . import hub_api

_NO_TASK = re.compile(r"^(?:no such task: (.+)|KeyError: [\"']no task (.+)[\"'])$")

# What a request to the Hub can raise. `_HubClient` marks these with `hub_target`; the same types from elsewhere are bugs.
HUB_ERRORS = (OSError, http.client.HTTPException, ValueError)


def no_job(name: str) -> str:
    return f"No job named {name}. List jobs with: x-sched ps --all"


def _own(url: str) -> bool:
    """Whether this is the Hub that `x-sched up` starts on this machine, and not another one that XK_HUB names."""
    return urllib.parse.urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1") and url == hub_api.resolve_client_config({})[0].rstrip("/")


def _fix(url: str) -> str:
    if _own(url):
        return "Run `x-sched up`. It starts or restarts the Hub, or names the program that uses its port. Running jobs continue."
    return "Check the XK_HUB and XK_KEY_FILE settings, or run `x-sched up` on the machine of the Hub."


def _no_answer(url: str, exc: BaseException) -> str:
    cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if not url.startswith(("http://", "https://")) or isinstance(cause, (ValueError, http.client.InvalidURL)):
        return f"{url} is not the address of a Hub. Check the XK_HUB setting. An address looks like http://127.0.0.1:18800."
    log = os.path.join(cluster_json.state_dir(), "logs", "hub.log")
    if isinstance(cause, TimeoutError):
        return f"The Hub at {url} did not answer in time. Try again. " + (
            f"If this goes on, look at {log}." if _own(url) else "If this goes on, check the connection to that machine.")
    if isinstance(cause, ConnectionRefusedError) and _own(url):
        return f"x-sched is not running (could not reach the Hub at {url}). Start it with: x-sched up"
    if isinstance(exc, urllib.error.URLError) or not _own(url):
        return f"Could not reach the Hub at {url} ({cause}). Check that it is running there, and the XK_HUB setting."
    return f"The program at {url} closed the connection without an answer. If it is the Hub, {log} says why. {_fix(url)}"


def explain(exc: BaseException) -> str | None:
    """Return a short message with a next step for an expected failure, or None."""
    if isinstance(exc, (hub_api.NotInitialized, cluster_json.ClusterConfigMissing, cluster_json.ClusterConfigError)):
        return str(exc)
    target = getattr(exc, "hub_target", None)
    if target is None:
        return None
    url, key_file = target
    if isinstance(exc, UnverifiedHub):
        return (f"The program at {url} did not sign its answer with the key of this cluster. "
                f"It is a Hub from an older x-sched, or another program that uses the port. {_fix(url)}")
    if not isinstance(exc, urllib.error.HTTPError):
        return _no_answer(url, exc)
    try:
        detail = str(json.loads(exc.read())["error"])
    except (*HUB_ERRORS, KeyError, TypeError):
        return f"The program at {url} answered with HTTP {exc.code}. That is probably not the x-sched Hub. {_fix(url)}"
    if exc.code == 401:
        return (f"The Hub at {url} rejected the key in {key_file}. {_fix(url)} "
                "If the Hub is on another machine, the two clocks must agree to within 5 minutes.")
    if missing := _NO_TASK.match(detail):
        return no_job(missing[1] or missing[2])
    return f"The Hub refused this request: {detail.removeprefix('ValueError: ')}"


def run_guarded(fn, argv: list[str], *, wants_json):
    """Run a command line entry point, turning expected failures into a message and a non-zero exit code."""
    debug, folder = os.environ.get("XSCHED_DEBUG") == "1", hooks.configure(cluster_json.state_dir())
    try:
        return fn(argv)
    except KeyboardInterrupt:
        if debug:
            raise
        return 130
    except (*HUB_ERRORS, hub_api.NotInitialized) as exc:
        message = None if debug else explain(exc)
        if message is None:
            raise
        if wants_json(argv):
            print(json.dumps({"ok": False, "error": message}, ensure_ascii=False, indent=2))
        else:
            print(message, file=sys.stderr)
        return 1
    finally:
        hooks.configure(folder)
