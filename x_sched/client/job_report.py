"""What people read about a job: why it waits, how far it is, why it failed, and where its log and its outputs are."""
import json
import os
import re
import shlex
from collections import Counter
from pathlib import Path

from ..cluster import cluster_json
from ..kernel import schema, workdir


def latest_attempts(snap: dict) -> dict[str, dict]:
    """{job: its last attempt}. One of an earlier job with the same name does not count."""
    tasks, latest = snap.get("tasks") or {}, {}
    for a in (snap.get("attempts") or {}).values():
        name = a.get("task")
        if (a.get("dispatched_ts") or 0) >= ((tasks.get(name) or {}).get("submit_ts") or 0) and (a.get("started_ts") or 0) >= (latest.get(name, {}).get("started_ts") or 0):
            latest[name] = a
    return latest


_ORDER = {state: n for n, state in enumerate(("running", "starting", "pending", "verifying_outputs", "failed", "outputs_missing", "done", "cancelled"))}


def listed(snap: dict, *, state: str = "", line: str = "", everything: bool = False) -> tuple[list[tuple[str, dict, dict]], int]:
    """The jobs to show, as (name, job, its last attempt), and how many are left out.

    Of the jobs that have ended, only the last 10 are shown, unless the user wants `everything` or those in one `state`."""
    last = latest_attempts(snap)
    rows = [(name, task, last.get(name) or {}) for name, task in (snap.get("tasks") or {}).items()
            if state in ("", task.get("state")) and line in ("", task.get("line"))]
    rows.sort(key=lambda row: (_ORDER.get(row[1].get("state"), len(_ORDER)), -(row[1].get("submit_ts") or 0)))
    if everything or state:
        return rows, 0
    ended = sorted((row for row in rows if row[1].get("state") in schema.TERMINAL), key=lambda row: -(row[1].get("finished_ts") or 0))
    old = {name for name, _, _ in ended[10:]}
    return [row for row in rows if row[0] not in old], len(old)


def job_log(name: str, host: str) -> tuple[str, str]:
    """Return (SSH alias, log path) of a job on a node. The alias is empty for this machine; a remote path may start with ~/."""
    state_dir = Path(os.environ.get("XK_STATE_DIR", "~/.xkernel")).expanduser()
    root = alias = ""
    try:
        root = str(json.loads((state_dir / f"agent-{host}.json").read_text(encoding="utf-8")).get("root") or "")
    except (OSError, ValueError):
        pass
    try:
        node = json.loads(cluster_json.find_cluster_config().read_text(encoding="utf-8"))["nodes"][host] or {}
        alias, root = str(node.get("ssh") or ""), root or str(node.get("root") or "")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    path = f"{(root or str(state_dir / 'agents' / host)).rstrip('/')}/logs/{name}.log"
    return alias, path if alias else os.path.expanduser(path)


def tail(alias: str, path: str, lines: int, *, follow: bool = False, ssh: str = "ssh") -> list[str]:
    """The command that reads the end of a log on another machine. The shell there has to expand a leading ~/."""
    quoted = "~/" + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)
    return [ssh, "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", alias, f"tail -n {lines} {'-f ' if follow else ''}{quoted}"]


def never_ran(attempt: dict) -> bool:
    """True if the agent sent the job back before starting it, so there is no log."""
    return attempt.get("state") == "lost" and str(attempt.get("reason") or "").startswith(_NOT_STARTED)


def lost_parent(task: dict) -> str:
    """The job whose failure kept this one from starting, or ''."""
    reason = str((task.get("status") or {}).get("last_transition_reason") or "")
    return reason.removeprefix("after:") if task.get("state") == "failed" and reason.startswith("after:") else ""


def failed_on(doc: dict) -> dict[str, dict]:
    """The last run of a job that failed on each node."""
    return {str(a.get("host") or "?"): a for a in doc.get("attempts") or [] if a.get("reason") and a.get("state") in ("lost", "failed")}


def failure_notes(doc: dict) -> list[str]:
    """Say what went wrong with a job, one line per node, from its /v1/task document."""
    reasons = {**(((doc.get("task") or {}).get("status") or {}).get("excluded") or {}), **{host: str(a["reason"]) for host, a in failed_on(doc).items()}}
    lines, retry = [f"{host}: {_humanize_reason(r)}" for host, r in sorted(reasons.items())], f"x-sched ctl retry {(doc.get('task') or {}).get('id') or 'JOB'}"
    lines += [item_progress(doc)] if any(row["state"] == "failed" for row in doc.get("items") or ()) else []
    if reasons and all("workdir missing on host" in r for r in reasons.values()):
        lines.append(f"No node that can run this job has the project. Copy it to one, then: {retry}. Or send it with the job: "
                     "repeat your x-sched run command with --code .")
    if any("code snapshot would replace" in r for r in reasons.values()):
        lines.append(f"A job or somebody else wrote these files. Move them away, then: {retry}. If jobs write them, "
                     "do not send them: let Git ignore them, or name what to send in --code instead of the whole project, or add them to "
                     "code_exclude in cluster.json. If x-sched may overwrite that workspace, set code_sync: true for the node.")
    task = doc.get("task") or {}
    if task.get("state") == "outputs_missing":
        lines.append(f"# outputs=: {((task.get('status') or {}).get('sync') or {}).get('detail') or 'they were not found'}")
    if (task.get("status") or {}).get("last_transition_reason") == "family_hold" and len(doc.get("attempts") or []) <= int(task.get("max_retries") or 0):
        lines.append("It was not tried again, because this and similar jobs kept failing in the same way.")
    if parent := lost_parent(task):
        lines.append(f"It did not start, because {parent} failed or was cancelled. When that is fixed, retry both: "
                     f"x-sched ctl retry {parent} --cascade. If {parent} is done by now: x-sched ctl retry {task.get('id')}")
    return lines


def item_progress(doc: dict) -> str:
    """How far an array is and which of its items have failed, from its /v1/task document. '' for any other job."""
    rows, failed = doc.get("items") or [], {}
    for i, row in enumerate(rows):
        if row["state"] == "failed":
            rc = row.get("rc")
            failed.setdefault("because its worker stopped" if rc in (None, -1) else f"with exit code {rc}", []).append(str(i))
    count = Counter(row["state"] for row in rows)
    said = [f"{count['done']} of {len(rows)} items done"] + [f"{count[st]} {word}" for st, word in (("leased", "running"), ("todo", "waiting"), ("cancelled", "cancelled")) if count[st]]
    said += [f"item{'s' if len(which) > 1 else ''} {', '.join(which[:10])}{f' and {len(which) - 10} more' if len(which) > 10 else ''} failed {how}" for how, which in failed.items()]
    return "; ".join(said) if rows else ""


def ended(attempt: dict) -> str:
    """How a run of a job ended that was not its last one."""
    return f"{attempt.get('host')}: {_humanize_reason(str(attempt.get('reason') or '')) or 'it was stopped'}"


def copied_to(doc: dict) -> str:
    """Where the copy of a job's results is that `# home=` asks for, or ''."""
    task = doc.get("task") or {}
    sync = (task.get("status") or {}).get("sync") or {}
    if sync.get("state") != "synced" or not sync.get("paths"):
        return ""
    more = f" and {len(sync['paths']) - 3} more" if len(sync["paths"]) > 3 else ""
    return f"copied to {', '.join(workdir.tilde(p) for p in sync['paths'][:3])}{more} on {(task.get('hdr') or {}).get('home') or sync.get('pool')}"


def start_notes(attempt: dict) -> list[str]:
    """What a node reported when it started the job, for example that its copy of a file is another version, or that the node is silent."""
    return [str(x) for x in attempt.get("notes") or []]


# An agent sends a job back with one of these reasons instead of starting it.
_NOT_STARTED = ("lost: workdir missing", "lost: code snapshot", "lost: needs_files missing", "lost: env ", "lost: cannot start")


def _gpu_oom(r: str) -> str:
    """Explain the reason of a job that ran out of GPU memory. '' for any other reason."""
    m = re.search(r"GPU_OOM: (OOM_PHYSICAL|OOM_QUOTA|CO_LOCATION_OOM)?(?:\((?:([\d.]+)G/)?(?:phys=|cap=)?([\d.]+)G[^)]*\))? ?(.*)", r)
    if not m:
        return ""
    kind, used, limit, said = m.groups()
    if kind == "CO_LOCATION_OOM" or r.startswith("CO_LOCATION_OOM"):
        why = "other jobs or programs on this GPU used the rest"
    elif kind == "OOM_QUOTA":
        why = f"it may use {limit} GiB, which is what it asked for" if limit else "it used all that it asked for"
    else:
        why = f"the card has {limit} GiB" if limit else ""
    most = re.match(r"OOM_EXCEEDS_POOL_MAX \((?:need [\d.]+G > pool max|no GPU has more than) ([\d.]+)G; ", r)
    return ("out of GPU memory" + (f" after using {float(used):g} GiB" if used and float(used) else "") + (f": {why}" if why else "")
            + (f", and no GPU offers more than {most[1]} GiB to a job" if most else "")
            + (f" ({said.removesuffix(')')[:90]})" if said and "out of memory" not in said.lower() else ""))


def _humanize_reason(r: str) -> str:
    """Rephrase the most common solver filter messages in plain English (raw text stays available via --json)."""
    r = re.sub(r"^auto-excluded after startup failure \((.*)\); run xctl retry after fixing$", r"\1", r).removeprefix("quick fail ")
    if oom := _gpu_oom(r):
        return oom
    if r.startswith("HOST_OOM"):
        return "x-sched stopped it, because the machine was almost out of memory"
    if r == "lost: agent no longer reports it":
        return "the node does not know this job any more. Maybe it was set up again"
    if m := re.match(r"rc=-1(?!\d)(?:: (.*)| \[log: .*)?", r):
        return "it ended without an exit code: the machine was restarted, or something killed all processes of the job" + (f" (last output: {m[1]})" if m[1] else "")
    r = re.sub(r"^(IMPORT_ERR: |CODE_MISSING_FILE: \S+ \| )", "", r)
    if r.startswith("lost: workdir missing on host: "):
        what = r.removeprefix("lost: workdir missing on host: ")
        return what if re.search(" has no | is only a copy ", what) else f"has no directory {what}"
    if r.startswith("lost: needs_files missing on host: "):
        return f"does not have {r.removeprefix('lost: needs_files missing on host: ')}"
    if m := re.match(r"rc=(-?\d+(?: \(\w+\))?)(?:: *(?:\S+/scripts/\S+: line \d+: )?)?", r):
        rest = r[m.end():]
        return f"exit code {m.group(1)}" + (", without any output" if rest.startswith(" [log: ") else f": {rest}" if rest else "")
    r = r.removeprefix("lost: ")
    m = re.match(r"in use ([\d.]+) GiB/(\d+) jobs?; need ([\d.]+) GiB within ([\d.]+)x([\d.]+)", r)
    if m:
        used, n, need, frac, cap = m.groups()
        return f"{float(used):g} GiB already used by {n} job(s); +{float(need):g} GiB would exceed {float(frac) * 100:.0f}% of {float(cap):g} GiB"
    m = re.match(r"card has (\d+) heavy job\(s\); latest ran (\d+)m, waiting (\d+)m to measure throughput", r)
    if m:
        return f"won't stack next to a heavy job until its throughput is measured (~{max(0, int(m.group(3)) - int(m.group(2)))}m)"
    if m := re.match(r"pool \S+ not in allowed \[(.*)\]", r):
        return f"the job may only run in {m.group(1)}".replace("'", "")
    m = re.match(r"card limit ([\d.]+) GiB < request ([\d.]+) GiB", r)
    if m:
        return f"GPUs too small ({float(m.group(1)):g} GiB usable < {float(m.group(2)):g} GiB requested)"
    return r


def parents(doc: dict) -> str:
    return ", ".join(f"{k} ({v})" for k, v in doc["waiting_for"].items())


def node_note(row: dict) -> str:
    """Why a job does not start on this node, from a row of /v1/why."""
    reason, notes = str(row.get("reason") or ""), [s.split(": ", 1)[1] for s in (row.get("slots") or []) if ": " in s and not s.endswith(": fits now")]
    several = re.match(r"gang needs (\d+) GPUs, only (\d+)/", reason)
    if reason and not several:
        return _humanize_reason(reason)
    said = next((_humanize_reason(n) for n in notes if n != "state down"), "")
    if several:
        return f"the job needs {several[1]} GPUs at once, and {several[2]} can take it now" + (f". About another one: {said}" if said else "")
    more = len(row.get("slots") or ()) - 1
    return said + (f" ({more} more GPU{'s are' if more > 1 else ' is'} not free either)" if more else "") if said else "no usable GPU"


def waits(doc: dict) -> str:
    """One line on why a pending job does not start, from /v1/why. Empty if it is about to start."""
    if doc.get("blocked_reason") or doc.get("waiting_for"):
        return doc.get("blocked_reason") or f"for {parents(doc)}"
    rows = doc.get("hosts") or []
    rows = [r for r in rows if not str(r.get("reason")).startswith("pool ")] or rows       # not the nodes that the user has ruled out
    if any(s.endswith("fits now") for r in rows if not r.get("reason") for s in r.get("slots") or ()):
        return ""
    return "; ".join(f"{r.get('host')}: {node_note(r)}" for r in rows[:4]) + (f"; and {len(rows) - 4} more nodes" if len(rows) > 4 else "")
