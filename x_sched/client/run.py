"""`x-sched run`: reads the command and its options, sends the job or the sweep, and with --wait follows it to its end."""
import argparse
import json
import os
import re
import shlex
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..kernel import job_env, provenance, schema, workdir
from . import checks, hub_api, job_command, job_report, job_spec, send_code, sweep


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="x-sched run",
        description="Submit a command or shell script to the cluster (zero boilerplate)",
        usage="x-sched run [options] [--] <command or script...>\n"
              "       x-sched run [options] --sweep PATH [PATH ...] -- <command...>",
        epilog='Example: x-sched run --dry-run --sweep "configs/*.yaml" -- python train.py --config "{config}"',
    )
    ap.add_argument("-n", "--name", default="", help="Job name or sweep prefix (derived from the command by default)")
    ap.add_argument("--sweep", nargs="+", action="extend", metavar="PATH",
                    help="One job per file or glob match. Replace {config} in arguments or append --config PATH")
    ap.add_argument("--dry-run", action="store_true", help="Preview jobs locally without submitting or waiting")
    ap.add_argument("-C", "--workdir", default="", metavar="DIR",
                    help="Directory to run in (default: the current one). The job goes to a node that has it, unless you use --code")
    ap.add_argument("--code", action=job_spec.Several, default="", metavar="PATHS",
                    help="Send these files or directories with the job (a,b or --code a --code b), and what the command uses, for nodes without a "
                         "copy. Use . for the whole project, except for what Git ignores")
    ap.add_argument("-e", "--env", action="append", default=[], metavar="NAME[=VALUE]",
                    help="Give the job this variable of your shell, or one with this value. Repeat it for more. Of the others "
                         "here, it gets only the active virtual or conda environment")
    ap.add_argument("--header", dest="headers", action="append", default=[], metavar="NAME=VALUE",
                    help="What a line `# NAME=VALUE` in a .sh script says, for example kind=eval. Repeat it for more. docs/job-headers.md lists them")
    ap.add_argument("-g", "--gpu", "--gpu-gib", dest="gpu", default=None,
                    help="VRAM per GPU, e.g. 12G, 24, 0 for CPU-only (default: 4G for GPU jobs)")
    ap.add_argument("--gpus", type=int, default=None, help="Number of GPUs on a single host (gang scheduling)")
    ap.add_argument("--cpu-only", action="store_true", help="Run as a pure CPU job (gpu_gib=0)")
    ap.add_argument("-c", "--cpu", type=int, default=None, help="CPU cores (default: 4 for GPU, 1 for CPU-only)")
    ap.add_argument("-m", "--ram", "--mem", dest="ram", default=None, help="Host RAM request, e.g. 16G")
    ap.add_argument("-p", "--priority", type=int, default=None, help="Job priority (lower runs first; default: 5, or what # priority= in the script says)")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--node", "--host", dest="node", action=job_spec.Several, default="", help="Run only on this node, or on one of a,b")
    where.add_argument("--pool", action=job_spec.Several, default="", help="Run only in this storage/compute pool, or in one of a,b")
    ap.add_argument("--after", action=job_spec.Several, default="", help="Comma-separated job names that must finish first")
    ap.add_argument("--retries", type=int, default=None, metavar="N",
                    help="If the job fails, run it again from the start, up to N times (default: 0, or what # max_retries= in the script says)")
    ap.add_argument("--line", default="", help="Project line / fair-share group (default: default, or what # line= in the script says)")
    ap.add_argument("--issuer", default="", help="Explicit submitting agent/session key (e.g. antigravity:<id>, codex:<id>, claude:<id>, opencode:<id>)")
    ap.add_argument("--agent", default="", help="Submitting agent name (e.g. antigravity, codex, claude-code, opencode, cursor)")
    ap.add_argument("--session", default="", help="Submitting session/conversation ID (paired with --agent or full <agent>:<id>)")
    ap.add_argument("--exclusive", action="store_true", help="Request exclusive whole-GPU access")
    ap.add_argument("-w", "--wait", action="store_true", help="Wait for job completion and exit with its status")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command or script to run")
    return ap


@dataclass
class _Command:
    """What follows the options of `x-sched run`, and the script of the job that it makes."""

    tokens: list[str]
    path: str                   # the shell script whose headers count, or ''
    is_script: bool             # the command is that script
    preamble: str               # what stands before the command in `text`, '' if the command is a script
    text: str
    by_name: dict               # the header fields that --header gives
    header: dict                # these, and what the headers in `text` say


def _read_command(ap: argparse.ArgumentParser, args: argparse.Namespace) -> _Command:
    """Read the command and the script that it names. Exit with a usage error if that cannot be done."""
    tokens = list(args.cmd)
    if args.sweep and tokens[:1] != ["--"]:
        ap.error("--sweep requires a command after --")
    if tokens and tokens[0] == "--":
        tokens = tokens[1:]
    if not tokens or not tokens[0].strip():
        ap.error("expected a command or script, e.g.: x-sched run -- python train.py")

    script_file = os.path.join(workdir.absolute(args.workdir), tokens[0]) if len(tokens) == 1 and tokens[0].endswith(".sh") else ""
    is_script = os.path.isfile(script_file)
    if script_file and not is_script and os.path.isdir(os.path.dirname(script_file)) and os.path.isfile(tokens[0]):
        ap.error(f"{args.workdir} has no {tokens[0]}. With -C, the paths in a command start in that directory.")
    if is_script:
        path, preamble = script_file, ""
        text = Path(script_file).read_text(encoding="utf-8")
    else:
        path, declared = job_command.called_script(tokens, args.workdir)
        preamble = job_command.preamble(declared)
        cmd_str = shlex.join(tokens) if len(tokens) > 1 else tokens[0]
        text = f"{preamble}{cmd_str}\n"
    try:
        header = schema.header(text)
    except ValueError as exc:
        ap.error(f"{path}: {exc}" if path else str(exc))
    try:
        by_name = job_spec.headers_by_name(args.headers)
    except ValueError as exc:
        ap.error(f"--header: {exc}")
    return _Command(tokens, path, is_script, preamble, text, by_name, {**header, **by_name})


def _make_header(args: argparse.Namespace, command: _Command) -> tuple[dict, int]:
    """The header fields that the options ask for, and the number of GPUs."""
    return job_command.job_header(
        command.text, command.by_name, line=args.line, priority=args.priority, cpu_only=args.cpu_only, gpu_gib=args.gpu, gpus=args.gpus, cpu=args.cpu,
        ram_gib=None if args.ram is None else job_command.parse_gib(args.ram), exclusive=args.exclusive,
        after=job_command.comma_list(args.after), retries=args.retries, pools=job_command.comma_list(args.pool),
        machines=job_command.comma_list(args.node), code=job_command.comma_list(args.code))


def _make_tasks(ap: argparse.ArgumentParser, args: argparse.Namespace, command: _Command, header: dict, location: dict) -> tuple[list[dict], dict[str, str]]:
    """The jobs to send: one, or with --sweep one per settings file. Also return {job: its settings file}."""
    name = args.name.strip()
    if not args.sweep:
        return [{"name": name or job_command.auto_job_name(command.tokens), "script": command.text, "header": header}], {}
    try:
        rows = sweep.plan(args.sweep, command.tokens, name or job_command.job_stem(command.tokens), command.text if command.is_script else None,
                          workdir=workdir.absolute(chosen) if (chosen := args.workdir or command.header.get("workdir")) else "")
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    configs = {job: path for job, path, _ in rows}
    tasks = [{"name": job, "script": command.preamble + text, "header": {**header, **send_code.sweep_input(location, path)}} for job, path, text in rows]
    return tasks, configs


def _print_dry_run(args: argparse.Namespace, tasks: list[dict], configs: dict[str, str], preamble: str, where: str, notes: list[str]) -> int:
    """Print the jobs that would be sent, without the values of secret variables."""
    for task in tasks:
        if passed := task["header"].get("env_vars"):
            task["header"] = {**task["header"], "env_vars": job_env.shown(passed)}
    if args.json:
        if args.sweep:
            for task in tasks:
                task["config"] = configs[task["name"]]
        print(json.dumps({"ok": True, "dry_run": True, "count": len(tasks), "tasks": tasks, **({"warnings": notes} if notes else {})}, ensure_ascii=False, indent=2))
    else:
        print(f"Dry run: {len(tasks)} {'task' if len(tasks) == 1 else 'tasks'}, no jobs submitted")
        print(f"  Runs in: {where}")
        for task in tasks:
            print(f"[{task['name']}] {task['script'].removeprefix(preamble).rstrip()}")
        for note in notes:
            print(f"Warning: {note}", file=sys.stderr)
    return 0


def _refused(args: argparse.Namespace, tasks: list[dict], configs: dict[str, str], refused: checks.Rejected, notes: list[str]) -> int:
    """Say why no job was sent. Return the exit code."""
    if args.json:
        rows = [{"name": task["name"], **({"config": configs[task["name"]]} if args.sweep else {}), "ok": False} for task in tasks]
        print(json.dumps({"ok": False, **({"count": len(rows), "tasks": rows} if args.sweep else {"name": rows[0]["name"]}), "rejected": refused.reasons,
                          **({"warnings": notes} if notes else {})}, ensure_ascii=False, indent=2))
        return 1
    for note in notes:
        print(f"Warning: {note}", file=sys.stderr)
    print(refused, file=sys.stderr)
    if any("`# " in reason for reason in refused.reasons):
        print("A line `# name=value` goes into the .sh script of the job. Without a script, use --header name=value.", file=sys.stderr)
    return 1


def _job_result(args: argparse.Namespace, task: dict, gpus: int, res: dict, where: str, notes: list[str]) -> int:
    """Say what became of the one job that was sent, and with --wait follow it to its end. Return the exit code."""
    job_name = task["name"]
    rejected = res.get("rejected") or {}
    if job_name in rejected:
        why = rejected[job_name]
        if args.json:
            print(json.dumps({"ok": False, "name": job_name, "rejected": why}, ensure_ascii=False, indent=2))
        else:
            print(f"Rejected {job_name}: {'; '.join(why) if isinstance(why, list) else why}", file=sys.stderr)
        return 1

    warnings = _submit_warnings(notes, res, args.json)
    if args.wait:
        result = wait_for_jobs([job_name], args.json)[job_name]
        if warnings:
            result["warnings"] = warnings
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        rc = result["rc"]
        return 0 if result["ok"] else (int(rc) if isinstance(rc, int) and rc > 0 else 1)

    gpu_gib, cpu = task["header"]["gpu_gib"], task["header"]["cpu"]
    if args.json:
        payload = {"ok": True, "name": job_name, "gpu_gib": gpu_gib, "gpus": gpus, "cpu": cpu, "runs_in": where, "result": res}
        if warnings:
            payload["warnings"] = warnings
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        res_s = f"{gpus} GPU · {gpu_gib:g} GiB · {cpu} CPU" if gpu_gib > 0 else f"CPU-only · {cpu} CPU"
        print(f"Submitted {job_name} ({res_s})")
        print(f"  Runs in: {where}")
        print("  Track:   x-sched ps")
        print(f"  Logs:    x-sched logs {job_name}")
        print(f"  Explain: x-sched why {job_name}")
    return 0


def cmd_run(argv: list[str]) -> int:
    ap = parser()
    args = ap.parse_args(argv)
    command = _read_command(ap, args)
    try:
        header, gpus = _make_header(args, command)
        location, where = job_command.locate({**command.header, **header}, command.text, args.workdir, ask_hub=not args.dry_run)
        passed = job_env.parse(args.env)
    except ValueError as exc:
        ap.error(str(exc))
    header.update(location)
    if passed:
        header["env_vars"] = passed
    notes = job_command.header_warnings(command.path) + job_command.unread_headers(command.tokens, args.workdir)
    env_dir = workdir.absolute(args.workdir or str(command.header.get("workdir") or ""))
    notes += job_command.env_warnings(command.text, env_dir, passed, location.get("dir_files"), {**command.header, **header})
    explicit_issuer = args.issuer.strip() or (provenance.format_session_key(args.agent, args.session) if (args.agent or args.session) else "")
    if explicit_issuer:
        header["issuer"] = explicit_issuer

    tasks, configs = _make_tasks(ap, args, command, header, location)
    actor = job_spec.stamp_provenance(tasks, explicit_issuer=explicit_issuer or None)
    try:
        checks.ask_gates(tasks, root=env_dir, actor=actor, dry=args.dry_run, say=notes.append)
    except checks.Rejected as refused:
        return _refused(args, tasks, configs, refused, notes)
    if args.dry_run:
        return _print_dry_run(args, tasks, configs, command.preamble, where, notes)
    if not location.get("workdir"):
        send_code.ship_code(tasks, args.workdir or None)
    res = hub_api.post("/v1/submit", {"tasks": tasks}, actor=actor)
    if args.sweep:
        return _sweep_result(configs, res, args, where, notes)
    return _job_result(args, tasks[0], gpus, res, where, notes)


def _submit_warnings(notes: list[str], res: dict, as_json: bool) -> list[str]:
    """Distinct warnings for this submission, ours and those of the Hub, printed to stderr unless they go into the JSON output."""
    found = list(dict.fromkeys([*notes, *(w for text in (res.get("warnings") or {}).values() for w in str(text).split(" | "))]))
    if not as_json:
        for w in found:
            print(f"Warning: {w}", file=sys.stderr)
    return found


def _sweep_result(configs: dict[str, str], res: dict, args: argparse.Namespace, where: str, notes: list[str]) -> int:
    accepted = Counter(res.get("accepted") or [])
    rejected = res.get("rejected") or {}
    jobs, rows = [], []
    for name, path in configs.items():
        row = {"name": name, "config": path}
        if name in rejected or accepted[name] != 1:
            why = rejected.get(name, "duplicate acceptance" if accepted[name] else "missing submission result")
            row.update(ok=False, rejected=why)
            if not args.json:
                reason = "; ".join(why) if isinstance(why, list) else why
                print(f"Submission error for {name} ({path}): {reason}", file=sys.stderr)
        else:
            jobs.append(name)
            row.update(ok=True)
            if not args.json:
                print(f"Submitted {name} ({path})")
        rows.append(row)
    warnings = _submit_warnings(notes if jobs else [], res, args.json)
    if args.wait:
        results = wait_for_jobs(jobs, args.json)
        for row in rows:
            row.update(results.get(row["name"], {}))
    ok = all(row["ok"] for row in rows)
    if args.json:
        payload = {"ok": ok, "count": len(rows), "runs_in": where, "tasks": rows, "result": res}
        if warnings:
            payload["warnings"] = warnings
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Submitted {len(jobs)}/{len(rows)} tasks")
        print(f"  Runs in: {where}")
    return 0 if ok else 1


def _as_printed(state: str, attempt: dict) -> str:
    """The state of a job and where it is, like `running on gpu01/0`."""
    if state == "running" and not attempt.get("started_ts"):           # a node that lacks the directory of the job hands it back
        state = "starting"
    return f"{state} on {attempt['slot']}" if attempt.get("slot") and state != "pending" else state


def _tell_news(name: str, doc: dict, before: str, told: set) -> None:
    """Print what has happened to a job: runs that ended and are repeated, its state if it is not as `before`, and notes on its start."""
    def once(key, line: str) -> None:
        if key not in told:
            told.add(key)
            print(f"[{name}] {line}", file=sys.stderr, flush=True)

    state, attempts = doc["task"]["state"], doc.get("attempts") or [{}]
    runs = [a for a in attempts if a.get("started_ts")]
    for a in runs[:-1] if state in schema.TERMINAL else runs:
        if a.get("state") in ("failed", "lost", "preempted"):
            once(a["id"], f"{job_report.ended(a)}. It runs again")
    if (now := _as_printed(state, attempts[-1])) != before:
        print(f"[{name}] {now}", flush=True)
    for line in job_report.start_notes(attempts[-1]):
        once((attempts[-1].get("id"), _without_numbers(line)), line)


def _without_numbers(text: str) -> str:
    return re.sub(r"\d+", "#", text)


def _outcome(name: str, doc: dict) -> dict:
    """How a job ended."""
    state, attempts = doc["task"]["state"], doc.get("attempts") or [{}]
    runs = sum(1 for a in attempts if a.get("started_ts"))
    why = job_report.failure_notes(doc) if state in ("failed", "outputs_missing") else []
    return {"ok": state == "done", "name": name, "state": state, "rc": attempts[-1].get("rc"), **({"runs": runs} if runs > 1 else {}),
            **({"notes": job_report.start_notes(attempts[-1])} if attempts[-1].get("notes") else {}), **({"why": why} if why else {})}


def wait_for_jobs(names: list[str], as_json: bool) -> dict:
    """Look at each job once per second until all of them have ended, also after one has failed. Return {job: how it ended}."""
    now, results, told, seconds = dict.fromkeys(names, ""), {}, set(), 0                 # now: {job that has not ended: its state, as printed}
    while now:
        for name in list(now):
            doc = hub_api.get(f"/v1/task/{name}")
            if not as_json:
                _tell_news(name, doc, now[name], told)
            now[name] = _as_printed(doc["task"]["state"], (doc.get("attempts") or [{}])[-1])
            if doc["task"]["state"] in schema.TERMINAL:
                del now[name]
                results[name] = _outcome(name, doc)
                for line in () if as_json else results[name].get("why", ()):
                    print(f"  {line}", file=sys.stderr)
        waiting = [name for name, state in now.items() if state == "pending"]
        if waiting and seconds % 5 == 3:                 # one job at a time: with many jobs, this is a costly question
            name = waiting[seconds // 5 % len(waiting)]
            why = job_report.waits(hub_api.get(f"/v1/why/{name}"))
            if why and _without_numbers(why) not in told:
                told.add(_without_numbers(why))
                print(f"[{name}] waits: {why}", file=sys.stderr, flush=True)
        if now:
            time.sleep(1.0)
            seconds += 1
    return results
