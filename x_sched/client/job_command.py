"""Reads the command of a job: its name, its script, the headers in it, what it asks for, and what it may have forgotten."""
import contextlib
import itertools
import json
import os
import re
import secrets
import shlex
from pathlib import Path

from ..cluster import cluster_json
from ..kernel import job_env, schema, workdir
from . import code_trace, send_code


def parse_gib(raw: str | float | int | None) -> float:
    """Parse human-friendly memory sizes like '12', '12G', '12GiB', '4096M' -> GiB float."""
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip().lower()
    if not s:
        return 0.0
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(g|gb|gib|m|mb|mib)?", s)
    if not m:
        raise SystemExit(f"invalid size {raw!r}: expected e.g. 12, 12G, 16GiB, or 4096M")
    val = float(m.group(1))
    unit = m.group(2) or "g"
    if unit.startswith("m"):
        return round(val / 1024.0, 3)
    return val


def comma_list(text: str) -> list[str] | None:
    """The values of an option like `a,b`, or None if it was not given."""
    return [x.strip() for x in text.split(",") if x.strip()] if text else None


def gpu_request(cpu_only: bool, size, count, script: dict) -> tuple[float, int]:
    """(GiB per GPU, number of GPUs) of a job: what the user asked for, else what its script says, else one GPU with 4 GiB.

    `size`, `count`: None if the user did not say. `script`: `gpu_gib` and `gpus`, if its headers set them."""
    if cpu_only:
        return 0.0, 0
    count = None if count is None else int(count)
    gpus = script.get("gpus") if count is None else count
    gib = parse_gib(size) if size is not None else 0.0 if count == 0 else script.get("gpu_gib", 0.0 if gpus == 0 else 4.0)
    if gib == 0 and count in (None, 1):                  # 1 is the default, so a CPU job may say it
        gpus = 0
    elif gpus is None:
        gpus = 1
    if gib < 0 or gpus < 0 or bool(gib) != bool(gpus):
        raise ValueError(f"{gpus} GPUs with {gib:g} GiB each are not possible")
    return gib, gpus


def job_header(script: str, by_name: dict, *, line: str | None, priority: int | None, cpu_only: bool, gpu_gib, gpus, cpu, ram_gib: float | None, exclusive: bool,
               after: list[str] | None, retries: int | None, pools: list[str] | None, machines: list[str] | None, code: list[str] | None) -> tuple[dict, int]:
    """The header fields for what the user asks of a job with this script, and how many GPUs it gets. None: the user did not say.

    `by_name`: the fields that the user gave with `--header`. The other options count more, and the script counts less."""
    if pools is not None and machines is not None:
        raise ValueError("node and pool both say where the job runs. Give one of them")
    says = {**schema.header(script), **by_name}
    said = {key: says[key] for key in ("gpu_gib", "gpus", "line", "priority") if key in by_name or schema.declares(script, key)}
    gpu_gib, gpus = gpu_request(cpu_only, gpu_gib, gpus, said)
    header = {"line": line or said.get("line") or "default", "priority": said.get("priority", 5) if priority is None else priority,
              "gpu_gib": gpu_gib, "cpu": schema.submission_cpu(cpu, gpu_gib, says)}
    optional = {"gpus": max(1, gpus) if gpus > 1 or "gpus" in said else None, "host_mem_gib": ram_gib, "exclusive_gpu": "1" if exclusive else None,
                "after": after, "max_retries": None if retries is None else max(0, retries), "pools": pools, "machines": machines, "code": code}
    return {**by_name, **header, **{key: value for key, value in optional.items() if value is not None}}, gpus


def job_stem(tokens: list[str]) -> str:
    """Derive a readable short name from command tokens or a script path."""
    skip = {"python", "python3", "bash", "sh", "env", "uv", "run", "torchrun", "accelerate", "launch", "deepspeed"}
    pick = ""
    for tok in tokens:
        t = tok.strip()
        if not t or t.startswith("-") or "=" in t:
            continue
        base = os.path.basename(t)
        stem = os.path.splitext(base)[0]
        if base.lower() in skip or stem.lower() in skip:
            continue
        pick = stem
        break
    if not pick and tokens:
        pick = os.path.splitext(os.path.basename(tokens[0]))[0]
    return re.sub(r"[^a-zA-Z0-9]+", "-", pick).strip("-").lower()[:28] or "job"


def auto_job_name(tokens: list[str]) -> str:
    return f"{job_stem(tokens)}-{secrets.token_hex(2)}"


def _words(tokens: list[str]) -> list[str]:
    """The words of a command. It may be one text, as in `x-sched run -- "bash job.sh | tee log.txt"`."""
    try:
        return shlex.split(tokens[0]) or tokens if len(tokens) == 1 else tokens
    except ValueError:
        return tokens[0].split()


def _script_in(tokens: list[str]) -> str:
    """The script that a command like `./job.sh 3` or `bash -x job.sh 3` runs, or ''."""
    words = iter(tokens if tokens[0].endswith(".sh") else tokens[1:] if re.search(r"(^|/)(ba|z|da)?sh$", tokens[0]) else [])
    for word in words:
        if re.fullmatch(r"[-+]\w*[oO]|--(rc|init-)file", word):           # has a value, as in `bash -eo pipefail job.sh`
            next(words, "")
        elif re.fullmatch(r"-\w*c", word):                               # `bash -c` runs a text
            break
        elif not word.startswith(("-", "+")):
            return word if word.endswith(".sh") else ""
    return ""


def called_script(tokens: list[str], directory: str = "") -> tuple[str, list[str]]:
    """The script that a command runs, and the lines in it that set a header. `bash job.sh 3` and `./job.sh 3` follow them too."""
    name = _script_in(_words(tokens)) if tokens else ""
    path = os.path.join(workdir.absolute(directory), name) if name else ""
    return (path, schema.header_lines(Path(path).read_text(encoding="utf-8", errors="replace"))) if os.path.isfile(path) else ("", [])


def preamble(declared: list[str]) -> str:
    """The lines before the command in the script of a job. `declared`: the header lines of the script that the command runs."""
    return "\n".join(["#!/usr/bin/env bash", *declared, "set -euo pipefail", ""])


def locate(header: dict, script: str, directory: str = "", project: str = "", ask_hub: bool = True) -> tuple[dict, str]:
    """Decide where a job from `x-sched run` runs. Return its header fields and a line for the user.

    It runs in `directory`, or in `project`, by default the current directory. Its code goes along, so that other nodes can run it in
    a copy, if `--code` says so. If it declares files that the Hub has to find, or comes after a job that does, the whole project does."""
    tied, parent = workdir.workspace_headers(header), ""
    chosen = bool(directory or header.get("workdir"))
    if ask_hub and not chosen and not tied:
        parent = next(iter(send_code.parent_outputs(header.get("after") or ())), "")
    fields = send_code.run_location(header, directory or ("" if chosen else project), script, send="code" in tied or not chosen and bool(tied or parent))
    env = f"  (environment: {workdir.tilde(fields['venv'][0])})" if fields.get("venv") else ""
    if fields.get("workdir"):
        return fields, workdir.tilde(fields["workdir"][0]) + env
    where = f"{workdir.tilde(workdir.absolute(directory or project))} on this machine, or a copy on another node"
    if "code" not in tied:
        fields["code"] = ["."]
        where += f". The project goes along because {f'{parent} declares # outputs=' if parent else f'of # {tied[0]}='}"
    return fields, where + env


def header_warnings(path: str) -> list[str]:
    """Which comments in the script of a job look like headers and are none. `path` is '' for a command without a script."""
    found = schema.misspelled(Path(path).read_text(encoding="utf-8", errors="replace")) if path else {}
    return [f"`# {said}=` in {os.path.basename(path)} is not a header of x-sched, so it has no effect. Did you mean `# {meant}=`?" for said, meant in found.items()]


_FILE_TOOLS = frozenset("cat chmod cp diff echo git grep head less ln ls mv printf rm rsync scp sed tail tar touch wc zip".split())


def _python_script(command: str, directory: str) -> str:
    """The path of the first Python script that a command runs, not one that it only copies or prints. '' if there is none."""
    lex, part = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=True), []
    lex.whitespace_split, lex.commenters = True, ""
    try:
        words = [*lex, ";"]
    except ValueError:                                                   # a quote that does not end
        return ""
    for word in words:
        if word.strip("();<>|&"):
            part += [word] if part or not re.match(r"\w+=", word) else []
            continue
        if part[:1] == ["cd"]:
            directory = os.path.join(directory, *part[1:2])
        elif part and os.path.basename(part[0]) not in _FILE_TOOLS:
            if path := next((p for p in (os.path.join(directory, w) for w in part if w.endswith(".py")) if os.path.isfile(p)), ""):
                return path
        part = []
    return ""


def unread_headers(tokens: list[str], directory: str = "") -> list[str]:
    """A note if the command runs a Python script that begins with headers. Only those of shell scripts are read."""
    path = _python_script(tokens[0] if len(tokens) == 1 else shlex.join(tokens), workdir.absolute(directory))
    if not path:
        return []
    begin = itertools.takewhile(lambda line: not line.strip() or line.lstrip().startswith("#"), Path(path).read_text(encoding="utf-8", errors="replace").splitlines())
    found, name = [f"`{' '.join(line.split())}`" for line in schema.header_lines("\n".join(begin))], os.path.basename(path)
    return [f"x-sched reads headers only from .sh scripts, so {', '.join(found[:3])} in {name} {'has' if len(found) == 1 else 'have'} no effect. "
            f"Write {'it' if len(found) == 1 else 'them'} into a .sh script that runs {name}, and submit that"] if found else []


def env_warnings(script: str, directory: str, passed: dict, files=None, header=()) -> list[str]:
    """Which variables of this shell a job would use and does not get. `files`: what its command uses, relative to `directory`.
    `header`: may limit the job to certain `machines` or `pools`."""
    if files is None:
        files = code_trace.dir_files(script, directory).get("dir_files") or {}
    shell, other = [script], []
    for name in files:
        (shell if name.endswith(".sh") else other).append(Path(directory, name).read_text(encoding="utf-8", errors="replace"))
    state, known, header = Path(os.environ.get("XK_STATE_DIR", "~/.xkernel")).expanduser(), {"nodes": {}, "pools_of_host": {}}, dict(header or ())
    for path, key in ((cluster_json.find_cluster_config(), "nodes"), (state / "hub.json", "pools_of_host")):
        with contextlib.suppress(OSError, ValueError, AttributeError):
            known[key] = json.loads(path.read_text(encoding="utf-8")).get(key) or {}
    nodes, pools = known.values()
    machines, only = header.get("machines"), pools and schema.norm_pools(header.get("pools"), pools)
    remote = {bool((n or {}).get("ssh")) for name, n in nodes.items() if (not machines or name in machines) and (not only or set(only).intersection(schema.norm_pools([name], pools)))}
    return job_env.notes("\n".join(shell), "\n".join(other), passed, state / "agent-env.json", True in remote, False in remote)
