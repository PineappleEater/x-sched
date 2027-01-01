"""The GPUs, CPUs and memory of a machine, and what of it `cluster.json` should say."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from . import cluster_json, connections, render



# ---------------------------------------------------------------- Hardware probe & ergonomic node management
_PROBE_PY = connections._USED_PY + r"""
import json, os, shutil, subprocess, sys
gpus, gpu_error, no_size = [], "", []
smi = shutil.which("nvidia-smi") or next((p for p in ("/usr/bin/nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi") if os.path.isfile(p)), None)
if smi:
    try:
        r = subprocess.run([smi, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=25)      # slow with many GPUs and no persistence mode
        if r.returncode == 0:
            for ln in r.stdout.strip().splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 3 and parts[0].isdigit():
                    if not parts[2].replace(".", "").isdigit():      # [N/A]: it shares the memory of the machine, or is broken
                        no_size.append(parts[0])
                        continue
                    mib = float(parts[2])
                    gib = round(mib / 1024.0, 1)
                    tier = f"{int(round(gib))}g"
                    gpus.append({"index": parts[0], "name": parts[1], "total_gib": gib, "limit_gib": gib, "tier": tier})
        if not gpus and not no_size:
            said = [ln for ln in (r.stderr + "\n" + r.stdout).splitlines() if ln.strip() and not ln.split(",")[0].strip().isdigit()]
            gpu_error = (said or ["it lists no GPU"])[0].strip()[:200]
    except Exception as e:
        gpus, gpu_error = [], str(e)[:200]
ram_gib = None
try:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("MemTotal:"):
                ram_gib = round(int(ln.split()[1]) / (1024 * 1024), 1)
                break
except OSError:
    try:
        r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3)
        if r.returncode == 0 and r.stdout.strip().isdigit():
            ram_gib = round(int(r.stdout.strip()) / (1024 ** 3), 1)
    except Exception:
        pass
port = int(sys.argv[1]) if len(sys.argv) > 1 else 0
while port and used(port):
    port += 1
print(json.dumps({
    "ok": True,
    "free_port": port,
    "hostname": socket.gethostname().split(".")[0],
    "cpus": os.cpu_count() or 1,
    "ram_gib": ram_gib,
    "gpus": gpus,
    "gpu_error": gpu_error,
    "no_size": no_size,
    "nvidia_smi": smi,
    "work": os.path.join(os.path.expanduser("~"), "workspace"),
    "python": shutil.which("python3") or "python3",
}))
""".strip()


def _hardware_settings(hw: dict) -> dict:
    """What `cluster.json` records about a machine: without `gpus`, its agent offers no GPU."""
    out: dict[str, object] = {}
    if hw.get("cpus"):
        out["cpu"] = int(hw["cpus"])
    if hw.get("ram_gib"):
        out["ram_gib"] = float(hw["ram_gib"])
    if hw.get("gpus"):
        out["gpus"] = {
            str(g["index"]): {
                "total_gib": float(g["total_gib"]),
                "limit_gib": float(g["limit_gib"]),
                "tier": str(g["tier"]),
                **({"name": str(g["name"])} if g.get("name") else {}),
            }
            for g in hw["gpus"]
        }
        out["baseline_cards"] = len(hw["gpus"])
    return out


def _update_hardware(node: dict, hw: dict, name: str = "") -> list[str]:
    """Put what a probe found into the entry of a node. What the user has set lower stays. Return what the user should know.
    `name`: what to write after `x-sched node add` to run this again."""
    new, had, notes = _hardware_settings(hw), node.get("gpus") if isinstance(node.get("gpus"), dict) else None, []
    for key, unit in (("cpu", "CPU cores"), ("ram_gib", "GiB of memory")):
        if 0 < (own := float(node.get(key) or 0)) < 0.98 * float(new.get(key) or 0):      # the memory varies a little with the kernel
            notes.append(f"x-sched still uses {own:g} of its {new.pop(key):g} {unit}, as set in cluster.json ({key})")
    found, cards, no_size = new.pop("gpus", {}), new.pop("baseline_cards", 1), hw.get("no_size") or []
    if bare := [i for i in no_size if i not in (had or {})]:
        notes.append(f"x-sched does not use its GPU {', '.join(bare)}, because nvidia-smi does not say how much memory it has")
    if wrong := hw.get("gpu_error") or ("" if found or not had or hw.get("nvidia_smi") else "it is not installed, or not in the PATH of SSH commands"):
        notes.append(f"nvidia-smi does not work there: {wrong}. " + (
            "Its GPUs stay in the cluster. If they are gone for good, remove \"gpus\" from this node in cluster.json" if had
            else f"So x-sched uses no GPU there. When it works, run: x-sched node add {name}"))
    elif had is None:
        node.update({"gpus": found} if found else {}, baseline_cards=cards)
    else:
        def same(a, b) -> bool:
            size = a.get("total_gib") if isinstance(a, dict) else None            # a bare number is a limit
            return size is None or abs(float(size) - b["total_gib"]) <= 0.5 + 0.05 * b["total_gib"]
        node["gpus"] = {i: g if i in no_size or same(g, found[i]) else found[i] for i, g in had.items() if i in found or i in no_size}
        for i, g in node["gpus"].items():                                         # older versions set a limit 2 GiB below the size
            if g is not had[i] and (limit := float(had[i].get("limit_gib") or 0)) and limit < float(had[i]["total_gib"]) - 2.1:
                notes.append(f"its GPU {i} now has {g['total_gib']:g} GiB, so your limit of {limit:g} GiB for the old one no longer applies")
        if gone := sorted(set(had) - set(node["gpus"])):
            notes.append(f"it has no GPU {', '.join(gone)} any more")
        if more := sorted(set(found) - set(had)):
            notes.append(f"x-sched does not use its GPU {', '.join(more)}, which cluster.json does not list. To use all GPUs, remove \"gpus\" from this node there and run this command again")
        if node.get("baseline_cards"):
            node["baseline_cards"] = max(1, min(int(node["baseline_cards"]), len(node["gpus"])))
        if had and not node["gpus"]:                                              # an empty list means: use none
            del node["gpus"]
    node.update(new)
    return notes


def probe_nodes(doc: dict, ssh_bin: str = "ssh") -> tuple[dict[str, str], dict[str, str]]:
    """Record the hardware of all nodes in a new `cluster.json` document.

    Return {node: error} for the nodes that did not answer, and {node: what the user should know} for the others."""
    from concurrent.futures import ThreadPoolExecutor
    _, hub_port = cluster_json._parse_host_port(str(doc["hub"]["listen"]), 18800)
    nodes, failed, notes = doc["nodes"], {}, {}
    with ThreadPoolExecutor(max(1, min(16, len(nodes)))) as pool:
        found = pool.map(lambda n: probe_host_hardware(str(n.get("ssh") or ""), ssh_bin=ssh_bin, port=hub_port if n.get("ssh") else 0), nodes.values())
        for (name, node), hw in zip(nodes.items(), found):
            if hw.get("ok"):
                if said := _update_hardware(node, hw, name + render.config_arg(Path(doc["state_dir"]).expanduser() / "cluster.json")):
                    notes[name] = "; ".join(said)
                if hw.get("free_port", hub_port) not in (0, hub_port):
                    node["tunnel_port"] = hw["free_port"]
            else:
                failed[name] = str(hw.get("error"))
    return failed, notes


def probe_host_hardware(ssh_host: str = "", ssh_bin: str = "ssh", timeout: int = 40, port: int = 0) -> dict:
    """Inspect local or remote SSH host hardware (GPUs, CPU cores, RAM, workspace, python3).

    `free_port` in the result is `port`, or the next one that no program there uses."""
    if not ssh_host:
        ask = lambda: subprocess.run([sys.executable, "-c", _PROBE_PY, str(port)], capture_output=True, text=True, timeout=timeout)
    else:
        ask = lambda: connections._ssh(ssh_bin, ssh_host, connections._python("python3", _PROBE_PY, str(port)), timeout, options=("-o", "StrictHostKeyChecking=accept-new"))
    try:
        r = ask()
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "error": str(e)}
    if r.returncode != 0:
        err = (r.stderr or r.stdout or f"exit {r.returncode}").strip().splitlines()
        return {"ok": False, "error": err[-1] if err else f"exit {r.returncode}"}
    try:
        out = json.loads((r.stdout or "").strip().splitlines()[-1])
        if isinstance(out, dict):
            out.setdefault("ok", True)
            return out
    except (ValueError, IndexError):
        pass
    return {"ok": False, "error": f"unexpected probe output: {(r.stdout or '')[:160]}"}
