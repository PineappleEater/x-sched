"""A coding agent that calls the tools of `x-sched mcp`. The calls and their answers are real, its words are not."""
import html
import json
import subprocess

import gif
from terminal import Terminal

from x_sched.lab import live

STYLE = """
.window:first-of-type { flex: 1.55 }
#beside { padding: 12px 14px; gap: 9px }
#beside h4 { color: #8b949e; font: 700 11px Mono }
.node { padding: 9px 11px; border: 1px solid #263142; border-radius: 9px; background: #151b25 }
.node b { font: 700 12.5px Mono; color: #f0f6fc }
.node small { display: block; margin: 2px 0 7px; color: #7d8590; font-size: 11px }
.node i, .legend i { display: inline-block; width: 30px; height: 30px; margin-right: 7px; border: 1.5px dashed #3a4656; border-radius: 6px }
i.ours { border: 0; background: var(--c) }
i.new { box-shadow: 0 0 0 2px #f0f6fc }
i.others { border: 0; background: repeating-linear-gradient(135deg, #3b4352 0 4px, #2a303b 4px 8px) }
.legend { display: flex; flex-wrap: wrap; gap: 4px 12px; margin-top: auto; color: #8b949e; font-size: 11px }
.legend i { width: 11px; height: 11px; margin-right: 5px; border-radius: 3px; vertical-align: -1px }
"""
SEEDS = [f"whisper-small-sweep-s{seed}" for seed in range(4)]


class Tools:
    def __init__(self, lab):
        self.server = subprocess.Popen(["x-sched", "mcp"], env={**lab.env, "FORCE_COLOR": ""}, cwd=lab.work, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.ask("initialize", protocolVersion="2024-11-05", capabilities={}, clientInfo={"name": "recording", "version": "1"})

    def ask(self, method, **params):
        self.server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
        self.server.stdin.flush()
        return json.loads(self.server.stdout.readline())["result"]

    def call(self, tool, /, **arguments):
        return json.loads(self.ask("tools/call", name=tool, arguments=arguments)["content"][0]["text"])


def cluster(tools, colors):
    """The GPUs of all machines, as `cluster_status` describes them."""
    jobs, nodes = {job["name"]: job for job in tools.call("list_jobs")["jobs"]}, []
    for name, node in tools.call("cluster_status")["nodes"].items():
        tiles, model = [], live.NODES[name]["gpu"].removeprefix("NVIDIA ")
        gpus = [slot for slot in node["slots"] if slot["index"] is not None]
        for gpu in gpus:
            here = gpu["running_jobs"]
            look = ("new ours" if set(here) & set(SEEDS) else "ours") if here else "others" if (name, gpu["index"]) in live.COLLEAGUES else ""
            tiles.append(f'<i class="{look}" style="--c: {colors.get(jobs[here[0]]["line"]) if here else ""}"></i>')
        nodes.append(f'<div class="node"><b>{name}</b><small>{len(gpus)} \u00d7 {html.escape(model)}</small>{"".join(tiles)}</div>')
    legend = [f'<span><i class="ours" style="--c: {colors[line]}"></i>{name}</span>' for line, name in live.LINE_NAMES.items()]
    legend += ['<span><i class="others"></i>colleagues</span>', "<span><i></i>idle</span>"]
    return f'<h4>LIVE CLUSTER \u00b7 {sum(job["state"] == "running" for job in jobs.values())} running</h4>{"".join(nodes)}<div class="legend">{"".join(legend)}</div>'


def record(page, lab, path):
    tools = Tools(lab)
    config = json.loads((live.lab_paths(lab.root)["state"] / "dashboard.config.json").read_text())
    terminal = Terminal(page, "coding agent \u2014 ~/llm-sweep", 1280, 720, STYLE, lambda: cluster(tools, {line["id"]: line["dark"] for line in config["lines"]}))

    def call(tool, describe, /, **arguments):
        """Call a tool as the agent does, and show what `describe` makes of the answer."""
        given = ", ".join(f"{key}={json.dumps(value)}" for key, value in arguments.items())
        terminal.write(f'<span class="green">\u25cf</span> <span class="violet bold">x-sched</span> \u00b7 {tool}(<span class="blue">{html.escape(given)}</span>)\n')
        terminal.shoot(380, '<span class="yellow">  \u2026 running</span>', cursor=False)
        answer = tools.call(tool, **arguments)
        terminal.write("".join(f'<span class="gray">  \u2514 {html.escape(line)}</span>\n' for line in describe(answer)))
        terminal.shoot(900)
        return answer

    terminal.write('<span class="blue bold">\u203a</span> ')
    terminal.shoot(700)
    terminal.type("Run a 4-seed sweep of train.py for whisper-small (12 GB each) on whatever GPUs are idle. Don't touch my colleagues' jobs. Tell me where each seed landed.", (4, 7))
    terminal.write("\n")
    terminal.shoot(500)

    def idle(status):
        gpus = [slot for node in status["nodes"].values() for slot in node["slots"] if slot.get("index") is not None]
        free = [slot["slot"] for slot in gpus if slot["state"] == "up" and not slot.get("running_jobs")]
        return [f"{len(status['nodes'])} nodes \u00b7 {len(gpus)} GPUs \u00b7 {len(free)} idle", f"idle: {', '.join(free[:5]) or 'none'}"]
    call("cluster_status", idle)
    for seed, name in enumerate(SEEDS):
        call("run_job", lambda job: [f"queued {job['name']}"], name=name, cmd=f"python train.py --model whisper-small --seed {seed}", gpu_gib=12, line="speech")
    for _ in range(6):
        terminal.shoot(450)
    found = {}

    def places(answer):
        found.update({job["name"]: job for job in answer["jobs"] if job["name"] in SEEDS})
        return [f"{name.rpartition('-')[2]}  {found[name]['state']:<8} {found[name].get('slot') or ''}" for name in SEEDS]
    call("list_jobs", places, line="speech")
    running = [name for name in SEEDS if found[name]["state"] == "running"]
    says = f"{len(running)} of 4 seeds are running: " + ", ".join(f"{name.rpartition('-')[2]} on {found[name]['slot']}" for name in running) + "."
    if waiting := [name for name in SEEDS if name not in running]:
        call("why_job", lambda answer: [host["slots"][-1] for host in answer["why"]["hosts"] if host["slots"]], name=waiting[0])
        says += " The others start by themselves when a GPU is free."
    terminal.write('\n<span class="green bold">\u2713</span> ')
    terminal.type(says + " The GPUs of your colleagues were left alone.", (5, 8))
    for _ in range(7):
        terminal.shoot(450)
    tools.server.terminate()
    for name in SEEDS:
        lab.run(f"x-sched cancel {name}")
    gif.save(terminal.frames, path)
