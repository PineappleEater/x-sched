"""From examples/sweep, with x-sched installed:

    python3 train.py --make-configs
    x-sched run --cpu-only --dry-run --sweep "configs/*.yaml" -- python3 train.py --config "{config}"

Remove --dry-run to submit when workers share this directory. JSON is valid YAML.
"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
mode = parser.add_mutually_exclusive_group(required=True)
mode.add_argument("--make-configs", action="store_true")
mode.add_argument("--config", type=Path)
args = parser.parse_args()
if args.make_configs:
    Path("configs").mkdir()
    for i in range(24):
        params = {"lr": [0.01, 0.05, 0.1][i // 8], "steps": 10 * (i % 8 + 1)}
        Path(f"configs/run-{i:02}.yaml").write_text(json.dumps(params), encoding="utf-8")
else:
    params = json.loads(args.config.read_text(encoding="utf-8"))
    weight = 0.0
    for _ in range(params["steps"]):
        weight -= params["lr"] * 2 * (weight - 1)
    print(params, "loss", (weight - 1) ** 2)
