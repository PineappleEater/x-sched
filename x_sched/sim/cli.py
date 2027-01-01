"""CLI entry point for `x-sched sim`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import SimConfig, simulate
from .metrics import format_markdown_report, format_text_report, to_json_report
from .synth import generate_synthetic_trace
from .trace import Trace, load_trace, save_trace


def _load_json_arg(flag: str, raw: str | None) -> dict:
    """The settings that `--params` or `--compare` gives: a JSON object, or the name of a file with one."""
    if not raw:
        return {}
    path = Path(raw.strip()).expanduser()
    try:
        inline = raw.lstrip().startswith(("{", "["))
        data = json.loads(raw if inline else path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"{flag}: cannot read {path}: {exc.strerror}. Give a file, or JSON such as '{{\"scoring\": \"cost\"}}'") from None
    except ValueError as exc:
        raise SystemExit(f"{flag}: {'this' if inline else path} is not JSON: {exc}") from None
    if not isinstance(data, dict):
        raise SystemExit(f"{flag} needs a JSON object, such as '{{\"scoring\": \"cost\"}}'")
    return data


def _load_trace(path: str) -> Trace:
    try:
        trace = load_trace(path)
    except OSError as exc:
        raise SystemExit(f"--trace: cannot read {path}: {exc.strerror or exc}") from None
    except ValueError as exc:
        raise SystemExit(f"--trace: {path}: {exc}") from None
    if not trace.tasks:
        raise SystemExit(f'--trace: {path} has no tasks. Each is a line such as {{"type": "task", "id": "t1", "submit_ts": 1700000000, "est_s": 900, "req": {{"vram": 16}}}}')
    return trace


def _config(flag: str, params: dict, args: argparse.Namespace) -> SimConfig:
    try:
        return SimConfig.from_params(params, round_s=args.round_s, until_hours=args.until)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"{flag}: {exc}") from None


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not value >= 0:
        raise argparse.ArgumentTypeError(f"this has to be a number, 0 or more, and not {text}")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="x-sched sim",
        description="Trace-driven offline scheduling simulator for x-sched",
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", default=None, help="Path to JSONL or JSONL.GZ trace file")
    src.add_argument("--synthetic", type=int, default=None, metavar="N", help="Generate a deterministic synthetic trace with N tasks")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for --synthetic (default: 42)")
    ap.add_argument("--params", default=None, help="Baseline solver/sim params as inline JSON or path to JSON file")
    ap.add_argument("--compare", default=None, help="Candidate solver/sim params (JSON or file) for side-by-side comparison")
    ap.add_argument("--until", type=_number, default=None, metavar="HOURS", help="Stop simulation after HOURS of simulated time")
    ap.add_argument("--round-s", type=_number, default=None, help="Solver round interval in seconds (default: 2.0; 0: whenever something changes)")
    ap.add_argument("--out", default=None, metavar="FILE", help="Write structured JSON report to FILE")
    ap.add_argument("--md", default=None, metavar="FILE", help="Write Markdown report to FILE")
    ap.add_argument("--save-trace", default=None, metavar="FILE", help="Save generated synthetic trace to FILE (.jsonl or .jsonl.gz)")
    args = ap.parse_args(argv)

    if args.trace is not None:
        trace = _load_trace(args.trace)
    else:
        if args.synthetic < 0:
            raise SystemExit("--synthetic N must be >= 0")
        trace = generate_synthetic_trace(args.synthetic, seed=args.seed)
        if args.save_trace:
            save_trace(trace, args.save_trace)

    base_raw = _load_json_arg("--params", args.params)
    cmp_raw = None if args.compare is None else _load_json_arg("--compare", args.compare)
    base_cfg = _config("--params", base_raw, args)
    # What --compare does not name is as in --params.
    cmp_cfg = None if cmp_raw is None else _config("--compare", {**base_raw, **cmp_raw}, args)
    base_res = simulate(trace, base_cfg)
    cmp_res = None if cmp_cfg is None else simulate(trace, cmp_cfg)

    print(format_text_report(base_res.metrics, cmp_res.metrics if cmp_res else None))

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = to_json_report(
            base_res.metrics,
            cmp_res.metrics if cmp_res else None,
            params_base=base_raw,
            params_compare=cmp_raw,
        )
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.md:
        md_p = Path(args.md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(
            format_markdown_report(base_res.metrics, cmp_res.metrics if cmp_res else None),
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
