"""CLI entry point for `x-sched sim`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import SimConfig, simulate
from .metrics import format_markdown_report, format_text_report, to_json_report
from .synth import generate_synthetic_trace
from .trace import load_trace, save_trace


def _load_json_arg(raw: str | None) -> dict:
    """Parse a JSON string or load a JSON object from a file path."""
    if not raw:
        return {}
    s = raw.strip()
    if s.startswith("{"):
        data = json.loads(s)
    else:
        p = Path(s).expanduser()
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            data = json.loads(s)
    if not isinstance(data, dict):
        raise SystemExit(f"expected JSON object for parameter override, got {type(data).__name__}")
    return data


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
    ap.add_argument("--until", type=float, default=None, metavar="HOURS", help="Stop simulation after HOURS of simulated time")
    ap.add_argument("--round-s", type=float, default=None, help="Solver round interval in seconds (default: 2.0)")
    ap.add_argument("--out", default=None, metavar="FILE", help="Write structured JSON report to FILE")
    ap.add_argument("--md", default=None, metavar="FILE", help="Write Markdown report to FILE")
    ap.add_argument("--save-trace", default=None, metavar="FILE", help="Save generated synthetic trace to FILE (.jsonl or .jsonl.gz)")
    args = ap.parse_args(argv)

    if args.trace is not None:
        trace = load_trace(args.trace)
    else:
        if args.synthetic < 0:
            raise SystemExit("--synthetic N must be >= 0")
        trace = generate_synthetic_trace(args.synthetic, seed=args.seed)
        if args.save_trace:
            save_trace(trace, args.save_trace)

    base_raw = _load_json_arg(args.params)
    base_cfg = SimConfig.from_params(base_raw, round_s=args.round_s, until_hours=args.until)
    base_res = simulate(trace, base_cfg)

    cmp_res = None
    cmp_raw = None
    if args.compare is not None:
        cmp_raw = _load_json_arg(args.compare)
        # Merge compare overrides on top of baseline params so partial diffs work naturally.
        merged_cmp = {**base_raw, **cmp_raw}
        cmp_cfg = SimConfig.from_params(merged_cmp, round_s=args.round_s, until_hours=args.until)
        cmp_res = simulate(trace, cmp_cfg)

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
