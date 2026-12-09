"""Offline trace-driven discrete-event simulator for `x_sched.kernel.solver`."""
from __future__ import annotations

from .engine import SimConfig, SimResult, SlowdownFn, proportional_slowdown, simulate
from .metrics import (
    SimMetrics,
    TaskRecord,
    format_markdown_report,
    format_text_report,
    percentile,
    to_json_report,
)
from .synth import generate_synthetic_trace
from .trace import (
    Trace,
    TraceAttempt,
    TraceHost,
    TraceSlot,
    TraceTask,
    load_trace,
    save_trace,
    trace_from_rows,
)

__all__ = [
    "SimConfig",
    "SimMetrics",
    "SimResult",
    "SlowdownFn",
    "TaskRecord",
    "Trace",
    "TraceAttempt",
    "TraceHost",
    "TraceSlot",
    "TraceTask",
    "format_markdown_report",
    "format_text_report",
    "generate_synthetic_trace",
    "load_trace",
    "percentile",
    "proportional_slowdown",
    "save_trace",
    "simulate",
    "to_json_report",
    "trace_from_rows",
]
