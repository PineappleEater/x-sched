"""Order-preserving sliding-window concurrency, fcntl-locked budget ledger, and tapered-concurrency ETA primitives.

Provides:
- Bounded cross-subject sliding-window concurrency with locked budget reserve/settle
  (`LockedBudgetLedger`) and whole-subject atomic commits (preventing partial-subject corruption
  and concurrent budget overruns).
- Automatic concurrency tapering near the budget gate (`tapered_concurrency_limit`) with
  P95 in-flight drain tail included in ETA estimation.
- Structured separation of `settled_usd / reserved_usd / draining` state and effective end-to-end
  rate (`compute_api_eta`) so completion spikes or draining waits are not misread as stalls.
"""
from __future__ import annotations

import concurrent.futures
import fcntl
import json
import math
import os
import threading
import time
from typing import Any, Callable, Sequence, TypeVar

T = TypeVar("T")


class LockedBudgetLedger:
    """Process- and thread-safe (`threading.Lock` + `fcntl.flock`) reserve/settle API budget ledger."""

    def __init__(self, ledger_path: str, *, cap_usd: float) -> None:
        if cap_usd <= 0:
            raise ValueError(f"cap_usd must be > 0, got {cap_usd}")
        self.ledger_path = os.path.abspath(ledger_path)
        self.lock_path = self.ledger_path + ".lock"
        self.cap_usd = float(cap_usd)
        self._tlock = threading.Lock()
        os.makedirs(os.path.dirname(self.ledger_path) or ".", exist_ok=True)
        with self._locked_state(write=True) as st:
            st["cap_usd"] = self.cap_usd

    class _Ctx:
        def __init__(self, parent: "LockedBudgetLedger", write: bool) -> None:
            self.p = parent
            self.write = write
            self.fh: Any = None
            self.state: dict[str, Any] = {}

        def __enter__(self) -> dict[str, Any]:
            self.p._tlock.acquire()
            self.fh = open(self.p.lock_path, "a+", encoding="utf-8")
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
            try:
                with open(self.p.ledger_path, encoding="utf-8") as f:
                    st = json.load(f)
            except (OSError, ValueError):
                st = {}
            st.setdefault("cap_usd", self.p.cap_usd)
            st.setdefault("settled_usd", 0.0)
            st.setdefault("settled_calls", 0)
            st.setdefault("reservations", {})
            self.state = st
            return st

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            try:
                if exc_type is None and self.write:
                    tmp = f"{self.p.ledger_path}.tmp.{os.getpid()}"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(self.state, f, ensure_ascii=False, sort_keys=True)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp, self.p.ledger_path)
            finally:
                try:
                    fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
                    self.fh.close()
                finally:
                    self.p._tlock.release()

    def _locked_state(self, *, write: bool) -> "_Ctx":
        return self._Ctx(self, write=write)

    def reserve(self, token_id: str, est_usd: float) -> bool:
        """Atomically reserve `est_usd` before an API call; returns False if `settled + reserved + est > cap`."""
        est = max(0.0, float(est_usd))
        with self._locked_state(write=True) as st:
            res = st["reservations"]
            if token_id in res:
                return True
            reserved_sum = sum(float(v) for v in res.values())
            if float(st["settled_usd"]) + reserved_sum + est > float(st["cap_usd"]) + 1e-9:
                return False
            res[str(token_id)] = round(est, 8)
            return True

    def settle(self, token_id: str, actual_usd: float) -> dict[str, Any]:
        """Convert a reservation into settled spend `actual_usd` after the call completes."""
        act = max(0.0, float(actual_usd))
        with self._locked_state(write=True) as st:
            st["reservations"].pop(str(token_id), None)
            st["settled_usd"] = round(float(st["settled_usd"]) + act, 8)
            st["settled_calls"] = int(st["settled_calls"]) + 1
            return self._format_snapshot(st)

    def release(self, token_id: str) -> dict[str, Any]:
        """Release a reservation when a call is cancelled or fails without billing."""
        with self._locked_state(write=True) as st:
            st["reservations"].pop(str(token_id), None)
            return self._format_snapshot(st)

    @staticmethod
    def _format_snapshot(st: dict[str, Any]) -> dict[str, Any]:
        res = st.get("reservations") or {}
        reserved = round(sum(float(v) for v in res.values()), 8)
        settled = round(float(st.get("settled_usd") or 0.0), 8)
        cap = float(st.get("cap_usd") or 0.0)
        return {
            "cap_usd": cap,
            "settled_usd": settled,
            "reserved_usd": reserved,
            "available_usd": round(max(0.0, cap - settled - reserved), 8),
            "active_reservations": len(res),
            "settled_calls": int(st.get("settled_calls") or 0),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._locked_state(write=False) as st:
            return self._format_snapshot(st)


def tapered_concurrency_limit(
    available_usd: float,
    est_unit_usd: float,
    max_concurrency: int,
    *,
    safety_factor: float = 1.25,
) -> int:
    """Taper concurrency near the budget gate.

    Uses full `max_concurrency` when budget is ample; narrows linearly via
    `available_usd / (est_unit_usd * safety_factor)` down to `1` near the cap,
    and returns `0` (drain-only) when remaining budget is below one full unit.
    """
    mx = max(1, int(max_concurrency))
    unit = max(1e-9, float(est_unit_usd))
    avail = float(available_usd)
    if avail + 1e-12 < unit:
        return 0
    safe_units = int(math.floor(avail / (unit * max(1.0, float(safety_factor)))))
    return min(mx, max(1, safe_units))


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    xs = sorted(float(v) for v in vals)
    idx = min(len(xs) - 1, max(0, int(math.ceil(q * len(xs))) - 1))
    return xs[idx]


def compute_api_eta(
    *,
    completed_units: int,
    elapsed_s: float,
    remaining_units: int,
    inflight_latencies_s: Sequence[float] = (),
    historical_call_s: Sequence[float] = (),
    settled_usd: float = 0.0,
    reserved_usd: float = 0.0,
    cap_usd: float | None = None,
    current_window: int | None = None,
    max_window: int | None = None,
) -> dict[str, Any]:
    """API evaluation progress/ETA estimator separating effective rate, reserved budget, and P95 drain tail."""
    el = max(1e-6, float(elapsed_s))
    done = max(0, int(completed_units))
    rem = max(0, int(remaining_units))
    eff_per_s = (done / el) if done > 0 else 0.0
    steady_rem_s = (rem / eff_per_s) if (rem > 0 and eff_per_s > 0) else (0.0 if rem == 0 else float("inf"))

    # P95 per-request latency (combining completed call history and elapsed in-flight lower bound)
    p95_hist = _percentile(historical_call_s, 0.95)
    p95_inflight = _percentile(inflight_latencies_s, 0.95)
    drain_tail_s = max(p95_hist, p95_inflight) if inflight_latencies_s else 0.0

    draining_only = (rem == 0 and len(inflight_latencies_s) > 0) or (current_window == 0 and len(inflight_latencies_s) > 0)
    if draining_only:
        mode = "draining"
        eta_s = drain_tail_s
    elif current_window is not None and max_window is not None and 0 < current_window < max_window:
        mode = "tapering"
        eta_s = max(steady_rem_s, drain_tail_s)
    else:
        mode = "steady"
        eta_s = max(steady_rem_s, drain_tail_s)

    avail = round(max(0.0, float(cap_usd) - float(settled_usd) - float(reserved_usd)), 6) if cap_usd is not None else None
    return {
        "mode": mode,
        "completed_units": done,
        "remaining_units": rem,
        "draining_inflight": len(inflight_latencies_s),
        "effective_units_per_min": round(eff_per_s * 60.0, 3),
        "steady_rem_s": round(steady_rem_s, 2) if math.isfinite(steady_rem_s) else None,
        "p95_drain_tail_s": round(drain_tail_s, 2),
        "eta_s": round(eta_s, 2) if math.isfinite(eta_s) else None,
        "settled_usd": round(float(settled_usd), 6),
        "reserved_usd": round(float(reserved_usd), 6),
        "available_usd": avail,
    }


def _load_committed_subjects(out_jsonl: str, subject_counts: dict[str, int]) -> set[str]:
    if not os.path.isfile(out_jsonl):
        return set()
    seen: dict[str, int] = {}
    with open(out_jsonl, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except ValueError:
                continue
            sid = str(rec.get("subject_id") or "")
            if sid:
                seen[sid] = seen.get(sid, 0) + 1
    return {sid for sid, cnt in seen.items() if cnt >= subject_counts.get(sid, 1)}


def run_subject_window_eval(
    subjects: Sequence[tuple[str, Sequence[T]]],
    eval_item_fn: Callable[[str, int, T], tuple[dict[str, Any], float]],
    out_jsonl: str,
    *,
    ledger: LockedBudgetLedger,
    est_item_usd: float,
    max_subject_window: int = 4,
    max_item_concurrency: int = 16,
    resume: bool = True,
    safety_factor: float = 1.25,
) -> dict[str, Any]:
    """Order-preserving sliding-window concurrent API evaluator by subject.

    1. Opens up to `tapered_concurrency_limit` subjects from the prefix at a time, with per-item
       concurrency capped by `max_item_concurrency`.
    2. Reserves budget via `ledger.reserve` before each call and settles via `ledger.settle` on completion.
    3. Atomically appends and fsyncs only 100%-complete subjects in original order to `out_jsonl`,
       draining cleanly at the budget cap without writing partial subjects.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_jsonl)) or ".", exist_ok=True)
    subj_counts = {str(sid): len(items) for sid, items in subjects}
    committed = _load_committed_subjects(out_jsonl, subj_counts) if resume else set()

    todo = [(str(sid), list(items)) for sid, items in subjects if str(sid) not in committed]
    t0 = time.perf_counter()
    call_durations: list[float] = []
    committed_now = 0
    dropped_incomplete = 0
    budget_stopped = False

    def _run_one_subject(sid: str, items: list[T], pool: concurrent.futures.ThreadPoolExecutor) -> tuple[bool, list[dict[str, Any]]]:
        nonlocal budget_stopped
        n_items = len(items)
        if n_items == 0:
            return True, []
        # Reserve all items for the subject upfront so budget exhaustion never produces a partial subject
        tokens = [f"{sid}:{idx}:{os.getpid()}:{time.monotonic_ns()}" for idx in range(n_items)]
        reserved_idx: list[int] = []
        for idx, tok in enumerate(tokens):
            if ledger.reserve(tok, est_item_usd):
                reserved_idx.append(idx)
            else:
                for r_i in reserved_idx:
                    ledger.release(tokens[r_i])
                budget_stopped = True
                return False, []

        def _do_item(idx: int) -> dict[str, Any]:
            tok = tokens[idx]
            ts = time.perf_counter()
            try:
                rec, actual_usd = eval_item_fn(sid, idx, items[idx])
            except Exception:
                ledger.release(tok)
                raise
            dur = time.perf_counter() - ts
            call_durations.append(dur)
            ledger.settle(tok, actual_usd)
            out_rec = dict(rec)
            out_rec.setdefault("subject_id", sid)
            out_rec.setdefault("item_index", idx)
            return out_rec

        futs = [pool.submit(_do_item, idx) for idx in range(n_items)]
        rows: list[dict[str, Any]] = []
        try:
            for fut in futs:
                rows.append(fut.result())
        except Exception:
            for fut in futs:
                fut.cancel()
            return False, []
        rows.sort(key=lambda r: int(r.get("item_index", 0)))
        return True, rows

    idx_cursor = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_item_concurrency))) as item_pool:
        while idx_cursor < len(todo) and not budget_stopped:
            snap = ledger.snapshot()
            sample_n = max(1, len(todo[idx_cursor][1]))
            est_subj_usd = max(1e-9, float(est_item_usd) * sample_n)
            win = tapered_concurrency_limit(
                snap["available_usd"],
                est_subj_usd,
                max_subject_window,
                safety_factor=safety_factor,
            )
            if win <= 0:
                budget_stopped = True
                break
            batch = todo[idx_cursor : idx_cursor + win]
            idx_cursor += len(batch)

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch)) as subj_pool:
                subj_futs = [subj_pool.submit(_run_one_subject, sid, items, item_pool) for sid, items in batch]
                results = [f.result() for f in subj_futs]

            with open(out_jsonl, "a", encoding="utf-8") as fh:
                wrote_any = False
                for ok, rows in results:
                    if ok:
                        for row in rows:
                            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        committed_now += 1
                        wrote_any = True
                    else:
                        dropped_incomplete += 1
                if wrote_any:
                    fh.flush()
                    os.fsync(fh.fileno())

    elapsed = time.perf_counter() - t0
    final_snap = ledger.snapshot()
    rem_subjects = max(0, len(todo) - committed_now)
    eta_info = compute_api_eta(
        completed_units=committed_now,
        elapsed_s=elapsed,
        remaining_units=rem_subjects,
        inflight_latencies_s=(),
        historical_call_s=call_durations,
        settled_usd=final_snap["settled_usd"],
        reserved_usd=final_snap["reserved_usd"],
        cap_usd=final_snap["cap_usd"],
    )
    return {
        "total_subjects": len(subjects),
        "skipped_existing_subjects": len(committed),
        "committed_subjects": committed_now,
        "dropped_incomplete_subjects": dropped_incomplete,
        "budget_stopped": budget_stopped,
        "ledger": final_snap,
        "eta": eta_info,
        "out_jsonl": os.path.abspath(out_jsonl),
    }
