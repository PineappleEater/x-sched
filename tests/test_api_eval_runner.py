"""perf_kit.api_eval_runner: many requests to a model that costs money."""
import json
import os
import time
import unittest

from support.home import new_folder

from x_sched.perf_kit import LockedBudgetLedger, append_prediction_journal, compute_api_eta, load_resumed_predictions, run_subject_window_eval, tapered_concurrency_limit


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)

    def test_api_eval_runner_locked_ledger_tapering_and_complete_subject_commit(self):
        self.assertEqual(tapered_concurrency_limit(20.0, 1.0, 4, safety_factor=1.25), 4)
        self.assertEqual(tapered_concurrency_limit(2.6, 1.0, 4, safety_factor=1.25), 2)
        self.assertEqual(tapered_concurrency_limit(1.1, 1.0, 4, safety_factor=1.25), 1)
        self.assertEqual(tapered_concurrency_limit(0.8, 1.0, 4, safety_factor=1.25), 0)

        eta = compute_api_eta(
            completed_units=10,
            elapsed_s=100.0,
            remaining_units=0,
            inflight_latencies_s=[30.0, 380.0],
            historical_call_s=[40.0, 60.0],
            settled_usd=8.0,
            reserved_usd=1.5,
            cap_usd=10.0,
            current_window=0,
            max_window=4,
        )
        self.assertEqual(eta["mode"], "draining")
        self.assertEqual(eta["draining_inflight"], 2)
        self.assertGreaterEqual(eta["eta_s"], 380.0, "drain-phase ETA must be bounded below by in-flight P95 tail, not 0s")

        td = new_folder(self)
        ledger = LockedBudgetLedger(os.path.join(td, "ledger.json"), cap_usd=2.50)
        out_jsonl = os.path.join(td, "preds.jsonl")
        # 4 subjects x 3 items at $0.30 each ($0.90/subject): $2.50 cap completes at most 2 subjects ($1.80) with zero partial contamination
        subjects = [(f"S{i}", ["q0", "q1", "q2"]) for i in range(4)]

        def _fake_api(sid: str, idx: int, prompt: str):
            time.sleep(0.01)
            return {"prompt": prompt, "ans": f"{sid}-{idx}"}, 0.28

        rep = run_subject_window_eval(
            subjects,
            _fake_api,
            out_jsonl,
            ledger=ledger,
            est_item_usd=0.30,
            max_subject_window=3,
            max_item_concurrency=6,
        )
        self.assertEqual(rep["committed_subjects"], 2)
        self.assertTrue(rep["budget_stopped"])
        self.assertEqual(rep["ledger"]["active_reservations"], 0)
        self.assertLessEqual(rep["ledger"]["settled_usd"], 2.50)

        rows = [json.loads(ln) for ln in open(out_jsonl, encoding="utf-8") if ln.strip()]
        self.assertEqual(len(rows), 6, "only the 2 complete 3-item subjects should persist, with 0 partial rows")
        by_subj: dict[str, list[int]] = {}
        for r in rows:
            by_subj.setdefault(r["subject_id"], []).append(r["item_index"])
        for idxs in by_subj.values():
            self.assertEqual(idxs, [0, 1, 2])

    def test_sibling_journal_resume_merges_and_backfills(self):
        nas = os.path.join(self.td, 'shared_nas')
        j_old = os.path.join(nas, 'xk_work-node1', 'runs', 'exp1', 'predictions.journal.jsonl')
        j_new = os.path.join(nas, 'xk_work-node2', 'runs', 'exp1', 'predictions.journal.jsonl')
        append_prediction_journal(j_old, {'id': 'q1', 'ans': 'A'}, fsync=False)
        append_prediction_journal(j_old, {'id': 'q2', 'ans': 'old'}, fsync=False)
        append_prediction_journal(j_new, {'id': 'q2', 'ans': 'new'}, fsync=False)
        merged, st = load_resumed_predictions(j_new, key_field='id', backfill=True)
        self.assertEqual(sorted(merged.keys()), ['q1', 'q2'])
        self.assertEqual(merged['q2']['ans'], 'new')
        self.assertEqual(st['backfilled'], 1)
