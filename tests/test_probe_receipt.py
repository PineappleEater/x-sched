"""Receipts that perf_kit.train_runner signs: whether they are genuine, and whether they show that a job uses its GPU."""
import json
import unittest
from pathlib import Path

from support.home import new_folder
from support.receipts import signed_receipt

from x_sched.gates.probe_receipt_gate import check_probe_receipt, is_valid_two_slot_evidence


class SignedCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(new_folder(self))

    def file(self, receipt, name='r.json'):
        (self.root / name).write_text(receipt if isinstance(receipt, str) else json.dumps(receipt))
        return str(self.root / name)

    def codes(self, receipt, **job):
        """What is wrong with a receipt, for a job of one hour."""
        answer = check_probe_receipt(receipt and self.file(receipt), **{'est_h': 1, **job})
        self.assertEqual((answer['ok'], bool(answer['problems'])), (not answer['codes'], bool(answer['codes'])))
        return answer['codes']


class SignedReceiptTests(SignedCase):
    def setUp(self):
        super().setUp()
        self.script = self.root / 'train.py'
        self.script.write_text('print("train")\n')

    def test_a_good_one(self):
        self.assertEqual(check_probe_receipt(self.file(signed_receipt(self.script)), script_path=str(self.script), est_h=1, batch_count=4)['verdict'], 'PASS')
        self.assertEqual(self.codes(signed_receipt(self.script)), [], 'without the script, its hash does not matter')

    def test_what_is_not_genuine(self):
        good = signed_receipt(self.script)
        for receipt, code in (({**good, 'cuda_over_wall': 0.83}, 'RECEIPT_INVALID_SIG'), (signed_receipt(self.script, script_sha256='b' * 64), 'SCRIPT_SHA_MISMATCH'), (signed_receipt(self.script, script_sha256='b'), 'SCRIPT_SHA_MISMATCH'),
                              ({key: value for key, value in good.items() if key != 'receipt_sig'}, 'RECEIPT_UNSIGNED_OR_MANUAL'), ({**good, 'receipt_sig': ' '}, 'RECEIPT_UNSIGNED_OR_MANUAL'),
                              ({**good, 'receipt_sig': 'sha256:\u00e9'}, 'RECEIPT_INVALID_SIG'), (signed_receipt(self.script, schema='other'), 'RECEIPT_UNSIGNED_OR_MANUAL'),
                              ('gpu_busy: 0.90\nvram_peak: 60/78 GiB\n', 'RECEIPT_UNSIGNED_OR_MANUAL'), ('[]', 'RECEIPT_UNSIGNED_OR_MANUAL')):
            with self.subTest(receipt):
                self.assertEqual(self.codes(receipt, script_path=str(self.script)), [code])

    def test_numbers_that_cannot_be(self):
        for code, changes in {'RECEIPT_INCONSISTENT': (dict(cuda_over_wall=0.95), dict(vram_frac=0.99), dict(cpu_dispatch_gap=-1.0), dict(cpu_dispatch_gap=0.5), dict(h2d_pin_alloc_count=-1), dict(h2d_pin_alloc_count=1.5), dict(step_wall_ms=0),
                                                       dict(vram_peak_gib=-1), dict(vram_peak_gib='64'), dict(vram_peak_gib=None), dict(in_pack_dead_zone='no'), dict(vram_frac=True)),
                              'ZERO_SYNC_DISABLED': (dict(zero_sync_mode=0), dict(zero_sync_mode=1), dict(zero_sync_mode=True)), 'RECEIPT_PROBE_FAILED': (dict(verdict='FAIL'),)}.items():
            for change in changes:
                with self.subTest(change):
                    self.assertEqual(self.codes(signed_receipt(**change)), [code])

    def test_a_gpu_that_waits(self):
        self.assertEqual(self.codes(signed_receipt(cuda_kernel_ms=55.0, cuda_over_wall=0.55, cpu_dispatch_gap=0.45, h2d_pin_alloc_count=3)), ['CUDA_UTIL_LOW', 'CPU_DISPATCH_GAP', 'DYNAMIC_PIN_ALLOC'])
        self.assertEqual(self.codes(signed_receipt(cuda_kernel_ms=70.0, cuda_over_wall=0.7, cpu_dispatch_gap=0.3)), [])

    def test_who_needs_one(self):
        slow = signed_receipt(cuda_kernel_ms=40.0, cuda_over_wall=0.40, cpu_dispatch_gap=0.60)
        for receipt, job, verdict in ((None, dict(est_h=0.025), 'EXEMPT_FAST_PROBE'), ('gpu_busy: 0.5', dict(est_h=0.05), 'EXEMPT_FAST_PROBE'), (slow, dict(est_h=0.02), 'REJECT'), (None, dict(est_h=0), 'NOT_REQUIRED'),
                                      (None, dict(est_h=None), 'NOT_REQUIRED'), (None, dict(est_h='soon'), 'NOT_REQUIRED'), (None, dict(est_h=0.2), 'NOT_REQUIRED'), (None, dict(est_h=0.25), 'REJECT'), (None, dict(est_h=0.02, batch_count=2), 'REJECT'),
                                      (None, dict(est_h=0.02, gpu_count=2), 'NOT_REQUIRED'), (None, dict(est_h=9, require_signed=False), 'NOT_REQUIRED')):
            with self.subTest(job, receipt=receipt):
                answer = check_probe_receipt(receipt and self.file(receipt), **job)
                self.assertEqual((answer['verdict'], answer['ok']), (verdict, verdict != 'REJECT'))
                self.assertEqual(bool(answer['warnings']), answer['ok'])
        missing = check_probe_receipt(None, est_h=1)
        self.assertEqual(missing['codes'], ['RECEIPT_MISSING'])
        self.assertIn('attach `# perf_receipt=<path.json>`', missing['problems'][0])
        self.assertEqual(check_probe_receipt(str(self.root / 'gone.json'), est_h=1)['codes'], ['RECEIPT_MISSING'])


class HalfAGpuTests(SignedCase):
    """From 45% to 70% of the memory, two jobs do not fit on a GPU, and one leaves much of it unused."""

    def half(self, **changes):
        return signed_receipt(**{'vram_peak_gib': 45.0, 'vram_frac': 0.5769, 'in_pack_dead_zone': True, **changes})

    def test_it_has_to_show_that_two_do_not_fit(self):
        answer = check_probe_receipt(self.file(self.half()), est_h=1, pack_exempt='dynamic shapes')
        self.assertEqual(answer['codes'], ['PACK_DEAD_ZONE_UNPROVEN'])
        self.assertIn("free-text pack_exempt='dynamic shapes' is rejected", answer['problems'][0])
        self.assertEqual(self.codes(self.half(two_slot_evidence=dict(outcome='oom', oom_gib=22.4))), [])
        small = signed_receipt(vram_peak_gib=45.0, slot_usable_gib=50.0, vram_frac=0.9)
        self.assertEqual(self.codes(small), [])
        self.assertEqual(self.codes(small, slot_gib=78), ['PACK_DEAD_ZONE_UNPROVEN'], 'the job goes to a larger GPU')

    def test_what_counts_as_evidence(self):
        slower = dict(outcome='throughput_degraded', single_step_ms=100.0, dual_step_ms=190.5)
        for evidence, ok in (('oom', False), ({}, False), (dict(outcome='oom'), False), (dict(outcome='oom', note='short'), False), (dict(outcome='oom', oom_gib=22.4), True), (dict(outcome='oom', oom_gib=0), False),
                             (dict(outcome='oom', attempt_id='job~1'), True), (dict(outcome='oom', log_sha256='deadbeef'), True), (dict(outcome='oom', note='OOM with two of them'), True), (dict(outcome='slow'), False),
                             (slower, True), ({**slower, 'throughput_ratio': 1.05}, True), ({**slower, 'throughput_ratio': 1.02}, False), ({**slower, 'throughput_ratio': 'low'}, False), ({**slower, 'dual_step_ms': 181.8}, False),
                             ({**slower, 'dual_step_ms': 0}, False), ({**slower, 'dual_step_ms': None}, False)):
            with self.subTest(evidence):
                self.assertEqual(is_valid_two_slot_evidence(evidence)[0], ok)


if __name__ == '__main__':
    unittest.main()
