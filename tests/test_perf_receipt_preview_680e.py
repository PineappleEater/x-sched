"""Keep the legacy submission preview API aligned with the packaged formal gate."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from x_sched.gates import perf_gate as PG
from x_sched.kernel.schema import header


class PerfReceiptPreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def spec(self, script, **fields):
        return {'name': 'preview-main', 'script': script,
                'header': {'gpu_gib': 16, 'est_h': 1, **fields}}

    def receipt(self, busy='0.9'):
        text = (f'gpu_busy: {busy}\ncpu_util: 0.9\nvram_peak: 14 GiB\nstep_s: 0.1\n'
                + '\n'.join(f'{key}: on' for key in PG.OPT_KEYS) + '\n')
        Path(self.root, 'receipt.txt').write_text(text)

    def preview(self, specs, **kw):
        return PG.check_perf_receipt_readonly(specs, header, self.root, ws=self.root, **kw)

    def test_cpu_contract_does_not_write_or_mutate(self):
        specs = [self.spec('# kind=cpu\n# workers=2\necho ok\n', gpu_gib=0, cpu=2)]
        before = copy.deepcopy(specs)
        with mock.patch.object(PG.hooks, 'notify', side_effect=AssertionError('notify')), \
                mock.patch.object(PG, 'record_exempt', side_effect=AssertionError('record')), \
                mock.patch.object(PG, 'stamp_spec_metadata', side_effect=AssertionError('stamp')), \
                mock.patch.object(PG, 'enforce', side_effect=AssertionError('enforce')):
            result = self.preview(specs)
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['blockers'], [])
        self.assertEqual(result['gpu_h'], 0)
        self.assertEqual(specs, before)
        self.assertEqual(list(Path(self.root).iterdir()), [])
        required = {'ok', 'blockers', 'warnings', 'exempts', 'hints', 'pin_soften_blockers',
                    'pin_soften_warnings', 'pin_soften_diagnostics', 'missing_receipt_jobs',
                    'perf_exempt_without_receipt_jobs', 'cuda_timeline_hint_triggered', 'gpu_h'}
        self.assertTrue(required.issubset(result))
        json.dumps(result)

    def test_missing_receipt_is_not_silently_allowed_by_adapter(self):
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_exempt=serial evaluation\necho ok\n')]
        result = self.preview(specs)
        self.assertFalse(result['ok'])
        self.assertEqual(result['missing_receipt_jobs'], ['preview-main'])
        self.assertEqual(result['perf_exempt_without_receipt_jobs'], ['preview-main'])
        self.assertTrue(result['cuda_timeline_hint_triggered'])
        self.assertEqual(result['blockers'], PG.check(specs, header, self.root, ws=self.root)['problems'])

    def test_cumulative_gpu_hours_reuse_formal_receipt_checks(self):
        self.receipt()
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_receipt=receipt.txt\necho ok\n')]
        with mock.patch.dict('os.environ', {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'}):
            self.assertTrue(self.preview(specs)['ok'])
            result = self.preview(specs, prior_gpu_h=14)
            self.assertFalse(result['ok'])
            self.assertEqual(result['blockers'], PG.check(
                specs, header, self.root, prior_gpu_h=14, ws=self.root)['problems'])
        self.assertIn('GPU-h >= 15', '\n'.join(result['blockers']))

    def test_hard_pin_diagnostics_keep_job_and_level(self):
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_probe=1\necho ok\n',
                           pools=['pool:example'], pin_reason='debug_single_host: replay', est_h=1.1)]
        result = self.preview(specs)
        self.assertFalse(result['ok'])
        self.assertEqual(len(result['pin_soften_blockers']), 1)
        self.assertIn(result['pin_soften_blockers'][0], result['blockers'])
        self.assertEqual(result['pin_soften_diagnostics'][0]['job'], 'preview-main')
        self.assertEqual(result['pin_soften_diagnostics'][0]['level'], 'blocker')

    def test_soft_pin_warning_remains_a_warning(self):
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_probe=1\necho ok\n',
                           pools=['pool:example'], pin_reason='vram_physical_min: small model', est_h=0.01)]
        result = self.preview(specs)
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['pin_soften_blockers'], [])
        self.assertEqual(len(result['pin_soften_warnings']), 1)
        self.assertIn(result['pin_soften_warnings'][0], result['warnings'])

    def test_unattributable_receipt_preserves_timeline_hint(self):
        self.receipt('unobserved unknown_foreign_pid')
        specs = [self.spec('# kind=eval\n# ckpts=4\n# perf_receipt=receipt.txt\necho ok\n')]
        with mock.patch.dict('os.environ', {'XSCHED_ALLOW_LEGACY_RECEIPT': '1'}):
            result = self.preview(specs)
            self.assertTrue(result['cuda_timeline_hint_triggered'])
            self.assertIn('per-process CUDA timeline', result['hints'][0])
            self.assertEqual(result['blockers'], PG.check(specs, header, self.root, ws=self.root)['problems'])

    def test_live_probe_quota_is_forwarded(self):
        spec = self.spec('# kind=eval\n# ckpts=4\n# perf_probe=1\necho ok\n',
                         gpu_gib=3, est_h=0.1, card='card-a')
        spec['name'] = 'receipt-smoke-s42'
        tasks = {f'receipt-smoke-s{seed}': {'card': 'card-a', 'state': 'running',
                                         'perf_probe': 1, 'submit_ts': 950}
                 for seed in (102, 202)}
        result = self.preview([spec], tasks=tasks, now=1000)
        self.assertFalse(result['ok'])
        self.assertIn('perf probes', '\n'.join(result['blockers']))

    def test_empty_batch_is_valid_and_json_serializable(self):
        result = self.preview([])
        self.assertTrue(result['ok'])
        self.assertEqual(result['gpu_h'], 0)
        self.assertEqual(result['hints'], [])
        json.dumps(result)


if __name__ == '__main__':
    unittest.main()
