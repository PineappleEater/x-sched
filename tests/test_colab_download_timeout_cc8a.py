import tempfile
import unittest
from pathlib import Path

from x_sched.kernel import colab


class ColabDownloadTimeoutGuardsTest(unittest.TestCase):
    def test_download_optional_handles_timeout_and_legacy_signature(self):
        class TimeoutBe:
            def download(self, name, src, dst, optional=False, timeout=None, retries=None):
                raise RuntimeError('cli-download-timeout')

        class LegacyBe:
            def __init__(self):
                self.calls = []

            def download(self, name, src, dst, optional=False):
                self.calls.append((name, src, optional))
                Path(dst).write_text('{"state":"running"}')
                return True

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / 'status.json'
            self.assertFalse(colab._download_optional(TimeoutBe(), 's1', '/r/status.json', dst, timeout=60, label='status.json'))
            leg = LegacyBe()
            self.assertTrue(colab._download_optional(leg, 's1', '/r/status.json', dst, timeout=60, retries=1, label='status.json'))
            self.assertEqual(leg.calls, [('s1', '/r/status.json', True)])

    def test_classify_artifact_fetch_rc(self):
        self.assertEqual(colab._classify_artifact_fetch_rc(0, 'OperationError: cli-download-timeout'), 75)
        self.assertEqual(colab._classify_artifact_fetch_rc(0, 'sha256 mismatch'), 1)
        self.assertEqual(colab._classify_artifact_fetch_rc(1, 'OperationError: cli-download-timeout'), 1)


if __name__ == '__main__':
    unittest.main()
