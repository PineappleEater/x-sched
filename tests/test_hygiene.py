"""Repository hygiene test: guarantees zero leaked secrets, user home paths, private IPs, or lab-specific names."""
import unittest
from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import scan_hygiene  # noqa: E402


class HygieneTests(unittest.TestCase):
    def test_no_secrets_home_paths_or_private_ips(self):
        files, hits = scan_hygiene.scan(ROOT)
        self.assertGreater(files, 15)
        self.assertEqual(hits, [], f"Hygiene violations found: {hits[:10]}")


if __name__ == "__main__":
    unittest.main()
