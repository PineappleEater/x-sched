"""Repository hygiene test: guarantees zero leaked secrets, user home paths, private IPs, or lab-specific names."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# scripts/ is not a package: load the scanner straight from its file.
_spec = importlib.util.spec_from_file_location("scan_hygiene", ROOT / "scripts" / "scan_hygiene.py")
scan_hygiene = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan_hygiene)


class HygieneTests(unittest.TestCase):
    def test_no_secrets_home_paths_or_private_ips(self):
        files, hits = scan_hygiene.scan(ROOT)
        self.assertGreater(files, 15)
        self.assertEqual(hits, [], f"Hygiene violations found: {hits[:10]}")


if __name__ == "__main__":
    unittest.main()
