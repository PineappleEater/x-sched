"""Nothing private gets into the repository."""
import importlib.util
import shutil
import subprocess
import unittest
from pathlib import Path

from support.home import new_folder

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

    @unittest.skipUnless(shutil.which("git"), "needs Git")
    def test_what_git_ignores_is_left_out(self):
        repo = Path(new_folder(self))
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        private = "log of /ho" + "me/somebody/results\n"
        for name, text in {".gitignore": "*.cache\n", "run.cache": private, "new.txt": private}.items():
            (repo / name).write_text(text)
        files, hits = scan_hygiene.scan(repo)
        self.assertEqual((files, [h["file"] for h in hits]), (2, ["new.txt"]))

    def test_the_name_of_a_folder_above_does_not_matter(self):
        unpacked = Path(new_folder(self), "build", "x-sched")
        (unpacked / "__pycache__").mkdir(parents=True)
        for name in ("notes.txt", "__pycache__/notes.txt"):
            (unpacked / name).write_text("log of /ho" + "me/somebody/results\n")
        files, hits = scan_hygiene.scan(unpacked)
        self.assertEqual((files, [h["file"] for h in hits]), (1, ["notes.txt"]))

    def test_a_list_of_private_names(self):
        folder = Path(new_folder(self))
        (folder / "repo").mkdir()
        (folder / "repo" / "notes.txt").write_text("it ran on lab-gpu-7\n")
        (folder / "names.json").write_text('["LAB-GPU-\\\\d"]')
        self.assertEqual(scan_hygiene.scan(folder / "repo"), (1, []))
        self.assertEqual(scan_hygiene.scan(folder / "repo", folder / "names.json"), (1, [{"file": "notes.txt", "line": 1, "rule": "denylist[0]"}]))
        with self.assertRaisesRegex(SystemExit, "There is no .*name.json"):
            scan_hygiene.scan(folder / "repo", folder / "name.json")
