"""scripts/release/check_release.py stops a release whose version, files or texts are wrong."""
import importlib.util
import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("check_release", Path(__file__).resolve().parents[1] / "scripts" / "release" / "check_release.py")
check_release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_release)


class ReleaseCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "repo"
        self.dist = Path(tmp.name) / "dist"
        self.dist.mkdir()
        for name, text in {"x_sched/__init__.py": '__version__ = "3.5.0"\n', "x_sched/panel/static/page.js": "1;\n", "CHANGELOG.md": "# Changelog\n\n## [3.5.0] - 2027-01-02\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text, encoding="utf-8")
        cache = self.root / "x_sched" / "__pycache__" / "a.cpython-311.pyc"
        cache.parent.mkdir()
        cache.write_bytes(b"")

    def archives(self, add=(), leave_out=(), sdist_add=(), version="3.5.0"):
        """What the check says about a wheel and an sdist with these files."""
        files = {"x_sched/__init__.py": "", "x_sched/panel/static/page.js": "", "x_sched-3.5.0.dist-info/METADATA": f"Metadata-Version: 2.1\nVersion: {version}\n", **dict.fromkeys(add, "")}
        with zipfile.ZipFile(self.dist / "x_sched-3.5.0-py3-none-any.whl", "w") as zf:
            for name in files.keys() - set(leave_out):
                zf.writestr(name, files[name])
        with tarfile.open(self.dist / "x_sched-3.5.0.tar.gz", "w:gz") as tf:
            for name, text in {"x_sched-3.5.0/PKG-INFO": f"Version: {version}\n", "x_sched-3.5.0/tests/test_a.py": "", **dict.fromkeys(sdist_add, "")}.items():
                info = tarfile.TarInfo(name)
                info.size = len(text)
                tf.addfile(info, io.BytesIO(text.encode()))
        return " ".join(check_release.check_distributions(self.root, self.dist, "3.5.0")["errors"])

    def test_archives(self):
        self.assertEqual(self.archives(), "")
        self.assertRegex(self.archives(leave_out=["x_sched/panel/static/page.js"]), r"lacks files of the package: \['x_sched/panel/static/page\.js'\]")
        self.assertRegex(self.archives(version="3.4.1"), r"wheel has version '3\.4\.1'.*sdist has version '3\.4\.1'")
        for name in ("tests/test_a.py", "scripts/a.py", "x_sched/__pycache__/a.pyc", "x_sched/keys/admin.key", "x_sched/.env"):
            self.assertRegex(self.archives(add=[name]), f"The wheel contains files that do not belong there: .*{name}")
        for name in ("x_sched-3.5.0/.private/a.md", "x_sched-3.5.0/HANDOFF.md", "x_sched-3.5.0/denylist.json"):
            self.assertRegex(self.archives(sdist_add=[name]), f"The sdist contains files that do not belong there: .*{name}")

    def test_archives_that_are_not_there(self):
        self.assertIn("has no wheel", check_release.check_distributions(self.root, self.dist, "3.5.0")["errors"][0])

    def test_changelog(self):
        def says(version, heading):
            (self.root / "x_sched" / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
            (self.root / "CHANGELOG.md").write_text(f"# Changelog\n\n{heading}\n\n## [3.4.1] - 2026-12-26\n", encoding="utf-8")
            return " ".join(check_release.check_version_consistency(self.root)["errors"])
        self.assertEqual(says("3.5.0", "## [3.5.0] - 2027-01-02"), "")
        self.assertEqual(says("3.5.0.dev0", "## [3.5.0] - Unreleased"), "")
        self.assertIn("cannot have an Unreleased top", says("3.5.0", "## [3.5.0] - Unreleased"))
        self.assertIn("does not reference version '3.6.0'", says("3.6.0", "## [3.5.0] - 2027-01-02"))

    def test_other_scripts_only_in_translations(self):
        (self.root / "x_sched" / "panel" / "static" / "i18n").mkdir()
        for name in ("README.zh.md", "x_sched/panel/static/i18n/zh.json", "x_sched/core.py"):
            (self.root / name).write_text("a = 1\n# \u4e2d\u6587\n", encoding="utf-8")
        found = check_release.check_cjk(self.root)
        self.assertEqual([(v["file"], v["sample_lines"]) for v in found["violations"]], [("x_sched/core.py", [2])])


if __name__ == "__main__":
    unittest.main()
