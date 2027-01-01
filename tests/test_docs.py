"""The guides name what exists: their links work, and the map of the code base has every module."""
import importlib
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDES = sorted(p for d in (".", "docs", ".github", "examples", "skills", "tests", "x_sched") for p in ((ROOT / d).glob("*.md") if d == "." else (ROOT / d).rglob("*.md")))


def prose(path):
    """The text of a page without its code blocks."""
    return re.sub(r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.M | re.S)


def anchors(path):
    """The anchors that GitHub gives to the headings of a page."""
    out = set()
    for title in re.findall(r"^#{1,6} +(.+?) *$", prose(path), re.M):
        name = re.sub(r"[^\w\- ]", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title).lower()).replace(" ", "-")
        n = 0
        while (key := f"{name}-{n}" if n else name) in out:
            n += 1
        out.add(key)
    return out


class GuideTests(unittest.TestCase):
    def test_links_lead_to_files_and_headings_that_exist(self):
        seen = 0
        for page in GUIDES:
            text = re.sub(r"`[^`\n]*`", "", prose(page))
            for target in re.findall(r"\]\(([^)\s]+)\)|(?:href|src|srcset)=\"([^\"]+)\"", text):
                target = target[0] or target[1]
                if re.match(r"[a-z]+:", target):
                    continue
                name, _, anchor = target.partition("#")
                there = (page.parent / name).resolve() if name else page
                seen += 1
                with self.subTest(page=page.relative_to(ROOT).as_posix(), target=target):
                    self.assertTrue(there.exists(), "no such file")
                    if anchor and there.suffix == ".md":
                        self.assertIn(anchor, anchors(there), "no such heading")
        self.assertGreater(seen, 100)

    def test_the_files_that_the_guides_name_exist(self):
        seen = 0
        for page in GUIDES:
            if page.name != "CHANGELOG.md":        # that one tells how it was
                for name in re.findall(r"`((?:tests|scripts|examples|x_sched)/[\w./]+)`", page.read_text(encoding="utf-8")):
                    seen += 1
                    with self.subTest(page=page.relative_to(ROOT).as_posix(), name=name):
                        self.assertTrue((ROOT / name).exists())
        self.assertGreater(seen, 50)

    def test_python_in_the_guides_imports_what_exists(self):
        found = {("x_sched.kernel.xctl", "get"), ("x_sched.kernel.xctl", "post")}                      # in the guides up to 3.4.1
        for page in GUIDES:
            for module, names in re.findall(r"\bfrom (x_sched[\w.]*) import ([\w, ]+)", page.read_text(encoding="utf-8")):
                found.update((module, name.split(" as ")[0].strip()) for name in names.split(","))
        for module, name in sorted(found):
            with self.subTest(module=module, name=name):
                self.assertTrue(hasattr(importlib.import_module(module), name) or importlib.import_module(f"{module}.{name}"))
        self.assertGreater(len(found), 10)

    def test_the_map_of_the_code_base_has_every_module(self):
        code_map, kit = ((ROOT / f).read_text(encoding="utf-8") for f in ("docs/architecture.md", "x_sched/perf_kit/README.md"))
        for path in sorted((ROOT / "x_sched").rglob("*.py")):
            if path.name not in ("__init__.py", "__main__.py"):
                page, text = ("x_sched/perf_kit/README.md", kit) if path.parent.name == "perf_kit" else ("docs/architecture.md", code_map)
                with self.subTest(module=path.relative_to(ROOT).as_posix()):
                    self.assertTrue(f"`{path.name}`" in text or f"/{path.name}`" in text or f"[`{path.name}`]" in text, f"{page} does not say what this module is for")

    def test_each_file_of_tests_says_what_it_is_about(self):
        for path in sorted((ROOT / "tests").rglob("*.py")):
            with self.subTest(path.name):
                self.assertTrue(path.name == "__init__.py" or path.read_text(encoding="utf-8").startswith('"""'))
