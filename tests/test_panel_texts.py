"""Every text of the dashboard has a translation, and static/i18n has no others."""
import json
import re
import unittest
from html import unescape
from pathlib import Path

from x_sched.panel import auth

STATIC = Path(auth.__file__).parent / "static"
CALL = re.compile(r'\bt\(\s*("(?:[^"\\]|\\.)*")?')


class Asked(dict):
    """Translations that remember what was looked up."""

    def get(self, text, default=None):
        return self.setdefault(text, default)


def page_texts():
    """The English texts in the scripts, in the HTML file and on the page to sign in."""
    texts = Asked()
    for rejected in (False, True):
        auth.Login(b"key").page("en", texts, rejected)
    texts = set(texts)
    for script in sorted((STATIC / "js").glob("*.js")):
        if script.name == "i18n.js":                 # has t() itself
            continue
        for text in CALL.findall(script.read_text(encoding="utf-8")):
            assert text, f"{script.name}: t() needs the text itself, or nobody can tell which translations there have to be"
            texts.add(json.loads(text))
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    texts.update(unescape(text) for text in re.findall(r"\bdata-t>([^<]+)<", page) + re.findall(r'aria-label="([^"]+)"', page))
    return texts


class TextTests(unittest.TestCase):
    def test_translations(self):
        wanted = page_texts()
        for file in sorted((STATIC / "i18n").glob("*.json")):
            texts = json.loads(file.read_text(encoding="utf-8"))
            self.assertEqual(sorted(wanted - texts.keys()), [], f"{file.name} lacks these")
            self.assertEqual(sorted(texts.keys() - wanted), [], f"{file.name} has these, which the page does not show")
            for english, other in texts.items():
                self.assertEqual(set(re.findall(r"\{\d\}", other)) - set(re.findall(r"\{\d\}", english)), set(), english)


if __name__ == "__main__":
    unittest.main()
