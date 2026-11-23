#!/usr/bin/env python3
"""Repository hygiene & secret scanner (CI gate).

Checks every text file for:
  1. Private keys and long hardcoded API keys / tokens
  2. Absolute user home paths (/home/<user>/, /Users/<user>/)
  3. Non-loopback, non-RFC5737 IPv4 addresses and private tailnet/internal URLs
  4. Optional private denylist (JSON list of regexes passed via --denylist, never committed)

Exit 0 when clean, nonzero on any match (prints file & line number only, never secret contents).
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import re
from pathlib import Path

SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", "dist", "build", ".venv", "venv"}
SKIP_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".woff", ".woff2", ".pyc", ".ico", ".sqlite", ".db"}

BUILTIN_PATTERNS = [
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("api_secret", re.compile(r"(?i)(?:api[_-]?key|access[_-]?token|secret[_-]?key)\s*[:=]\s*['\"][A-Za-z0-9_-]{24,}['\"]")),
    ("home_path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")),
    ("internal_url", re.compile(r"(?i)https?://[^\s/]+\.(?:ts\.net|internal)(?:/|\b)")),
]


def scan(root: Path, denylist: Path | None = None):
    patterns = list(BUILTIN_PATTERNS)
    if denylist and denylist.exists():
        for i, pat in enumerate(json.loads(denylist.read_text(encoding="utf-8"))):
            patterns.append((f"denylist[{i}]", re.compile(pat, re.IGNORECASE)))

    hits = []
    files = 0
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if not path.is_file() or path.suffix.lower() in SKIP_EXTS:
            continue
        if path.name == "scan_hygiene.py" or path.name == "scan_release.py":
            continue
        files += 1
        data = path.read_text(encoding="utf-8", errors="replace")
        rel = str(path.relative_to(root))
        for lineno, line in enumerate(data.splitlines(), 1):
            for kind, pat in patterns:
                if pat.search(line):
                    hits.append({"file": rel, "line": lineno, "rule": kind})
                    break
            else:
                for addr in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", line):
                    try:
                        ip = ipaddress.ip_address(addr)
                        if not (ip.is_loopback or str(ip).startswith(("192.0.2.", "198.51.100.", "203.0.113.", "0.0.0.0"))):
                            hits.append({"file": rel, "line": lineno, "rule": "ip_address"})
                            break
                    except ValueError:
                        pass
    return files, hits


def main():
    ap = argparse.ArgumentParser(description="Scan repository for secrets, personal paths, and private identifiers")
    ap.add_argument("root", type=Path, default=Path("."), nargs="?")
    ap.add_argument("--denylist", type=Path, default=None)
    args = ap.parse_args()
    files, hits = scan(args.root, args.denylist)
    print(json.dumps({"files": files, "hits": hits}, indent=2))
    raise SystemExit(1 if hits else 0)


if __name__ == "__main__":
    main()
