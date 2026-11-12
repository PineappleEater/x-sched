"""Scan release text with generic checks and an external, private regex denylist.
The denylist must never be committed. Exit nonzero on any hit; print no secrets.
"""
import argparse
import ipaddress
import json
from pathlib import Path
import re
import subprocess


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--denylist',type=Path)
    args=ap.parse_args()
    patterns=[re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
              re.compile(r'(?i)(?:api[_-]?key|access[_-]?token)\s*[:=]\s*[\"\x27][a-zA-Z0-9_-]{24,}'),
              re.compile(r'/(?:home|Users)/[^/\s]+/'),re.compile(r'(?i)https?://[^\s/]+\.(?:ts\.net|internal)(?:/|\b)')]
    if args.denylist:
        patterns += [re.compile(p,re.IGNORECASE) for p in json.loads(args.denylist.read_text())]
    hits=[];files=0
    for path in sorted(args.root.rglob('*')):
        if not path.is_file() or path.suffix.lower() in ('.png','.jpg','.jpeg','.woff','.pyc'):
            continue
        files+=1
        data=path.read_text(errors='replace')
        for lineno,line in enumerate(data.splitlines(),1):
            bad=any(p.search(line) for p in patterns)
            for address in re.findall(r'\b(?:\d{1,3}\.){3}\d{1,3}\b',line):
                try:
                    ip=ipaddress.ip_address(address)
                    bad |= not (ip.is_loopback or str(ip).startswith(('192.0.2.','198.51.100.','203.0.113.')))
                except ValueError:
                    pass
            if bad:hits.append({'file':str(path.relative_to(args.root)),'line':lineno})
    print(json.dumps({'files':files,'hits':hits},indent=2))
    raise SystemExit(bool(hits))


if __name__=='__main__':main()
