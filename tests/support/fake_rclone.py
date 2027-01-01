"""A program that stands for rclone: the directory $FAKE_DRIVE is the drive `gdrive`. `install` makes the program and its settings."""
import configparser
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path


def install(folder, minutes_left, **more):
    """Returns (program, settings file). The token has so many minutes left. `more`: what else the section says."""
    program, conf = Path(folder, 'rclone'), Path(folder, 'rclone.conf')
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{os.path.abspath(__file__)}" "$@"\n')
    program.chmod(0o755)
    token = dict(access_token='OLD', token_type='Bearer', refresh_token='PERMANENT', expiry=_time(time.time() + 60 * minutes_left))
    said = dict(type='drive', client_id='ID', client_secret='SECRET', token=json.dumps(token), **more)
    conf.write_text('[gdrive]\n' + ''.join(f'{key} = {value}\n' for key, value in said.items()))
    return str(program), str(conf)


def _time(at):
    """As Go writes it, with nine digits after the dot."""
    return time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(at)) + '.123456789Z'


def _renew(conf):
    """rclone gets a new token when the old one is over, not earlier, and keeps it in its settings file."""
    settings = configparser.RawConfigParser()
    settings.read(conf)
    token = json.loads(settings['gdrive']['token'])
    if token['expiry'] < _time(time.time()) and token.get('refresh_token') and 'broken' not in settings['gdrive']:
        settings['gdrive']['token'] = json.dumps(dict(token, access_token='NEW', expiry=_time(time.time() + 3600)))
        with open(conf, 'w') as f:
            settings.write(f)


def _row(path, name):
    """What `rclone lsjson --hash` says about a file or a directory. Google's own documents have no checksum."""
    size = -1 if path.is_dir() else path.stat().st_size
    hashes = {} if path.is_dir() or path.suffix == '.gdoc' else dict(Hashes=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return dict(Path=name, Name=path.name, Size=size, IsDir=path.is_dir(), ID=f'id-of-{path.name}', **hashes)


def main(args):
    conf = args[args.index('--config') + 1] if '--config' in args else os.environ['RCLONE_CONFIG']
    options, (what, *names) = {a for a in args if a.startswith('-')}, [a for a in args if not a.startswith('-') and not a.isdigit() and a not in (conf, '60s')]
    _renew(conf)
    with open(os.environ['FAKE_DRIVE'] + '.log', 'a') as f:
        f.write(what + '\n')
    drive = Path(os.environ['FAKE_DRIVE'], names[-1].removeprefix('gdrive:'))
    if what == 'copyto':
        drive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(names[0], drive)
    elif what == 'cat':
        sys.stdout.buffer.write(drive.read_bytes())
    elif what == 'mkdir':
        drive.mkdir(parents=True, exist_ok=True)
    elif what == 'lsjson':
        if not drive.exists():
            sys.exit('directory not found')
        found = [p for p in sorted(drive.rglob('*') if '-R' in options else drive.iterdir()) if p.is_file()] if '--stat' not in options else []
        print(json.dumps(_row(drive, '') if '--stat' in options else [_row(p, str(p.relative_to(drive))) for p in found]))


if __name__ == '__main__':
    main(sys.argv[1:])
